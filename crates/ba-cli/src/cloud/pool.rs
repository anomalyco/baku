//! A reservation precedes every POST. Neither a timeout nor a successful DELETE proves
//! that billing has stopped. Failed cleanup leaves a durable, non-reusable liability.
use super::{
    Config, Globals, Launch, Selection,
    adapter::{Client, Creation, Presence},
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

pub(super) fn permit(g: &Globals, ids: &str) -> Result<String> {
    ensure!(
        ids.len() <= ba_protocol::farm::MAX_PEERS * 33 && ids.split(',').all(hex_id),
        "expected public invite ID(s)"
    );
    let id = admin(g, &["permit", &g.session_name(), ids])?;
    ensure!(hex_id(&id), "invalid operation permit");
    Ok(id)
}

fn inspect(g: &Globals, id: &str) -> Result<String> {
    let state = admin(g, &["inspect", id])?;
    ensure!(
        matches!(state.as_str(), "idle" | "busy" | "reconnecting" | "pending" | "gone"),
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

fn matching(row: &Instance, s: &Selection, session: &str) -> bool {
    row.session == session && row.preset == s.preset && row.id.is_some() && !row.due(now_secs())
}

fn preflight(s: &Selection, session: &str, c: &Config, store: &Store) -> Result<(Plan, u32)> {
    let mut reusable = 0;
    for row in store
        .ledger
        .instances
        .iter()
        .filter(|r| matching(r, s, session))
    {
        if claim(store, row)?.is_some() {
            reusable += 1;
        }
    }
    let count = s.count.saturating_sub(reusable);
    let plan = store
        .ledger
        .plan(c.policy()?, cost(s, session, c, true, count)?)?;
    Ok((plan, count))
}

pub(super) fn preset_is_gpu(g: &Globals, s: &Selection) -> Result<bool> {
    let (c, _store) = registry::open(g, &s.provider, false)?;
    let preset = c
        .presets
        .get(&s.preset)
        .context("unknown provider preset")?;
    Ok(preset.vram_gb > 0)
}

pub(super) fn estimate(g: &Globals, s: &Selection) -> Result<Value> {
    let (c, store) = registry::open(g, &s.provider, false)?;
    let (plan, count) = preflight(s, &g.session_name(), &c, &store)?;
    Ok(
        json!({"dry_run":true,"provider":s.provider,"preset":s.preset,"new":count,
        "reusable_if_ready":s.count-count,"reservation":plan,"max_lifetime_s":c.limits.max_lifetime_s}),
    )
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
                Ok("idle" | "busy") => {
                    if claim(store, &row)?.is_none() {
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
                    // keep their lease while mesh/direct self-healing runs.
                    if let Some(id) = &row.id
                        && let Ok(client) = api(c)
                    {
                        let verdict = client.health(&c.namespace, id, &row.tag);
                        let _ = admin(g, &["health", &row.invite, verdict.as_str()]);
                        if matches!(
                            verdict,
                            super::adapter::Health::Unhealthy | super::adapter::Health::Terminated
                        ) {
                            remove = true;
                        }
                    }
                }
                Ok("pending") => {
                    // A paired worker may need a new probe after reconnect.
                    // BOOT_S bounds unclaimed startup, not the age of a live
                    // render. acquire() enforces its own readiness deadline.
                    remove = claim(store, &row)?.is_some()
                        && (now.saturating_sub(row.started_at) >= BOOT_S || row.due(now));
                }
                _ => remove = true,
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
    let (c, mut store) = registry::open(g, name, verb != "status")?;
    if verb != "status" && !store.ledger.instances.is_empty() {
        // A failed restart must not prevent the operator from returning machines.
        let watcher = start_watcher(g, name, &c);
        reconcile(g, &mut store, &c, verb == "down", true)?;
        if !store.ledger.instances.is_empty() {
            watcher?;
        }
    }
    Ok(
        json!({"provider":name,"instances":store.ledger.instances,"spent_micro":store.ledger.spent_micro,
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
    let ownership = lock_file(&registry::watcher_lock(g, name)?)?;
    std::io::stdout().write_all(&[1])?;
    std::io::stdout().flush()?;
    let Some(ownership) = ownership else {
        return Ok(());
    };
    let mut next = Instant::now();
    loop {
        {
            let (c, mut store) = registry::open(g, name, true)?;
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
        let (c, mut store) = registry::open(self.globals, &self.selection.provider, true)?;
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
        let (c, mut store) = registry::open(g, &s.provider, true)?;
        preflight(s, &session, &c, &store)?;
        let policy = c.policy()?;
        let preset = c.presets.get(&s.preset).context("unknown preset")?;
        start_watcher(g, &s.provider, &c)?;
        reconcile(g, &mut store, &c, false, true)?;
        for row in &store.ledger.instances {
            if matching(row, s, &session)
                && let Some(file) = claim(&store, row)?
                && inspect(g, &row.invite)? == "idle"
            {
                lease.claims.push(file);
                lease.ids.push(row.invite.clone());
                if lease.ids.len() == s.count as usize {
                    break;
                }
            }
        }
        let count = s.count - lease.ids.len() as u32;
        let req = cost(s, &session, &c, render, count)?;
        lease.keep = req.keep_warm_s;
        let plan = store.ledger.plan(policy, req)?;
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
            let launch = Launch {
                namespace: &c.namespace,
                preset,
                image: &c.image,
                tag: &tag,
                token: &ticket.token,
                expires_at: row.expires_at,
                lifetime_s: policy.max_lifetime_s,
                budget_micro: plan.unit_micro,
            };
            let (id, observed_live) = match api
                .create(&launch)
                .context("create unconfirmed; reserved for reconciliation")?
            {
                Creation::Accepted { id, observed_live } => (id, observed_live),
                Creation::Refused(code) => {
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
                    bail!("provider refused create (HTTP {code})");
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
    let started = Instant::now();
    loop {
        let mut ready = true;
        for id in &lease.ids {
            match inspect(g, id)?.as_str() {
                "idle" => (),
                "pending" => ready = false,
                _ => bail!("cloud worker disappeared or became unavailable"),
            }
        }
        if ready {
            break;
        }
        ensure!(
            started.elapsed() < Duration::from_secs(BOOT_S),
            "cloud worker readiness timed out; check relay, ABI, GPU and sandbox"
        );
        thread::sleep(Duration::from_millis(350));
    }
    lease.committed = true;
    Ok(lease)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn terminal_before_first_live_poll_and_eventually_consistent_reads() {
        assert!(settled(Presence::Terminal, false, false, 1));
        assert!(!settled(Presence::Missing, false, false, BOOT_S - 1));
        assert!(settled(Presence::Missing, false, false, BOOT_S));
        assert!(!settled(Presence::Missing, true, true, BOOT_S + 1));
        assert!(!settled(Presence::Terminal, true, true, BOOT_S + 1));
        assert!(!settled(Presence::Live, false, true, BOOT_S + 1));
    }
}
