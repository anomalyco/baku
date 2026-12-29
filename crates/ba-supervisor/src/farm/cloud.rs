//! Local compute reservations. Save a pending row *before* issuing its one create
//! request. Neither losing the response nor crossing a deadline frees capacity:
//! only the controller, after confirming termination, may call [`Ledger::release`].

use crate::{
    FileLock, durable, paths::ensure_private_dir, process::open_no_follow, validate_session_id,
};
use serde::{Deserialize, Serialize};
use std::{
    cell::Cell,
    collections::BTreeSet,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

/// Initial per-pod budget reservation horizon (1 hour) when `max_lifetime_s == 0`
/// (unbounded wall-clock lifetime). Governs upfront `--max-usd` / `max_total_usd`
/// headroom without imposing any wall-clock kill timer on active pods.
const UNBOUNDED_RESERVE_HORIZON_S: u64 = 3600;
const STOP_ALLOWANCE_S: u64 = 120;
const MAX_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy)]
pub struct Limits {
    pub max_instances: u32,
    pub max_hourly_micro: u64,
    pub max_total_micro: u64,
    pub idle_shutdown_s: u64,
    pub max_lifetime_s: u64,
}

#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub session: &'a str,
    pub preset: &'a str,
    /// Preset ceiling in micro-USD/hour, even if the live quote is lower.
    pub rate_micro: u64,
    /// Additional machines only. Reusing an existing pool requires zero.
    pub count: u32,
    pub keep_warm_s: u64,
    pub now: u64,
    pub max_usd_micro: Option<u64>,
}

#[derive(Serialize)]
pub struct Plan {
    pub hourly_micro: u64,
    pub total_micro: u64,
    pub additional_micro: u64,
    pub unit_micro: u64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Instance {
    pub tag: String,
    /// Public invite ID. The single-use bearer is never a ledger field.
    pub invite: String,
    pub id: Option<String>,
    /// A missing read directly after an asynchronous create is not deletion.
    #[serde(default)]
    pub observed_live: bool,
    #[serde(default)]
    pub recovered: bool,
    pub preset: String,
    pub session: String,
    pub rate_micro: u64,
    /// Actual hourly rate echoed by the provider on create (micro-USD/hour),
    /// when reported. `rate_micro` remains the reserved preset ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_rate_micro: Option<u64>,
    pub started_at: u64,
    pub last_active: u64,
    pub keep_warm_s: u64,
    pub keep_warm_until: u64,
    pub expires_at: u64,
    pub retiring: bool,
    pub reserved_micro: u64,
}

impl Instance {
    /// Activity can move the idle deadline but never the provider's hard deadline.
    pub fn touch(&mut self, now: u64) {
        if now >= self.last_active {
            self.last_active = now;
            // Extend keep_warm_until smoothly on active progress; clamp only
            // when a finite expires_at (> 0) is configured and still in the future.
            let next_warm = now.saturating_add(self.keep_warm_s);
            self.keep_warm_until = if self.expires_at != 0 && now < self.expires_at {
                next_warm.min(self.expires_at)
            } else {
                next_warm
            };
        }
    }

    pub fn due(&self, now: u64) -> bool {
        self.retiring
            || now < self.last_active
            || (self.expires_at != 0 && now >= self.expires_at)
            || now >= self.keep_warm_until
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ledger {
    pub provider_id: String,
    pub spent_micro: u64,
    pub instances: Vec<Instance>,
    pub updated_at: u64,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn over_budget(reason: &str, requested: u64, cap: u64) -> io::Error {
    let usd = |micro: u64| format!("${}.{:06}", micro / 1_000_000, micro % 1_000_000);
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "{reason}: {} required, {} available",
            usd(requested),
            usd(cap)
        ),
    )
}

fn corrupt() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid cloud farm ledger")
}

fn overflow() -> io::Error {
    invalid("cloud reservation arithmetic overflow")
}

fn random_hex<const N: usize>() -> io::Result<String> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|_| io::Error::other("cannot generate cloud identity"))?;
    Ok(super::hex(&bytes))
}

fn is_hex(value: &str, digits: usize) -> bool {
    value.len() == digits
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

// Round the period to whole minutes, then the per-machine debit to whole
// micro-USD. Widen before multiplying so a representable debit isn't lost.
fn charge(rate: u64, seconds: u64) -> io::Result<u64> {
    let minutes = seconds.div_ceil(60) + STOP_ALLOWANCE_S / 60;
    let debit = (u128::from(rate) * u128::from(minutes)).div_ceil(60);
    u64::try_from(debit).map_err(|_| overflow())
}

impl Default for Ledger {
    fn default() -> Self {
        Self::fresh().expect("cloud ledger requires OS randomness")
    }
}

impl Ledger {
    fn fresh() -> io::Result<Self> {
        Ok(Self {
            provider_id: random_hex::<6>()?,
            spent_micro: 0,
            instances: Vec::new(),
            updated_at: 0,
        })
    }

    fn validate(&self) -> io::Result<()> {
        if !is_hex(&self.provider_id, 12) {
            return Err(corrupt());
        }
        let prefix = format!("ba-{}-", self.provider_id);
        let mut tags = BTreeSet::new();
        let mut invites = BTreeSet::new();
        let mut ids = BTreeSet::new();
        for row in &self.instances {
            let lifetime_bad = if row.expires_at == 0 {
                row.rate_micro == 0
                    || row.reserved_micro < charge(row.rate_micro, row.keep_warm_s.max(1))?
            } else {
                let lifetime = row
                    .expires_at
                    .checked_sub(row.started_at)
                    .ok_or_else(corrupt)?;
                lifetime == 0
                    || row.rate_micro == 0
                    || charge(row.rate_micro, lifetime)? != row.reserved_micro
                    || row.keep_warm_s > lifetime
            };
            if lifetime_bad
                || row.started_at > self.updated_at
                || row.last_active < row.started_at
                || row.keep_warm_until < row.started_at
                || validate_session_id(&row.session).is_err()
                || validate_session_id(&row.preset).is_err()
                || !row.tag.strip_prefix(&prefix).is_some_and(|s| is_hex(s, 16))
                || !tags.insert(&row.tag)
                || !is_hex(&row.invite, 32)
                || !invites.insert(&row.invite)
            {
                return Err(corrupt());
            }
            if let Some(id) = &row.id
                && (id.is_empty()
                    || id.len() > 256
                    || id.chars().any(char::is_control)
                    || !ids.insert(id))
            {
                return Err(corrupt());
            }
        }
        Ok(())
    }

    pub fn check_clock(&self, now: u64) -> io::Result<()> {
        if now < self.updated_at || self.instances.iter().any(|row| now < row.last_active) {
            return Err(invalid("cloud ledger clock regressed"));
        }
        Ok(())
    }

    /// Check the entire deficit before contacting a provider. All sessions,
    /// presets, unacknowledged creates and pending deletes share the limits.
    pub fn plan(&self, limits: Limits, request: Request<'_>) -> io::Result<Plan> {
        self.validate()?;
        self.check_clock(request.now)?;
        if limits.max_instances == 0
            || limits.max_hourly_micro == 0
            || limits.max_total_micro == 0
            || limits.idle_shutdown_s == 0
            || (limits.max_lifetime_s != 0 && limits.idle_shutdown_s > limits.max_lifetime_s)
            || request.keep_warm_s > limits.idle_shutdown_s
            || request.rate_micro == 0
            || validate_session_id(request.session).is_err()
            || validate_session_id(request.preset).is_err()
        {
            return Err(invalid("invalid cloud limits or reservation"));
        }
        if request.count != 0
            && limits.max_lifetime_s != 0
            && request.now.checked_add(limits.max_lifetime_s).is_none()
        {
            return Err(overflow());
        }
        let existing = u32::try_from(self.instances.len()).map_err(|_| overflow())?;
        if existing.checked_add(request.count).ok_or_else(overflow)? > limits.max_instances {
            return Err(invalid("cloud instance limit exceeded"));
        }
        let count = u64::from(request.count);
        let reserve_s = if limits.max_lifetime_s == 0 {
            limits.idle_shutdown_s.max(UNBOUNDED_RESERVE_HORIZON_S)
        } else {
            limits.max_lifetime_s
        };
        let unit_micro = charge(request.rate_micro, reserve_s)?;
        let additional_micro = unit_micro.checked_mul(count).ok_or_else(overflow)?;
        let mut hourly_micro = request.rate_micro.checked_mul(count).ok_or_else(overflow)?;
        let mut total_micro = self
            .spent_micro
            .checked_add(additional_micro)
            .ok_or_else(overflow)?;
        for row in &self.instances {
            hourly_micro = hourly_micro
                .checked_add(row.rate_micro)
                .ok_or_else(overflow)?;
            total_micro = total_micro
                .checked_add(row.reserved_micro)
                .ok_or_else(overflow)?;
        }
        if hourly_micro > limits.max_hourly_micro {
            return Err(over_budget(
                "cloud hourly spend limit exceeded",
                hourly_micro,
                limits.max_hourly_micro,
            ));
        }
        if total_micro > limits.max_total_micro {
            return Err(over_budget(
                "cloud cumulative spend limit exceeded",
                total_micro,
                limits.max_total_micro,
            ));
        }
        if let Some(cap) = request.max_usd_micro
            && additional_micro > cap
        {
            return Err(over_budget(
                "cloud reservation exceeds --max-usd",
                additional_micro,
                cap,
            ));
        }
        Ok(Plan {
            hourly_micro,
            total_micro,
            additional_micro,
            unit_micro,
        })
    }

    pub fn reserve(
        &mut self,
        limits: Limits,
        request: Request<'_>,
        invite: &str,
    ) -> io::Result<String> {
        if request.count != 1
            || !is_hex(invite, 32)
            || self.instances.iter().any(|row| row.invite == invite)
        {
            return Err(invalid("expected one machine with a fresh invite ID"));
        }
        let plan = self.plan(limits, request)?;
        let tag = format!("ba-{}-{}", self.provider_id, random_hex::<8>()?);
        if self.instances.iter().any(|row| row.tag == tag) {
            return Err(io::Error::other("cloud launch tag collision"));
        }
        self.instances.push(Instance {
            tag: tag.clone(),
            invite: invite.to_owned(),
            id: None,
            observed_live: false,
            recovered: false,
            preset: request.preset.to_owned(),
            session: request.session.to_owned(),
            rate_micro: request.rate_micro,
            actual_rate_micro: None,
            started_at: request.now,
            last_active: request.now,
            keep_warm_s: request.keep_warm_s,
            // plan checked durations and overflow.
            keep_warm_until: request.now.saturating_add(request.keep_warm_s),
            expires_at: if limits.max_lifetime_s == 0 {
                0
            } else {
                request.now + limits.max_lifetime_s
            },
            retiring: false,
            reserved_micro: plan.unit_micro,
        });
        self.updated_at = request.now;
        Ok(tag)
    }

    /// Settle only on terminal confirmation, never when sending a delete.
    /// An ambiguous create costs at least its entire reservation. Don't hide
    /// a delayed shutdown by truncating elapsed time at the planned expiry.
    pub fn release(&mut self, tag: &str, now: u64) -> io::Result<()> {
        self.validate()?;
        self.check_clock(now)?;
        let index = self
            .instances
            .iter()
            .position(|row| row.tag == tag)
            .ok_or_else(|| invalid("unknown cloud reservation"))?;
        let row = &self.instances[index];
        let elapsed = now.checked_sub(row.started_at).ok_or_else(overflow)?;
        let measured = charge(row.rate_micro, elapsed.max(1))?;
        let debit = if row.id.is_none() || row.recovered {
            measured.max(row.reserved_micro)
        } else {
            measured
        };
        self.spent_micro = self.spent_micro.checked_add(debit).ok_or_else(overflow)?;
        self.instances.remove(index);
        self.updated_at = now;
        Ok(())
    }
}

/// Provider definitions live under the config root; liabilities live under
/// the state root. They are bound by the installation's random provider ID.
pub fn provider_dir(base: &Path) -> io::Result<PathBuf> {
    private_subdir(base, "providers")
}

/// The reaper's election lock lives in the same admission domain as the ledger.
pub fn ledger_dir(base: &Path) -> io::Result<PathBuf> {
    private_subdir(base, "cloud")
}

fn private_subdir(base: &Path, name: &str) -> io::Result<PathBuf> {
    // Check each parent before creating anything beneath it. Windows junctions
    // can look like directories even to symlink_metadata.
    if let Err(e) = check_directory(base)
        && e.kind() != io::ErrorKind::NotFound
    {
        return Err(e);
    }
    let farm = super::private_dir(base)?;
    check_directory(&farm)?;
    let dir = farm.join(name);
    ensure_private_dir(&dir)?;
    check_directory(&dir)?;
    super::require_local(&dir)?;
    Ok(dir)
}

fn check_directory(path: &Path) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_dir() {
        return Err(invalid("expected a private cloud directory"));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(invalid("refusing a cloud directory reparse point"));
        }
    }
    Ok(())
}

/// Check the path before opening (a named pipe could block) and the handle
/// before reading. Only actual absence, never a dangling link, means new.
fn private_file(path: &Path) -> io::Result<Option<fs::File>> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
        Ok(meta) if !meta.is_file() => return Err(corrupt()),
        Ok(_) => {}
    }
    let file = open_no_follow(fs::OpenOptions::new().read(true), path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(corrupt());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != crate::paths::effective_uid()
            || meta.mode() & 0o077 != 0
            || meta.nlink() != 1
        {
            return Err(corrupt());
        }
    }
    #[cfg(windows)]
    if crate::liveness::link_count(&file)? != 1 {
        return Err(corrupt());
    }
    Ok(Some(file))
}

// Domain-separate both the format version and the provider name. Hash the
// exact bytes on disk, not a re-serialization of potentially corrupt input.
fn checksum(provider: &str, payload: &[u8]) -> blake3::Hash {
    blake3::Hasher::new_derive_key("Baku cloud farm ledger v1")
        .update(provider.as_bytes())
        .update(&[0])
        .update(payload)
        .finalize()
}

fn load(path: &Path, provider: &str) -> io::Result<Option<(Ledger, blake3::Hash)>> {
    let Some(file) = private_file(path)? else {
        return Ok(None);
    };
    let mut data = Vec::new();
    file.take(MAX_BYTES as u64 + 1).read_to_end(&mut data)?;
    if !(blake3::OUT_LEN..=MAX_BYTES).contains(&data.len()) {
        return Err(corrupt());
    }
    let (payload, stored) = data.split_at(data.len() - blake3::OUT_LEN);
    let digest = checksum(provider, payload);
    if digest.as_bytes() != stored {
        return Err(corrupt());
    }
    let ledger: Ledger = serde_json::from_slice(payload).map_err(|_| corrupt())?;
    ledger.validate()?;
    Ok(Some((ledger, digest)))
}

/// Exclusive, per-provider controller transaction. Drop before waiting for
/// worker readiness so the reaper can intervene. Dropping never commits.
pub struct Store {
    pub ledger: Ledger,
    _lock: FileLock,
    directory: PathBuf,
    provider: String,
    provider_id: String,
    revision: Cell<Option<blake3::Hash>>,
}

impl Store {
    /// A missing ledger gets a *fresh*, uncommitted ID. For an installed
    /// provider the caller must match it against the config binding before use.
    pub fn open(base: &Path, provider: &str) -> io::Result<Self> {
        if !(1..=64).contains(&provider.len())
            || !provider
                .bytes()
                .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'-'))
        {
            return Err(invalid("invalid cloud provider name"));
        }
        let directory = ledger_dir(base)?;
        let lock_path = directory.join(format!("ledger-{provider}.lock"));
        private_file(&lock_path)?;
        let lock = FileLock::acquire(&lock_path)?;
        let path = directory.join(format!("ledger-{provider}.bin"));
        let (ledger, revision) = match load(&path, provider)? {
            Some((ledger, digest)) => (ledger, Some(digest)),
            None => (Ledger::fresh()?, None),
        };
        Ok(Self {
            provider_id: ledger.provider_id.clone(),
            ledger,
            _lock: lock,
            directory,
            provider: provider.to_owned(),
            revision: Cell::new(revision),
        })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn save(&self) -> io::Result<()> {
        self.ledger.validate()?;
        let path = self.directory.join(format!("ledger-{}.bin", self.provider));
        // Never overwrite an unexpected deletion, replacement or damaged
        // reservation, even if it happened while this process held the lock.
        let previous = load(&path, &self.provider)?;
        if previous.as_ref().map(|(_, digest)| *digest) != self.revision.get()
            || self.ledger.provider_id != self.provider_id
            || previous.is_some_and(|(old, _)| {
                self.ledger.spent_micro < old.spent_micro || self.ledger.updated_at < old.updated_at
            })
        {
            return Err(corrupt());
        }
        let mut data = serde_json::to_vec(&self.ledger).map_err(|_| corrupt())?;
        if data.len() > MAX_BYTES - blake3::OUT_LEN {
            return Err(invalid("cloud ledger size limit exceeded"));
        }
        let digest = checksum(&self.provider, &data);
        data.extend_from_slice(digest.as_bytes());
        durable::write_atomic(&path, &data)?;
        self.revision.set(Some(digest));
        Ok(())
    }
}

/// Read only atomic, checksum-verified ledger images. Observation must not
/// acquire the admission lock, create a store, or contact a provider.
pub fn observations(state: &Path, config: &Path) -> io::Result<Vec<(String, Ledger, Option<u64>)>> {
    let dir = state.join("farm/cloud");
    let providers = config.join("farm/providers");
    for parent in [
        state,
        &state.join("farm"),
        &dir,
        config,
        &config.join("farm"),
        &providers,
    ] {
        check_directory(parent)?;
    }
    let mut result = Vec::new();
    for entry in fs::read_dir(&dir)?.take(256).flatten() {
        let name = entry.file_name();
        let Some(provider) = name
            .to_str()
            .and_then(|n| n.strip_prefix("ledger-"))
            .and_then(|n| n.strip_suffix(".bin"))
        else {
            continue;
        };
        if provider.is_empty()
            || provider.len() > 64
            || !provider
                .bytes()
                .all(|b| matches!(b,b'a'..=b'z'|b'0'..=b'9'|b'-'))
        {
            continue;
        }
        let Some((ledger, _)) = load(&entry.path(), provider)? else {
            continue;
        };
        let limit = hourly_limit(&providers.join(format!("{provider}.json")));
        result.push((provider.to_owned(), ledger, limit));
        if result.len() == 32 {
            break;
        }
    }
    Ok(result)
}

/// Parse a positive decimal USD string (up to 6 fractional digits) into micro-USD.
pub fn parse_usd_micro(price: &str) -> Option<u64> {
    let (whole, part) = price.split_once('.').unwrap_or((price, ""));
    if whole.is_empty()
        || whole.len() > 9
        || part.len() > 6
        || price.ends_with('.')
        || !whole.bytes().chain(part.bytes()).all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let n = whole
        .parse::<u64>()
        .ok()?
        .checked_mul(1_000_000)?
        .checked_add(format!("{part:0<6}").parse().ok()?)?;
    (n != 0).then_some(n)
}

/// Compute a strictly non-secret [`BudgetSummary`] from a provider's ledger and limits.
pub fn budget_summary(
    ledger: &Ledger,
    limits: &ba_protocol::farm::cloud_broker::LimitsSummary,
) -> ba_protocol::farm::cloud_broker::BudgetSummary {
    let mut active_pods = 0u32;
    let mut retiring_pods = 0u32;
    let mut active_hourly_micro = 0u64;
    let mut reserved_micro = 0u64;
    for row in &ledger.instances {
        if row.retiring {
            retiring_pods = retiring_pods.saturating_add(1);
        } else {
            active_pods = active_pods.saturating_add(1);
        }
        active_hourly_micro = active_hourly_micro.saturating_add(row.rate_micro);
        reserved_micro = reserved_micro.saturating_add(row.reserved_micro);
    }
    let committed = ledger.spent_micro.saturating_add(reserved_micro);
    ba_protocol::farm::cloud_broker::BudgetSummary {
        active_pods,
        retiring_pods,
        active_hourly_micro,
        spent_micro: ledger.spent_micro,
        reserved_micro,
        remaining_total_micro: limits.max_total_micro.saturating_sub(committed),
        remaining_hourly_micro: limits.max_hourly_micro.saturating_sub(active_hourly_micro),
    }
}

fn valid_provider_name(name: &str) -> bool {
    (1..=40).contains(&name.len())
        && name.as_bytes()[0].is_ascii_lowercase()
        && name
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'-'))
}

fn read_provider_value(path: &Path) -> io::Result<Option<serde_json::Value>> {
    let Some(file) = private_file(path)? else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    file.take(128 * 1024 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > 128 * 1024 {
        return Err(corrupt());
    }
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| corrupt())?;
    Ok(Some(value))
}

/// Home-local lookup of a provider's registered `api_key_env` variable name.
/// Must never be serialized onto a peer-facing wire message.
pub fn provider_api_key_env(config: &Path, name: &str) -> io::Result<Option<String>> {
    if !valid_provider_name(name) {
        return Err(invalid("invalid cloud provider name"));
    }
    let providers = config.join("farm").join("providers");
    if let Err(e) = check_directory(&providers) {
        if e.kind() == io::ErrorKind::NotFound {
            return Ok(None);
        }
        return Err(e);
    }
    let Some(value) = read_provider_value(&providers.join(format!("{name}.json")))? else {
        return Ok(None);
    };
    Ok(value["config"]["api_key_env"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned))
}

/// Read-only, strictly non-secret projection of all locally registered cloud
/// providers and their authoritative ledger summaries. Never includes API key
/// values, `api_key_env` names, adapter origins/headers, or auth tokens.
pub fn provider_catalog(
    state: &Path,
    config: &Path,
    has_key: impl Fn(&str) -> bool,
) -> io::Result<Vec<ba_protocol::farm::cloud_broker::ProviderSummary>> {
    use ba_protocol::farm::cloud_broker::{
        BudgetSummary, LimitsSummary, PresetSummary, ProviderSummary,
    };
    let providers_dir = config.join("farm").join("providers");
    match check_directory(&providers_dir) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    }
    let ledgers_dir = state.join("farm").join("cloud");
    let has_ledgers = match check_directory(&ledgers_dir) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(e) => return Err(e),
    };
    let mut names = Vec::new();
    for entry in fs::read_dir(&providers_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(name) = fname.to_str().and_then(|n| n.strip_suffix(".json")) else {
            continue;
        };
        if valid_provider_name(name) {
            names.push(name.to_owned());
        }
    }
    names.sort();
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let Some(value) = read_provider_value(&providers_dir.join(format!("{name}.json")))? else {
            continue;
        };
        let cfg = &value["config"];
        let Some(image) = cfg["image"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let lim = &cfg["limits"];
        let (
            Some(max_instances),
            Some(max_hourly_micro),
            Some(raw_total_micro),
            Some(idle_shutdown_s),
            Some(max_lifetime_s),
        ) = (
            lim["max_instances"].as_u64().and_then(|n| u32::try_from(n).ok()),
            lim["max_usd_per_hour"].as_str().and_then(parse_usd_micro),
            lim["max_total_usd"].as_str().and_then(parse_usd_micro),
            lim["idle_shutdown_s"].as_u64(),
            lim["max_lifetime_s"].as_u64(),
        )
        else {
            continue;
        };
        let max_total_micro = match cfg["funding_cap_usd"].as_str().filter(|s| !s.is_empty()) {
            Some(cap) => match parse_usd_micro(cap) {
                Some(v) => v.min(raw_total_micro),
                None => continue,
            },
            None => raw_total_micro,
        };
        let limits = LimitsSummary {
            max_instances,
            max_hourly_micro,
            max_total_micro,
            idle_shutdown_s,
            max_lifetime_s,
        };
        let Some(preset_map) = cfg["presets"].as_object() else {
            continue;
        };
        let mut presets = Vec::with_capacity(preset_map.len());
        let mut valid_presets = true;
        for (pname, pval) in preset_map {
            let (Some(gpu), Some(vram_gb), Some(disk_gb), Some(rate)) = (
                pval["gpu"].as_str(),
                pval["vram_gb"].as_u64().and_then(|n| u32::try_from(n).ok()),
                pval["disk_gb"].as_u64().and_then(|n| u32::try_from(n).ok()),
                pval["max_usd_per_hour"].as_str().and_then(parse_usd_micro),
            ) else {
                valid_presets = false;
                break;
            };
            presets.push(PresetSummary {
                name: pname.clone(),
                gpu: gpu.to_owned(),
                vram_gb,
                disk_gb,
                region: pval["region"].as_str().unwrap_or_default().to_owned(),
                cloud: pval["cloud"].as_str().unwrap_or_default().to_owned(),
                max_usd_per_hour_micro: rate,
                has_volume: pval["volume_id"].as_str().is_some_and(|s| !s.is_empty()),
            });
        }
        if !valid_presets {
            continue;
        }
        presets.sort_by(|a, b| a.name.cmp(&b.name));
        let budget = if has_ledgers {
            match load(&ledgers_dir.join(format!("ledger-{name}.bin")), &name)? {
                Some((ledger, _)) => budget_summary(&ledger, &limits),
                None => BudgetSummary {
                    remaining_total_micro: limits.max_total_micro,
                    remaining_hourly_micro: limits.max_hourly_micro,
                    ..BudgetSummary::default()
                },
            }
        } else {
            BudgetSummary {
                remaining_total_micro: limits.max_total_micro,
                remaining_hourly_micro: limits.max_hourly_micro,
                ..BudgetSummary::default()
            }
        };
        let ready = cfg["api_key_env"]
            .as_str()
            .filter(|s| !s.is_empty())
            .is_some_and(&has_key);
        out.push(ProviderSummary {
            name,
            image: image.to_owned(),
            presets,
            limits,
            budget,
            ready,
        });
    }
    Ok(out)
}

fn hourly_limit(path: &Path) -> Option<u64> {
    let value = read_provider_value(path).ok()??;
    let price = value["config"]["limits"]["max_usd_per_hour"].as_str()?;
    parse_usd_micro(price)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INVITE: &str = "0123456789abcdef0123456789abcdef";
    const LIMITS: Limits = Limits {
        max_instances: 2,
        max_hourly_micro: 7_200_000,
        max_total_micro: 480_000,
        idle_shutdown_s: 60,
        max_lifetime_s: 61,
    };
    const ONE: Request<'static> = Request {
        session: "shot-01",
        preset: "render",
        rate_micro: 3_600_000,
        count: 1,
        keep_warm_s: 10,
        now: 100,
        max_usd_micro: None,
    };

    #[test]
    fn whole_batch_rounds_up_per_machine_and_shares_caps_across_sessions() {
        let mut ledger = Ledger::default();
        // 61s -> two billable minutes plus two minutes stop allowance.
        let pair = Request { count: 2, ..ONE };
        let tiny = ledger
            .plan(
                LIMITS,
                Request {
                    rate_micro: 16,
                    ..pair
                },
            )
            .unwrap();
        assert_eq!((tiny.unit_micro, tiny.additional_micro), (2, 4));
        let capped = Request {
            max_usd_micro: Some(479_999),
            ..pair
        };
        assert!(ledger.plan(LIMITS, capped).is_err());
        assert!(ledger.reserve(LIMITS, pair, INVITE).is_err());
        ledger.reserve(LIMITS, ONE, INVITE).unwrap();
        // Pending and retiring rows are just as real as confirmed ones.
        ledger.instances[0].retiring = true;
        let next = Request {
            session: "shot-02",
            preset: "other",
            max_usd_micro: Some(240_000),
            ..ONE
        };
        let plan = ledger.plan(LIMITS, next).unwrap();
        assert_eq!((plan.hourly_micro, plan.total_micro), (7_200_000, 480_000));
        assert_eq!((plan.unit_micro, plan.additional_micro), (240_000, 240_000));
        assert!(ledger.plan(LIMITS, pair).is_err());
        let hourly = Limits {
            max_hourly_micro: 7_199_999,
            ..LIMITS
        };
        let total = Limits {
            max_total_micro: 479_999,
            ..LIMITS
        };
        assert!(ledger.plan(hourly, next).is_err());
        assert!(ledger.plan(total, next).is_err());
        let reuse = Request {
            count: 0,
            max_usd_micro: Some(0),
            ..ONE
        };
        let plan = ledger.plan(LIMITS, reuse).unwrap();
        assert_eq!((plan.total_micro, plan.additional_micro), (240_000, 0));
    }

    #[test]
    fn confirmed_release_bills_rounded_elapsed_time_and_does_not_reset_spend() {
        let mut ledger = Ledger::default();
        let tag = ledger.reserve(LIMITS, ONE, INVITE).unwrap();
        ledger.instances[0].id = Some("pod-1".into());
        assert!(ledger.release(&tag, 99).is_err());
        assert!(ledger.release("absent", 160).is_err());
        ledger.release(&tag, 160).unwrap();
        assert_eq!(ledger.spent_micro, 180_000);
        assert!(ledger.release(&tag, 160).is_err());
        let next = Request { now: 160, ..ONE };
        assert_eq!(ledger.plan(LIMITS, next).unwrap().total_micro, 420_000);
        let pair = Request { count: 2, ..next };
        assert!(ledger.plan(LIMITS, pair).is_err());
    }

    #[test]
    fn lost_create_survives_reopen_and_settles_at_full_cost() {
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::open(root.path(), "gpu-1").unwrap();
        let tag = store.ledger.reserve(LIMITS, ONE, INVITE).unwrap();
        let prefix = format!("ba-{}-", store.ledger.provider_id);
        assert!(is_hex(tag.strip_prefix(&prefix).unwrap(), 16));
        store.save().unwrap();
        drop(store);

        let mut store = Store::open(root.path(), "gpu-1").unwrap();
        assert_eq!(store.ledger.instances[0].tag, tag);
        assert!(store.ledger.instances[0].id.is_none());
        assert!(store.ledger.reserve(LIMITS, ONE, INVITE).is_err());
        store.ledger.release(&tag, 101).unwrap();
        store.save().unwrap();
        drop(store);

        let store = Store::open(root.path(), "gpu-1").unwrap();
        assert!(store.ledger.instances.is_empty());
        assert_eq!(store.ledger.spent_micro, 240_000);
        assert!(store.ledger.plan(LIMITS, ONE).is_err()); // time went backwards
    }

    #[test]
    fn clock_and_warm_deadlines_never_extend_the_hard_lease() {
        let mut ledger = Ledger::default();
        ledger.reserve(LIMITS, ONE, INVITE).unwrap();
        let row = &mut ledger.instances[0];
        assert!(!row.due(109));
        assert!(row.due(110));
        row.touch(108);
        assert!(!row.due(117));
        row.touch(107);
        assert!(row.due(107));
        row.touch(158);
        assert_eq!(row.keep_warm_until, 161);
        assert!(!row.due(160));
        assert!(row.due(161));
        row.retiring = true;
        assert!(row.due(159));
        assert!(ledger.check_clock(157).is_err());

        let mut ledger = Ledger::default();
        let late = Request {
            now: u64::MAX - 61,
            ..ONE
        };
        ledger.reserve(LIMITS, late, INVITE).unwrap();
        let row = &mut ledger.instances[0];
        row.touch(u64::MAX - 1);
        assert_eq!(row.keep_warm_until, u64::MAX);
        assert!(row.due(u64::MAX));
    }

    #[test]
    fn invalid_boundaries_and_overflows_fail_without_mutation() {
        let mut ledger = Ledger::default();
        for request in [
            Request {
                now: u64::MAX,
                ..ONE
            },
            Request {
                rate_micro: 0,
                ..ONE
            },
            Request {
                keep_warm_s: 61,
                ..ONE
            },
            Request {
                session: "../session",
                ..ONE
            },
            Request { preset: "", ..ONE },
        ] {
            assert!(ledger.reserve(LIMITS, request, INVITE).is_err());
        }
        for limits in [
            Limits {
                idle_shutdown_s: 0,
                ..LIMITS
            },
            Limits {
                idle_shutdown_s: 62,
                ..LIMITS
            },
        ] {
            assert!(ledger.reserve(limits, ONE, INVITE).is_err());
        }
        assert!(ledger.reserve(LIMITS, ONE, "not-an-invite-id").is_err());
        assert!(ledger.instances.is_empty());
        let limits = Limits {
            max_total_micro: u64::MAX,
            max_hourly_micro: u64::MAX,
            ..LIMITS
        };
        let huge = Request {
            rate_micro: u64::MAX,
            ..ONE
        };
        assert!(ledger.plan(limits, huge).is_ok());
        assert!(ledger.plan(limits, Request { count: 2, ..huge }).is_err());
        assert!(
            ledger
                .plan(
                    Limits {
                        max_lifetime_s: 86_400,
                        ..limits
                    },
                    huge
                )
                .is_err()
        );
        let tag = ledger.reserve(limits, huge, INVITE).unwrap();
        assert!(ledger.release(&tag, u64::MAX).is_err());
        assert_eq!(ledger.spent_micro, 0);
        assert_eq!(ledger.instances.len(), 1);
        ledger.spent_micro = u64::MAX;
        assert!(ledger.release(&tag, 101).is_err());
        assert_eq!(ledger.instances.len(), 1);
        assert!(ledger.plan(limits, ONE).is_err());
    }

    #[test]
    fn concurrent_controllers_cannot_both_take_the_last_slot() {
        let root = tempfile::tempdir().unwrap();
        let barrier = std::sync::Barrier::new(2);
        let contender = |invite| {
            barrier.wait();
            let mut store = Store::open(root.path(), "pool").unwrap();
            let limits = Limits {
                max_instances: 1,
                ..LIMITS
            };
            if store.ledger.reserve(limits, ONE, invite).is_err() {
                return false;
            }
            store.save().unwrap();
            true
        };
        std::thread::scope(|scope| {
            let a = scope.spawn(|| contender(INVITE));
            let b = scope.spawn(|| contender("fedcba9876543210fedcba9876543210"));
            assert_ne!(a.join().unwrap(), b.join().unwrap());
        });
        let store = Store::open(root.path(), "pool").unwrap();
        assert_eq!(store.ledger.instances.len(), 1);
    }

    #[test]
    fn deleted_or_changed_ledger_cannot_silently_reset_a_binding() {
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::open(root.path(), "pool").unwrap();
        let path = store.directory().join("ledger-pool.bin");
        let binding = store.ledger.provider_id.clone();
        store.ledger.spent_micro = 777;
        store.save().unwrap();
        store.ledger.spent_micro = 0;
        assert!(store.save().is_err());
        store.ledger.spent_micro = 777;
        let mut data = fs::read(&path).unwrap();
        // Make a syntactically valid change to the payload, retaining its old checksum.
        let start = data.windows(3).position(|w| w == b"777").unwrap();
        data[start] = b'1';
        fs::write(&path, data).unwrap();
        assert!(store.save().is_err());
        drop(store);
        assert!(Store::open(root.path(), "pool").is_err());
        fs::write(&path, vec![0; MAX_BYTES + 1]).unwrap();
        assert!(Store::open(root.path(), "pool").is_err());
        fs::remove_file(&path).unwrap();
        let mut new = Store::open(root.path(), "pool").unwrap();
        assert_ne!(new.ledger.provider_id, binding);
        new.ledger.provider_id = binding;
        assert!(new.save().is_err());
    }

    #[test]
    fn rejects_aliases_and_hard_links() {
        let root = tempfile::tempdir().unwrap();
        for name in ["", "../x", "a/b", "a\\b", "UPPER", "x.y", "x:stream"] {
            assert!(Store::open(root.path(), name).is_err());
        }
        let store = Store::open(root.path(), "pool").unwrap();
        store.save().unwrap();
        let path = store.directory().join("ledger-pool.bin");
        fs::hard_link(path, root.path().join("alias")).unwrap();
        assert!(store.save().is_err());
        drop(store);
        assert!(Store::open(root.path(), "pool").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn private_paths_reject_links_even_when_the_target_is_absent() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let root = tempfile::tempdir().unwrap();
        let alias = root.path().join("alias");
        let other = tempfile::tempdir().unwrap();
        symlink(other.path(), &alias).unwrap();
        assert!(Store::open(&alias, "pool").is_err());
        assert!(provider_dir(&alias).is_err());
        assert!(!other.path().join("farm").exists());
        let store = Store::open(root.path(), "pool").unwrap();
        let dir = store.directory().to_owned();
        let path = dir.join("ledger-pool.bin");
        store.save().unwrap();
        drop(store);
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        for folder in [&dir, &provider_dir(root.path()).unwrap()] {
            assert_eq!(
                fs::metadata(folder).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
        for file in [path, dir.join("ledger-pool.lock")] {
            fs::remove_file(&file).unwrap();
            symlink(root.path().join("absent"), &file).unwrap();
            assert!(Store::open(root.path(), "pool").is_err());
            fs::remove_file(&file).unwrap();
        }
        fs::remove_dir(&dir).unwrap();
        symlink(root.path(), &dir).unwrap();
        assert!(Store::open(root.path(), "pool").is_err());
    }

    #[test]
    fn unbounded_lifetime_survives_past_3600s_while_enforcing_idle_and_budget() {
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::open(root.path(), "runpod").unwrap();
        let limits = Limits {
            max_instances: 2,
            max_hourly_micro: 5_000_000,
            max_total_micro: 6_000_000,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        };
        let req = Request {
            session: "fargo",
            preset: "rtx5090",
            rate_micro: 2_500_000,
            count: 1,
            keep_warm_s: 600,
            now: 1_000,
            max_usd_micro: Some(3_000_000),
        };
        // Upfront reservation uses the 1h headroom horizon ($2.583334 at $2.50/h).
        let plan = store.ledger.plan(limits, req).unwrap();
        assert_eq!(plan.unit_micro, 2_583_334);
        assert!(
            store
                .ledger
                .plan(
                    limits,
                    Request {
                        max_usd_micro: Some(2_000_000),
                        ..req
                    }
                )
                .is_err()
        );
        let tag = store.ledger.reserve(limits, req, INVITE).unwrap();
        store.ledger.instances[0].id = Some("pod-unbounded".into());
        store.save().unwrap();
        drop(store);

        // Reloading an unbounded (expires_at == 0) row validates cleanly.
        let mut store = Store::open(root.path(), "runpod").unwrap();
        let row = &mut store.ledger.instances[0];
        assert_eq!(row.expires_at, 0);
        // Active progress past 3,604 s and 10,000 s never triggers due().
        for t in [1_500, 3_600, 4_604, 7_200, 11_000] {
            row.touch(t);
            assert!(!row.due(t + 599), "active pod must not expire at {t}");
        }
        // Going idle for idle_shutdown_s still retires cleanly.
        assert!(row.due(11_000 + 600));
        // Release settles actual elapsed time (10,600 s > 3,600 s).
        store.ledger.release(&tag, 11_600).unwrap();
        assert!(store.ledger.spent_micro > 7_000_000);
        assert!(store.ledger.instances.is_empty());
    }
}
