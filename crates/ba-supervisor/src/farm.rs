//! Farm runtime state: the private status snapshot and the per-session generation.
//!
//! The render farm is opt-in (config `farm`, feature `farm`). With it disabled nothing here is
//! called, so a normal build has no farm I/O, thread or probe at startup. When the role is
//! enabled the broker publishes one bounded, owner-only JSON snapshot of its state; `ba status`
//! and MCP `status` read it back without contacting the broker. [`snapshot`] never starts a
//! broker, boots Blender or creates a file.
//!
//! A grant is scoped to a logical session's *generation*, a random 16-byte value that outlives
//! parking and waking: a reused session name must never inherit another document's grants. The
//! generation lives beside the logical session records (`sessions/logical/.supervisor/generations`)
//! and is created by [`grant`] only, rotated on destroy/recreate ([`rotate`]), and read by the
//! broker with [`generation`]. Nothing here creates a session.
//!
//! Paths: [`private_dir`] creates (or verifies) the owner-only `<root>/farm` runtime folder;
//! [`admin_path`] and [`session_path`] name the two local sockets inside it, shortened under
//! `<root>/s` when the root is too long for the platform's socket path limit.

pub mod cloud;
pub mod publication;
pub mod service;
pub mod upgrade;

use crate::durable::{remove_file, write_atomic};
use crate::paths::{
    MAX_SOCKET_PATH_BYTES, ensure_private_dir, runtime_fs_network, validate_session_id,
};
use crate::process::FileLock;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// How old a published snapshot may be before callers report it stale: a broker publishes at
/// 1 Hz plus every transition, so ten seconds of silence is a stopped one.
pub const SNAPSHOT_STALE_MS: u64 = 10_000;

/// Upper bound on the encoded snapshot envelope. The snapshot is a status summary, not a
/// journal: a larger encoding is refused rather than truncated silently.
pub const SNAPSHOT_MAX_BYTES: usize = 64 * 1024;

/// At most this many workers or jobs survive [`publish`] and [`snapshot`].
const MAX_ENTRIES: usize = 64;
/// At most this many keys survive in one object.
const MAX_KEYS: usize = 32;
/// Longest text value (`reason`, ids, state names) kept, in characters.
const MAX_TEXT_CHARS: usize = 256;
/// Longest diagnostic `detail` string (e.g. `ineligibility.detail`) kept, in characters.
const MAX_DETAIL_CHARS: usize = 2048;
/// Deepest object/array nesting kept; a deeper value is dropped.
const MAX_DEPTH: usize = 4;
/// Shortest prefix [`snapshot`] shows for a public peer ID when `full_ids` is false.
const MIN_PREFIX_CHARS: usize = 8;
/// Keys never copied into a snapshot: tickets, keys and raw local paths are not status.
const DENY_KEYS: [&str; 10] = [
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

/// File name of the published snapshot inside [`private_dir`].
const SNAPSHOT_FILE: &str = "status.json";

/// The owner-only farm runtime folder `<root>/farm` (0700 on Unix; the per-user ACL on Windows).
/// Fails when the root is on a network filesystem: farm state must be local.
pub fn private_dir(root: &Path) -> io::Result<PathBuf> {
    require_local(root)?;
    let dir = private_dir_path(root);
    ensure_private_dir(&dir)?;
    Ok(dir)
}

/// Create the private socket parent, including the short-name fallback.
pub fn prepare_endpoints(root: &Path) -> io::Result<PathBuf> {
    let dir = private_dir(root)?;
    for endpoint in [
        admin_path(root),
        role_admin_path(root, "home"),
        role_admin_path(root, "worker"),
        session_path(root),
        watch_path(root),
        control_path(root),
    ] {
        crate::check_socket_path(&endpoint, root).map_err(io::Error::other)?;
        if let Some(parent) = endpoint.parent()
            && parent != dir
        {
            ensure_private_dir(parent)?;
        }
    }
    Ok(dir)
}

fn private_dir_path(root: &Path) -> PathBuf {
    root.join("farm")
}

/// Dedicated read-only broker socket. Its capability cannot authorize admin calls.
pub fn watch_path(root: &Path) -> PathBuf {
    private_socket_path(root, "watch")
}

/// Typed control queries need their own owner-only capability. Never upgrade
/// an existing watch capability to write access.
pub fn control_path(root: &Path) -> PathBuf {
    private_socket_path(root, "control")
}

/// The broker's admin socket: a short path inside [`private_dir`]. Shortened under `<root>/s`
/// when the plain path would exceed the platform's socket path limit.
pub fn admin_path(root: &Path) -> PathBuf {
    private_socket_path(root, "admin")
}

/// The admin socket for a secondary farm role on a dual-role installation
/// (e.g. a worker running alongside an existing home broker).
pub fn role_admin_path(root: &Path, role: &str) -> PathBuf {
    private_socket_path(root, &format!("{role}-admin"))
}

/// The session channel's socket: a short path inside [`private_dir`], distinct from
/// [`admin_path`] and subject to the same length fallback.
pub fn session_path(root: &Path) -> PathBuf {
    private_socket_path(root, "s")
}

/// Dedicated local socket owned by a paired worker broker for forwarding
/// `render.sequence --provider` jobs to its paired Home broker. Kept separate
/// from [`session_path`] so dual-role home+worker installs never collide.
pub fn cloud_forward_path(root: &Path) -> PathBuf {
    private_socket_path(root, "cf")
}

/// Foreground demand includes Cycles CPU renders that deliberately bypass
/// GPU slots. A shared lock permits any number of local callers. A crashed
/// client cannot strand a pressure flag.
pub fn demand_file(root: &Path) -> io::Result<std::fs::File> {
    use ba_protocol::platform::OwnerOnly;
    let path = private_dir(root)?.join("foreground");
    let mut options = std::fs::OpenOptions::new();
    options
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .owner_only();
    crate::process::open_no_follow(&mut options, &path)
}

pub fn foreground() -> io::Result<std::fs::File> {
    let file = demand_file(&ba_protocol::platform::runtime_dir())?;
    file.lock_shared()?;
    Ok(file)
}

/// A broker only probes; it never queues ahead of a local caller.
pub fn local_priority(file: &std::fs::File) -> bool {
    file.try_lock().is_err() || file.unlock().is_err()
}

fn private_socket_path(root: &Path, kind: &str) -> PathBuf {
    let plain = private_dir_path(root).join(format!("{kind}.sock"));
    if path_bytes(&plain) <= MAX_SOCKET_PATH_BYTES {
        return plain;
    }
    // One hashed name below the existing short-socket folder, prefixed so it cannot collide
    // with a session's own `<hash>.sock`.
    let mut key = Vec::new();
    key.extend_from_slice(root.as_os_str().as_encoded_bytes());
    key.push(0);
    key.extend_from_slice(kind.as_bytes());
    root.join("s").join(format!("f{:016x}.sock", fnv(&key)))
}

fn path_bytes(path: &Path) -> usize {
    path.as_os_str().as_encoded_bytes().len()
}

fn fnv(bytes: &[u8]) -> u64 {
    crate::durable::fnv(bytes)
}

fn require_local(root: &Path) -> io::Result<()> {
    match runtime_fs_network(root) {
        Some(filesystem) => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "the farm runtime must be on a local filesystem, but {} is on {filesystem}",
                root.display()
            ),
        )),
        None => Ok(()),
    }
}

// -- session generations ----------------------------------------------------------------------

/// The session's current generation, or `None` when the name has none yet. Read-only: never
/// creates a folder or file. An unreadable or malformed generation is an error, not `None`: a
/// broker must fail closed rather than treat it as "never granted".
pub fn generation(root: &Path, session: &str) -> io::Result<Option<[u8; 16]>> {
    require_local(root)?;
    read_generation(&generation_file(root, session)?)
}

fn read_generation(path: &Path) -> io::Result<Option<[u8; 16]>> {
    match std::fs::read(path) {
        Ok(bytes) => parse_generation(&bytes).map(Some).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} is not a session generation", path.display()),
            )
        }),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// Intersect a peer's grants with the supervisor's current generations.
/// Only an explicit re-host needs this scan. Generation files survive
/// parking and include pending pre-boot grants; lock files are empty.
pub fn current_generations(root: &Path, candidates: &[[u8; 16]]) -> io::Result<BTreeSet<[u8; 16]>> {
    require_local(root)?;
    let mut current = BTreeSet::new();
    for entry in std::fs::read_dir(generations_dir(root))? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str().filter(|s| validate_session_id(s).is_ok()) else {
            continue; // including unpublished .ba-write-* files
        };
        let meta = match entry.metadata() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue, // concurrent rotation
            result => result?,
        };
        if !meta.is_file() || (meta.len() == 0 && name.ends_with(".lock")) {
            continue;
        }
        if let Some(id) = read_generation(&entry.path())?
            && candidates.contains(&id)
        {
            current.insert(id);
            if current.len() == candidates.len() {
                break;
            }
        }
    }
    Ok(current)
}

/// The generation grants are scoped to, creating it once under the generation lock when the
/// session name has none. Only explicit names are accepted; no session is created or started.
pub fn grant(root: &Path, session: &str) -> io::Result<[u8; 16]> {
    require_local(root)?;
    let path = generation_file(root, session)?;
    let dir = generations_dir(root);
    ensure_private_dir(&dir)?;
    let _lock = FileLock::acquire(&dir.join(format!("{session}.lock")))?;
    if let Ok(bytes) = std::fs::read(&path)
        && let Some(generation) = parse_generation(&bytes)
    {
        return Ok(generation);
    }
    // A malformed generation (or none) is replaced: it cannot authorize anything.
    let mut generation = [0u8; 16];
    getrandom::fill(&mut generation).map_err(|error| {
        io::Error::other(format!("cannot generate a session generation: {error}"))
    })?;
    // A grant can precede the first boot of an explicit session. Only this
    // pending generation may be claimed by a fresh, non-parked document.
    let active = crate::liveness::probe(&crate::life_lock_path(root, session)).is_alive()
        || crate::parking::is_parked(root, session).map_err(io::Error::other)?;
    let mut encoded = hex(&generation);
    if !active {
        encoded.insert(0, '+');
    }
    write_atomic(&path, encoded.as_bytes())?;
    Ok(generation)
}

/// Bind a pre-boot grant once. Otherwise a new non-parked document under a
/// previously used name has no grant, even after an unclean session exit.
pub(crate) fn starting(root: &Path, session: &str) -> io::Result<()> {
    let path = generation_file(root, session)?;
    let dir = generations_dir(root);
    if !dir.try_exists()? {
        return Ok(());
    }
    let _lock = FileLock::acquire(&dir.join(format!("{session}.lock")))?;
    match std::fs::read(&path) {
        Ok(bytes) if bytes.first() == Some(&b'+') && parse_generation(&bytes).is_some() => {
            write_atomic(&path, &bytes[1..])
        }
        Ok(_) => remove_file(&path),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Forget the session's generation; the next [`grant`] mints a new one. Called on destroy and
/// on every non-parked (re)creation of a session, never on parking/waking. Idempotent and
/// read-only when the name has no generation.
pub fn rotate(root: &Path, session: &str) -> io::Result<()> {
    let path = generation_file(root, session)?;
    match std::fs::symlink_metadata(&path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
        Ok(_) => {
            let dir = generations_dir(root);
            let _lock = FileLock::acquire(&dir.join(format!("{session}.lock")))?;
            remove_file(&path)
        }
    }
}

fn generations_dir(root: &Path) -> PathBuf {
    root.join("sessions")
        .join("logical")
        .join(".supervisor")
        .join("generations")
}

fn generation_file(root: &Path, session: &str) -> io::Result<PathBuf> {
    validate_session_id(session)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
    Ok(generations_dir(root).join(session))
}

fn parse_generation(bytes: &[u8]) -> Option<[u8; 16]> {
    let text = std::str::from_utf8(bytes).ok()?.trim();
    let raw = text.strip_prefix('+').unwrap_or(text).as_bytes();
    if raw.len() != 32 {
        return None;
    }
    let mut generation = [0u8; 16];
    for (index, byte) in generation.iter_mut().enumerate() {
        *byte = (nibble(raw[index * 2])? << 4) | nibble(raw[index * 2 + 1])?;
    }
    Some(generation)
}

fn nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

// -- status snapshot --------------------------------------------------------------------------

/// Replace the farm status snapshot atomically. `snapshot` is the broker's JSON object with its
/// `role`, `epoch`, `workers`, `jobs` and `reason`; it is bounded and sanitized on the way in
/// (no tickets, keys, socket paths or oversized text), stamped with the publish time, and
/// written owner-only. A snapshot too large to bound is an `InvalidInput` error, never partially
/// written: readers see the previous one or the new one.
pub fn publish(root: &Path, snapshot: &Value) -> io::Result<()> {
    let content = sanitize(snapshot).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "a farm snapshot is an object with a string role, an optional epoch and reason, and \
             optional arrays of worker and job objects",
        )
    })?;
    let envelope = json!({
        "v": 1,
        "published_at_ms": now_ms(),
        "snapshot": content,
    });
    let encoded = serde_json::to_vec(&envelope)
        .map_err(|error| io::Error::other(format!("encode the farm snapshot: {error}")))?;
    if encoded.len() > SNAPSHOT_MAX_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "the farm snapshot encodes to {} bytes, over the {SNAPSHOT_MAX_BYTES}-byte limit",
                encoded.len()
            ),
        ));
    }
    let dir = private_dir(root)?;
    write_atomic(&dir.join(SNAPSHOT_FILE), &encoded)
}

/// The last published snapshot, or `None` when none exists, cannot be read, or is malformed.
/// The answer always carries `age_ms` and `stale` (older than [`SNAPSHOT_STALE_MS`]). With
/// `full_ids` false, public peer IDs in `workers` are shortened to unique prefixes for MCP;
/// local callers pass true. Read-only: no probe, no boot, no file created.
pub fn snapshot(root: &Path, full_ids: bool) -> Option<Value> {
    let path = private_dir_path(root).join(SNAPSHOT_FILE);
    let metadata = std::fs::metadata(&path).ok()?;
    if !metadata.is_file() || metadata.len() > SNAPSHOT_MAX_BYTES as u64 {
        return None;
    }
    let encoded = std::fs::read(&path).ok()?;
    if encoded.len() > SNAPSHOT_MAX_BYTES {
        return None;
    }
    let envelope: Value = serde_json::from_slice(&encoded).ok()?;
    if envelope.get("v").and_then(Value::as_u64) != Some(1) {
        return None;
    }
    let published_at = envelope.get("published_at_ms").and_then(Value::as_u64)?;
    let mut content = sanitize(envelope.get("snapshot")?)?;
    let age_ms = now_ms().saturating_sub(published_at);
    let stale = age_ms > SNAPSHOT_STALE_MS;
    let object = content.as_object_mut()?;
    object.insert("age_ms".into(), json!(age_ms));
    object.insert("stale".into(), json!(stale));
    if !full_ids {
        shorten_worker_ids(&mut content);
    }
    Some(content)
}

/// One snapshot object, bounded and stripped of anything status must not carry. `None` when the
/// shape is not a farm snapshot (missing role, a worker without an id, a job without a session).
fn sanitize(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let role = source.get("role").and_then(Value::as_str)?;
    let mut out = Map::new();
    out.insert("role".into(), Value::String(text(role, 64)));
    if let Some(epoch) = source.get("epoch").and_then(Value::as_u64) {
        out.insert("epoch".into(), Value::from(epoch));
    }
    if let Some(reason) = source.get("reason").and_then(Value::as_str) {
        out.insert("reason".into(), Value::String(text(reason, MAX_TEXT_CHARS)));
    }
    if let Some(cloud) = source.get("cloud_summary").and_then(Value::as_object) {
        let mut summary = Map::new();
        for key in [
            "active_pods",
            "usd_per_hour",
            "spent_usd",
            "headroom_micro_hr",
        ] {
            if let Some(Value::Number(n)) = cloud.get(key) {
                summary.insert(key.to_string(), Value::Number(n.clone()));
            }
        }
        out.insert("cloud_summary".into(), Value::Object(summary));
    }
    if let Some(workers) = source.get("workers") {
        let workers = workers.as_array()?;
        let mut kept = Vec::new();
        for worker in workers.iter().take(MAX_ENTRIES) {
            let worker = worker.as_object()?;
            worker.get("id").filter(|id| id.is_string())?;
            kept.push(capped(&Value::Object(worker.clone()), 1)?);
        }
        out.insert("workers".into(), Value::Array(kept));
    }
    if let Some(jobs) = source.get("jobs") {
        let jobs = jobs.as_array()?;
        let mut kept = Vec::new();
        for job in jobs.iter().take(MAX_ENTRIES) {
            let job = job.as_object()?;
            job.get("session").filter(|session| session.is_string())?;
            kept.push(capped(&Value::Object(job.clone()), 1)?);
        }
        out.insert("jobs".into(), Value::Array(kept));
    }
    Some(Value::Object(out))
}

/// A value with every text trimmed to [`MAX_TEXT_CHARS`], arrays to [`MAX_ENTRIES`], objects to
/// [`MAX_KEYS`], nesting to [`MAX_DEPTH`], and denied keys dropped at any depth.
fn capped(value: &Value, depth: usize) -> Option<Value> {
    match value {
        Value::String(text_in) => Some(Value::String(text(text_in, MAX_TEXT_CHARS))),
        Value::Number(number) => Some(Value::Number(number.clone())),
        Value::Bool(flag) => Some(Value::Bool(*flag)),
        Value::Null => Some(Value::Null),
        Value::Array(items) => {
            if depth >= MAX_DEPTH {
                return Some(Value::Array(Vec::new()));
            }
            Some(Value::Array(
                items
                    .iter()
                    .take(MAX_ENTRIES)
                    .filter_map(|item| capped(item, depth + 1))
                    .collect(),
            ))
        }
        Value::Object(source) => {
            if depth >= MAX_DEPTH {
                return None;
            }
            let mut out = Map::new();
            for (key, value) in source {
                if out.len() >= MAX_KEYS {
                    break;
                }
                if denied(key) {
                    continue;
                }
                let next = match value {
                    Value::String(text_in) if key == "detail" => {
                        Some(Value::String(text(text_in, MAX_DETAIL_CHARS)))
                    }
                    _ => capped(value, depth + 1),
                };
                if let Some(value) = next {
                    out.insert(key.clone(), value);
                }
            }
            Some(Value::Object(out))
        }
    }
}

fn denied(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    DENY_KEYS.contains(&key.as_str())
}

/// `value` as status text: control characters dropped (no terminal escapes), capped by
/// characters rather than bytes so the result stays valid UTF-8.
fn text(value: &str, max: usize) -> String {
    let mut out = String::new();
    let mut kept = 0;
    for character in value.chars() {
        if kept >= max {
            break;
        }
        if character.is_control() {
            continue;
        }
        out.push(character);
        kept += 1;
    }
    out
}

/// Shorten public peer IDs to the shortest unique prefix of at least [`MIN_PREFIX_CHARS`]
/// characters, so MCP clients cannot collect full identities from status.
fn shorten_worker_ids(value: &mut Value) {
    let mut ids = std::collections::BTreeSet::new();
    for worker in value["workers"].as_array().into_iter().flatten().chain(
        value["jobs"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|job| job["lanes"].as_array().into_iter().flatten()),
    ) {
        if let Some(id) = worker["id"].as_str() {
            ids.insert(id.to_owned());
        }
        if let Some(relay) = worker["relay_peer_id"].as_str() {
            ids.insert(relay.to_owned());
        }
    }
    // A refused peer may have no committed lane and may no longer be connected.
    for job in value["jobs"].as_array().into_iter().flatten() {
        if let Some(id) = job["ineligibility"]["worker"].as_str() {
            ids.insert(id.to_owned());
        }
    }
    if ids.is_empty() {
        return;
    }
    let longest = ids.iter().map(|id| id.chars().count()).max().unwrap_or(0);
    let mut width = MIN_PREFIX_CHARS;
    while width < longest {
        let mut counts: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for id in &ids {
            let prefix: String = id.chars().take(width).collect();
            *counts.entry(prefix).or_default() += 1;
        }
        if counts.values().all(|count| *count == 1) {
            break;
        }
        width += 1;
    }
    let shorten = |worker: &mut Value| {
        if let Some(id) = worker["id"].as_str() {
            worker["id"] = Value::String(id.chars().take(width).collect());
        }
        if let Some(relay) = worker["relay_peer_id"].as_str() {
            worker["relay_peer_id"] = Value::String(relay.chars().take(width).collect());
        }
    };
    if let Some(workers) = value.get_mut("workers").and_then(Value::as_array_mut) {
        workers.iter_mut().for_each(shorten);
    }
    if let Some(jobs) = value.get_mut("jobs").and_then(Value::as_array_mut) {
        for job in jobs {
            if let Some(worker) = job.pointer_mut("/ineligibility/worker")
                && let Some(id) = worker.as_str()
            {
                *worker = Value::String(id.chars().take(width).collect());
            }
            if let Some(lanes) = job.get_mut("lanes").and_then(Value::as_array_mut) {
                lanes.iter_mut().for_each(shorten);
            }
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ba-farm-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_snapshot() -> Value {
        json!({
            "role": "home",
            "epoch": 7,
            "reason": "local_priority",
            "workers": [
                {"id": "home", "state": "rendering", "cycles": "OPTIX"},
                {"id": "f8130000000000000000000000000000000000000000000000000000000000aa",
                 "state": "rendering", "path": "direct", "rtt_ms": 4, "leased": [41, 42]},
                {"id": "f8130000000000000000000000000000000000000000000000000000000000bb",
                 "state": "yielded", "reason": "local_priority"}
            ],
            "jobs": [
                {"session": "film", "job": "job-1-3", "stage": "render", "verified": 37,
                 "total": 96, "in_flight": 4}
            ]
        })
    }

    #[test]
    fn a_foreground_cpu_lane_yields_only_background_capacity() {
        let root = temp("priority");
        let monitor = demand_file(&root).unwrap();
        assert!(!local_priority(&monitor));
        for _ in 0..2 {
            let foreground = demand_file(&root).unwrap();
            foreground.lock_shared().unwrap();
            assert!(local_priority(&monitor));
            drop(foreground);
            assert!(!local_priority(&monitor));
        }
        drop(monitor);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_generation_is_created_once_and_reused() {
        let root = temp("generation");
        assert_eq!(generation(&root, "film").unwrap(), None);
        let first = grant(&root, "film").unwrap();
        assert_eq!(grant(&root, "film").unwrap(), first);
        assert_eq!(generation(&root, "film").unwrap(), Some(first));
        let other = grant(&root, "shots").unwrap();
        assert_ne!(other, first);
        assert_eq!(generation(&root, "shots").unwrap(), Some(other));
        assert_ne!(first, [0u8; 16]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn preboot_authorization_applies_to_only_one_logical_document() {
        let root = temp("preboot");
        let id = grant(&root, "film").unwrap();
        starting(&root, "film").unwrap();
        assert_eq!(generation(&root, "film").unwrap(), Some(id));
        starting(&root, "film").unwrap();
        assert_eq!(generation(&root, "film").unwrap(), None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn reading_a_generation_creates_nothing() {
        let root = temp("read-only");
        assert_eq!(generation(&root, "film").unwrap(), None);
        assert!(!root.join("farm").exists());
        assert!(!generations_dir(&root).exists());
        assert_eq!(generation(&root, "film").unwrap(), None);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn rotating_forgets_the_generation_and_the_next_grant_differs() {
        let root = temp("rotate");
        let first = grant(&root, "film").unwrap();
        rotate(&root, "film").unwrap();
        assert_eq!(generation(&root, "film").unwrap(), None);
        let second = grant(&root, "film").unwrap();
        assert_ne!(first, second);
        rotate(&root, "film").unwrap();
        rotate(&root, "film").unwrap();
        assert_eq!(generation(&root, "film").unwrap(), None);
        rotate(&root, "never-granted").unwrap();
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn invalid_session_names_are_refused() {
        let root = temp("names");
        for session in ["", "../x", ".hidden", "a/b", &"x".repeat(65)] {
            assert!(grant(&root, session).is_err(), "{session:?}");
            assert!(generation(&root, session).is_err(), "{session:?}");
            assert!(rotate(&root, session).is_err(), "{session:?}");
        }
        assert!(!root.join("sessions").exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn generation_files_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let root = temp("mode");
        grant(&root, "film").unwrap();
        let file = generation_file(&root, "film").unwrap();
        let mode = std::fs::metadata(&file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "{} is {mode:o}", file.display());
        let dir = generations_dir(&root);
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "{} is {mode:o}", dir.display());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_published_snapshot_reads_back_fresh_with_its_shape() {
        let root = temp("snapshot");
        let snapshot_value = sample_snapshot();
        publish(&root, &snapshot_value).unwrap();
        let read = snapshot(&root, true).unwrap();
        assert_eq!(read["role"], "home");
        assert_eq!(read["epoch"], 7);
        assert_eq!(read["reason"], "local_priority");
        assert_eq!(read["workers"].as_array().unwrap().len(), 3);
        assert_eq!(read["workers"][1]["path"], "direct");
        assert_eq!(read["workers"][1]["leased"], json!([41, 42]));
        assert_eq!(read["jobs"][0]["session"], "film");
        assert_eq!(read["jobs"][0]["job"], "job-1-3");
        assert!(read["age_ms"].as_u64().unwrap() < 5_000, "{read}");
        assert_eq!(read["stale"], false);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn an_old_snapshot_is_reported_stale() {
        let root = temp("stale");
        publish(&root, &sample_snapshot()).unwrap();
        let path = private_dir_path(&root).join(SNAPSHOT_FILE);
        let mut envelope: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        envelope["published_at_ms"] = json!(now_ms().saturating_sub(SNAPSHOT_STALE_MS + 5_000));
        std::fs::write(&path, serde_json::to_vec(&envelope).unwrap()).unwrap();
        let read = snapshot(&root, true).unwrap();
        assert_eq!(read["stale"], true);
        assert!(read["age_ms"].as_u64().unwrap() >= 15_000, "{read}");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_missing_or_corrupt_snapshot_is_none() {
        let root = temp("corrupt");
        assert!(snapshot(&root, true).is_none());
        let dir = private_dir(&root).unwrap();
        let path = dir.join(SNAPSHOT_FILE);
        std::fs::write(&path, b"not json").unwrap();
        assert!(snapshot(&root, true).is_none());
        std::fs::write(
            &path,
            json!({"v": 2, "published_at_ms": 1, "snapshot": {}}).to_string(),
        )
        .unwrap();
        assert!(snapshot(&root, true).is_none());
        std::fs::write(
            &path,
            json!({"v": 1, "published_at_ms": 1, "snapshot": {"role": 3}}).to_string(),
        )
        .unwrap();
        assert!(snapshot(&root, true).is_none());
        std::fs::write(&path, vec![b'x'; SNAPSHOT_MAX_BYTES + 1]).unwrap();
        assert!(snapshot(&root, true).is_none());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn mcp_ids_are_unique_prefixes_and_local_ids_are_full() {
        let root = temp("prefix");
        publish(&root, &sample_snapshot()).unwrap();
        let full = snapshot(&root, true).unwrap();
        let first = full["workers"][1]["id"].as_str().unwrap();
        assert_eq!(first.len(), 64);
        assert_eq!(full["workers"][0]["id"], "home");
        let short = snapshot(&root, false).unwrap();
        let a = short["workers"][1]["id"].as_str().unwrap();
        let b = short["workers"][2]["id"].as_str().unwrap();
        assert!(a.len() < first.len(), "{a}");
        assert!(a.starts_with("f813"), "{a}");
        assert_ne!(a, b, "prefixes must stay unique");
        assert_eq!(short["workers"][0]["id"], "home");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn mcp_refused_worker_participates_in_unique_prefixes() {
        let root = temp("refusal");
        let live = format!("{}a", "1".repeat(63));
        let refused = format!("{}{}", "1".repeat(12), "2".repeat(52));
        publish(
            &root,
            &json!({
                "role":"home", "workers":[{"id":"home"}, {"id":live}],
                "jobs":[{"session":"film","ineligibility":{"reason":"worker_render_failed","worker":refused,
                    "error_code":"scene_digest_mismatch"}}]
            }),
        )
        .unwrap();
        let local = snapshot(&root, true).unwrap();
        assert_eq!(local["jobs"][0]["ineligibility"]["worker"], refused);
        let short = snapshot(&root, false).unwrap();
        assert_eq!(short["workers"][1]["id"], &live[..13]);
        let failure = &short["jobs"][0]["ineligibility"];
        assert_eq!(failure["worker"], &refused[..13]);
        assert_eq!(failure["error_code"], "scene_digest_mismatch");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn publishing_strips_secrets_caps_text_and_lists() {
        let root = temp("caps");
        let mut workers: Vec<Value> = (0..100)
            .map(|index| {
                json!({
                    "id": format!(r"home-{index}"),
                    "state": "ready",
                    "token": "leaked",
                    "nested": {"ticket": "leaked", "note": "x".repeat(1_000)},
                })
            })
            .collect();
        workers[0]["reason"] = json!("y".repeat(1_000));
        let value = json!({"role": "home", "workers": workers, "unknown": {"deep": true}});
        publish(&root, &value).unwrap();
        let read = snapshot(&root, true).unwrap();
        assert!(read.get("unknown").is_none());
        let kept = read["workers"].as_array().unwrap();
        assert_eq!(kept.len(), MAX_ENTRIES);
        assert!(kept[0].get("token").is_none(), "{}", kept[0]);
        assert!(kept[0]["nested"].get("ticket").is_none(), "{}", kept[0]);
        assert_eq!(
            kept[0]["reason"].as_str().unwrap().chars().count(),
            MAX_TEXT_CHARS
        );
        assert_eq!(
            kept[0]["nested"]["note"].as_str().unwrap().chars().count(),
            MAX_TEXT_CHARS
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn ineligibility_detail_preserves_long_remote_seeder_diagnostics() {
        let root = temp("detail-len");
        let detail = format!(
            "remote_seeder_unreachable: reasons=[relay_budget=4, unreachable=2], peers=[{}]",
            "peer=0123456789abcdef routes=[10.0.0.1:4433]; ".repeat(12)
        );
        assert!(detail.len() > MAX_TEXT_CHARS && detail.len() < MAX_DETAIL_CHARS);
        publish(
            &root,
            &json!({
                "role": "home",
                "jobs": [{
                    "session": "film",
                    "ineligibility": {
                        "reason": "worker_render_failed",
                        "detail": detail,
                    }
                }]
            }),
        )
        .unwrap();
        let read = snapshot(&root, true).unwrap();
        assert_eq!(read["jobs"][0]["ineligibility"]["detail"], detail);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_bad_shape_or_oversized_snapshot_is_refused() {
        let root = temp("refuse");
        for bad in [
            json!(null),
            json!([]),
            json!({"workers": []}),
            json!({"role": "home", "workers": "none"}),
            json!({"role": "home", "workers": [{"state": "ready"}]}),
            json!({"role": "home", "workers": [3]}),
            json!({"role": "home", "jobs": [{"job": "job-1"}]}),
        ] {
            assert!(publish(&root, &bad).is_err(), "{bad}");
        }
        let jobs: Vec<Value> = (0..MAX_ENTRIES)
            .map(|index| {
                let mut job = Map::new();
                job.insert("session".into(), json!(format!("s{index}")));
                job.insert("job".into(), json!("job-1"));
                for key in 0..MAX_KEYS {
                    job.insert(format!("k{key}"), json!("z".repeat(MAX_TEXT_CHARS)));
                }
                Value::Object(job)
            })
            .collect();
        let error = publish(&root, &json!({"role": "home", "jobs": jobs})).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(snapshot(&root, true).is_none());
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn the_snapshot_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let root = temp("snapshot-mode");
        publish(&root, &sample_snapshot()).unwrap();
        let path = private_dir_path(&root).join(SNAPSHOT_FILE);
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "{} is {mode:o}", path.display());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_private_directory_and_sockets_stay_inside_the_root() {
        let root = temp("paths");
        let dir = private_dir(&root).unwrap();
        assert_eq!(dir, root.join("farm"));
        assert!(dir.is_dir());
        let admin = admin_path(&root);
        let session = session_path(&root);
        assert_ne!(admin, session);
        for path in [&admin, &session] {
            assert!(path.starts_with(&dir), "{}", path.display());
            assert_eq!(path.extension().and_then(|e| e.to_str()), Some("sock"));
            assert!(
                path_bytes(path) <= MAX_SOCKET_PATH_BYTES,
                "{}",
                path.display()
            );
        }
        assert_eq_fallback(&root, &admin);
        let _ = std::fs::remove_dir_all(root);
    }

    fn assert_eq_fallback(root: &Path, admin: &Path) {
        // A root far too long for the plain sockets still yields distinct hashed names inside
        // the root's short-socket folder (the caller reports a root too long for any socket).
        let long = root.join("z".repeat(90));
        let admin_long = admin_path(&long);
        let session_long = session_path(&long);
        assert_ne!(admin_long, session_long);
        assert!(
            admin_long.starts_with(long.join("s")),
            "{}",
            admin_long.display()
        );
        assert!(
            session_long.starts_with(long.join("s")),
            "{}",
            session_long.display()
        );
        assert!(path_bytes(&admin_long) < path_bytes(&long) + 40);
        // With a normal root the plain name is used, and the two differ.
        assert!(admin.starts_with(root.join("farm")));
        assert!(path_bytes(admin) < path_bytes(root) + 24);
    }

    #[test]
    fn snapshot_preserves_worker_waiting_and_ordered_queue() {
        let dir = tempfile::tempdir().unwrap();
        let worker_id = "a".repeat(64);
        let value = json!({
            "role": "home",
            "workers": [
                {"id": "home", "state": "idle", "leased": []},
                {
                    "id": worker_id,
                    "state": "rendering",
                    "leased": [1],
                    "waiting": 2,
                    "queue": [
                        {"position": 1, "session": "show-handto"},
                        {"position": 2, "session": "face-asleep"},
                    ],
                },
            ],
        });
        publish(dir.path(), &value).unwrap();
        let read = snapshot(dir.path(), true).unwrap();
        assert_eq!(read["workers"][1]["waiting"], 2);
        assert_eq!(
            read["workers"][1]["queue"],
            json!([
                {"position": 1, "session": "show-handto"},
                {"position": 2, "session": "face-asleep"},
            ])
        );
    }
}
