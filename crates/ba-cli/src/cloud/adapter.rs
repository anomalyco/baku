//! A closed request vocabulary for operator-installed, single-origin providers.
//! Paths have whole-segment slots. Body slots write JSON values at JSON Pointers;
//! neither provider data nor credentials are ever evaluated as template source.
use super::{Launch, Preset, http, micro};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

const BAD_PATH: &str = "invalid provider route or missing route parameter";
const BAD_DATA: &str = "invalid provider response";
const BAD_PAGE: &str = "incomplete or ambiguous provider collection";
const BAD_PRICE: &str = "invalid provider rate";
const BAD_OWNER: &str = "provider resource identity mismatch";
const BAD_BODY: &str = "invalid provider create template";
const MAX_ROWS: usize = 1000;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Adapter {
    pub(super) origin: String,
    pub(super) auth: String,
    quote: Quote,
    create: Create,
    list: List,
    status: String,
    terminate: Terminate,
    resource: Resource,
}

pub(super) struct Client<'a> {
    pub(super) adapter: &'a Adapter,
    pub(super) key: &'a str,
}

pub(super) enum Creation {
    Accepted {
        id: String,
        observed_live: bool,
        rate_micro: Option<u64>,
    },
    Refused { code: u16, detail: Option<String> },
}

const MAX_REFUSAL_DETAIL_CHARS: usize = 240;

/// Extract a bounded, single-line, secret-redacted error snippet from a
/// provider refusal body (`detail` / `error` / `message`).
pub(super) fn extract_refusal_detail(row: &Value, secrets: &[&str]) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut push = |raw: &str| {
        let cleaned: String = raw
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
        let mut text = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.is_empty() {
            return;
        }
        for secret in secrets {
            if !secret.is_empty() && text.contains(secret) {
                text = text.replace(secret, "[redacted]");
            }
        }
        let trimmed = text.trim();
        if !trimmed.is_empty() && !parts.iter().any(|p| p == trimmed) {
            parts.push(trimmed.to_owned());
        }
    };
    if let Some(s) = row.get("detail").and_then(Value::as_str) {
        push(s);
    }
    match row.get("error") {
        Some(Value::String(s)) => push(s),
        Some(Value::Object(inner)) => {
            for key in ["detail", "message"] {
                if let Some(s) = inner.get(key).and_then(Value::as_str) {
                    push(s);
                }
            }
        }
        _ => {}
    }
    if let Some(s) = row.get("message").and_then(Value::as_str) {
        push(s);
    }
    if parts.is_empty() {
        return None;
    }
    let joined = parts.join(" — ");
    let bounded: String = joined.chars().take(MAX_REFUSAL_DETAIL_CHARS).collect();
    let trimmed = bounded.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// True when an explicit HTTP 400/429/503 refusal indicates transient GPU
/// capacity or host-placement exhaustion (safe to retry across fallback
/// datacenters or after a short backoff, never matching billing/balance errors
/// or a generic HTTP 503 "Service Unavailable").
pub(super) fn is_transient_capacity_refusal(code: u16, detail: Option<&str>) -> bool {
    if !matches!(code, 400 | 429 | 503) {
        return false;
    }
    let Some(detail) = detail else {
        return false;
    };
    let lower = detail.to_ascii_lowercase();
    if ["fund", "balance", "credit", "billing", "payment"]
        .iter()
        .any(|w| lower.contains(w))
    {
        return false;
    }
    let matches_capacity = [
        "does not have the resources to deploy",
        "does not have the resources",
        "try a different machine",
        "no longer any instances available",
        "no longer any instances",
        "no available",
        "no instances",
        "no machines",
        "not available",
        "not enough resources",
        "not enough free",
        "out of stock",
        "capacity",
        "supply",
        "insufficient",
    ]
    .iter()
    .any(|needle| lower.contains(needle));
    // Bare "unavailable" is only definitive on HTTP 400; on 503 a generic
    // "Service Unavailable" proxy error must stay unconfirmed.
    matches_capacity || (code == 400 && lower.contains("unavailable"))
}

/// A missing response can be a delayed index. A terminal response has
/// positively identified both the instance and our launch marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presence {
    Live,
    Terminal,
    Missing,
}

/// Generic machine health verdict derived purely from declarative provider JSON
/// (`status` endpoint + `resource.terminal` + `resource.unhealthy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Health {
    Healthy,
    Unhealthy,
    Terminated,
    Unknown,
}

impl Health {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Unhealthy => "unhealthy",
            Self::Terminated => "terminated",
            Self::Unknown => "unknown",
        }
    }
}

type Checks = BTreeMap<String, Value>;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Quote {
    path: String,
    // Absent = one object. Empty pointer = a bare JSON array.
    rows: Option<String>,
    gpu: String,
    vram: String,
    cloud: Option<String>,
    fixed_cloud: Option<String>,
    availability: Option<Availability>,
    #[serde(default)]
    require: Checks,
    price: String,
    unit: Unit,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Availability {
    rows: String,
    region: String,
    price_usd: Option<String>,
    require: Checks,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Unit {
    UsdPerHour,
    CentsPerHour,
    MicroUsdPerMinute,
    MicroUsdPerHour,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    path: String,
    body: Body,
    // Some asynchronous APIs return just a receipt; recovery still needs an
    // independent resource read with the pre-committed tag before any DELETE.
    echo: Option<Echo>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Echo {
    gpu: String,
    cloud: Option<String>,
    price_usd: Option<String>,
    #[serde(default)]
    require: Checks,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Body {
    tag: String,
    image: String,
    gpu: String,
    cloud: Option<String>,
    region: Option<String>,
    #[serde(default)]
    data_centers: Option<String>,
    disk_gb: Option<String>,
    #[serde(default)]
    volume_id: Option<String>,
    #[serde(default)]
    volume_mount: Option<String>,
    /// Optional scalar/empty-array fields emitted strictly alongside `volume_id`
    /// when a shared volume is attached (omitted cleanly when unset).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    volume_constants: Checks,
    private_env: PrivateEnv,
    expiry: Expiry,
    budget: Option<Budget>,
    #[serde(default)]
    constants: Checks,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum PrivateEnv {
    Map(String),
    List(String),
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Expiry {
    Rfc3339(String),
    Unix(String),
    SingleAttempt {
        attempts: String,
        schedule_s: String,
        runtime_s: String,
    },
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Budget {
    Usd(String),
    MicroUsd(String),
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct List {
    path: String,
    rows: String,
    page: Page,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Page {
    Complete,
    Cursor,
    Total,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Terminate {
    method: String,
    path: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Resource {
    id: String,
    tag: String,
    state: String,
    namespace: Option<String>,
    #[serde(default)]
    require: Checks,
    terminal: Vec<String>,
    #[serde(default)]
    unhealthy: Vec<String>,
}

fn identifier(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

// The only extra characters in the preset alphabet are dots and spaces.
// Never accept pre-escaped text, slashes, query separators or dot segments.
fn route(template: &str, slots: &[(&str, &str)]) -> Result<String> {
    let segment = |part: &str| -> Result<String> {
        let value = if part.starts_with('{') {
            slots
                .iter()
                .find(|(name, _)| *name == part)
                .context(BAD_PATH)?
                .1
        } else {
            part
        };
        ensure!(
            (1..=128).contains(&value.len())
                && !matches!(value, "." | "..")
                && value
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._- ".contains(&b)),
            BAD_PATH
        );
        Ok(value.replace(' ', "%20"))
    };
    ensure!(template.len() <= 1024, BAD_PATH);
    let (path, query) = template.split_once('?').unwrap_or((template, ""));
    let mut out = String::new();
    for part in path.strip_prefix('/').context(BAD_PATH)?.split('/') {
        out.push('/');
        out.push_str(&segment(part)?);
    }
    if !query.is_empty() {
        let mut keys = BTreeSet::new();
        for part in query.split('&') {
            let (key, value) = part.split_once('=').context(BAD_PATH)?;
            ensure!(identifier(key) && keys.insert(key), BAD_PATH);
            out.push(if keys.len() == 1 { '?' } else { '&' });
            out.push_str(key);
            out.push('=');
            // Label filters have a fixed key and one value, e.g. baku={tag}.
            let value = if let Some((label, val)) = value.split_once('=') {
                ensure!(identifier(label), BAD_PATH);
                out.push_str(label);
                out.push_str("%3D");
                val
            } else {
                value
            };
            out.push_str(&segment(value)?);
        }
    }
    Ok(out)
}

fn pointer(s: &str) -> bool {
    s.len() <= 256
        && s.strip_prefix('/')
            .is_some_and(|p| p.split('/').all(identifier))
}

fn valid_checks(checks: &Checks) -> bool {
    checks.len() <= 16
        && checks.iter().all(|(key, value)| {
            pointer(key)
                && (value.is_boolean() || value.is_u64() || value.as_str().is_some_and(identifier))
        })
}

fn matches(row: &Value, checks: &Checks) -> bool {
    checks
        .iter()
        .all(|(key, expected)| row.pointer(key) == Some(expected))
}

impl Adapter {
    pub(super) fn validate(&self) -> Result<()> {
        http::validate_origin(&self.origin)?;
        ensure!(
            matches!(self.auth.as_str(), "bearer" | "x-api-key"),
            "invalid provider authentication"
        );
        ensure!(
            matches!(self.terminate.method.as_str(), "DELETE" | "POST"),
            "invalid termination method"
        );
        let resource = &self.resource;
        let quote = &self.quote;
        let body = &self.create.body;
        body.validate()?;
        // Use the actual route evaluator to reject unknown, misplaced, or
        // embedded slots at installation, well before making an HTTP request.
        route(
            &quote.path,
            &[
                ("{gpu}", "g"),
                ("{cloud}", "c"),
                ("{region}", "r"),
                ("{namespace}", "n"),
            ],
        )?;
        for (path, by_id, listing) in [
            (&self.create.path, false, false),
            (&self.list.path, false, true),
            (&self.status, true, false),
            (&self.terminate.path, true, false),
        ] {
            route(path, &[("{namespace}", "n"), ("{id}", "i"), ("{tag}", "t")])?;
            let parts = path.split('?').next().context(BAD_PATH)?;
            ensure!(
                path.matches("{id}").count() == usize::from(by_id)
                    && parts.split('/').any(|s| s == "{id}") == by_id
                    && path.contains("{namespace}") == resource.namespace.is_some()
                    && (listing || !path.contains("{tag}")),
                BAD_PATH
            );
        }
        for rows in quote.rows.iter().chain([&self.list.rows]) {
            ensure!(
                rows.is_empty() || rows.strip_prefix('/').is_some_and(identifier),
                BAD_PAGE
            );
        }
        ensure!(
            !self.list.rows.is_empty() || matches!(self.list.page, Page::Complete),
            BAD_PAGE
        );
        ensure!(
            pointer(&resource.id)
                && pointer(&resource.tag)
                && pointer(&resource.state)
                && resource.namespace.as_deref().is_none_or(pointer)
                && resource.id != resource.tag
                && resource.id != resource.state
                && resource.tag != resource.state
                && valid_checks(&resource.require)
                && resource.terminal.len() <= 16
                && resource.terminal.iter().all(|s| identifier(s))
                && resource.unhealthy.len() <= 16
                && resource.unhealthy.iter().all(|s| identifier(s)),
            BAD_OWNER
        );
        ensure!(
            pointer(&quote.gpu)
                && pointer(&quote.price)
                && pointer(&quote.vram)
                && valid_checks(&quote.require)
                && quote.cloud.as_deref().is_none_or(pointer)
                && quote.fixed_cloud.as_deref().is_none_or(identifier)
                && !(quote.cloud.is_some() && quote.fixed_cloud.is_some())
                && body.cloud.is_some() == (quote.cloud.is_some() || quote.fixed_cloud.is_some())
                && body.region.is_some() == quote.availability.is_some(),
            BAD_PRICE
        );
        if let Some(a) = &quote.availability {
            ensure!(
                pointer(&a.rows)
                    && pointer(&a.region)
                    && a.price_usd.as_deref().is_none_or(pointer)
                    && valid_checks(&a.require),
                BAD_PRICE
            );
        }
        if let Some(e) = &self.create.echo {
            ensure!(
                pointer(&e.gpu)
                    && e.cloud.as_deref().is_none_or(pointer)
                    && e.price_usd.as_deref().is_none_or(pointer)
                    && valid_checks(&e.require),
                BAD_OWNER
            );
        }
        Ok(())
    }

    pub(super) fn supports_region_override(&self) -> bool {
        self.create.body.region.is_some() || self.create.body.data_centers.is_some()
    }

    pub(super) fn check_preset(&self, p: &Preset, namespace: &str) -> Result<()> {
        let body = &self.create.body;
        ensure!(
            self.resource.namespace.is_none() || !namespace.is_empty(),
            "provider requires --namespace"
        );
        let region_ok = if body.region.is_some() {
            !p.region.is_empty() && identifier(&p.region)
        } else if body.data_centers.is_some() {
            p.region.is_empty() || expand_region_preference(&p.region).is_ok()
        } else {
            p.region.is_empty()
        };
        ensure!(
            body.cloud.is_some() != p.cloud.is_empty()
                && region_ok
                && body.disk_gb.is_some() == (p.disk_gb > 0)
                && self
                    .quote
                    .fixed_cloud
                    .as_ref()
                    .is_none_or(|c| c == &p.cloud),
            "preset does not match provider placement or disk policy"
        );
        if !p.volume_id.is_empty() || !p.volume_mount.is_empty() {
            ensure!(
                !p.volume_id.is_empty() && body.volume_id.is_some(),
                "provider does not support shared volume_id or --volume-id is missing"
            );
            ensure!(identifier(&p.volume_id), "invalid shared volume_id");
            ensure!(
                valid_volume_mount(&p.volume_mount),
                "invalid or missing shared volume_mount path"
            );
        }
        Ok(())
    }
}

/// Strict allowlist of dedicated shared-volume cache mount destinations.
/// Prevents mounting an untrusted shared volume over verified binaries
/// (`/opt/baku`), worker state (`/home/baku`), `/tmp`, system dirs, or
/// sandbox mounts (`/app`, `/in`, `/out`, `/jobs`).
fn valid_volume_mount(s: &str) -> bool {
    if !(2..=128).contains(&s.len())
        || !s.starts_with('/')
        || s.ends_with('/')
        || s.contains("//")
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._/-".contains(&b))
    {
        return false;
    }
    let segments: Vec<&str> = s.split('/').skip(1).collect();
    let Some(&first) = segments.first() else {
        return false;
    };
    if !segments
        .iter()
        .all(|seg| !seg.is_empty() && !matches!(*seg, "." | ".."))
    {
        return false;
    }
    match first {
        // Dedicated single-level or nested volume mount points.
        "runpod-volume" => true,
        // Require at least a second path segment under generic mount roots
        // (e.g. `/workspace/baku-cas`, `/mnt/baku-cas`, `/shared/cas`).
        "workspace" | "mnt" | "vol" | "volumes" | "cache" | "shared" => segments.len() >= 2,
        _ => false,
    }
}

/// Parse a canonical RFC 6901 array-index token (`"0"` or `[1-9][0-9]*`).
/// Leading zeros (e.g. `"01"`) are rejected so object keys and array indices
/// are never ambiguous.
fn array_index(seg: &str) -> Option<usize> {
    if seg == "0" {
        return Some(0);
    }
    if seg.is_empty() || seg.starts_with('0') || !seg.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    seg.parse().ok()
}

fn valid_constant_value(value: &Value) -> bool {
    value.is_boolean()
        || value.is_u64()
        || value.as_str().is_some_and(identifier)
        || value.as_array().is_some_and(Vec::is_empty)
}

/// Verify that every parent container addressed by `paths` is consistently
/// either an object (string keys) or a dense array (`0..n`, no sparse `null`
/// holes), and that the root itself is a JSON object.
fn validate_pointer_containers<'a>(paths: impl IntoIterator<Item = &'a str>) -> Result<()> {
    let mut arrays: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut objects: BTreeSet<String> = BTreeSet::new();
    for path in paths {
        let mut parent = String::new();
        for seg in path.split('/').skip(1) {
            if seg.bytes().all(|b| b.is_ascii_digit()) {
                let idx = array_index(seg).context(BAD_BODY)?;
                // Request body root must be a JSON object, never a bare array.
                ensure!(!parent.is_empty() && !objects.contains(&parent), BAD_BODY);
                arrays.entry(parent.clone()).or_default().insert(idx);
            } else {
                ensure!(!arrays.contains_key(&parent), BAD_BODY);
                objects.insert(parent.clone());
            }
            parent.push('/');
            parent.push_str(seg);
        }
    }
    for indices in arrays.values() {
        for (expected, &actual) in indices.iter().enumerate() {
            ensure!(actual == expected, BAD_BODY);
        }
    }
    Ok(())
}

/// Write `value` at a validated RFC 6901 JSON Pointer, materializing nested
/// JSON objects for key segments and JSON arrays for canonical numeric index
/// segments (`0`, `1`, ...).
fn set_pointer(root: &mut Value, path: &str, value: Value) -> Result<()> {
    let mut dst = root;
    for seg in path.split('/').skip(1) {
        if let Some(idx) = array_index(seg) {
            if dst.is_null() {
                *dst = Value::Array(Vec::new());
            }
            let arr = dst.as_array_mut().context(BAD_BODY)?;
            if arr.len() <= idx {
                arr.resize(idx + 1, Value::Null);
            }
            dst = &mut arr[idx];
        } else {
            if dst.is_null() {
                *dst = Value::Object(serde_json::Map::new());
            }
            let map = dst.as_object_mut().context(BAD_BODY)?;
            dst = map.entry(seg.to_owned()).or_insert(Value::Null);
        }
    }
    *dst = value;
    Ok(())
}

fn forbidden_body_segment(part: &str, allow_volume_container: bool) -> bool {
    let norm = part.to_ascii_lowercase().replace(['_', '-'], "");
    if matches!(norm.as_str(), "mounts" | "volumes" | "volumemounts") {
        return !allow_volume_container;
    }
    matches!(
        norm.as_str(),
        "cmd"
            | "command"
            | "commands"
            | "args"
            | "arguments"
            | "entrypoint"
            | "exec"
            | "hook"
            | "hooks"
            | "script"
            | "scriptconfiguration"
            | "startupscript"
            | "userdata"
            | "cloudinit"
            | "onstart"
            | "webhook"
            | "webhookurl"
            | "templateid"
            | "credentials"
            | "apikey"
            | "token"
            | "bakujointoken"
            | "privatekey"
            | "password"
            | "authorization"
            | "privileged"
    )
}

impl Body {
    fn validate(&self) -> Result<()> {
        // Slots describe data, never code. Disjoint destinations are important: writing
        // a scalar over a parent object could erase the deadline or publish the bearer.
        ensure!(
            (self.volume_mount.is_none() && self.volume_constants.is_empty())
                || self.volume_id.is_some(),
            BAD_BODY
        );
        // Track `(pointer, is_volume_slot)` so only the dedicated, validated
        // shared-volume slots may address `mounts` / `volumes` / `volumeMounts`
        // containers; arbitrary `constants` and non-volume slots remain barred.
        let mut base_paths: Vec<&str> =
            vec![self.tag.as_str(), self.image.as_str(), self.gpu.as_str()];
        base_paths.extend(
            [
                self.cloud.as_deref(),
                self.region.as_deref(),
                self.data_centers.as_deref(),
                self.disk_gb.as_deref(),
            ]
            .into_iter()
            .flatten(),
        );
        let private = match &self.private_env {
            PrivateEnv::Map(p) | PrivateEnv::List(p) => p.as_str(),
        };
        ensure!(
            matches!(
                private.rsplit('/').next(),
                Some("env" | "envs" | "secrets" | "environment" | "private_env")
            ) && !private.split('/').any(|s| {
                matches!(
                    s.to_ascii_lowercase().as_str(),
                    "labels" | "metadata" | "tags" | "public" | "annotations"
                )
            }),
            BAD_BODY
        );
        base_paths.push(private);
        if let Some(Budget::Usd(p) | Budget::MicroUsd(p)) = &self.budget {
            base_paths.push(p);
        }
        match &self.expiry {
            Expiry::Rfc3339(p) | Expiry::Unix(p) => base_paths.push(p),
            Expiry::SingleAttempt {
                attempts,
                schedule_s,
                runtime_s,
            } => {
                base_paths.extend([attempts.as_str(), schedule_s.as_str(), runtime_s.as_str()]);
            }
        }
        ensure!(
            self.constants.len() + self.volume_constants.len() <= 24,
            BAD_BODY
        );
        for (path, value) in &self.constants {
            ensure!(valid_constant_value(value), BAD_BODY);
            base_paths.push(path);
        }
        let mut volume_paths: Vec<&str> = [self.volume_id.as_deref(), self.volume_mount.as_deref()]
            .into_iter()
            .flatten()
            .collect();
        for (path, value) in &self.volume_constants {
            ensure!(valid_constant_value(value), BAD_BODY);
            volume_paths.push(path);
        }
        let mut paths: Vec<(&str, bool)> = base_paths.iter().map(|&p| (p, false)).collect();
        paths.extend(volume_paths.iter().map(|&p| (p, true)));
        for (i, &(path, is_volume)) in paths.iter().enumerate() {
            ensure!(
                pointer(path)
                    && path.split('/').count() <= 9
                    && !path
                        .split('/')
                        .any(|part| forbidden_body_segment(part, is_volume)),
                BAD_BODY
            );
            for &(other, _) in &paths[..i] {
                ensure!(
                    path != other
                        && !path
                            .strip_prefix(other)
                            .is_some_and(|tail| tail.starts_with('/'))
                        && !other
                            .strip_prefix(path)
                            .is_some_and(|tail| tail.starts_with('/')),
                    BAD_BODY
                );
            }
        }
        // Validate container shapes both with and without optional volume,
        // data_centers, and wall-clock expiry slots so omitting an optional
        // field can never leave a sparse array with `null` holes.
        validate_pointer_containers(base_paths.iter().copied())?;
        let optional_expiry: Vec<&str> = match &self.expiry {
            Expiry::Rfc3339(p) | Expiry::Unix(p) => vec![p.as_str()],
            Expiry::SingleAttempt {
                schedule_s,
                runtime_s,
                ..
            } => vec![schedule_s.as_str(), runtime_s.as_str()],
        };
        validate_pointer_containers(
            base_paths
                .iter()
                .copied()
                .filter(|p| !optional_expiry.contains(p)),
        )?;
        if let Some(dc) = self.data_centers.as_deref() {
            validate_pointer_containers(base_paths.iter().copied().filter(|&p| p != dc))?;
        }
        if !volume_paths.is_empty() {
            validate_pointer_containers(paths.iter().map(|&(p, _)| p))?;
        }
        Ok(())
    }

    fn render(&self, launch: &Launch<'_>, now: u64) -> Result<Value> {
        let remaining = if launch.lifetime_s == 0 {
            ensure!(
                launch.expires_at == 0 && launch.budget_micro > 0,
                "invalid provider lease"
            );
            None
        } else {
            let rem = launch
                .expires_at
                .checked_sub(now)
                .context("provider lease expired")?;
            ensure!(
                (1..=launch.lifetime_s).contains(&rem) && launch.budget_micro > 0,
                "invalid provider lease"
            );
            Some(rem)
        };
        let mut body = json!({});
        // All destinations are disjoint paths in the validated vocabulary.
        let preset = launch.preset;
        set_pointer(&mut body, &self.tag, json!(launch.tag))?;
        set_pointer(&mut body, &self.image, json!(launch.image))?;
        set_pointer(&mut body, &self.gpu, json!(preset.gpu))?;
        if let Some(p) = &self.cloud {
            set_pointer(&mut body, p, json!(preset.cloud))?;
        }
        if let Some(p) = &self.region {
            set_pointer(&mut body, p, json!(preset.region))?;
        }
        if let Some(p) = &self.data_centers
            && !launch.data_centers.is_empty()
        {
            set_pointer(&mut body, p, json!(launch.data_centers))?;
        }
        if let Some(p) = &self.disk_gb {
            set_pointer(&mut body, p, json!(preset.disk_gb))?;
        }
        if !preset.volume_id.is_empty() {
            if let Some(p) = &self.volume_id {
                set_pointer(&mut body, p, json!(preset.volume_id))?;
            }
            if let Some(p) = &self.volume_mount
                && !preset.volume_mount.is_empty()
            {
                set_pointer(&mut body, p, json!(preset.volume_mount))?;
            }
            for (path, value) in &self.volume_constants {
                set_pointer(&mut body, path, value.clone())?;
            }
        }
        for (path, value) in &self.constants {
            set_pointer(&mut body, path, value.clone())?;
        }
        match &self.expiry {
            Expiry::Rfc3339(p) => {
                // Omit provider wall-clock kill fields when max_lifetime_s == 0.
                if remaining.is_some() {
                    let deadline =
                        OffsetDateTime::from_unix_timestamp(launch.expires_at.try_into()?)?;
                    set_pointer(&mut body, p, json!(deadline.format(&Rfc3339)?))?;
                }
            }
            Expiry::Unix(p) => {
                if remaining.is_some() {
                    set_pointer(&mut body, p, json!(launch.expires_at))?;
                }
            }
            Expiry::SingleAttempt {
                attempts,
                schedule_s,
                runtime_s,
            } => {
                set_pointer(&mut body, attempts, json!(1))?;
                if let Some(remaining) = remaining {
                    // A job may spend *both* timeouts. Queue time must not extend
                    // the lease, and the vendor requires a minimum of five seconds.
                    ensure!(remaining > 5, "insufficient time left to schedule job");
                    let queue = (remaining / 3).clamp(5, 120);
                    set_pointer(&mut body, schedule_s, json!(queue))?;
                    set_pointer(&mut body, runtime_s, json!(remaining - queue))?;
                }
            }
        }
        let amount = launch.budget_micro;
        match &self.budget {
            Some(Budget::Usd(p)) => set_pointer(
                &mut body,
                p,
                json!(format!("{}.{:06}", amount / 1_000_000, amount % 1_000_000)),
            )?,
            Some(Budget::MicroUsd(p)) => set_pointer(&mut body, p, json!(amount))?,
            None => (),
        }
        let shared_cache = (!preset.volume_id.is_empty() && !preset.volume_mount.is_empty())
            .then_some(preset.volume_mount.as_str());
        match &self.private_env {
            PrivateEnv::Map(p) => {
                if let Some(dir) = shared_cache {
                    set_pointer(
                        &mut body,
                        p,
                        json!({"BAKU_JOIN_TOKEN": launch.token, "BAKU_SHARED_CACHE_DIR": dir}),
                    )?;
                } else {
                    set_pointer(&mut body, p, json!({"BAKU_JOIN_TOKEN": launch.token}))?;
                }
            }
            PrivateEnv::List(p) => {
                if let Some(dir) = shared_cache {
                    set_pointer(
                        &mut body,
                        p,
                        json!([
                            {"name":"BAKU_JOIN_TOKEN", "value":launch.token},
                            {"name":"BAKU_SHARED_CACHE_DIR", "value":dir}
                        ]),
                    )?;
                } else {
                    set_pointer(
                        &mut body,
                        p,
                        json!([{"name":"BAKU_JOIN_TOKEN", "value":launch.token}]),
                    )?;
                }
            }
        }
        Ok(body)
    }
}

/// Test-hook entry point exposing the exact generic `Adapter` validation and
/// request-body mapper to the isolated Tear workspace.
#[cfg(feature = "test-hooks")]
pub fn render_create_body_for_test(
    provider_json: &str,
    preset_name: &str,
    volume: Option<(&str, &str)>,
    data_centers: &[String],
) -> Result<Value> {
    let cfg: super::Config = serde_json::from_str(provider_json)?;
    cfg.adapter.validate()?;
    let mut preset = cfg
        .presets
        .get(preset_name)
        .cloned()
        .context("unknown preset")?;
    if let Some((id, mount)) = volume {
        preset.volume_id = id.to_owned();
        preset.volume_mount = mount.to_owned();
    }
    cfg.adapter.check_preset(&preset, &cfg.namespace)?;
    let expires_at = 1_800_000_000;
    let launch = Launch {
        namespace: &cfg.namespace,
        tag: "baku-test-pod",
        image: "ghcr.io/anomalyco/baku-worker@sha256:0000000000000000000000000000000000000000000000000000000000000000",
        token: "test-join-token",
        preset: &preset,
        data_centers: data_centers.to_vec(),
        expires_at,
        lifetime_s: 3600,
        budget_micro: 5_000_000,
    };
    cfg.adapter.create.body.render(&launch, expires_at - 600)
}

fn text<'a>(row: &'a Value, pointer: &str) -> Result<&'a str> {
    row.pointer(pointer)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .context(BAD_DATA)
}

fn array(value: &Value) -> Result<&[Value]> {
    let rows = value.as_array().context(BAD_PAGE)?;
    ensure!(rows.len() <= MAX_ROWS, BAD_PAGE);
    Ok(rows)
}

impl Page {
    fn rows<'a>(self, root: &'a Value, path: &str) -> Result<&'a [Value]> {
        let value = root.pointer(path).context(BAD_PAGE)?;
        if path.is_empty() {
            ensure!(matches!(self, Self::Complete), BAD_PAGE);
            return array(value);
        }
        // No unrecognized envelope fields (e.g. cursor, truncated or links).
        // Link headers are checked separately by the transport.
        let envelope = root.as_object().context(BAD_PAGE)?;
        match self {
            Self::Complete => ensure!(envelope.len() == 1, BAD_PAGE),
            Self::Cursor => ensure!(
                envelope.len() == 2
                    && root.get("pagination")
                        == Some(&json!({"nextCursor": null, "hasNextPage": false})),
                BAD_PAGE
            ),
            Self::Total => {
                let total = root
                    .get("total")
                    .and_then(Value::as_u64)
                    .context(BAD_PAGE)?;
                ensure!(envelope.len() == 2, BAD_PAGE);
                if value.is_null() && total == 0 {
                    return Ok(&[]);
                }
                ensure!(total == array(value)?.len() as u64, BAD_PAGE);
            }
        }
        array(value)
    }
}

impl Unit {
    fn hourly(self, price: &Value) -> Result<u64> {
        let scaled = |factor| {
            price
                .as_u64()
                .and_then(|n| n.checked_mul(factor))
                .context(BAD_PRICE)
        };
        let rate = match self {
            Self::CentsPerHour => scaled(10_000)?,
            Self::MicroUsdPerMinute => scaled(60)?,
            Self::MicroUsdPerHour => scaled(1)?,
            Self::UsdPerHour => {
                // Render the shortest decimal (also expands exponent notation),
                // then round the fractional tail up. Never multiply a float
                // by a billing unit or round a fractional micro-dollar down.
                let usd = price.as_f64().context(BAD_PRICE)?.to_string();
                let (whole, fraction) = usd.split_once('.').unwrap_or((&usd, ""));
                ensure!(
                    whole.len() <= 9 && whole.bytes().all(|b| b.is_ascii_digit()),
                    BAD_PRICE
                );
                let (digits, tail) = fraction.split_at(fraction.len().min(6));
                let micros = format!("{digits:0<6}")
                    .parse::<u64>()
                    .ok()
                    .context(BAD_PRICE)?;
                whole.parse::<u64>().ok().context(BAD_PRICE)? * 1_000_000
                    + micros
                    + u64::from(tail.bytes().any(|b| b != b'0'))
            }
        };
        ensure!(rate > 0, BAD_PRICE);
        Ok(rate)
    }
}

fn ceiling(preset: &Preset, rate: u64) -> Result<u64> {
    ensure!(
        rate <= micro(&preset.max_usd_per_hour)?,
        "provider rate exceeds preset ceiling"
    );
    Ok(rate)
}

impl Quote {
    fn rate(&self, response: &Value, preset: &Preset) -> Result<u64> {
        let rows = match &self.rows {
            Some(path) => Page::Complete.rows(response, path)?,
            None => std::slice::from_ref(response),
        };
        let mut selected = None;
        for row in rows {
            if text(row, &self.gpu)? != preset.gpu {
                continue;
            }
            if let Some(path) = &self.cloud
                && text(row, path)? != preset.cloud
            {
                continue;
            }
            if let Some(a) = &self.availability {
                let choices = array(row.pointer(&a.rows).context(BAD_DATA)?)?;
                let mut found = false;
                for choice in choices {
                    if text(choice, &a.region)? == preset.region && matches(choice, &a.require) {
                        ensure!(!found, "ambiguous regional offer");
                        // A regional override must not silently supersede the
                        // catalog rate. Ignore prices on other rental types.
                        if let Some(price) = a.price_usd.as_ref().and_then(|p| choice.pointer(p)) {
                            let regional = micro(price.as_str().context(BAD_PRICE)?)?;
                            ensure!(
                                regional
                                    == self
                                        .unit
                                        .hourly(row.pointer(&self.price).context(BAD_PRICE)?)?,
                                "conflicting regional rate"
                            );
                        }
                        found = true;
                    }
                }
                if !found {
                    continue;
                }
            }
            ensure!(selected.replace(row).is_none(), "ambiguous provider rate");
        }
        let row = selected.context("no matching provider offer")?;
        let vram = row.pointer(&self.vram).context(BAD_DATA)?;
        ensure!(
            matches(row, &self.require)
                && (vram.as_u64() == Some(u64::from(preset.vram_gb))
                    || vram
                        .as_str()
                        .is_some_and(|s| s == format!("{} GB", preset.vram_gb))),
            "provider offer does not match requested hardware or units"
        );
        ceiling(
            preset,
            self.unit
                .hourly(row.pointer(&self.price).context(BAD_PRICE)?)?,
        )
    }
}

impl Resource {
    fn id<'a>(&self, row: &'a Value) -> Result<&'a str> {
        let id = text(row, &self.id)?;
        ensure!(identifier(id) && !id.contains("bkt1_"), BAD_OWNER);
        Ok(id)
    }

    fn live(&self, row: &Value, namespace: &str, tag: &str) -> Result<bool> {
        ensure!(
            text(row, &self.tag)? == tag && matches(row, &self.require),
            BAD_OWNER
        );
        if let Some(path) = &self.namespace {
            ensure!(text(row, path)? == namespace, BAD_OWNER);
        }
        let state = text(row, &self.state)?;
        // Unknown states remain liabilities. Stopped, exiting and deleting
        // resources must not be confused with a confirmed terminal state.
        Ok(!self.terminal.iter().any(|s| s == state))
    }
}

impl Adapter {
    fn created(&self, row: &Value, launch: &Launch<'_>) -> Result<(String, Option<u64>)> {
        let id = self.resource.id(row)?;
        let preset = launch.preset;
        let mut echoed_rate = None;
        if let Some(echo) = &self.create.echo {
            ensure!(
                self.resource.live(row, launch.namespace, launch.tag)?
                    && text(row, &echo.gpu)? == preset.gpu
                    && matches(row, &echo.require),
                BAD_OWNER
            );
            if let Some(path) = &echo.cloud {
                ensure!(text(row, path)? == preset.cloud, BAD_OWNER);
            }
            if let Some(path) = &echo.price_usd {
                let rate = Unit::UsdPerHour.hourly(row.pointer(path).context(BAD_PRICE)?)?;
                ceiling(preset, rate)?;
                echoed_rate = Some(rate);
            }
        } else {
            // Asynchronous receipt: no owner fields yet. Never treat an
            // arbitrary object with an ID as a successful launch.
            let state = text(row, &self.resource.state)?;
            ensure!(
                !self.resource.terminal.iter().any(|s| s == state),
                BAD_OWNER
            );
            if row.pointer(&self.resource.tag).is_some() {
                ensure!(text(row, &self.resource.tag)? == launch.tag, BAD_OWNER);
            }
        }
        Ok((id.to_owned(), echoed_rate))
    }

    fn discovered(&self, root: &Value, namespace: &str, tag: &str) -> Result<Vec<String>> {
        let rows = self.list.page.rows(root, &self.list.rows)?;
        let mut seen = BTreeSet::new();
        let mut ids = Vec::new();
        for row in rows {
            let id = self.resource.id(row)?;
            ensure!(seen.insert(id), BAD_PAGE);
            if text(row, &self.resource.tag)? == tag && self.resource.live(row, namespace, tag)? {
                ids.push(id.to_owned());
            }
        }
        Ok(ids)
    }

    fn inspected(
        &self,
        code: u16,
        row: &Value,
        namespace: &str,
        id: &str,
        tag: &str,
    ) -> Result<Presence> {
        if code == 404 {
            return Ok(Presence::Missing);
        }
        ensure!(code == 200 && self.resource.id(row)? == id, BAD_OWNER);
        Ok(if self.resource.live(row, namespace, tag)? {
            Presence::Live
        } else {
            Presence::Terminal
        })
    }

    fn health_inspected(
        &self,
        code: u16,
        row: &Value,
        namespace: &str,
        id: &str,
        tag: &str,
    ) -> Result<Health> {
        if code == 404 {
            // An uncorroborated 404 can be an eventually-consistent read;
            // hold the >= 60 s grace window unless terminal/unhealthy is confirmed.
            return Ok(Health::Unknown);
        }
        ensure!(code == 200 && self.resource.id(row)? == id, BAD_OWNER);
        ensure!(
            text(row, &self.resource.tag)? == tag && matches(row, &self.resource.require),
            BAD_OWNER
        );
        if let Some(path) = &self.resource.namespace {
            ensure!(text(row, path)? == namespace, BAD_OWNER);
        }
        let state = text(row, &self.resource.state)?;
        if self.resource.terminal.iter().any(|s| s == state) {
            return Ok(Health::Terminated);
        }
        if self.resource.unhealthy.iter().any(|s| s == state) {
            return Ok(Health::Unhealthy);
        }
        Ok(Health::Healthy)
    }
}

pub(super) fn detect_nearby_region_code() -> &'static str {
    if let Ok(tz) = std::env::var("TZ")
        && let Some(r) = region_from_tz_name(&tz)
    {
        return r;
    }
    #[cfg(unix)]
    if let Ok(target) = std::fs::read_link("/etc/localtime")
        && let Some(r) = region_from_tz_name(&target.to_string_lossy())
    {
        return r;
    }
    if let Some(hours) = local_utc_offset_hours() {
        return match hours {
            -11..=-2 => "US",
            -1..=4 => "EU",
            5..=9 => "AP",
            10..=14 => "OC",
            _ => "US",
        };
    }
    "EU"
}

#[cfg(unix)]
fn local_utc_offset_hours() -> Option<i32> {
    let now = OffsetDateTime::now_utc().unix_timestamp() as libc::time_t;
    let mut tm = std::mem::MaybeUninit::<libc::tm>::zeroed();
    // SAFETY: localtime_r writes into our stack-owned tm struct without mutating global state.
    let ptr = unsafe { libc::localtime_r(&now, tm.as_mut_ptr()) };
    if ptr.is_null() {
        return None;
    }
    let gmtoff = unsafe { (*ptr).tm_gmtoff };
    Some((gmtoff / 3600) as i32)
}

#[cfg(windows)]
fn local_utc_offset_hours() -> Option<i32> {
    #[repr(C)]
    struct TimeZoneInfo {
        bias: i32,
        _rest: [u8; 168],
    }
    unsafe extern "system" {
        fn GetTimeZoneInformation(info: *mut TimeZoneInfo) -> u32;
    }
    let mut info = TimeZoneInfo {
        bias: 0,
        _rest: [0; 168],
    };
    // SAFETY: info has the exact 172-byte layout of Win32 TIME_ZONE_INFORMATION.
    let rc = unsafe { GetTimeZoneInformation(&mut info) };
    if rc == u32::MAX {
        return None;
    }
    Some((-info.bias) / 60)
}

#[cfg(not(any(unix, windows)))]
fn local_utc_offset_hours() -> Option<i32> {
    None
}

fn region_from_tz_name(tz: &str) -> Option<&'static str> {
    let lower = tz.to_ascii_lowercase();
    if lower.contains("europe/") || lower.contains("atlantic/reykjavik") {
        Some("EU")
    } else if lower.contains("america/") || lower.contains("us/") || lower.contains("canada/") {
        Some("US")
    } else if lower.contains("asia/") {
        Some("AP")
    } else if lower.contains("australia/") || lower.contains("pacific/auckland") {
        Some("OC")
    } else {
        None
    }
}

/// Expand a region shorthand (`auto`, `EU`, `US`, `CA`, `AP`, `OC`) or comma-separated
/// explicit datacenter IDs (`EU-RO-1,EU-NL-1`) into an optional RunPod catalog
/// continental filter and a fallback ordered datacenter ID list.
pub(super) fn expand_region_preference(spec: &str) -> Result<(Option<&'static str>, Vec<String>)> {
    let trimmed = spec.trim();
    ensure!(!trimmed.is_empty() && trimmed.len() <= 256, "invalid cloud region");
    let effective = if trimmed.eq_ignore_ascii_case("auto") {
        detect_nearby_region_code()
    } else {
        trimmed
    };
    let upper = effective.to_ascii_uppercase();
    match upper.as_str() {
        "EU" | "EUR" | "EUROPE" => Ok((
            Some("EUROPE"),
            [
                "EU-RO-1", "EU-NL-1", "EU-CZ-1", "EU-SE-1", "EU-FR-1", "EUR-IS-1", "EUR-IS-2",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        )),
        "US" | "NA" | "NORTH_AMERICA" | "NORTH-AMERICA" => Ok((
            Some("NORTH_AMERICA"),
            [
                "US-TX-3", "US-TX-4", "US-KS-2", "US-GA-2", "US-IL-1", "US-CA-2", "US-DE-1",
                "US-NC-1", "US-WA-1",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        )),
        "CA" | "CANADA" => Ok((
            None,
            ["CA-MTL-1", "CA-MTL-2", "CA-MTL-3"]
                .into_iter()
                .map(String::from)
                .collect(),
        )),
        "AP" | "APAC" | "ASIA" => Ok((
            Some("ASIA"),
            ["AP-JP-1", "SEA-SG-1"]
                .into_iter()
                .map(String::from)
                .collect(),
        )),
        "OC" | "OCEANIA" | "AU" => Ok((
            Some("OCEANIA"),
            ["OC-AU-1"].into_iter().map(String::from).collect(),
        )),
        _ => {
            let mut ids = Vec::new();
            for part in trimmed.split(',') {
                ensure!(
                    !part.is_empty() && ids.len() < 16 && identifier(part) && !ids.iter().any(|x| x == part),
                    "invalid datacenter or region preference"
                );
                ids.push(part.to_owned());
            }
            ensure!(!ids.is_empty(), "invalid datacenter or region preference");
            Ok((None, ids))
        }
    }
}

impl Client<'_> {
    pub(super) fn resolve_data_centers(&self, preset: &Preset) -> Result<Vec<String>> {
        if self.adapter.create.body.data_centers.is_none() || preset.region.is_empty() {
            return Ok(Vec::new());
        }
        let (catalog_region, fallback) = expand_region_preference(&preset.region)?;
        let Some(region_enum) = catalog_region else {
            return Ok(fallback);
        };
        if self.adapter.origin == "https://api.runpod.io" {
            let path = format!(
                "/v2/catalog/datacenters?regions={region_enum}&include=GPU_AVAILABILITY"
            );
            if let Ok((200, response)) = self.send("GET", &path, None)
                && let Some(rows) = response.get("dataCenters").and_then(Value::as_array)
            {
                let mut ranked: Vec<(u8, String)> = Vec::new();
                for dc in rows {
                    let Some(id) = dc.get("id").and_then(Value::as_str).filter(|s| identifier(s))
                    else {
                        continue;
                    };
                    let Some(gpus) = dc.get("gpuAvailability").and_then(Value::as_array) else {
                        continue;
                    };
                    for g in gpus {
                        if g.get("id").and_then(Value::as_str) == Some(preset.gpu.as_str()) {
                            let rank = match g.get("availability").and_then(Value::as_str) {
                                Some("HIGH") => Some(0),
                                Some("MEDIUM") => Some(1),
                                Some("LOW") => Some(2),
                                _ => None,
                            };
                            if let Some(r) = rank
                                && !ranked.iter().any(|(_, existing)| existing == id)
                            {
                                ranked.push((r, id.to_owned()));
                            }
                        }
                    }
                }
                ranked.sort_by_key(|(r, _)| *r);
                let live: Vec<String> = ranked.into_iter().take(16).map(|(_, id)| id).collect();
                if !live.is_empty() {
                    return Ok(live);
                }
            }
        }
        Ok(fallback)
    }

    fn send(&self, method: &str, path: &str, body: Option<&Value>) -> Result<(u16, Value)> {
        // A response can echo credentials. Never reuse one as an ID in a URL.
        ensure!(!path.contains(self.key), BAD_PATH);
        http::request(
            &self.adapter.origin,
            &self.adapter.auth,
            self.key,
            method,
            path,
            body,
        )
    }

    pub(super) fn quote(&self, preset: &Preset, namespace: &str) -> Result<u64> {
        self.adapter.check_preset(preset, namespace)?;
        let quote = &self.adapter.quote;
        let path = route(
            &quote.path,
            &[
                ("{namespace}", namespace),
                ("{gpu}", &preset.gpu),
                ("{cloud}", &preset.cloud),
                ("{region}", &preset.region),
            ],
        )?;
        let (code, response) = self.send("GET", &path, None)?;
        ensure!(code == 200, "provider catalog unavailable");
        quote.rate(&response, preset)
    }

    pub(super) fn create(&self, launch: &Launch<'_>) -> Result<Creation> {
        self.adapter.check_preset(launch.preset, launch.namespace)?;
        let create = &self.adapter.create;
        let path = route(&create.path, &[("{namespace}", launch.namespace)])?;
        let now = OffsetDateTime::now_utc().unix_timestamp().try_into()?;
        let body = create.body.render(launch, now)?;
        let (code, row) = self.send("POST", &path, Some(&body))?;
        match code {
            200..=202 => {
                let (id, rate_micro) = self.adapter.created(&row, launch)?;
                Ok(Creation::Accepted {
                    id,
                    observed_live: create.echo.is_some(),
                    rate_micro,
                })
            }
            // Only an explicit refusal of this fresh POST is final. A
            // timeout (including HTTP 408) or malformed success is not.
            400 | 403 | 404 | 409 | 422 => Ok(Creation::Refused {
                code,
                detail: extract_refusal_detail(&row, &[self.key, launch.token]),
            }),
            429 | 503 => {
                let detail = extract_refusal_detail(&row, &[self.key, launch.token]);
                if is_transient_capacity_refusal(code, detail.as_deref()) {
                    Ok(Creation::Refused { code, detail })
                } else {
                    anyhow::bail!("provider did not confirm creation")
                }
            }
            _ => anyhow::bail!("provider did not confirm creation"),
        }
    }

    pub(super) fn list(&self, namespace: &str, tag: &str) -> Result<Vec<String>> {
        let path = route(
            &self.adapter.list.path,
            &[("{namespace}", namespace), ("{tag}", tag)],
        )?;
        let (code, response) = self.send("GET", &path, None)?;
        ensure!(code == 200, BAD_PAGE);
        self.adapter.discovered(&response, namespace, tag)
    }

    pub(super) fn status(&self, namespace: &str, id: &str, tag: &str) -> Result<Presence> {
        ensure!(identifier(id), BAD_OWNER);
        let path = route(
            &self.adapter.status,
            &[("{namespace}", namespace), ("{id}", id)],
        )?;
        let (code, response) = self.send("GET", &path, None)?;
        self.adapter.inspected(code, &response, namespace, id, tag)
    }

    /// Generic provider-agnostic health check using the declarative `status`
    /// endpoint. Never leaks credentials or panics: network/HTTP failures map
    /// cleanly to `Health::Unknown` so the farm holds the >= 60 s grace window.
    pub(super) fn health(&self, namespace: &str, id: &str, tag: &str) -> Health {
        if !identifier(id) {
            return Health::Unknown;
        }
        let Ok(path) = route(
            &self.adapter.status,
            &[("{namespace}", namespace), ("{id}", id)],
        ) else {
            return Health::Unknown;
        };
        let Ok((code, response)) = self.send("GET", &path, None) else {
            return Health::Unknown;
        };
        self.adapter
            .health_inspected(code, &response, namespace, id, tag)
            .unwrap_or(Health::Unknown)
    }

    pub(super) fn terminate(&self, namespace: &str, id: &str) -> Result<()> {
        ensure!(identifier(id), BAD_OWNER);
        let terminate = &self.adapter.terminate;
        let path = route(&terminate.path, &[("{namespace}", namespace), ("{id}", id)])?;
        let (code, _) = self.send(&terminate.method, &path, None)?;
        // E.g. a Shadeform instance cannot be deleted while "creating".
        // The controller keeps the obligation and retries from a fresh read.
        ensure!(
            matches!(code, 200..=299 | 404),
            "provider termination pending"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::Config;

    const RUN: &str = include_str!("providers/runpod.json");
    const SHADE: &str = include_str!("providers/shadeform.json");
    const JOBS: &str = include_str!("providers/huggingface.json");
    const GATEWAY: &str = include_str!("providers/custom.json");
    const TAG: &str = "ba-001122334455-0011223344556677";

    fn fixture(source: &str) -> (Adapter, Preset) {
        let config: Config = serde_json::from_str(source).unwrap();
        let name = match source {
            RUN => "rtx5090",
            GATEWAY => "render",
            _ => "l40s",
        };
        let preset = config.presets[name].clone();
        config.adapter.validate().unwrap();
        config.adapter.check_preset(&preset, "studio").unwrap();
        (config.adapter, preset)
    }

    fn launch(preset: &Preset) -> Launch<'_> {
        Launch {
            namespace: "studio",
            preset,
            data_centers: Vec::new(),
            image: "registry/worker@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            tag: TAG,
            token: "bkt1_synthetic",
            expires_at: 1_800_000_000,
            lifetime_s: 3600,
            budget_micro: 2_583_334,
        }
    }

    #[test]
    fn declarative_health_maps_live_unhealthy_terminal_and_missing_across_providers() {
        for (source, live_state, unhealthy_state, terminal_state, row_fn) in [
            (
                RUN,
                "RUNNING",
                "EXITED",
                "TERMINATED",
                (|st: &str| json!({"id":"pod1","name":TAG,"status":st})) as fn(&str) -> Value,
            ),
            (
                SHADE,
                "active",
                "error",
                "deleted",
                (|st: &str| json!({"id":"inst1","name":TAG,"status":st,"shade_cloud":true}))
                    as fn(&str) -> Value,
            ),
            (
                JOBS,
                "RUNNING",
                "FAILED",
                "COMPLETED",
                (|st: &str| {
                    json!({"id":"job1","labels":{"baku":TAG},"status":{"stage":st},"owner":{"name":"studio"}})
                }) as fn(&str) -> Value,
            ),
            (
                GATEWAY,
                "running",
                "unhealthy",
                "deleted",
                (|st: &str| json!({"id":"lease1","tag":TAG,"status":st})) as fn(&str) -> Value,
            ),
        ] {
            let (adapter, _) = fixture(source);
            let id = row_fn(live_state)["id"].as_str().unwrap().to_owned();
            assert_eq!(
                adapter
                    .health_inspected(200, &row_fn(live_state), "studio", &id, TAG)
                    .unwrap(),
                Health::Healthy
            );
            assert_eq!(
                adapter
                    .health_inspected(200, &row_fn(unhealthy_state), "studio", &id, TAG)
                    .unwrap(),
                Health::Unhealthy
            );
            assert_eq!(
                adapter
                    .health_inspected(200, &row_fn(terminal_state), "studio", &id, TAG)
                    .unwrap(),
                Health::Terminated
            );
            assert_eq!(
                adapter
                    .health_inspected(404, &json!({}), "studio", &id, TAG)
                    .unwrap(),
                Health::Unknown
            );
            // Wrong tag fails closed (owner identity mismatch).
            assert!(
                adapter
                    .health_inspected(200, &row_fn(live_state), "studio", &id, "wrong-tag")
                    .is_err()
            );
        }
    }

    #[test]
    fn paths_do_not_parse_untrusted_segments_or_evaluate_expressions() {
        assert_eq!(
            route("/gpu/{gpu}", &[("{gpu}", "NVIDIA RTX")]).unwrap(),
            "/gpu/NVIDIA%20RTX"
        );
        assert_eq!(
            route("/jobs?label=baku={tag}", &[("{tag}", TAG)]).unwrap(),
            format!("/jobs?label=baku%3D{TAG}")
        );
        for id in [
            "", ".", "..", "a/b", "%2e%2e", "?a=b", "x#f", "a&n=2", "x\\y", "{tag}",
        ] {
            assert!(route("/machines/{id}", &[("{id}", id)]).is_err());
        }
        for path in [
            "//host/pods",
            "https://host",
            "/{token}",
            "/pods/../x",
            "/jobs?x=1&x=2",
            "/{id}/cancel",
        ] {
            let (mut adapter, _) = fixture(GATEWAY);
            adapter.create.path = path.into();
            assert!(adapter.validate().is_err());
        }
    }

    #[test]
    fn bootstrap_is_single_use_data_and_expiry_is_mandatory() {
        for source in [RUN, SHADE, JOBS, GATEWAY] {
            let (a, p) = fixture(source);
            let l = launch(&p);
            let body = a.create.body.render(&l, l.expires_at - 3598).unwrap();
            assert_eq!(body.to_string().matches(l.token).count(), 1);
            assert_eq!(body.pointer(&a.create.body.tag).unwrap(), TAG);
            assert!(a.create.body.render(&l, l.expires_at).is_err());

            let mut spec = serde_json::to_value(&a).unwrap();
            spec["create"]["body"]
                .as_object_mut()
                .unwrap()
                .remove("expiry");
            assert!(serde_json::from_value::<Adapter>(spec).is_err());
            let mut tampered = a.clone();
            tampered.create.body.private_env = PrivateEnv::Map("/labels".into());
            assert!(tampered.validate().is_err());
            for path in [
                "/command",
                "/userData",
                "/config/cloud-init",
                "/hooks",
                "/BAKU_JOIN_TOKEN",
            ] {
                let mut tampered = a.clone();
                tampered
                    .create
                    .body
                    .constants
                    .insert(path.into(), json!("run"));
                assert!(tampered.validate().is_err());
            }
            let mut overlapping = a;
            overlapping.create.body.image = format!("{}/nested", overlapping.create.body.tag);
            assert!(overlapping.validate().is_err());
        }
    }

    #[test]
    fn queue_and_attempt_share_the_original_lease() {
        let (a, p) = fixture(JOBS);
        assert!(a.check_preset(&p, "").is_err());
        let l = launch(&p);
        for left in [6, 10, 119, 600, 3599] {
            let job = a.create.body.render(&l, l.expires_at - left).unwrap();
            let queue = job["schedulingTimeoutSeconds"].as_u64().unwrap();
            let runtime = job["timeoutSeconds"].as_u64().unwrap();
            assert!(queue >= 5 && runtime > 0 && queue + runtime <= left);
            assert_eq!(job["attempts"], 1);
        }
        assert!(a.create.body.render(&l, l.expires_at - 5).is_err());
    }

    #[test]
    fn hourly_rates_round_up_and_never_wrap() {
        assert_eq!(
            Unit::UsdPerHour.hourly(&json!(1.0000001)).unwrap(),
            1_000_001
        );
        assert_eq!(Unit::UsdPerHour.hourly(&json!(1e-9)).unwrap(), 1);
        assert_eq!(Unit::UsdPerHour.hourly(&json!(0.89)).unwrap(), 890_000);
        for price in [
            json!(0),
            json!(-1),
            json!(null),
            json!("0.01"),
            json!(u64::MAX),
        ] {
            assert!(Unit::UsdPerHour.hourly(&price).is_err());
            assert!(Unit::CentsPerHour.hourly(&price).is_err());
            assert!(Unit::MicroUsdPerMinute.hourly(&price).is_err());
        }
        let (a, mut p) = fixture(RUN);
        let mut rate =
            json!({"id":p.gpu,"memory":32,"secure":true,"price":{"secure":2.50,"community":0.5}});
        assert_eq!(a.quote.rate(&rate, &p).unwrap(), 2_500_000);
        rate["price"]["secure"] = json!(2.5000001);
        assert!(a.quote.rate(&rate, &p).is_err());
        p.cloud = "COMMUNITY".into();
        assert!(a.check_preset(&p, "").is_err());
        let (a, p) = fixture(GATEWAY);
        let mut rate = json!({"sku":"render","vram_gb":96,"hourly_micro_usd":1_550_000});
        assert_eq!(a.quote.rate(&rate, &p).unwrap(), 1_550_000);
        rate["sku"] = json!("render-lite");
        assert!(a.quote.rate(&rate, &p).is_err());
    }

    #[test]
    fn region_must_be_available_on_demand_and_the_sku_unambiguous() {
        let (a, p) = fixture(SHADE);
        let spot =
            json!({"region":p.region,"rental_type":"spot","available":true,"hourly_price":"0.10"});
        let on_demand = json!({"region":p.region,"rental_type":"on_demand","available":true});
        let mut item = json!({"cloud":p.cloud,"shade_instance_type":p.gpu,
            "num_gpus":1,"deployment_type":"vm","configuration":{"vram_per_gpu_in_gb":48},
            "hourly_price":135,"availability":[spot,on_demand]});
        let rate = |item: &Value| a.quote.rate(&json!({"instance_types":[item]}), &p);
        assert_eq!(rate(&item).unwrap(), 1_350_000);
        assert!(
            a.quote
                .rate(&json!({"instance_types":[item,item]}), &p)
                .is_err()
        );
        item["availability"] = json!([spot]);
        assert!(rate(&item).is_err());
        item["availability"] = json!([on_demand, on_demand]);
        assert!(rate(&item).is_err());
        item["availability"] = json!([on_demand]);
        item["availability"][0]["hourly_price"] = json!("1.75");
        assert!(rate(&item).is_err());
        item["availability"][0]["hourly_price"] = json!("1.35");
        assert_eq!(rate(&item).unwrap(), 1_350_000);
        for (path, value) in [
            ("/availability/0/region", json!("remote")),
            ("/availability/0/available", json!(false)),
            ("/cloud", json!("other")),
            ("/num_gpus", json!(2)),
            ("/hourly_price", json!(1.35)),
        ] {
            let mut bad = item.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(rate(&bad).is_err());
        }
    }

    #[test]
    fn job_units_namespace_and_terminal_identity_are_checked() {
        let (a, p) = fixture(JOBS);
        let mut catalog = json!([{"name":"l40sx1","accelerator":{"type":"gpu","quantity":"1","vram":"48 GB"},
            "unitLabel":"minute","unitCostMicroUSD":30000}]);
        assert_eq!(a.quote.rate(&catalog, &p).unwrap(), 1_800_000);
        catalog[0]["unitLabel"] = json!("second");
        assert!(a.quote.rate(&catalog, &p).is_err());

        let row = json!({"id":"job","labels":{"baku":TAG},"flavor":"l40sx1",
                         "owner":{"name":"studio"},"status":{"stage":"COMPLETED"}});
        assert_eq!(
            a.inspected(200, &row, "studio", "job", TAG).unwrap(),
            Presence::Terminal
        );
        assert!(a.inspected(200, &row, "studio", "another", TAG).is_err());
        assert!(a.inspected(200, &row, "other", "job", TAG).is_err());
        assert!(a.inspected(200, &row, "studio", "job", "ba-").is_err());
        assert!(
            a.inspected(409, &Value::Null, "studio", "job", TAG)
                .is_err()
        );
        assert_eq!(
            a.inspected(404, &Value::Null, "studio", "job", TAG)
                .unwrap(),
            Presence::Missing
        );
    }

    #[test]
    fn recovery_collects_every_exact_live_match_or_fails_closed() {
        let (a, p) = fixture(RUN);
        let mut pod = json!({"id":"pod","name":TAG,"status":"RUNNING",
            "gpu":{"id":p.gpu,"count":1},"cloud":"SECURE","cost":1.20});
        assert_eq!(
            a.created(&pod, &launch(&p)).unwrap(),
            ("pod".to_owned(), Some(1_200_000))
        );
        pod["cost"] = json!(9);
        assert!(a.created(&pod, &launch(&p)).is_err());
        let mut page = json!({"pods":[pod,
            {"id":"other","name":format!("{TAG}-suffix"),"status":"RUNNING"},
            {"id":"gone","name":TAG,"status":"TERMINATED"},
            {"id":"stopped","name":TAG,"status":"EXITED"}],
            "pagination":{"nextCursor":null,"hasNextPage":false}});
        assert_eq!(a.discovered(&page, "", TAG).unwrap(), ["pod", "stopped"]);
        page["pagination"]["nextCursor"] = json!("more");
        assert!(a.discovered(&page, "", TAG).is_err());
        page["pagination"]["nextCursor"] = Value::Null;
        page["pods"][1]["id"] = json!("pod");
        assert!(a.discovered(&page, "", TAG).is_err());
        let (a, _) = fixture(SHADE);
        let mut page = json!({"instances":[{"id":"vm","name":TAG,"shade_cloud":true,"status":"deleting"}],"total":2});
        assert!(a.discovered(&page, "", TAG).is_err());
        page["total"] = json!(1);
        assert_eq!(a.discovered(&page, "", TAG).unwrap(), ["vm"]);
        page["instances"][0]["shade_cloud"] = json!(false);
        assert!(a.discovered(&page, "", TAG).is_err());
    }

    #[test]
    fn shared_volume_pointers_validate_and_render_provider_agnostically() {
        let (a, mut p) = fixture(RUN);
        // Without volume configured, body omits volume fields and BAKU_SHARED_CACHE_DIR.
        let l = launch(&p);
        let plain = a.create.body.render(&l, l.expires_at - 600).unwrap();
        assert!(plain.pointer("/mounts").is_none());
        assert!(plain.pointer("/networkVolumeId").is_none());
        assert!(plain.pointer("/volumeMountPath").is_none());
        assert!(plain.pointer("/env/BAKU_SHARED_CACHE_DIR").is_none());

        // With valid volume_id + volume_mount, body emits nested array-of-objects
        // `mounts.network: [{ volumeId, path }]` (RunPod REST v2) and env var.
        p.volume_id = "vol_abc-123".into();
        p.volume_mount = "/workspace/baku-cas".into();
        a.check_preset(&p, "").unwrap();
        let l = launch(&p);
        let body = a.create.body.render(&l, l.expires_at - 600).unwrap();
        assert_eq!(
            body.pointer("/mounts"),
            Some(&json!({
                "network": [{
                    "volumeId": "vol_abc-123",
                    "path": "/workspace/baku-cas"
                }]
            }))
        );
        assert!(body.pointer("/networkVolumeId").is_none());
        assert!(body.pointer("/volumeMountPath").is_none());
        assert_eq!(
            body.pointer("/env/BAKU_SHARED_CACHE_DIR"),
            Some(&json!("/workspace/baku-cas"))
        );

        // Generic provider with list env and custom pointers also works.
        let (mut custom_a, mut custom_p) = fixture(SHADE);
        custom_a.create.body.volume_id = Some("/storage/vol_id".into());
        custom_a.create.body.volume_mount = Some("/storage/mount_path".into());
        custom_a.validate().unwrap();
        custom_p.volume_id = "efs-99".into();
        custom_p.volume_mount = "/mnt/shared-cas".into();
        custom_a.check_preset(&custom_p, "").unwrap();
        let cl = launch(&custom_p);
        let cbody = custom_a.create.body.render(&cl, cl.expires_at - 600).unwrap();
        assert_eq!(cbody.pointer("/storage/vol_id"), Some(&json!("efs-99")));
        assert_eq!(
            cbody.pointer("/storage/mount_path"),
            Some(&json!("/mnt/shared-cas"))
        );
        let envs = cbody
            .pointer("/launch_configuration/docker_configuration/envs")
            .and_then(Value::as_array)
            .unwrap();
        assert!(envs.iter().any(|e| {
            e["name"] == "BAKU_SHARED_CACHE_DIR" && e["value"] == "/mnt/shared-cas"
        }));

        // Security rejections: forbidden paths (incl. /opt/baku, /home/baku, /tmp),
        // bare generic roots, traversal, bad IDs, missing pointers, pointer collisions.
        for bad_mount in [
            "",
            "relative/path",
            "/",
            "/workspace",
            "/mnt",
            "/opt/baku",
            "/opt/baku/bin",
            "/opt/baku/lib",
            "/home/baku",
            "/home/baku/.config",
            "/tmp/cas",
            "/etc/cas",
            "/proc/self",
            "/app/lib",
            "/in/scene",
            "/out/frame",
            "/jobs/scratch",
            "/workspace/../etc",
            "/workspace//cas",
            "/workspace/cas/",
            "/workspace/cas;rm",
        ] {
            let mut bad = p.clone();
            bad.volume_mount = bad_mount.into();
            assert!(a.check_preset(&bad, "").is_err(), "accepted {bad_mount}");
        }
        // Fixed-mount provider (volume_id without volume_mount pointer) still requires
        // a valid volume_mount so BAKU_SHARED_CACHE_DIR is never silently dropped.
        let mut fixed_a = custom_a.clone();
        fixed_a.create.body.volume_mount = None;
        fixed_a.validate().unwrap();
        let mut fixed_bad = custom_p.clone();
        fixed_bad.volume_mount.clear();
        assert!(fixed_a.check_preset(&fixed_bad, "").is_err());
        fixed_a.check_preset(&custom_p, "").unwrap();
        for bad_id in ["", "../escape", "vol/sub", "vol with space"] {
            let mut bad = p.clone();
            bad.volume_id = bad_id.into();
            assert!(a.check_preset(&bad, "").is_err(), "accepted {bad_id}");
        }
        // Provider without volume_id pointer refuses preset volume_id.
        let (no_vol, mut no_vol_p) = fixture(GATEWAY);
        no_vol_p.volume_id = "vol-1".into();
        assert!(no_vol.check_preset(&no_vol_p, "").is_err());

        // Adapter with volume_mount but no volume_id is rejected.
        let mut bad_a = a.clone();
        bad_a.create.body.volume_id = None;
        assert!(bad_a.validate().is_err());

        // Adapter pointing volume_id at a forbidden segment is rejected.
        let mut bad_ptr = a.clone();
        bad_ptr.create.body.volume_id = Some("/cmd".into());
        assert!(bad_ptr.validate().is_err());

        // Non-volume constants still cannot inject mounts/volumes/volumeMounts.
        for injected in ["/mounts/extra", "/volumes/0/id", "/volumeMounts/0/path"] {
            let mut bad_const = custom_a.clone();
            bad_const
                .create
                .body
                .constants
                .insert(injected.into(), json!("x"));
            assert!(bad_const.validate().is_err(), "accepted {injected}");
        }

        // Generic nested array-of-objects provider with conditional volume_constants
        // omits the entire container when no volume is configured.
        let (mut k8s_a, mut k8s_p) = fixture(SHADE);
        k8s_a.create.body.volume_id = Some("/spec/volumes/0/claimName".into());
        k8s_a.create.body.volume_mount = Some("/spec/volumeMounts/0/mountPath".into());
        k8s_a
            .create
            .body
            .volume_constants
            .insert("/spec/volumeMounts/0/readOnly".into(), json!(false));
        k8s_a
            .create
            .body
            .volume_constants
            .insert("/spec/volumes/0/kind".into(), json!("nfs"));
        k8s_a.validate().unwrap();
        let k8s_plain = k8s_a
            .create
            .body
            .render(&launch(&k8s_p), 1_800_000_000 - 600)
            .unwrap();
        assert!(k8s_plain.pointer("/spec").is_none());
        k8s_p.volume_id = "pvc-42".into();
        k8s_p.volume_mount = "/shared/cas".into();
        k8s_a.check_preset(&k8s_p, "").unwrap();
        let k8s_body = k8s_a
            .create
            .body
            .render(&launch(&k8s_p), 1_800_000_000 - 600)
            .unwrap();
        assert_eq!(
            k8s_body.pointer("/spec"),
            Some(&json!({
                "volumes": [{ "claimName": "pvc-42", "kind": "nfs" }],
                "volumeMounts": [{ "mountPath": "/shared/cas", "readOnly": false }]
            }))
        );

        // Sparse array indices, leading-zero indices, root arrays, and mixed
        // object/array siblings at the same parent are all rejected.
        let mut sparse = a.clone();
        sparse.create.body.volume_id = Some("/mounts/network/1/volumeId".into());
        sparse.create.body.volume_mount = Some("/mounts/network/1/path".into());
        assert!(sparse.validate().is_err());

        let mut leading_zero = a.clone();
        leading_zero.create.body.volume_id = Some("/mounts/network/00/volumeId".into());
        leading_zero.create.body.volume_mount = Some("/mounts/network/00/path".into());
        assert!(leading_zero.validate().is_err());

        let mut mixed = a.clone();
        mixed.create.body.volume_id = Some("/mounts/network/0/volumeId".into());
        mixed.create.body.volume_mount = Some("/mounts/network/path".into());
        assert!(mixed.validate().is_err());

        let mut root_arr = a.clone();
        root_arr.create.body.volume_id = Some("/0/volumeId".into());
        root_arr.create.body.volume_mount = None;
        assert!(root_arr.validate().is_err());

        let mut orphan_vc = custom_a.clone();
        orphan_vc.create.body.volume_id = None;
        orphan_vc.create.body.volume_mount = None;
        orphan_vc
            .create
            .body
            .volume_constants
            .insert("/volumes/0/kind".into(), json!("nfs"));
        assert!(orphan_vc.validate().is_err());
    }

    #[test]
    fn runpod_region_preferences_render_datacenter_ids_and_omit_when_unset() {
        let (a, mut p) = fixture(RUN);
        let plain = a.create.body.render(&launch(&p), 1_800_000_000 - 600).unwrap();
        assert!(plain.pointer("/dataCenterIds").is_none());

        p.region = "EU".into();
        a.check_preset(&p, "").unwrap();
        let (cat, eu_dcs) = expand_region_preference(&p.region).unwrap();
        assert_eq!(cat, Some("EUROPE"));
        assert!(eu_dcs.iter().any(|d| d == "EU-RO-1"));

        let mut l = launch(&p);
        l.data_centers = eu_dcs.clone();
        let eu_body = a.create.body.render(&l, l.expires_at - 600).unwrap();
        assert_eq!(eu_body.pointer("/dataCenterIds"), Some(&json!(eu_dcs)));

        for valid in ["US", "CA", "AP", "OC", "auto", "EU-RO-1", "EU-RO-1,EU-NL-1"] {
            p.region = valid.into();
            a.check_preset(&p, "").unwrap();
            let (_, dcs) = expand_region_preference(valid).unwrap();
            assert!(!dcs.is_empty());
        }

        for bad in ["EU-RO-1,EU-RO-1", "EU-RO-1,", ",EU-RO-1", "EU/RO", "EU;rm"] {
            p.region = bad.into();
            assert!(a.check_preset(&p, "").is_err(), "accepted {bad}");
        }
    }

    #[test]
    fn refusal_detail_extracts_bounds_and_redacts_secrets() {
        let row = json!({
            "error": "There are no available machines\nfor\tRTX 4090",
            "detail": "EU-RO-1 supply exhausted",
            "message": "EU-RO-1 supply exhausted",
            "env": {"BAKU_JOIN_TOKEN": "bkt1_ignored"}
        });
        assert_eq!(
            extract_refusal_detail(&row, &["my-api-key", "bkt1_tok"]).as_deref(),
            Some("EU-RO-1 supply exhausted — There are no available machines for RTX 4090")
        );

        let nested = json!({"error": {"message": "authorization failed for api_key my-api-key: quota exceeded"}});
        let msg = extract_refusal_detail(&nested, &["my-api-key", "bkt1_tok"]).unwrap();
        assert_eq!(
            msg,
            "authorization failed for api_key [redacted]: quota exceeded"
        );

        let invite = json!({"detail": "rejected token bkt1_tok in secret env; check image tag"});
        let msg = extract_refusal_detail(&invite, &["my-api-key", "bkt1_tok"]).unwrap();
        assert_eq!(
            msg,
            "rejected token [redacted] in secret env; check image tag"
        );

        let long = json!({"message": "x".repeat(1000)});
        let msg = extract_refusal_detail(&long, &[]).unwrap();
        assert_eq!(msg.chars().count(), MAX_REFUSAL_DETAIL_CHARS);

        assert_eq!(extract_refusal_detail(&Value::Null, &[]), None);
        assert_eq!(extract_refusal_detail(&json!({"other": "ignored"}), &[]), None);
    }

    #[test]
    fn transient_capacity_refusal_matches_supply_and_excludes_billing() {
        for msg in [
            "This machine does not have the resources to deploy your pod. Please try a different machine",
            "There are no longer any instances available with the requested specifications",
            "THIS MACHINE DOES NOT HAVE THE RESOURCES TO DEPLOY YOUR POD",
            "Please try a different machine",
            "There are no available machines in EU-RO-1",
            "insufficient GPU supply for request",
            "requested GPU is not available",
            "no instances currently available",
            "out of stock in selected region",
            "not enough free GPU capacity",
        ] {
            for code in [400, 429, 503] {
                assert!(
                    is_transient_capacity_refusal(code, Some(msg)),
                    "expected transient: ({code}, {msg})"
                );
            }
        }
        assert!(is_transient_capacity_refusal(
            400,
            Some("selected host unavailable")
        ));
        for (code, msg) in [
            (400, None),
            (400, Some("invalid image digest")),
            (400, Some("invalid gpuTypeId: NVIDIA_FAKE_9000")),
            (400, Some("unauthorized")),
            (400, Some("insufficient funds to launch pod")),
            (400, Some("insufficient account balance")),
            (400, Some("insufficient credits")),
            (401, Some("unauthorized")),
            (401, Some("no available machines")),
            (403, Some("no available machines")),
            (422, Some("not available")),
            (429, None),
            (429, Some("rate limit exceeded")),
            (503, None),
            (503, Some("Service Unavailable")),
            (503, Some("upstream temporarily unavailable")),
        ] {
            assert!(
                !is_transient_capacity_refusal(code, msg),
                "expected non-transient: ({code}, {msg:?})"
            );
        }
    }

    #[test]
    fn unbounded_lifetime_omits_provider_expiry_across_all_providers() {
        for (source, expiry_pointers) in [
            (RUN, &["/stopAt"][..]),
            (SHADE, &["/auto_delete/date_threshold"][..]),
            (JOBS, &["/timeoutSeconds", "/schedulingTimeoutSeconds"][..]),
            (GATEWAY, &["/expires_at"][..]),
        ] {
            let cfg: super::super::Config = serde_json::from_str(source).unwrap();
            assert_eq!(
                cfg.limits.max_lifetime_s, 0,
                "builtin provider must default to unbounded max_lifetime_s = 0"
            );
            let (a, p) = fixture(source);
            let mut l = launch(&p);
            l.lifetime_s = 0;
            l.expires_at = 0;
            let body = a.create.body.render(&l, 1_800_000_000).unwrap();
            for ptr in expiry_pointers {
                assert!(
                    body.pointer(ptr).is_none(),
                    "unbounded launch must omit {ptr}, got {body}"
                );
            }
            if source == JOBS {
                assert_eq!(body.pointer("/attempts"), Some(&json!(1)));
            }
            if source == SHADE {
                assert!(body.pointer("/auto_delete/spend_threshold").is_some());
            }
            if source == GATEWAY {
                assert!(body.pointer("/budget_micro_usd").is_some());
            }
            // Reject inconsistent unbounded launch with non-zero expires_at.
            l.expires_at = 1_800_003_600;
            assert!(a.create.body.render(&l, 1_800_000_000).is_err());

            // Explicit finite lifetime > 86_400 s (e.g. 48 h) is also accepted.
            l.lifetime_s = 172_800;
            l.expires_at = 1_800_172_800;
            let long_body = a.create.body.render(&l, 1_800_000_000).unwrap();
            for ptr in expiry_pointers {
                assert!(
                    long_body.pointer(ptr).is_some(),
                    "explicit finite lifetime must populate {ptr}"
                );
            }
        }
    }
}
