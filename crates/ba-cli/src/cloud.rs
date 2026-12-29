//! Local-only capacity management. Provider options never enter a render request or the
//! MCP schema. Only the broker can turn live invitations into an operation permit.
mod adapter;
#[cfg(feature = "test-hooks")]
pub use adapter::render_create_body_for_test;
mod ext;
mod http;
mod pool;
mod registry;

#[cfg(feature = "test-hooks")]
pub mod testing {
    pub use super::adapter::{Health, Presence};
    pub use super::pool::{BrokerOps, ProviderOps, reconcile_with};
}

use crate::{client, error::CliError, output, params, session};
use adapter::Adapter;
use anyhow::{Context, Result, bail, ensure};
use ba_cli::args::Globals;
use ba_supervisor::farm::cloud as billing;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::OnceLock};

const HELP: &str = "\
ba farm provider list [--remote] | show NAME | set-image NAME IMAGE | rm NAME
ba farm provider preset NAME PRESET [FILE] [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--volume-id ID --volume-mount PATH]
ba farm provider add NAME (--builtin runpod|shadeform|huggingface | --file FILE --origin HTTPS_ORIGIN)
  --api-key-env BAKU_NAME_API_KEY --image REPO/IMAGE(:TAG|@sha256:DIGEST)
  [--funding-project PROJECT] [--funding-cap-usd USD] [--namespace NAME]
  [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--volume-id ID --volume-mount PATH]
  [--max-instances N --max-usd-per-hour USD --max-total-usd USD --idle-shutdown-s S --max-lifetime-s S]
ba farm ext add ID --source PATH|URL [--target TRIPLE|source] [--sha256 HEX] [--blake3 HEX]
ba farm ext list
ba farm ext rm ID [--target TRIPLE|source]
  URL sources (.baext, .tar, .tar.gz, .tar.zst, .git) are fetched directly by one worker pod
  per target triple (0 bytes through Home), verified against optional #sha256=/--sha256 or
  #blake3=/--blake3 (64 hex chars), compiled natively with Blood on the pod when source-only,
  and fanned out pod-to-pod via P2P to sibling pods.
ba farm up --provider NAME [--preset P1,P2,...] --count N [--image IMAGE] [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--ext-source ID=PATH|URL] [--require-extensions] [--keep-warm 10m] [--max-usd USD] [--dry-run]
ba farm status|reconcile|down --provider NAME
ba run <script|dir|-> --provider NAME [--preset P1,P2,...] [--count N] --cloud-only [--session S] [--frame_start A --frame_end B --out_dir DIR | --render FILE] [--pull-scene FILE.blend] [--ext-source ID=PATH|URL] [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--keep-warm 10m] [--max-usd USD] [-- k=v ...]
ba render.sequence --provider NAME [--preset P1,P2,...] --count N [--cloud-image IMAGE] [--cloud-only] [--force-cloud] [--cloud-region REGION] [--cloud-volume ID[:MOUNT]] [--ext-source ID=PATH|URL] [--require-extensions | --bake-actors] [--keep-warm 10m] [--max-usd USD] [--dry-run] --out_dir DIR
ba render.frame --provider NAME [--preset P1,P2,...] [--count 1] --cloud-only --frame N --path FILE

Extensions (`ba run --cloud-only --ext-source <ID>=<URL|PATH>`, repeatable; also `ba farm up` / `ba render.sequence`):
  Supports <ID>@<TARGET>=..., #sha256=<64hex>, #blake3=<64hex>, .baext, .tar.zst, .tar.gz,
  .tar, .git, and $BAKU_EXT_REGISTRY_URL for automatic resolution. URL extensions are
  fetched directly by one worker pod per target triple (0 bytes through Home), compiled
  natively on-pod via Blood when source-only, and fanned out P2P to sibling pods.
  Local --ext-source directories and shared project assets in `ba run --cloud-only` are
  chunked on file boundaries and uploaded at most once from Home; subsequent or parallel
  shots on other pods (including separate --session s1 / --session s2 sharing the default
  BAKU_RUNTIME_DIR Home broker) pull cached BLAKE3 chunks pod-to-pod via P2P. Keep
  BAKU_RUNTIME_DIR shared (the default) across sessions so they share the singleton Home
  broker, remote extension cache, and pod-to-pod CAS pool.
Set relay:true in farm-policy.json. Re-running provider add updates NAME in place.
";

static KEYS: OnceLock<BTreeMap<String, String>> = OnceLock::new();

fn key_name(s: &str) -> bool {
    s.starts_with("BAKU_")
        && s.ends_with("_API_KEY")
        && (14..=96).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// Called before CLI dispatch, including commands which only spawn a session or extension.
/// The reaper is the sole child explicitly given one of these variables.
pub(super) fn capture_keys() {
    let mut keys = BTreeMap::new();
    for (name, value) in std::env::vars_os() {
        let Some(name) = name.to_str() else { continue };
        if key_name(name) {
            // SAFETY: first operation of main, before spawning threads or reading config.
            unsafe { std::env::remove_var(name) };
            if let Ok(value) = value.into_string() {
                keys.insert(name.to_owned(), value);
            }
        }
    }
    let _ = KEYS.set(keys);
}

/// Pass captured `BAKU_*_API_KEY` variables to a local `Role::Home` broker
/// launch (`worker host` / `invite`) so Home can broker paired LAN-peer cloud
/// renders. Never call this for worker, ephemeral, or render-child processes.
pub(crate) fn apply_captured_keys(cmd: &mut std::process::Command) {
    if let Some(keys) = KEYS.get() {
        for (k, v) in keys {
            cmd.env(k, v);
        }
    }
}

fn key(name: &str) -> Result<&'static str> {
    KEYS.get()
        .and_then(|k| k.get(name))
        .map(String::as_str)
        .filter(|s| (1..=4096).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_graphic()))
        .context("set the registered BAKU_*_API_KEY environment variable")
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    version: u8,
    adapter: Adapter,
    presets: BTreeMap<String, Preset>,
    /// Optional provider-level default GPU preset fallback order used when
    /// `--preset` is omitted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    default_presets: Vec<String>,
    limits: Limits,
    #[serde(default)]
    namespace: String,
    #[serde(default)]
    api_key_env: String,
    #[serde(default)]
    image: String,
    #[serde(default)]
    funding_cap_usd: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Preset {
    gpu: String,
    vram_gb: u32,
    disk_gb: u32,
    #[serde(default)]
    region: String,
    #[serde(default)]
    cloud: String,
    max_usd_per_hour: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    volume_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    volume_mount: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Limits {
    max_instances: u32,
    max_usd_per_hour: String,
    max_total_usd: String,
    idle_shutdown_s: u64,
    max_lifetime_s: u64,
}

struct Launch<'a> {
    namespace: &'a str,
    preset: &'a Preset,
    data_centers: Vec<String>,
    image: &'a str,
    tag: &'a str,
    token: &'a str,
    expires_at: u64,
    lifetime_s: u64,
    budget_micro: u64,
}

/// Parse and normalize an ordered comma-separated preset list (e.g.
/// `"rtx5090,rtx4090,l40s"`), preserving exact user order and deduplicating.
pub(super) fn parse_preset_list(spec: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let name = part.trim();
        ensure!(
            !name.is_empty(),
            "empty preset entry in --preset '{spec}'"
        );
        if !out.iter().any(|existing: &String| existing == name) {
            out.push(name.to_owned());
        }
    }
    ensure!(!out.is_empty(), "missing --preset; see ba farm --help");
    Ok(out)
}

fn normalize_preset_list(spec: &str) -> Result<String> {
    Ok(parse_preset_list(spec)?.join(","))
}

fn parse_cloud_volume(spec: &str) -> Result<(String, String)> {
    let (id, mount) = match spec.split_once(':') {
        Some((id, mount)) => (id, mount),
        None => (spec, "/runpod-volume"),
    };
    ensure!(!id.is_empty() && !mount.is_empty(), "expected --cloud-volume ID[:/mount/path]");
    Ok((id.to_owned(), mount.to_owned()))
}

fn estimate_uplink_bps(runtime_root: &std::path::Path) -> u64 {
    if let Ok(raw) = std::env::var("BAKU_CLOUD_UPLINK_MBPS")
        && let Ok(mbps) = raw.trim().parse::<f64>()
        && mbps.is_finite()
        && mbps >= 0.1
    {
        return ((mbps * 125_000.0) as u64).max(50_000);
    }
    if let Some(snap) = ba_supervisor::farm::snapshot(runtime_root, true)
        && let Some(workers) = snap["workers"].as_array()
    {
        let max_tx = workers
            .iter()
            .filter(|w| w["id"] != "home")
            .filter_map(|w| w["tx_bps"].as_u64())
            .max()
            .unwrap_or(0);
        if max_tx >= 128 << 10 {
            return max_tx;
        }
    }
    // Conservative residential uplink default: 4 MiB/s (~33.5 Mbps).
    4 << 20
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn micro(s: &str) -> Result<u64> {
    let (whole, fraction) = s.split_once('.').unwrap_or((s, ""));
    ensure!(
        whole.len() <= 9
            && !whole.is_empty()
            && fraction.len() <= 6
            && !s.ends_with('.')
            && whole
                .bytes()
                .chain(fraction.bytes())
                .all(|c| c.is_ascii_digit()),
        "expected decimal USD with at most six fractional digits"
    );
    let n = whole.parse::<u64>()? * 1_000_000 + format!("{fraction:0<6}").parse::<u64>()?;
    ensure!(n != 0, "USD amount must be positive");
    Ok(n)
}

fn duration(s: &str) -> Result<u64> {
    let (n, scale) = match s.as_bytes().last() {
        Some(b's') => (&s[..s.len() - 1], 1),
        Some(b'm') => (&s[..s.len() - 1], 60),
        Some(b'h') => (&s[..s.len() - 1], 3600),
        _ => (s, 1),
    };
    n.parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(scale))
        .context("expected duration, e.g. 30s, 10m or 1h")
}

#[derive(Default)]
struct Flags {
    map: BTreeMap<String, String>,
    ext_sources: Vec<String>,
}

impl Flags {
    fn split(args: &[String], render: bool) -> Result<(Self, Vec<String>)> {
        Self::split_with(args, render, render)
    }

    fn split_with(
        args: &[String],
        render: bool,
        json_value: bool,
    ) -> Result<(Self, Vec<String>)> {
        let mut flags = Self::default();
        let mut rest = Vec::new();
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            if render && arg == "--json" {
                rest.push(arg.clone());
                if json_value {
                    rest.push(iter.next().context("missing JSON argument")?.clone());
                }
                continue;
            }
            if render && arg == "--" {
                rest.push(arg.clone());
                rest.extend(iter.cloned());
                break;
            }
            let (name, inline) = arg
                .split_once('=')
                .map_or((arg.as_str(), None), |(n, v)| (n, Some(v)));
            if render
                && !matches!(
                    name,
                    "--provider"
                        | "--preset"
                        | "--count"
                        | "--keep-warm"
                        | "--max-usd"
                        | "--dry-run"
                        | "--invite"
                        | "--cloud-image"
                        | "--cloud-only"
                        | "--force-cloud"
                        | "--cloud-region"
                        | "--region"
                        | "--cloud-volume"
                        | "--volume-id"
                        | "--volume-mount"
                )
            {
                rest.push(arg.clone());
                continue;
            }
            ensure!(name.starts_with("--"), "expected a farm flag");
            let value = if matches!(
                name,
                "--dry-run" | "--sandbox-ready" | "--cloud-only" | "--force-cloud" | "--require-extensions"
            ) {
                ensure!(inline.is_none(), "unexpected value on boolean flag");
                "true"
            } else {
                inline
                    .or_else(|| iter.next().map(String::as_str))
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .context("missing farm flag value")?
            };
            if name == "--ext-source" {
                flags.ext_sources.push(value.to_owned());
            } else {
                ensure!(
                    flags.map.insert(name.to_owned(), value.to_owned()).is_none(),
                    "duplicate farm flag"
                );
            }
        }
        Ok((flags, rest))
    }
    fn take(&mut self, name: &str) -> Option<String> {
        self.map.remove(name)
    }
    fn need(&mut self, name: &str) -> Result<String> {
        self.take(name)
            .with_context(|| format!("missing {name}; see ba farm --help"))
    }
    fn finish(self) -> Result<()> {
        ensure!(
            self.map.is_empty() && self.ext_sources.is_empty(),
            "unknown or misplaced farm flag; see ba farm --help"
        );
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct Selection {
    provider: String,
    preset: String,
    count: u32,
    image: Option<String>,
    keep: Option<u64>,
    cap: Option<u64>,
    dry: bool,
    region: Option<String>,
    volume_id: Option<String>,
    volume_mount: Option<String>,
}

impl Selection {
    fn parse(mut f: Flags) -> Result<Self> {
        let image_a = f.take("--image");
        let image_b = f.take("--cloud-image");
        ensure!(
            !(image_a.is_some() && image_b.is_some()),
            "specify at most one of --image or --cloud-image"
        );
        let image = image_a.or(image_b);
        if let Some(img) = &image {
            ensure!(registry::valid_image(img), "{}", registry::BAD_IMAGE);
        }
        let region_a = f.take("--cloud-region");
        let region_b = f.take("--region");
        ensure!(
            !(region_a.is_some() && region_b.is_some()),
            "specify at most one of --cloud-region or --region"
        );
        let region = region_a.or(region_b);
        let cloud_vol = f.take("--cloud-volume");
        let mut volume_id = f.take("--volume-id");
        let mut volume_mount = f.take("--volume-mount");
        if let Some(spec) = cloud_vol {
            ensure!(
                volume_id.is_none() && volume_mount.is_none(),
                "do not combine --cloud-volume with --volume-id/--volume-mount"
            );
            let (id, mount) = parse_cloud_volume(&spec)?;
            volume_id = Some(id);
            volume_mount = Some(mount);
        }
        let provider = f.need("--provider")?;
        let preset = match f.take("--preset") {
            Some(raw) => normalize_preset_list(&raw)?,
            None => String::new(),
        };
        let result = Self {
            provider,
            preset,
            count: f.need("--count")?.parse().context("invalid count")?,
            image,
            keep: f.take("--keep-warm").as_deref().map(duration).transpose()?,
            cap: f.take("--max-usd").as_deref().map(micro).transpose()?,
            dry: f.take("--dry-run").is_some(),
            region,
            volume_id,
            volume_mount,
        };
        f.finish()?;
        ensure!(
            (1..=ba_protocol::farm::MAX_PEERS as u32).contains(&result.count),
            "expected 1 to {} machines",
            ba_protocol::farm::MAX_PEERS
        );
        Ok(result)
    }
}

pub(super) fn selected(args: &[String]) -> bool {
    args.iter().any(|a| {
        matches!(
            a.split('=').next(),
            Some(
                "--provider"
                    | "--invite"
                    | "--cloud-image"
                    | "--cloud-only"
                    | "--force-cloud"
                    | "--cloud-region"
                    | "--cloud-volume"
            )
        )
    })
}

fn local(g: &Globals) -> Result<()> {
    ensure!(
        g.socket.is_none()
            && g.token.is_none()
            && g.request_key.is_none()
            && std::env::var_os("BAKU_SOCKET").is_none(),
        "cloud operations require a named local session"
    );
    ba_supervisor::validate_session_id(&g.session_name())?;
    Ok(())
}

fn farm(g: &Globals, args: &[String]) -> Result<Option<Value>> {
    local(g)?;
    match args {
        [] => {
            output::print_text(HELP);
            Ok(None)
        }
        [verb, ..] if matches!(verb.as_str(), "-h" | "--help") => {
            output::print_text(HELP);
            Ok(None)
        }
        [verb, rest @ ..] if verb == "provider" => registry::manage(g, rest).map(Some),
        [verb, rest @ ..] if verb == "ext" => {
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                output::print_text(ext::HELP);
                Ok(None)
            } else {
                ext::manage(rest).map(Some)
            }
        }
        [verb, rest @ ..] => {
            let (mut f, _) = Flags::split(rest, false)?;
            if verb == "__lease" {
                let selection = Selection::parse(f)?;
                return pool::hold_lease(g, &selection).map(|()| None);
            }
            if verb == "up" {
                let _require_exts = f.take("--require-extensions").is_some();
                let ext_specs = std::mem::take(&mut f.ext_sources);
                let selection = Selection::parse(f)?;
                if !ext_specs.is_empty() {
                    ext::register_inline(&ext_specs)?;
                }
                if selection.dry {
                    return pool::estimate(g, &selection).map(Some);
                }
                return pool::acquire(g, &selection, false).map(|lease| Some(lease.summary()));
            }
            let name = f.need("--provider")?;
            f.finish()?;
            match verb.as_str() {
                "status" | "reconcile" | "down" => pool::control(g, &name, verb).map(Some),
                "__reap" => pool::watch(g, &name).map(|()| None),
                _ => bail!("unknown farm operation; see ba farm --help"),
            }
        }
    }
}

fn fail(g: &Globals, err: impl std::fmt::Display) -> i32 {
    let error = CliError::validation(err.to_string());
    output::print_error(&error, g.pretty);
    error.exit
}

pub(super) fn run(g: &Globals, args: &[String]) -> i32 {
    match farm(g, args) {
        Ok(Some(value)) => {
            output::print_json(&value, g.pretty);
            0
        }
        Ok(None) => 0,
        Err(e) => fail(g, e),
    }
}

/// Complete parameter validation and wake a parked logical session before reserving GPUs.
/// This path intentionally cannot retry a render with a consumed operation permit.
pub(super) fn sequence(g: &Globals, args: &[String]) -> i32 {
    match render(g, "render.sequence", args) {
        Ok(code) => code,
        Err(e) => fail(g, e),
    }
}

pub(super) fn frame(g: &Globals, args: &[String]) -> i32 {
    match render(g, "render.frame", args) {
        Ok(code) => code,
        Err(e) => fail(g, e),
    }
}

fn render(g: &Globals, cmd: &str, args: &[String]) -> Result<i32> {
    local(g)?;
    if args.iter().any(|a| a == "--help" || a == "-h") {
        output::print_text(HELP);
        return Ok(0);
    }
    let (mut flags, tokens) = Flags::split(args, true)?;
    let cloud_only = flags.take("--cloud-only").is_some();
    let force_cloud = flags.take("--force-cloud").is_some();
    let manual = flags.take("--invite");
    let selection = if manual.is_some() {
        flags.finish()?;
        None
    } else {
        if !flags.map.contains_key("--provider") && cloud_only {
            bail!("--cloud-only requires --provider NAME (or --invite ID); refusing to render locally on Home");
        }
        // Reuse pinned remote-session preset/volume when omitted on step 2.
        if let Some(info) = query_remote_scene_info(g)
            && flags.map.get("--provider").map(String::as_str) == Some(info.provider.as_str())
        {
            if !flags.map.contains_key("--preset") && !info.preset.is_empty() {
                flags.map.insert("--preset".to_owned(), info.preset);
            }
            if !flags.map.contains_key("--cloud-volume")
                && !flags.map.contains_key("--volume-id")
                && !info.volume_id.is_empty()
            {
                flags.map.insert("--cloud-volume".to_owned(), info.volume_id);
            }
        }
        if cmd == "render.frame" && !flags.map.contains_key("--count") {
            flags.map.insert("--count".to_owned(), "1".to_owned());
        }
        Some(Selection::parse(flags)?)
    };
    let spec = ba_spec::SpecRegistry::find_command(cmd)
        .with_context(|| format!("{cmd} unavailable"))?;
    let mut params = match params::coerce_params(&spec, &tokens) {
        Ok(params) => params,
        Err(error) => {
            output::print_error(&error, g.pretty);
            return Ok(error.exit);
        }
    };
    // Validate the same effective flags the daemon sees. `--json` may
    // contain values the registry coerces (e.g. background: "true").
    ba_spec::coerce_params(&mut params, &spec.params_schema);
    if cmd == "render.frame"
        && let Some(obj) = params.as_object_mut()
    {
        obj.insert("farm".to_owned(), Value::Bool(true));
    }
    ensure!(
        params.get("worker").is_none()
            && !params["background"].as_bool().unwrap_or(false)
            && (cloud_only || params["farm_calibration"] != "off"),
        "cloud renders require automatic worker selection, calibration (unless --cloud-only) and foreground execution"
    );
    if cloud_only && params["farm_calibration"] == "strict" {
        let worker_count = selection
            .as_ref()
            .map(|s| s.count as usize)
            .unwrap_or_else(|| manual.as_deref().map_or(0, |m| m.split(',').count()));
        ensure!(
            worker_count >= 2,
            "strict calibration with --cloud-only requires at least 2 cloud workers for cross-checking"
        );
    }
    // When `--provider NAME` is not configured locally on a paired LAN worker,
    // forward the render through paired Home's cloud broker with zero local
    // secrets or duplicated provider config.
    let remote_provider = if let Some(s) = &selection
        && !registry::is_installed(&s.provider)
        && registry::is_worker_role()
    {
        let cat = pool::remote_catalog(g)?;
        let home_hex: String = cat.home_id.iter().map(|b| format!("{b:02x}")).collect();
        let summary = cat
            .providers
            .into_iter()
            .find(|p| p.name == s.provider)
            .with_context(|| {
                format!(
                    "provider '{}' is not configured locally or on paired Home {home_hex}; see ba farm provider list",
                    s.provider
                )
            })?;
        let preset = resolve_remote_presets(&summary, &s.preset)?
            .into_iter()
            .next()
            .context("paired Home provider has no presets")?;
        if params["farm_calibration"] == "strict" {
            ensure!(
                s.count >= 2,
                "strict calibration on a forwarded cloud render requires at least 2 cloud workers for cross-checking"
            );
        }
        Some((home_hex, summary, preset))
    } else {
        None
    };
    let effective_cloud_only = cloud_only || remote_provider.is_some();
    if let Some(s) = &selection
        && s.dry
    {
        if let Some((home_hex, summary, preset)) = &remote_provider {
            output::print_json(&estimate_remote(home_hex, summary, preset, s)?, g.pretty);
        } else {
            output::print_json(&pool::estimate(g, s)?, g.pretty);
        }
        return Ok(0);
    }
    if let Some((home_hex, summary, _)) = &remote_provider {
        ensure!(
            summary.ready,
            "paired Home {home_hex} cloud provider '{}' has no API key loaded in the Home broker; start or restart Home's broker with its configured BAKU_*_API_KEY set",
            summary.name
        );
    }
    if std::env::var_os("BAKU_NO_AUTO_BAKE").is_some_and(|v| v == "1") {
        params["auto_bake"] = false.into();
    }
    let resolved = (|| {
        session::logical_dispatch(g, "session.info", &json!({}))?;
        crate::native::handoff_to_daemon_if_native(
            g,
            &format!("{cmd} on cloud farm requires ba-daemon"),
        )?;
        let s = session::resolve_for_call(g, session::Start::for_command(cmd, g.no_start))?;
        session::check_protocol(g, &s)?;
        Ok::<_, CliError>(s)
    })();
    let session = match resolved {
        Ok(s) => s,
        Err(e) => {
            output::print_error(&e, g.pretty);
            return Ok(e.exit);
        }
    };
    // Fail-fast farm eligibility preflight on the active session BEFORE renting
    // any cloud pods or consuming a one-shot permit.
    let mut preflight_params = if cmd == "render.frame" {
        let mut pf = json!({ "out_dir": "." });
        if let Some(f) = params.get("frame").cloned() {
            pf["frames"] = json!([f]);
        }
        for key in ["width", "height", "percentage", "samples", "device", "engine", "file_format", "film_transparent", "ext_sources", "bake_actors", "require_extensions", "farm_calibration"] {
            if let Some(v) = params.get(key).cloned() {
                pf[key] = v;
            }
        }
        pf
    } else {
        params.clone()
    };
    if effective_cloud_only && let Some(obj) = preflight_params.as_object_mut() {
        obj.insert("_cloud_only".to_owned(), Value::Bool(true));
    }
    if let Some(obj) = preflight_params.as_object_mut()
        && selection.is_some()
    {
        let target = std::env::var("BAKU_CLOUD_TARGET")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "linux-x86_64".to_owned());
        obj.insert("_cloud_target".to_owned(), Value::String(target));
    }
    if let Some(s) = &selection {
        let mock_http =
            cfg!(feature = "test-hooks") && std::env::var_os("BAKU_FARM_MOCK_HTTP").is_some();
        let is_gpu = match &remote_provider {
            Some((_, _, preset)) => preset.vram_gb > 0,
            None => pool::preset_is_gpu(s)?,
        };
        // Mock fleets may use CPU-only fixtures with no device request.
        // Explicit device selections always exercise real GPU eligibility.
        if is_gpu
            && (params["device"].is_string() || !mock_http)
            && let Some(obj) = preflight_params.as_object_mut()
        {
            obj.insert("_cloud_require_gpu".to_owned(), Value::Bool(true));
        }
    }
    let preflight_req = ba_protocol::Request {
        id: None,
        cmd: "render.farm_preflight".to_owned(),
        params: preflight_params,
        token: session.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    let preflight_info = match client::Client::connect(&session.socket_path)
        .and_then(|mut c| c.call(&preflight_req))
    {
        Ok(r) if r.ok => r.result.unwrap_or(Value::Null),
        Ok(r) => {
            output::print_response_error(&r, &session.session_id, g.pretty);
            return Ok(ba_mcp::result::EXIT_FAILURE);
        }
        Err(e) => {
            output::print_error(&e, g.pretty);
            return Ok(e.exit);
        }
    };
    let mut eta_warning: Option<String> = None;
    if let Some(s) = &selection
        && !effective_cloud_only
        && let (Some(scene_bytes), Some(local_render_s)) = (
            preflight_info["estimated_scene_bytes"].as_u64(),
            preflight_info["estimated_local_render_s"].as_f64(),
        )
    {
        let (new_pods, has_shared_volume) = pool::new_instance_plan(g, s)?;
        if !has_shared_volume && local_render_s > 0.0 {
            let uplink_bps = estimate_uplink_bps(&session::runtime_root(g));
            let upload_s = scene_bytes as f64 / uplink_bps as f64;
            if upload_s > local_render_s {
                let frame_count = preflight_info["frame_count"].as_u64().unwrap_or(0);
                let local_dev = preflight_info["local_device"].as_str().unwrap_or("LOCAL");
                let msg = format!(
                    "Cloud preflight guard (upload_slower_than_local): estimated scene upload (~{:.1}s for {:.1} MB) exceeds estimated local render (~{:.1}s for {} frame(s) on {}); paid cloud GPUs would likely render 0 frames.",
                    upload_s,
                    scene_bytes as f64 / 1_000_000.0,
                    local_render_s,
                    frame_count,
                    local_dev,
                );
                if new_pods > 0 && !force_cloud {
                    let err = CliError::new("INVALID_STATE", msg)
                        .with_hint(
                            "Omit --provider to render locally, pass --cloud-only to render 100% on cloud GPUs, or pass --force-cloud to provision cloud GPUs anyway.",
                        )
                        .with_details(json!({
                            "reason": "upload_slower_than_local",
                            "estimated_scene_bytes": scene_bytes,
                            "estimated_upload_s": round3(upload_s),
                            "estimated_local_render_s": round3(local_render_s),
                            "frames": frame_count,
                            "local_device": local_dev,
                        }));
                    output::print_error(&err, g.pretty);
                    return Ok(ba_mcp::result::EXIT_FAILURE);
                }
                eprintln!("warning: {msg}");
                eta_warning = Some(msg);
            }
        }
    }
    let (lease, req_id) = if remote_provider.is_some() {
        let s = selection.as_ref().context("missing cloud selection")?;
        let wire_sel = ba_protocol::farm::cloud_broker::CloudSelection {
            provider: s.provider.clone(),
            preset: s.preset.clone(),
            count: s.count,
            image: s.image.clone(),
            keep_warm_s: s.keep,
            max_usd_micro: s.cap,
            cloud_only: true,
            region: s.region.clone(),
            volume_id: s.volume_id.clone(),
            volume_mount: s.volume_mount.clone(),
        };
        let permit = pool::prepare_remote_forward(g, &wire_sel)?;
        (None, format!("cloud-forward:{permit}"))
    } else {
        let lease = selection
            .as_ref()
            .map(|s| pool::acquire(g, s, true))
            .transpose()?;
        let ids = if let Some(l) = &lease {
            l.ids.join(",")
        } else {
            manual.context("missing invite")?
        };
        let permit = pool::permit(g, &ids, lease.is_none(), cloud_only)?;
        let req_id = if cloud_only {
            format!("cloud-only:{permit}")
        } else {
            format!("cloud:{permit}")
        };
        (lease, req_id)
    };
    let req = ba_protocol::Request {
        id: Some(req_id),
        cmd: cmd.to_owned(),
        params,
        token: session.token.clone(),
        protocol: ba_protocol::PROTOCOL_VERSION,
        extensions: None,
    };
    let response = client::Client::connect(&session.socket_path).and_then(|mut c| c.call(&req));
    drop(lease);
    Ok(match response {
        Ok(r) if r.ok => {
            let mut value =
                crate::attach_recovery(r.result.unwrap_or(Value::Null), session.recovery);
            if let Some(warn) = eta_warning
                && let Some(obj) = value.as_object_mut()
            {
                let list = obj.entry("warnings").or_insert_with(|| json!([]));
                if let Some(arr) = list.as_array_mut() {
                    arr.push(Value::String(warn));
                }
            }
            output::attach_daemon_stale(&mut value, r.build.as_deref(), &session.session_id);
            output::print_json(&value, g.pretty);
            if value["ok"] == false {
                ba_mcp::result::EXIT_CHECK_FAILED
            } else {
                0
            }
        }
        Ok(r) => {
            output::print_response_error(&r, &session.session_id, g.pretty);
            ba_mcp::result::EXIT_FAILURE
        }
        Err(e) => {
            output::print_error(&e, g.pretty);
            e.exit
        }
    })
}

fn resolve_remote_presets(
    summary: &ba_protocol::farm::cloud_broker::ProviderSummary,
    raw: &str,
) -> Result<Vec<ba_protocol::farm::cloud_broker::PresetSummary>> {
    if raw.is_empty() {
        ensure!(
            !summary.presets.is_empty(),
            "paired Home provider '{}' has no presets",
            summary.name
        );
        return Ok(summary.presets.clone());
    }
    let names = parse_preset_list(raw)?;
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let found = summary
            .presets
            .iter()
            .find(|p| p.name == name)
            .cloned()
            .with_context(|| {
                format!(
                    "unknown preset '{}' on paired Home provider '{}'",
                    name, summary.name
                )
            })?;
        out.push(found);
    }
    Ok(out)
}

fn estimate_remote(
    home_hex: &str,
    summary: &ba_protocol::farm::cloud_broker::ProviderSummary,
    preset: &ba_protocol::farm::cloud_broker::PresetSummary,
    s: &Selection,
) -> Result<Value> {
    use ba_protocol::farm::cloud_broker::format_usd_micro;
    let existing = summary
        .budget
        .active_pods
        .saturating_add(summary.budget.retiring_pods);
    let total_instances = existing
        .checked_add(s.count)
        .context("cloud reservation arithmetic overflow")?;
    ensure!(
        total_instances <= summary.limits.max_instances,
        "cloud instance limit exceeded: {total_instances} requested, {} allowed on paired Home {home_hex}",
        summary.limits.max_instances
    );
    let reserve_s = if summary.limits.max_lifetime_s == 0 {
        summary.limits.idle_shutdown_s.max(3600)
    } else {
        summary.limits.max_lifetime_s
    };
    let minutes = reserve_s.div_ceil(60) + 2;
    let unit_micro = u64::try_from(
        (u128::from(preset.max_usd_per_hour_micro) * u128::from(minutes)).div_ceil(60),
    )
    .context("cloud reservation arithmetic overflow")?;
    let additional_micro = unit_micro
        .checked_mul(u64::from(s.count))
        .context("cloud reservation arithmetic overflow")?;
    let add_hourly = preset
        .max_usd_per_hour_micro
        .checked_mul(u64::from(s.count))
        .context("cloud reservation arithmetic overflow")?;
    let hourly_micro = summary
        .budget
        .active_hourly_micro
        .checked_add(add_hourly)
        .context("cloud reservation arithmetic overflow")?;
    ensure!(
        hourly_micro <= summary.limits.max_hourly_micro,
        "cloud hourly spend limit exceeded: ${} required, ${} available",
        format_usd_micro(hourly_micro),
        format_usd_micro(summary.limits.max_hourly_micro)
    );
    ensure!(
        additional_micro <= summary.budget.remaining_total_micro,
        "cloud cumulative spend limit exceeded: ${} required, ${} available",
        format_usd_micro(additional_micro),
        format_usd_micro(summary.budget.remaining_total_micro)
    );
    if let Some(cap) = s.cap {
        ensure!(
            additional_micro <= cap,
            "cloud reservation exceeds --max-usd: ${} required, ${} available",
            format_usd_micro(additional_micro),
            format_usd_micro(cap)
        );
    }
    Ok(json!({
        "dry_run": true,
        "source": "home",
        "home": home_hex,
        "provider": s.provider,
        "preset": s.preset,
        "image": s.image.as_deref().unwrap_or(&summary.image),
        "ready": summary.ready,
        "count": s.count,
        "hourly_usd": format_usd_micro(hourly_micro),
        "additional_usd": format_usd_micro(additional_micro),
        "remaining_total_usd": format_usd_micro(summary.budget.remaining_total_micro),
    }))
}

/// Pinned remote-scene provenance read from a live local session via `BKU1` `0x33`.
#[derive(Clone, Debug, Default)]
pub(crate) struct PinnedInfo {
    pub provider: String,
    pub preset: String,
    pub volume_id: String,
    pub seeder_hex: String,
}

/// Execute a single `BKU1` call directly on the local session socket, skipping
/// `0x81` heartbeats and leaving the read timeout unbounded so long remote
/// compiles, GPU physics solves, and `--pull-scene` streams are governed by the
/// daemon/broker progress-reset liveness watchdogs rather than a fixed timer.
pub(crate) fn bku1_session_call(
    g: &Globals,
    call: &ba_ui_rpc::binary::Call,
) -> Result<ba_ui_rpc::binary::Response> {
    use ba_ui_rpc::binary::{Frame, Response};
    let root = session::runtime_root(g);
    let stream = ba_ui_rpc::binary::connect(&root, None, 1, call)
        .context("connecting to local session BKU1 socket")?;
    stream.set_read_timeout(None)?;
    let mut reader = std::io::BufReader::new(stream);
    loop {
        let frame = Frame::read(&mut reader, 1).context("reading BKU1 session reply")?;
        ensure!(
            call.accepts(frame.response.op()),
            "unexpected BKU1 response opcode 0x{:02x}",
            frame.response.op()
        );
        if !matches!(frame.response, Response::Heartbeat {}) {
            return Ok(frame.response);
        }
    }
}

/// Query a session's pinned remote scene without starting a stopped daemon.
pub(crate) fn query_remote_scene_info(g: &Globals) -> Option<PinnedInfo> {
    use ba_ui_rpc::binary::{Call, Response};
    let call = Call::RemoteSceneInfo {
        session: g.session_name(),
    };
    match bku1_session_call(g, &call).ok()? {
        Response::RemoteSceneInfo {
            pinned: true,
            provider,
            preset,
            volume_id,
            seeder_hex,
            ..
        } => Some(PinnedInfo {
            provider,
            preset,
            volume_id,
            seeder_hex,
        }),
        _ => None,
    }
}

fn parse_seeder_hex(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Cloud/remote options extracted from `ba run` before `run_cmd` parses its flags.
pub(crate) struct RunCloudArgs {
    pub cloud_only: bool,
    pub manual_invite: Option<String>,
    pub selection: Option<Selection>,
}

/// Split cloud flags out of `ba run` args (preserving `--preset workbench|wireframe`
/// when `--provider` is absent, and preserving everything after `--`).
pub(crate) fn split_run_flags(
    g: &Globals,
    args: &[String],
    allow_default_count: bool,
) -> Result<(Option<RunCloudArgs>, Vec<String>)> {
    let has_provider = args
        .iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| a.split('=').next() == Some("--provider"));
    let has_cloud = args.iter().take_while(|a| a.as_str() != "--").any(|a| {
        matches!(
            a.split('=').next(),
            Some(
                "--provider"
                    | "--invite"
                    | "--cloud-image"
                    | "--cloud-only"
                    | "--force-cloud"
                    | "--cloud-region"
                    | "--region"
                    | "--cloud-volume"
                    | "--volume-id"
                    | "--volume-mount"
                    | "--keep-warm"
                    | "--max-usd"
                    | "--count"
                    | "--dry-run"
            )
        )
    });
    if !has_cloud {
        return Ok((None, args.to_vec()));
    }
    // Preserve `--preset workbench|wireframe` for local/invite runs without `--provider`.
    let (mut flags, mut rest) = if has_provider {
        Flags::split_with(args, true, false)?
    } else {
        let mut filtered = Vec::with_capacity(args.len());
        let mut kept_preset = Vec::new();
        let mut iter = args.iter();
        while let Some(a) = iter.next() {
            if a == "--" {
                filtered.push(a.clone());
                filtered.extend(iter.cloned());
                break;
            }
            if a == "--preset" {
                kept_preset.push(a.clone());
                if let Some(v) = iter.next() {
                    kept_preset.push(v.clone());
                }
                continue;
            }
            if a.starts_with("--preset=") {
                kept_preset.push(a.clone());
                continue;
            }
            filtered.push(a.clone());
        }
        let (f, mut r) = Flags::split_with(&filtered, true, false)?;
        // Re-insert kept_preset before any `--`.
        let pos = r.iter().position(|x| x == "--").unwrap_or(r.len());
        r.splice(pos..pos, kept_preset);
        (f, r)
    };
    let _ = &mut rest;
    let cloud_only = flags.take("--cloud-only").is_some();
    let _force_cloud = flags.take("--force-cloud").is_some();
    let manual_invite = flags.take("--invite");
    if manual_invite.is_some() {
        flags.finish()?;
        return Ok((
            Some(RunCloudArgs {
                cloud_only,
                manual_invite,
                selection: None,
            }),
            rest,
        ));
    }
    if !flags.map.contains_key("--provider") {
        if cloud_only {
            bail!(
                "--cloud-only requires --provider NAME (or --invite ID); refusing to run locally on Home"
            );
        }
        bail!("cloud flags require --provider NAME (or --invite ID); see ba farm --help");
    }
    // Reuse pinned session preset/volume when omitted on a follow-up `ba run`.
    if g.has_explicit_session()
        && let Some(info) = query_remote_scene_info(g)
        && flags.map.get("--provider").map(String::as_str) == Some(info.provider.as_str())
    {
        if !flags.map.contains_key("--preset") && !info.preset.is_empty() {
            flags.map.insert("--preset".to_owned(), info.preset);
        }
        if !flags.map.contains_key("--cloud-volume")
            && !flags.map.contains_key("--volume-id")
            && !info.volume_id.is_empty()
        {
            flags.map.insert("--cloud-volume".to_owned(), info.volume_id);
        }
    }
    if allow_default_count && !flags.map.contains_key("--count") {
        flags.map.insert("--count".to_owned(), "1".to_owned());
    }
    let selection = Selection::parse(flags)?;
    Ok((
        Some(RunCloudArgs {
            cloud_only,
            manual_invite: None,
            selection: Some(selection),
        }),
        rest,
    ))
}

/// Active cloud capacity handle shared across the remote-run, optional
/// `--pull-scene`, and optional one-shot render steps of a single `ba run`.
pub(crate) enum RunCloudHandle<'a> {
    Local {
        leases: Vec<pool::Lease<'a>>,
        pending_extra: Option<Selection>,
        ids: String,
        manual: bool,
        cloud_only: bool,
    },
    Forward {
        selection: ba_protocol::farm::cloud_broker::CloudSelection,
        target_count: u32,
    },
}

/// Split a `ba run` cloud count into `(initial_solve_count, deferred_render_extra)`.
/// `--cloud-only` remote runs lease 1 pod for the single-pod build/solve and
/// defer the remaining `count - 1` pods until `render.sequence` fans out.
pub(crate) fn staged_run_counts(cloud_only: bool, count: u32) -> (u32, u32) {
    if cloud_only && count > 1 {
        (1, count - 1)
    } else {
        (count, 0)
    }
}

/// Merge best-effort scale-out invite IDs into the active comma-separated set.
/// Partial or failed scale-out preserves the already-ready solver worker(s).
fn merge_scale_out<T>(
    ids: &mut String,
    requested: u32,
    outcome: Result<(T, Vec<String>)>,
) -> Option<T> {
    let existing = ids.split(',').filter(|s| !s.is_empty()).count();
    match outcome {
        Ok((lease, extra_ids)) if !extra_ids.is_empty() => {
            if !ids.is_empty() {
                ids.push(',');
            }
            ids.push_str(&extra_ids.join(","));
            if (extra_ids.len() as u32) < requested {
                eprintln!(
                    "warning: cloud scale-out added {}/{requested} extra worker(s); rendering on {} worker(s)",
                    extra_ids.len(),
                    existing + extra_ids.len()
                );
            }
            Some(lease)
        }
        Ok(_) => {
            eprintln!(
                "warning: cloud scale-out added 0/{requested} extra worker(s); continuing render on {existing} ready worker(s)"
            );
            None
        }
        Err(err) => {
            eprintln!(
                "warning: cloud scale-out failed for {requested} extra worker(s) ({err:#}); continuing render on {existing} ready worker(s)"
            );
            None
        }
    }
}

impl<'a> RunCloudHandle<'a> {
    /// Lease any deferred `count - 1` workers right before `render.sequence`.
    /// Never aborts a completed solve if the provider returns fewer (or 0) extra pods.
    pub(crate) fn scale_out(&mut self, g: &'a Globals, retire_on_drop: bool) {
        match self {
            Self::Local {
                leases,
                pending_extra,
                ids,
                ..
            } => {
                let Some(extra_sel) = pending_extra.take() else {
                    return;
                };
                let requested = extra_sel.count;
                let outcome = pool::acquire_partial(g, &extra_sel, retire_on_drop).map(|l| {
                    let extra_ids = l.ids.clone();
                    (l, extra_ids)
                });
                if let Some(lease) = merge_scale_out(ids, requested, outcome) {
                    leases.push(lease);
                }
            }
            Self::Forward {
                selection,
                target_count,
            } => {
                selection.count = *target_count;
            }
        }
    }

    pub(crate) fn mint_permit(&self, g: &Globals, keep_warm_override: Option<u64>) -> Result<String> {
        match self {
            Self::Local {
                ids,
                manual,
                cloud_only,
                ..
            } => {
                let p = pool::permit(g, ids, *manual, *cloud_only)?;
                Ok(if *cloud_only {
                    format!("cloud-only:{p}")
                } else {
                    format!("cloud:{p}")
                })
            }
            Self::Forward { selection, .. } => {
                let mut sel = selection.clone();
                if let Some(kw) = keep_warm_override {
                    sel.keep_warm_s = Some(kw);
                }
                let p = pool::prepare_remote_forward(g, &sel)?;
                Ok(format!("cloud-forward:{p}"))
            }
        }
    }
}

impl RunCloudArgs {
    pub(crate) fn provider_name(&self) -> &str {
        self.selection.as_ref().map_or("", |s| s.provider.as_str())
    }
    pub(crate) fn preset_name(&self) -> &str {
        self.selection.as_ref().map_or("", |s| s.preset.as_str())
    }
    pub(crate) fn volume_id(&self) -> &str {
        self.selection
            .as_ref()
            .and_then(|s| s.volume_id.as_deref())
            .unwrap_or("")
    }
    pub(crate) fn is_dry_run(&self) -> bool {
        self.selection.as_ref().is_some_and(|s| s.dry)
    }
    pub(crate) fn estimate(&self, g: &Globals) -> Result<Value> {
        let s = self.selection.as_ref().context("missing cloud selection")?;
        if !registry::is_installed(&s.provider) && registry::is_worker_role() {
            let cat = pool::remote_catalog(g)?;
            let home_hex: String = cat.home_id.iter().map(|b| format!("{b:02x}")).collect();
            let summary = cat
                .providers
                .into_iter()
                .find(|p| p.name == s.provider)
                .with_context(|| {
                    format!(
                        "provider '{}' is not configured locally or on paired Home {home_hex}",
                        s.provider
                    )
                })?;
            let preset = resolve_remote_presets(&summary, &s.preset)?
                .into_iter()
                .next()
                .context("paired Home provider has no presets")?;
            estimate_remote(&home_hex, &summary, &preset, s)
        } else {
            pool::estimate(g, s)
        }
    }

    /// Acquire cloud pods once for the entire `ba run` invocation.
    /// `retire_on_drop` should be `true` for one-shot render runs (unless
    /// `--keep-warm` is explicitly passed) and `false` for two-step build-only
    /// `--session` runs so Pod 0 stays warm for the subsequent render.
    pub(crate) fn acquire<'a>(
        &'a self,
        g: &'a Globals,
        retire_on_drop: bool,
    ) -> Result<RunCloudHandle<'a>> {
        local(g)?;
        if let Some(s) = &self.selection
            && !registry::is_installed(&s.provider)
            && registry::is_worker_role()
        {
            let cat = pool::remote_catalog(g)?;
            let home_hex: String = cat.home_id.iter().map(|b| format!("{b:02x}")).collect();
            let summary = cat
                .providers
                .into_iter()
                .find(|p| p.name == s.provider)
                .with_context(|| {
                    format!(
                        "provider '{}' is not configured locally or on paired Home {home_hex}; see ba farm provider list",
                        s.provider
                    )
                })?;
            let _ = resolve_remote_presets(&summary, &s.preset)?;
            ensure!(
                summary.ready,
                "paired Home {home_hex} cloud provider '{}' has no API key loaded in the Home broker; start or restart Home's broker with its configured BAKU_*_API_KEY set",
                summary.name
            );
            let (initial_count, _) = staged_run_counts(true, s.count);
            let wire_sel = ba_protocol::farm::cloud_broker::CloudSelection {
                provider: s.provider.clone(),
                preset: s.preset.clone(),
                count: initial_count,
                image: s.image.clone(),
                keep_warm_s: if retire_on_drop {
                    s.keep
                } else {
                    Some(s.keep.unwrap_or(summary.limits.idle_shutdown_s.max(60)))
                },
                max_usd_micro: s.cap,
                cloud_only: true,
                region: s.region.clone(),
                volume_id: s.volume_id.clone(),
                volume_mount: s.volume_mount.clone(),
            };
            return Ok(RunCloudHandle::Forward {
                selection: wire_sel,
                target_count: s.count,
            });
        }
        let (leases, pending_extra, ids, manual) = if let Some(s) = &self.selection {
            let (initial_count, extra_count) = staged_run_counts(self.cloud_only, s.count);
            let mut initial_sel = s.clone();
            initial_sel.count = initial_count;
            let lease = pool::acquire(g, &initial_sel, retire_on_drop)?;
            let ids = lease.ids.join(",");
            let pending_extra = (extra_count > 0).then(|| {
                let mut extra_sel = s.clone();
                extra_sel.count = extra_count;
                extra_sel
            });
            (vec![lease], pending_extra, ids, false)
        } else {
            (
                Vec::new(),
                None,
                self.manual_invite.clone().context("missing --invite")?,
                true,
            )
        };
        Ok(RunCloudHandle::Local {
            leases,
            pending_extra,
            ids,
            manual,
            cloud_only: self.cloud_only,
        })
    }

    pub(crate) fn keep_warm_for_intermediate(&self) -> Option<u64> {
        Some(
            self.selection
                .as_ref()
                .and_then(|s| s.keep)
                .filter(|&k| k > 0)
                .unwrap_or(300),
        )
    }
}

pub(crate) fn pinned_seeder_bytes(info: &PinnedInfo) -> Option<[u8; 32]> {
    parse_seeder_hex(&info.seeder_hex)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_numbers_do_not_round_down_or_accept_nonfinite_values() {
        assert_eq!(micro("0.000001").unwrap(), 1);
        assert_eq!(micro("1.97").unwrap(), 1_970_000);
        for v in [
            "0",
            "0.0000001",
            "1.",
            "1e4",
            "inf",
            "NaN",
            "-10",
            "+1",
            "999999999999",
        ] {
            assert!(micro(v).is_err())
        }
        assert!(duration("18446744073709551615h").is_err());
    }
    #[test]
    fn render_values_cannot_select_a_provider() {
        let args = ["--json", "--provider", "--", "--provider", "x"].map(String::from);
        let (f, t) = Flags::split(&args, true).unwrap();
        assert!(f.map.is_empty() && f.ext_sources.is_empty());
        assert_eq!(t, args);
    }

    #[test]
    fn cloud_only_region_and_volume_flags_parse_cleanly() {
        let args = [
            "--provider",
            "runpod",
            "--preset",
            "rtx4090",
            "--count",
            "2",
            "--cloud-only",
            "--force-cloud",
            "--cloud-region",
            "EU",
            "--cloud-volume",
            "vol_99",
            "--cloud-image",
            "repo/worker:0.0.0-dev-119",
            "--out_dir",
            "/tmp/out",
        ]
        .map(String::from);
        assert!(selected(&args));
        let (mut f, rest) = Flags::split(&args, true).unwrap();
        assert_eq!(rest, ["--out_dir", "/tmp/out"]);
        assert!(f.take("--cloud-only").is_some());
        assert!(f.take("--force-cloud").is_some());
        let sel = Selection::parse(f).unwrap();
        assert_eq!(sel.provider, "runpod");
        assert_eq!(sel.preset, "rtx4090");
        assert_eq!(sel.count, 2);
        assert_eq!(sel.region.as_deref(), Some("EU"));
        assert_eq!(sel.volume_id.as_deref(), Some("vol_99"));
        assert_eq!(sel.volume_mount.as_deref(), Some("/runpod-volume"));
        assert_eq!(sel.image.as_deref(), Some("repo/worker:0.0.0-dev-119"));

        let (id, custom_mount) = parse_cloud_volume("vol_99:/workspace/baku-cas").unwrap();
        assert_eq!(id, "vol_99");
        assert_eq!(custom_mount, "/workspace/baku-cas");
    }

    #[test]
    fn ordered_preset_list_parses_normalizes_and_works_in_run_flags() {
        assert_eq!(
            parse_preset_list("rtx5090,rtx4090,l40s").unwrap(),
            vec!["rtx5090", "rtx4090", "l40s"]
        );
        assert_eq!(
            parse_preset_list(" rtx5090 , rtx4090 , rtx5090 , l40s ").unwrap(),
            vec!["rtx5090", "rtx4090", "l40s"]
        );
        assert_eq!(parse_preset_list("rtx4090").unwrap(), vec!["rtx4090"]);
        assert!(parse_preset_list("").is_err());
        assert!(parse_preset_list("rtx5090,,l40s").is_err());

        // One-shot ba run --cloud-only with ordered preset list.
        let g = Globals::default();
        let args = [
            "scene.blood",
            "--provider",
            "studio",
            "--preset",
            "rtx5090,rtx4090,l40s",
            "--count",
            "2",
            "--cloud-only",
            "--frame_start",
            "1",
            "--frame_end",
            "8",
            "--out_dir",
            "frames",
        ]
        .map(String::from);
        let (cloud, rest) = split_run_flags(&g, &args, true).unwrap();
        let cloud = cloud.expect("cloud args");
        assert!(cloud.cloud_only);
        assert_eq!(cloud.preset_name(), "rtx5090,rtx4090,l40s");
        assert_eq!(rest[0], "scene.blood");

        // Omitting --preset is allowed (resolves to provider's default_presets at acquire/estimate).
        let omit_args = [
            "scene.blood",
            "--provider",
            "studio",
            "--cloud-only",
        ]
        .map(String::from);
        let (cloud2, _) = split_run_flags(&g, &omit_args, true).unwrap();
        let cloud2 = cloud2.expect("cloud args");
        assert_eq!(cloud2.preset_name(), "");

        // `ba run` treats `--json` as a boolean flag (must not swallow the next flag or fail at end).
        let json_before = [
            "scene.blood",
            "--json",
            "--provider",
            "studio",
            "--cloud-only",
        ]
        .map(String::from);
        let (cloud3, rest3) = split_run_flags(&g, &json_before, true).unwrap();
        assert!(cloud3.expect("cloud args").cloud_only);
        assert_eq!(rest3, ["scene.blood", "--json"]);

        let json_trailing = [
            "scene.blood",
            "--provider",
            "studio",
            "--cloud-only",
            "--json",
        ]
        .map(String::from);
        let (cloud4, rest4) = split_run_flags(&g, &json_trailing, true).unwrap();
        assert!(cloud4.expect("cloud args").cloud_only);
        assert_eq!(rest4, ["scene.blood", "--json"]);
    }

    #[test]
    fn staged_scale_out_leases_one_for_solve_and_tolerates_partial_or_zero_extra() {
        assert_eq!(staged_run_counts(true, 4), (1, 3));
        assert_eq!(staged_run_counts(true, 1), (1, 0));
        assert_eq!(staged_run_counts(false, 4), (4, 0));

        // Full scale-out: 1 solver + 3 extra = 4.
        let mut ids = "pod-0".to_owned();
        let kept = merge_scale_out(
            &mut ids,
            3,
            Ok((
                "extra-lease",
                vec!["pod-1".into(), "pod-2".into(), "pod-3".into()],
            )),
        );
        assert_eq!(kept, Some("extra-lease"));
        assert_eq!(ids, "pod-0,pod-1,pod-2,pod-3");

        // Partial scale-out: 1 solver + 2 of 3 extra = 3.
        let mut ids = "pod-0".to_owned();
        let kept = merge_scale_out(
            &mut ids,
            3,
            Ok(("partial-lease", vec!["pod-1".into(), "pod-2".into()])),
        );
        assert_eq!(kept, Some("partial-lease"));
        assert_eq!(ids, "pod-0,pod-1,pod-2");

        // Zero extra pods: keep rendering on solver pod.
        let mut ids = "pod-0".to_owned();
        let kept = merge_scale_out(&mut ids, 3, Ok(("empty", Vec::new())));
        assert_eq!(kept, None);
        assert_eq!(ids, "pod-0");

        // Provider error during scale-out: keep rendering on solver pod.
        let mut ids = "pod-0".to_owned();
        let kept: Option<&str> =
            merge_scale_out(&mut ids, 3, Err(anyhow::anyhow!("no GPU capacity")));
        assert_eq!(kept, None);
        assert_eq!(ids, "pod-0");

        // Forwarded handle starts at 1 for solve and expands to target_count on scale_out.
        let g = Globals::default();
        let mut fwd = RunCloudHandle::Forward {
            selection: ba_protocol::farm::cloud_broker::CloudSelection {
                provider: "studio".into(),
                preset: "rtx4090".into(),
                count: 1,
                image: None,
                keep_warm_s: None,
                max_usd_micro: None,
                cloud_only: true,
                region: None,
                volume_id: None,
                volume_mount: None,
            },
            target_count: 4,
        };
        fwd.scale_out(&g, true);
        match fwd {
            RunCloudHandle::Forward { selection, .. } => assert_eq!(selection.count, 4),
            _ => unreachable!(),
        }
    }
}
