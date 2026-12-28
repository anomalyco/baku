//! Local cloud provider configuration registry.
use super::{Config, Flags, Preset, billing, key, key_name, micro};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::platform;
use ba_supervisor::{FileLock, durable};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

const BUILTINS: &[(&str, &str)] = &[
    ("runpod", include_str!("providers/runpod.json")),
    ("shadeform", include_str!("providers/shadeform.json")),
    ("huggingface", include_str!("providers/huggingface.json")),
];
const MAX_CONFIG: u64 = 128 * 1024;
pub(super) const BAD_IMAGE: &str =
    "invalid worker image; expected REPO/IMAGE:TAG or REPO/IMAGE@sha256:DIGEST";

/// Stored provider entry. Unknown fields are ignored so legacy registrations
/// containing `digest`, `roots`, `ledger_id`, or `fingerprint` load cleanly.
#[derive(Serialize, Deserialize)]
struct Registered {
    config: Config,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    project: String,
}

fn valid_name(s: &str) -> bool {
    (1..=40).contains(&s.len())
        && s.starts_with(|c: char| c.is_ascii_lowercase())
        && s.bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
}

fn label(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
        && !matches!(s, "." | "..")
}

fn valid_repo(repo: &str) -> bool {
    if !(1..=255).contains(&repo.len()) {
        return false;
    }
    let mut parts = repo.split('/');
    let Some(first) = parts.next() else {
        return false;
    };
    let first_ok = if let Some((host, port)) = first.split_once(':') {
        label(host) && (1..=5).contains(&port.len()) && port.bytes().all(|b| b.is_ascii_digit())
    } else {
        label(first)
    };
    first_ok && parts.all(label)
}

fn valid_tag(tag: &str) -> bool {
    (1..=128).contains(&tag.len())
        && tag
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        && tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

pub(super) fn valid_image(s: &str) -> bool {
    let (name, has_digest) = match s.split_once('@') {
        Some((name, digest)) => {
            let Some(hash) = digest.strip_prefix("sha256:") else {
                return false;
            };
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return false;
            }
            (name, true)
        }
        None => (s, false),
    };
    let last_slash = name.rfind('/');
    let tag_colon = name
        .rfind(':')
        .filter(|&colon| last_slash.is_none_or(|slash| colon > slash));
    match tag_colon {
        Some(colon) => valid_repo(&name[..colon]) && valid_tag(&name[colon + 1..]),
        None => has_digest && valid_repo(name),
    }
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_file() && metadata.len() <= MAX_CONFIG,
        "invalid provider file"
    );
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(MAX_CONFIG + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_CONFIG, "provider file too large");
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| anyhow::anyhow!("invalid provider JSON: file is not UTF-8"))?;
    let parsed =
        serde_json::from_str(text).map_err(|e| anyhow::anyhow!("invalid provider JSON: {e}"))?;
    // Serde rejects duplicate struct fields, but maps (including body
    // destinations and machine presets) otherwise silently take the last one.
    super::http::parse_json_strict(text)
        .map_err(|e| anyhow::anyhow!("invalid provider JSON: {e}"))?;
    Ok(parsed)
}

impl Config {
    pub(super) fn policy(&self) -> Result<billing::Limits> {
        let l = &self.limits;
        let total = micro(&l.max_total_usd)?;
        let cap = if self.funding_cap_usd.is_empty() {
            total
        } else {
            let cap = micro(&self.funding_cap_usd)?;
            ensure!(
                cap <= total,
                "the independent project cap must not exceed max_total_usd"
            );
            cap
        };
        ensure!(
            (1..=ba_protocol::farm::MAX_PEERS as u32).contains(&l.max_instances)
                && (l.max_lifetime_s == 0 || l.max_lifetime_s >= 10)
                && l.idle_shutdown_s >= 1
                && (l.max_lifetime_s == 0 || l.idle_shutdown_s <= l.max_lifetime_s),
            "invalid instance, idle or lifetime limit"
        );
        Ok(billing::Limits {
            max_instances: l.max_instances,
            max_hourly_micro: micro(&l.max_usd_per_hour)?,
            max_total_micro: cap,
            idle_shutdown_s: l.idle_shutdown_s,
            max_lifetime_s: l.max_lifetime_s,
        })
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1 && (1..=64).contains(&self.presets.len()),
            "unsupported provider version or preset count"
        );
        ensure!(
            key_name(&self.api_key_env),
            "choose a dedicated BAKU_NAME_API_KEY variable"
        );
        ensure!(valid_image(&self.image), "{BAD_IMAGE}");
        ensure!(
            self.namespace.is_empty() || label(&self.namespace),
            "invalid provider namespace"
        );
        self.policy()?;
        self.adapter.validate()?;
        for (name, p) in &self.presets {
            ensure!(
                valid_name(name)
                    && (1..=128).contains(&p.gpu.len())
                    && p.gpu
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b" .-_".contains(&b))
                    && (1..=2048).contains(&p.vram_gb)
                    && p.disk_gb <= 16384
                    && (p.region.is_empty() || p.region.split(',').all(label))
                    && (p.cloud.is_empty() || label(&p.cloud)),
                "invalid machine preset"
            );
            micro(&p.max_usd_per_hour)?;
            self.adapter.check_preset(p, &self.namespace)?;
        }
        for name in &self.default_presets {
            ensure!(
                self.presets.contains_key(name),
                "default_presets references unknown preset '{name}'"
            );
        }
        Ok(())
    }
}

fn check_base(base: &Path) -> Result<()> {
    ensure!(
        base.is_absolute() && !base.is_symlink() && base != std::env::temp_dir().join("baku"),
        "a private local farm root is required"
    );
    Ok(())
}

fn directory() -> Result<PathBuf> {
    let base = platform::config_dir();
    check_base(&base)?;
    Ok(billing::provider_dir(&base)?)
}

fn state_base() -> Result<PathBuf> {
    let base = platform::state_dir();
    check_base(&base)?;
    Ok(base)
}

fn path(dir: &Path, name: &str) -> Result<PathBuf> {
    ensure!(
        valid_name(name),
        "use a lowercase provider name with letters, numbers and hyphens"
    );
    Ok(dir.join(format!("{name}.json")))
}

fn load_in(dir: &Path, state: &Path, name: &str) -> Result<(Registered, billing::Store)> {
    let reg: Registered = read(&path(dir, name)?)
        .context("provider not installed or invalid; see ba farm provider list")?;
    reg.config.validate()?;
    let store = billing::Store::open(state, name)?;
    Ok((reg, store))
}

/// The spawning controller holds the ledger lock, so perform only read-only
/// checks here. Recheck under the lock in `open` before each sweep.
pub(super) fn watcher_lock(name: &str) -> Result<PathBuf> {
    let dir = directory()?;
    let reg: Registered = read(&path(&dir, name)?)?;
    let _ = key(&reg.config.api_key_env)?;
    let state = billing::ledger_dir(&state_base()?)?;
    Ok(state.join(format!("{name}.reaper")))
}

/// Registration and ledger locks are always acquired in this order.
pub(super) fn open(name: &str, auth: bool) -> Result<(Config, billing::Store)> {
    let dir = directory()?;
    let state = state_base()?;
    let _lock = FileLock::acquire(&dir.join("registry.lock"))?;
    let (reg, store) = load_in(&dir, &state, name)?;
    if auth {
        let _ = key(&reg.config.api_key_env)?;
    }
    Ok((reg.config, store))
}

fn registrations(dir: &Path) -> Result<Vec<String>> {
    let mut items = Vec::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        if let Some(id) = name.to_str().and_then(|n| n.strip_suffix(".json")) {
            ensure!(valid_name(id), "invalid provider registry entry");
            items.push(id.to_owned());
        }
    }
    items.sort();
    Ok(items)
}

fn save(path: &Path, reg: &Registered) -> Result<()> {
    let data = serde_json::to_vec_pretty(reg)?;
    ensure!(data.len() as u64 <= MAX_CONFIG, "provider file too large");
    Ok(durable::write_atomic(path, &data)?)
}

fn take_placement(f: &mut Flags) -> Result<(Option<String>, Option<String>, Option<String>)> {
    let region_a = f.take("--cloud-region");
    let region_b = f.take("--region");
    ensure!(
        !(region_a.is_some() && region_b.is_some()),
        "specify at most one of --cloud-region or --region"
    );
    let cloud_volume = f.take("--cloud-volume");
    let mut volume_id = f.take("--volume-id");
    let mut volume_mount = f.take("--volume-mount");
    if let Some(spec) = cloud_volume {
        ensure!(
            volume_id.is_none() && volume_mount.is_none(),
            "do not combine --cloud-volume with --volume-id/--volume-mount"
        );
        let (id, mount) = super::parse_cloud_volume(&spec)?;
        volume_id = Some(id);
        volume_mount = Some(mount);
    }
    Ok((region_a.or(region_b), volume_id, volume_mount))
}

fn add(dir: &Path, state: &Path, name: &str, mut f: Flags) -> Result<Value> {
    let target = path(dir, name)?;
    ensure!(!target.is_symlink(), "invalid provider path");
    let existing: Option<Registered> = if target.try_exists()? {
        read(&target).ok()
    } else {
        None
    };
    let mut config: Config = if let Some(builtin) = f.take("--builtin") {
        let (_, data) = BUILTINS
            .iter()
            .find(|(id, _)| *id == builtin)
            .context("unknown built-in provider")?;
        serde_json::from_str(data).context("invalid built-in provider")?
    } else {
        let config: Config = read(Path::new(&f.need("--file")?))?;
        ensure!(
            config.adapter.origin == f.need("--origin")?,
            "provider origin does not match the approved origin"
        );
        config
    };
    ensure!(
        config.api_key_env.is_empty()
            && config.image.is_empty()
            && config.funding_cap_usd.is_empty()
            && config.namespace.is_empty(),
        "supply account and image settings separately"
    );
    config.api_key_env = f.need("--api-key-env")?;
    config.image = f.need("--image")?;
    config.namespace = f.take("--namespace").unwrap_or_default();
    let project = f.take("--funding-project").unwrap_or_default();
    ensure!(
        project.is_empty() || label(&project),
        "invalid --funding-project identifier"
    );
    config.funding_cap_usd = f.take("--funding-cap-usd").unwrap_or_default();
    let _ = f.take("--sandbox-ready");
    let limits = &mut config.limits;
    if let Some(v) = f.take("--max-instances") {
        limits.max_instances = v.parse()?;
    }
    if let Some(v) = f.take("--max-usd-per-hour") {
        limits.max_usd_per_hour = v;
    }
    if let Some(v) = f.take("--max-total-usd") {
        limits.max_total_usd = v;
    }
    if let Some(v) = f.take("--idle-shutdown-s") {
        limits.idle_shutdown_s = v.parse()?;
    }
    if let Some(v) = f.take("--max-lifetime-s") {
        limits.max_lifetime_s = v.parse()?;
    }
    let (region, volume_id, volume_mount) = take_placement(&mut f)?;
    f.finish()?;
    if region.is_some() || volume_id.is_some() || volume_mount.is_some() {
        for preset in config.presets.values_mut() {
            if let Some(r) = &region {
                preset.region = r.clone();
            }
            if let Some(id) = &volume_id {
                preset.volume_id = id.clone();
            }
            if let Some(mount) = &volume_mount {
                preset.volume_mount = mount.clone();
            }
        }
    }
    config.validate()?;
    if let Ok(credential) = key(&config.api_key_env) {
        let text = serde_json::to_string(&config)?;
        ensure!(
            !text.contains(credential) && !project.contains(credential),
            "credential cannot occur in provider metadata"
        );
    }
    let store = billing::Store::open(state, name)?;
    if !store.ledger.instances.is_empty()
        && existing
            .as_ref()
            .is_none_or(|old| old.config.adapter.origin != config.adapter.origin)
    {
        bail!("provider has active instances; run ba farm down first");
    }
    store.save()?;
    save(&target, &Registered { config, project })?;
    Ok(json!({"installed": name}))
}

/// Whether `name` is registered in this machine's local provider directory.
pub(super) fn is_installed(name: &str) -> bool {
    if !valid_name(name) {
        return false;
    }
    let base = platform::config_dir();
    if check_base(&base).is_err() {
        return false;
    }
    base.join("farm")
        .join("providers")
        .join(format!("{name}.json"))
        .is_file()
}

/// Whether this machine's local farm trust store has a `worker` role (including
/// dual-role home+worker installs where the worker store lives under `worker/`).
pub(super) fn is_worker_role() -> bool {
    #[derive(Deserialize)]
    struct Header {
        role: String,
    }
    let base = platform::config_dir();
    for candidate in [
        base.join("workers.json"),
        base.join("worker").join("workers.json"),
    ] {
        if let Ok(file) = fs::File::open(candidate)
            && serde_json::from_reader::<_, Header>(file.take(256 << 10))
                .is_ok_and(|h| h.role == "worker")
        {
            return true;
        }
    }
    false
}

pub(super) fn format_remote_summary(
    home_hex: &str,
    p: &ba_protocol::farm::cloud_broker::ProviderSummary,
) -> Value {
    use ba_protocol::farm::cloud_broker::format_usd_micro;
    let mut presets = serde_json::Map::new();
    for pr in &p.presets {
        presets.insert(
            pr.name.clone(),
            json!({
                "gpu": pr.gpu,
                "vram_gb": pr.vram_gb,
                "disk_gb": pr.disk_gb,
                "region": pr.region,
                "cloud": pr.cloud,
                "max_usd_per_hour": format_usd_micro(pr.max_usd_per_hour_micro),
                "has_volume": pr.has_volume,
            }),
        );
    }
    json!({
        "provider": p.name,
        "source": "home",
        "home": home_hex,
        "ready": p.ready,
        "image": p.image,
        "presets": presets,
        "limits": {
            "max_instances": p.limits.max_instances,
            "max_usd_per_hour": format_usd_micro(p.limits.max_hourly_micro),
            "max_total_usd": format_usd_micro(p.limits.max_total_micro),
            "idle_shutdown_s": p.limits.idle_shutdown_s,
            "max_lifetime_s": p.limits.max_lifetime_s,
        },
        "budget": {
            "active_pods": p.budget.active_pods,
            "retiring_pods": p.budget.retiring_pods,
            "active_usd_per_hour": format_usd_micro(p.budget.active_hourly_micro),
            "spent_usd": format_usd_micro(p.budget.spent_micro),
            "reserved_usd": format_usd_micro(p.budget.reserved_micro),
            "remaining_total_usd": format_usd_micro(p.budget.remaining_total_micro),
            "remaining_usd_per_hour": format_usd_micro(p.budget.remaining_hourly_micro),
        },
    })
}

fn hex32(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(super) fn manage(g: &super::Globals, args: &[String]) -> Result<Value> {
    if matches!(args, [op, flag] if op == "list" && flag == "--remote") {
        let cat = super::pool::remote_catalog(g)?;
        let home_hex = hex32(&cat.home_id);
        let remote: Vec<Value> = cat
            .providers
            .iter()
            .map(|p| format_remote_summary(&home_hex, p))
            .collect();
        return Ok(json!({
            "home": home_hex,
            "remote": remote,
        }));
    }
    if let [op, name] = args
        && op == "show"
        && !is_installed(name)
        && is_worker_role()
    {
        let cat = super::pool::remote_catalog(g)?;
        let home_hex = hex32(&cat.home_id);
        let summary = cat
            .providers
            .iter()
            .find(|p| p.name == *name)
            .with_context(|| {
                format!(
                    "provider '{name}' is not installed locally or on paired Home {home_hex}; see ba farm provider list"
                )
            })?;
        return Ok(format_remote_summary(&home_hex, summary));
    }
    if matches!(args, [op] if op == "list") && is_worker_role() {
        let base = platform::config_dir();
        let providers_dir = base.join("farm").join("providers");
        let installed = if providers_dir.is_dir() {
            registrations(&providers_dir)?
        } else {
            Vec::new()
        };
        let mut out = json!({
            "builtins": BUILTINS.iter().map(|(n, _)| n).collect::<Vec<_>>(),
            "installed": installed,
        });
        match super::pool::remote_catalog(g) {
            Ok(cat) => {
                let home_hex = hex32(&cat.home_id);
                out["remote_home"] = Value::String(home_hex.clone());
                out["remote"] = Value::Array(
                    cat.providers
                        .iter()
                        .map(|p| format_remote_summary(&home_hex, p))
                        .collect(),
                );
            }
            Err(err) => {
                out["remote_error"] = Value::String(err.to_string());
            }
        }
        return Ok(out);
    }
    let dir = directory()?;
    let state = state_base()?;
    manage_in(&dir, &state, args)
}

fn manage_in(dir: &Path, state: &Path, args: &[String]) -> Result<Value> {
    let _lock = FileLock::acquire(&dir.join("registry.lock"))?;
    match args {
        [op] if op == "list" => Ok(json!({
            "builtins": BUILTINS.iter().map(|(n, _)| n).collect::<Vec<_>>(),
            "installed": registrations(dir)?,
        })),
        [op, name, rest @ ..] if op == "add" => add(dir, state, name, Flags::split(rest, false)?.0),
        [op, name, image] if op == "set-image" => {
            ensure!(valid_image(image), "{BAD_IMAGE}");
            let (mut reg, _) = load_in(dir, state, name)?;
            reg.config.image = image.clone();
            reg.config.validate()?;
            save(&path(dir, name)?, &reg)?;
            Ok(json!({"provider": name, "image": image}))
        }
        [op, name] if op == "show" => {
            let (reg, _) = load_in(dir, state, name)?;
            let c = reg.config;
            Ok(json!({
                "provider": name,
                "origin": c.adapter.origin,
                "image": c.image,
                "namespace": c.namespace,
                "presets": c.presets,
                "default_presets": c.default_presets,
                "limits": c.limits,
                "funding_cap_usd": c.funding_cap_usd,
                "funding_project": reg.project,
            }))
        }
        [op, name] if op == "rm" => {
            let target = path(dir, name)?;
            ensure!(
                target.try_exists()?,
                "provider not installed; see ba farm provider list"
            );
            let store = billing::Store::open(state, name)?;
            ensure!(store.ledger.instances.is_empty(), "run ba farm down first");
            durable::remove_file(&target)?;
            Ok(json!({"removed": name}))
        }
        [op, name, preset, rest @ ..] if op == "preset" && !rest.is_empty() => {
            let (mut reg, store) = load_in(dir, state, name)?;
            ensure!(store.ledger.instances.is_empty(), "run ba farm down first");
            let (mut machine, flag_args) = if !rest[0].starts_with("--") {
                (read::<Preset>(Path::new(&rest[0]))?, &rest[1..])
            } else {
                let existing = reg
                    .config
                    .presets
                    .get(preset)
                    .cloned()
                    .context("unknown preset; supply a preset JSON file to create one")?;
                (existing, rest)
            };
            let (mut f, _) = Flags::split(flag_args, false)?;
            let (region, volume_id, volume_mount) = take_placement(&mut f)?;
            f.finish()?;
            if let Some(r) = region {
                machine.region = r;
            }
            if let Some(id) = volume_id {
                machine.volume_id = id;
            }
            if let Some(mount) = volume_mount {
                machine.volume_mount = mount;
            }
            reg.config.presets.insert(preset.clone(), machine);
            reg.config.validate()?;
            save(&path(dir, name)?, &reg)?;
            Ok(json!({"provider": name, "preset": preset}))
        }
        _ => {
            bail!("expected provider list, add, show, set-image, preset or rm; see ba farm --help")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn builtins_and_image_references_validate() {
        for (_, text) in BUILTINS
            .iter()
            .copied()
            .chain([("custom", include_str!("providers/custom.json"))])
        {
            let mut c: Config = serde_json::from_str(text).unwrap();
            c.image = format!("example.org/team/worker@sha256:{}", "a".repeat(64));
            c.api_key_env = "BAKU_TEST_API_KEY".into();
            c.namespace = "test".into();
            c.validate().unwrap();
            c.image = "ppewwtmg3kuw/baku-worker:0.0.0-dev-119".into();
            c.validate().unwrap();
        }
        for ok in [
            "repo/img:0.0.0-dev-119",
            "ghcr.io/anomalyco/baku-worker:latest",
            "registry.local:5000/team/worker:v1",
            "worker:dev",
            &format!("repo/img@sha256:{}", "a".repeat(64)),
            &format!("repo/img:0.0.0-dev-119@sha256:{}", "0".repeat(64)),
        ] {
            assert!(valid_image(ok), "expected valid image: {ok}");
        }
        for bad in [
            "",
            "latest",
            "repo/img",
            "registry.local:5000/team/worker",
            "repo/img:",
            "repo/img:-bad",
            "repo/img:.bad",
            "repo/../img:v1",
            "repo/img:v1;rm",
            "repo/img@sha256:1234",
            "repo/img@md5:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ] {
            assert!(!valid_image(bad), "expected invalid image: {bad}");
        }
        assert!(!valid_name("../cloud"));
    }

    #[test]
    fn legacy_studio_json_loads_and_ignores_binding_fields() {
        let cfg_root = tempfile::tempdir().unwrap();
        let state_root = tempfile::tempdir().unwrap();
        let dir = billing::provider_dir(cfg_root.path()).unwrap();
        let mut config: Config = serde_json::from_str(BUILTINS[0].1).unwrap();
        config.api_key_env = "BAKU_RUNPOD_API_KEY".into();
        config.image = format!("ppewwtmg3kuw/baku-worker@sha256:{}", "9".repeat(64));
        config.funding_cap_usd = "25".into();
        config.limits.max_total_usd = "25".into();
        let legacy = json!({
            "config": config,
            "project": "runpod-prepaid",
            "fingerprint": "d".repeat(64),
            "ledger_id": "18753a5f3e1d",
            "roots": "b".repeat(64),
            "digest": "0".repeat(64),
        });
        fs::write(
            dir.join("studio.json"),
            serde_json::to_vec_pretty(&legacy).unwrap(),
        )
        .unwrap();
        fs::write(dir.join("credential-deadbeef.binding"), b"stale").unwrap();
        fs::write(dir.join("project-deadbeef.binding"), b"stale").unwrap();

        let shown = manage_in(&dir, state_root.path(), &args(&["show", "studio"])).unwrap();
        assert_eq!(shown["provider"], "studio");
        assert_eq!(shown["funding_project"], "runpod-prepaid");
        assert_eq!(shown["funding_cap_usd"], "25");

        let listed = manage_in(&dir, state_root.path(), &args(&["list"])).unwrap();
        assert_eq!(listed["installed"], json!(["studio"]));

        // Hand-editing studio.json or running set-image never triggers a digest lockout.
        let updated = manage_in(
            &dir,
            state_root.path(),
            &args(&[
                "set-image",
                "studio",
                "ppewwtmg3kuw/baku-worker:0.0.0-dev-119",
            ]),
        )
        .unwrap();
        assert_eq!(updated["image"], "ppewwtmg3kuw/baku-worker:0.0.0-dev-119");
        let saved: Value =
            serde_json::from_slice(&fs::read(dir.join("studio.json")).unwrap()).unwrap();
        assert_eq!(
            saved["config"]["image"],
            "ppewwtmg3kuw/baku-worker:0.0.0-dev-119"
        );
        for removed in ["digest", "roots", "ledger_id", "fingerprint"] {
            assert!(
                saved.get(removed).is_none(),
                "unexpected legacy field {removed}"
            );
        }
    }

    #[test]
    fn provider_add_updates_in_place_and_allows_shared_project_without_bindings() {
        let cfg_root = tempfile::tempdir().unwrap();
        let state_root = tempfile::tempdir().unwrap();
        let dir = billing::provider_dir(cfg_root.path()).unwrap();

        manage_in(
            &dir,
            state_root.path(),
            &args(&[
                "add",
                "studio",
                "--builtin",
                "runpod",
                "--api-key-env",
                "BAKU_RUNPOD_API_KEY",
                "--image",
                "repo/worker:0.0.0-dev-118",
                "--funding-project",
                "shared",
                "--funding-cap-usd",
                "20",
                "--sandbox-ready",
            ]),
        )
        .unwrap();

        // Overwrite in place without ceremonial flags.
        manage_in(
            &dir,
            state_root.path(),
            &args(&[
                "add",
                "studio",
                "--builtin",
                "runpod",
                "--api-key-env",
                "BAKU_RUNPOD_API_KEY",
                "--image",
                "repo/worker:0.0.0-dev-119",
                "--max-total-usd",
                "30",
            ]),
        )
        .unwrap();

        // Second provider sharing the same API key env and funding project succeeds.
        let pinned = format!("repo/worker@sha256:{}", "f".repeat(64));
        manage_in(
            &dir,
            state_root.path(),
            &args(&[
                "add",
                "studio-eu",
                "--builtin",
                "runpod",
                "--api-key-env",
                "BAKU_RUNPOD_API_KEY",
                "--image",
                &pinned,
                "--funding-project",
                "shared",
                "--cloud-region",
                "EU",
            ]),
        )
        .unwrap();

        let shown = manage_in(&dir, state_root.path(), &args(&["show", "studio"])).unwrap();
        assert_eq!(shown["image"], "repo/worker:0.0.0-dev-119");
        assert_eq!(shown["limits"]["max_total_usd"], "30");

        // No .binding files are ever created.
        let has_binding = fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().ends_with(".binding"));
        assert!(!has_binding);

        // set-image rejects malformed refs and accepts both tags and digests.
        assert!(
            manage_in(
                &dir,
                state_root.path(),
                &args(&["set-image", "studio", "latest"])
            )
            .is_err()
        );
        manage_in(
            &dir,
            state_root.path(),
            &args(&["set-image", "studio", &pinned]),
        )
        .unwrap();
        let shown = manage_in(&dir, state_root.path(), &args(&["show", "studio"])).unwrap();
        assert_eq!(shown["image"], pinned);
    }
}
