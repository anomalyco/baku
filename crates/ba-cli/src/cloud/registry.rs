//! Installation is an operator action. A provider document is never permitted to choose
//! a credential, an account, or the location of its spending history.
use super::{Config, Flags, Globals, Preset, billing, key, key_name, micro};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::platform;
use ba_supervisor::{FileLock, durable};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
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

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Registered {
    config: Config,
    project: String,
    fingerprint: String,
    ledger_id: String,
    roots: String,
    digest: String,
}

fn fingerprint(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}
fn digest(config: &Config) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(config)?)))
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
fn valid_image(s: &str) -> bool {
    s.split_once("@sha256:").is_some_and(|(image, hash)| {
        (1..=255).contains(&image.len())
            && image
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-/".contains(&b))
            && image.split('/').all(label)
            && hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
    })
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
    let invalid = || anyhow::anyhow!("invalid provider JSON; check version, fields and types");
    let text = std::str::from_utf8(&bytes).map_err(|_| invalid())?;
    let parsed = serde_json::from_str(text).map_err(|_| invalid())?;
    // Serde rejects duplicate struct fields, but maps (including body
    // destinations and machine presets) otherwise silently take the last one.
    super::http::parse_json_strict(text).map_err(|_| invalid())?;
    Ok(parsed)
}

impl Config {
    pub(super) fn policy(&self) -> Result<billing::Limits> {
        let l = &self.limits;
        let total = micro(&l.max_total_usd)?;
        let cap = micro(&self.funding_cap_usd)?;
        ensure!(
            cap <= total,
            "the independent project cap must not exceed max_total_usd"
        );
        ensure!(
            (1..=ba_protocol::farm::MAX_PEERS as u32).contains(&l.max_instances)
                && (10..=86_400).contains(&l.max_lifetime_s)
                && (1..=l.max_lifetime_s).contains(&l.idle_shutdown_s),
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
        ensure!(
            valid_image(&self.image),
            "use a worker image pinned by @sha256:<64 hex digits>"
        );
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

fn roots(g: &Globals, state: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    let runtime = crate::session::runtime_root(g);
    check_base(&runtime)?;
    for base in [
        state.canonicalize()?,
        directory()?.canonicalize()?,
        runtime,
        ba_protocol::BaConfig::config_path(),
    ] {
        hash.update(base.as_os_str().as_encoded_bytes());
        hash.update([0]);
    }
    Ok(format!("{hash:x}", hash = hash.finalize()))
}

fn store(name: &str) -> Result<billing::Store> {
    let base = platform::state_dir();
    check_base(&base)?;
    Ok(billing::Store::open(&base, name)?)
}
fn path(dir: &Path, name: &str) -> Result<PathBuf> {
    ensure!(
        valid_name(name),
        "use a lowercase provider name with letters, numbers and hyphens"
    );
    Ok(dir.join(format!("{name}.json")))
}

// These tiny accounting anchors survive `provider rm`. An alias or changing
// BAKU_STATE_DIR must not reset cumulative spend, even between registrations.
// Canonicalize the origin so case and an explicit default port are immaterial.
fn bind(dir: &Path, reg: &Registered, install: bool) -> Result<()> {
    ensure!(
        reg.fingerprint.len() == 64
            && reg.fingerprint.bytes().all(|b| b.is_ascii_hexdigit())
            && label(&reg.project),
        "invalid funding registration"
    );
    let origin = url::Url::parse(&reg.config.adapter.origin)?
        .origin()
        .ascii_serialization();
    let project = fingerprint(&format!("{origin}\0{}", reg.project.to_ascii_lowercase()));
    let value = format!("{}:{}:{project}", reg.ledger_id, reg.roots);
    let mut missing = Vec::new();
    for name in [
        format!("project-{project}.binding"),
        format!("credential-{}.binding", reg.fingerprint),
    ] {
        let file = dir.join(name);
        ensure!(!file.is_symlink(), "invalid funding binding");
        if install && !file.try_exists()? {
            missing.push(file);
        } else {
            ensure!(
                fs::metadata(&file)?.is_file()
                    && fs::metadata(&file)?.len() == value.len() as u64
                    && fs::read(&file)? == value.as_bytes(),
                "funding scope belongs to a different ledger; use its original name and roots"
            );
        }
    }
    for file in missing {
        durable::write_atomic(&file, value.as_bytes())?;
    }
    Ok(())
}

fn load(g: &Globals, dir: &Path, name: &str) -> Result<(Registered, billing::Store)> {
    let reg: Registered = read(&path(dir, name)?)
        .context("provider not installed or invalid; see ba farm provider list")?;
    let store = store(name)?;
    ensure!(
        reg.ledger_id == store.ledger.provider_id && reg.roots == roots(g, store.directory())?,
        "wrong farm roots or missing spending ledger; restore the original state"
    );
    ensure!(
        reg.digest == digest(&reg.config)?,
        "installed provider changed outside farm administration"
    );
    reg.config.validate()?;
    bind(dir, &reg, false)?;
    Ok((reg, store))
}

/// The spawning controller holds the ledger lock, so perform only read-only
/// checks here. Recheck everything under the lock in `open` before each sweep.
pub(super) fn watcher_lock(g: &Globals, name: &str) -> Result<PathBuf> {
    let dir = directory()?;
    let reg: Registered = read(&path(&dir, name)?)?;
    let state = billing::ledger_dir(&platform::state_dir())?;
    ensure!(
        reg.roots == roots(g, &state)?
            && reg.fingerprint == fingerprint(key(&reg.config.api_key_env)?),
        "reaper does not have the registered roots and credential"
    );
    bind(&dir, &reg, false)?;
    Ok(state.join(format!("{name}.reaper")))
}

/// Registration and ledger locks are always acquired in this order. A reaper never
/// switches to the credentials of a newly installed provider with the same name.
pub(super) fn open(g: &Globals, name: &str, auth: bool) -> Result<(Config, billing::Store)> {
    let dir = directory()?;
    let _lock = FileLock::acquire(&dir.join("registry.lock"))?;
    let (reg, store) = load(g, &dir, name)?;
    if auth {
        ensure!(
            reg.fingerprint == fingerprint(key(&reg.config.api_key_env)?),
            "credential does not match the funded provider registration"
        );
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

fn save(path: &Path, mut reg: Registered) -> Result<()> {
    reg.digest = digest(&reg.config)?;
    let data = serde_json::to_vec_pretty(&reg)?;
    ensure!(data.len() as u64 <= MAX_CONFIG, "provider file too large");
    Ok(durable::write_atomic(path, &data)?)
}

fn add(g: &Globals, dir: &Path, name: &str, mut f: Flags) -> Result<Value> {
    let target = path(dir, name)?;
    ensure!(
        !target.try_exists()? && !target.is_symlink(),
        "provider already installed"
    );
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
    let project = f.need("--funding-project")?;
    ensure!(
        label(&project),
        "expected a dedicated funded project identifier"
    );
    config.funding_cap_usd = f.need("--funding-cap-usd")?;
    ensure!(
        f.take("--sandbox-ready").is_some(),
        "confirm the host supports Baku containment with --sandbox-ready"
    );
    let limits = &mut config.limits;
    if let Some(v) = f.take("--max-instances") {
        limits.max_instances = v.parse()?
    }
    if let Some(v) = f.take("--max-usd-per-hour") {
        limits.max_usd_per_hour = v
    }
    if let Some(v) = f.take("--max-total-usd") {
        limits.max_total_usd = v
    }
    if let Some(v) = f.take("--idle-shutdown-s") {
        limits.idle_shutdown_s = v.parse()?
    }
    if let Some(v) = f.take("--max-lifetime-s") {
        limits.max_lifetime_s = v.parse()?
    }
    let region_a = f.take("--cloud-region");
    let region_b = f.take("--region");
    ensure!(
        !(region_a.is_some() && region_b.is_some()),
        "specify at most one of --cloud-region or --region"
    );
    let region = region_a.or(region_b);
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
    let credential = key(&config.api_key_env)?;
    let fingerprint = fingerprint(credential);
    let text = serde_json::to_string(&config)?;
    ensure!(
        !text.contains(credential) && !project.contains(credential),
        "credential cannot occur in provider metadata"
    );
    let store = store(name)?;
    ensure!(
        store.ledger.instances.is_empty(),
        "provider has outstanding liabilities"
    );
    let reg = Registered {
        config,
        project,
        fingerprint,
        ledger_id: store.ledger.provider_id.clone(),
        roots: roots(g, store.directory())?,
        digest: String::new(),
    };
    store.save()?;
    bind(dir, &reg, true)?;
    save(&target, reg)?;
    Ok(json!({"installed":name}))
}

pub(super) fn manage(g: &Globals, args: &[String]) -> Result<Value> {
    let dir = directory()?;
    let _lock = FileLock::acquire(&dir.join("registry.lock"))?;
    match args {
        [op] if op == "list" => Ok(
            json!({"builtins":BUILTINS.iter().map(|(n,_)|n).collect::<Vec<_>>(),"installed":registrations(&dir)?}),
        ),
        [op, name, rest @ ..] if op == "add" => add(g, &dir, name, Flags::split(rest, false)?.0),
        [op, name] if op == "show" => {
            let (reg, _) = load(g, &dir, name)?;
            let c = reg.config;
            Ok(
                json!({"provider":name,"origin":c.adapter.origin,"image":c.image,"namespace":c.namespace,
                "presets":c.presets,"limits":c.limits,"funding_cap_usd":c.funding_cap_usd,"funding_project":reg.project}),
            )
        }
        [op, name] if op == "rm" => {
            let (_, store) = load(g, &dir, name)?;
            ensure!(store.ledger.instances.is_empty(), "run ba farm down first");
            durable::remove_file(&path(&dir, name)?)?;
            Ok(json!({"removed":name}))
        }
        [op, name, preset, rest @ ..] if op == "preset" && !rest.is_empty() => {
            let (mut reg, store) = load(g, &dir, name)?;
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
            let region_a = f.take("--cloud-region");
            let region_b = f.take("--region");
            ensure!(
                !(region_a.is_some() && region_b.is_some()),
                "specify at most one of --cloud-region or --region"
            );
            if let Some(r) = region_a.or(region_b) {
                machine.region = r;
            }
            if let Some(spec) = f.take("--cloud-volume") {
                let (id, mount) = super::parse_cloud_volume(&spec)?;
                machine.volume_id = id;
                machine.volume_mount = mount;
            }
            if let Some(v) = f.take("--volume-id") {
                machine.volume_id = v;
            }
            if let Some(v) = f.take("--volume-mount") {
                machine.volume_mount = v;
            }
            f.finish()?;
            reg.config.presets.insert(preset.clone(), machine);
            reg.config.validate()?;
            save(&path(&dir, name)?, reg)?;
            Ok(json!({"provider":name,"preset":preset}))
        }
        _ => bail!("expected provider list, add, show, preset or rm; see ba farm --help"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_and_root_changes_cannot_rebind_a_funded_project() {
        let dir = tempfile::tempdir().unwrap();
        let mut reg = Registered {
            config: serde_json::from_str(BUILTINS[0].1).unwrap(),
            project: "workspace".into(),
            fingerprint: fingerprint("sample"),
            ledger_id: "original".into(),
            roots: "scope".into(),
            digest: String::new(),
        };
        bind(dir.path(), &reg, true).unwrap();
        reg.config.adapter.origin.push_str(":443");
        bind(dir.path(), &reg, false).unwrap();
        reg.roots = "other".into();
        assert!(bind(dir.path(), &reg, true).is_err());
        reg.roots = "scope".into();
        reg.ledger_id = "another".into();
        reg.project = "another-name".into();
        assert!(bind(dir.path(), &reg, true).is_err());
        reg.project = "workspace".into();
        reg.fingerprint = fingerprint("changed");
        assert!(bind(dir.path(), &reg, true).is_err());
    }

    #[test]
    fn builtins_use_the_custom_decoder() {
        for (_, text) in BUILTINS
            .iter()
            .copied()
            .chain([("custom", include_str!("providers/custom.json"))])
        {
            let mut c: Config = serde_json::from_str(text).unwrap();
            c.image = format!("example.org/team/worker@sha256:{}", "a".repeat(64));
            c.api_key_env = "BAKU_TEST_API_KEY".into();
            c.funding_cap_usd = c.limits.max_total_usd.clone();
            c.namespace = "test".into();
            c.validate().unwrap();
        }
        assert!(!valid_image("latest"));
        assert!(!valid_name("../cloud"));
    }
}
