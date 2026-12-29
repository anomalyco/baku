use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    Quick,
    Standard,
    Nightmare,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "quick" => Ok(Self::Quick),
            "standard" => Ok(Self::Standard),
            "nightmare" => Ok(Self::Nightmare),
            _ => anyhow::bail!("unknown profile {s:?}; expected quick, standard or nightmare"),
        }
    }
}

impl std::fmt::Display for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Quick => "quick",
            Self::Standard => "standard",
            Self::Nightmare => "nightmare",
        })
    }
}

impl std::str::FromStr for Profile {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub run: Run,
    pub home: Home,
    #[serde(default)]
    pub workers: Vec<Worker>,
    pub watchers: Vec<Watcher>,
    #[serde(default)]
    pub providers: Vec<Provider>,
    pub workloads: Vec<Workload>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    #[serde(default)]
    pub scenarios: Vec<String>,
    pub profile: Profile,
    pub output_dir: PathBuf,
    pub timeout_s: u64,
    pub max_usd: f64,
    pub strict_parity_db: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Home {
    pub host: String,
    pub ba_bin: String,
    pub device: String,
    pub workdir: PathBuf,
    #[serde(default)]
    pub extra_env: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    pub name: String,
    pub transport: String,
    pub host: String,
    pub ba_bin: String,
    pub device: String,
    #[serde(default)]
    pub faults: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    pub name: String,
    pub builtin: String,
    pub api_key_env: String,
    pub image: String,
    pub preset: String,
    pub count: u32,
    pub max_usd: f64,
    pub max_usd_per_hour: f64,
    pub delete_hook: Option<String>,
    pub list_cmd: Option<String>,
    pub delete_cmd: Option<String>,
    pub funding_project: String,
    /// Custom adapter descriptor accepted by `ba farm provider add --file`.
    pub provider_file: Option<String>,
    pub origin: Option<String>,
    #[serde(default)]
    pub cloud_region: Option<String>,
    #[serde(default)]
    pub cloud_volume: Option<String>,
    #[serde(default)]
    pub cloud_only: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Watcher {
    pub name: String,
    pub kind: String,
    pub host: String,
    pub binary: String,
    pub count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    pub name: String,
    pub scene: String,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub frames: u32,
    pub chunk_size: u32,
    pub calibration: String,
}

impl Config {
    pub fn local_only() -> Self {
        Self::parse(include_str!("../examples/local-only.toml")).expect("checked local profile")
    }
    pub fn parse(text: &str) -> Result<Self> {
        let cfg: Self = if text.trim_start().starts_with('{') {
            serde_json::from_str(text).context("invalid JSON configuration")?
        } else {
            toml::from_str(text).map_err(|e| anyhow::anyhow!("invalid TOML: {}", e.message()))?
        };
        cfg.validate()?;
        Ok(cfg)
    }
    pub fn validate(&self) -> Result<()> {
        let run = &self.run;
        for scenario in &run.scenarios {
            let Some(canon) = canonical_scenario(scenario) else {
                anyhow::bail!("unknown or inapplicable scenario {scenario}");
            };
            let eligible = match canon {
                "F1" | "F2" | "F3" => self
                    .workers
                    .iter()
                    .any(|l| l.faults.iter().any(|f| fault_id(f) == canon)),
                "F4" => self.providers.iter().any(|p| p.count >= 3),
                "F6" | "G8" => !self.providers.is_empty(),
                "F5" | "F7" | "F8" | "F9" | "F10" | "F11" | "G1" | "G2" | "G3" | "G4" | "G5"
                | "G6" | "G7" | "G9" | "G10" | "G11" | "G12" | "G13" | "H1" | "H2" | "H3"
                | "H4" => true,
                _ => false,
            };
            ensure!(eligible, "unknown or inapplicable scenario {scenario}");
        }
        ensure!(
            (1..=604800).contains(&run.timeout_s)
                && (0.0..=1_000_000.0).contains(&run.max_usd)
                && (0.0..=200.0).contains(&run.strict_parity_db),
            "invalid timeout, budget or parity threshold"
        );
        ensure!(
            !run.output_dir.as_os_str().is_empty() && !self.home.workdir.as_os_str().is_empty(),
            "missing work or output directory"
        );
        ensure!(
            host(&self.home.host) && bin(&self.home.ba_bin) && device(&self.home.device),
            "invalid Home host, binary or device"
        );
        for (key, value) in &self.home.extra_env {
            ensure!(
                env_key(key)
                    && !value.contains('\0')
                    && !matches!(
                        key.as_str(),
                        "PATH"
                            | "HOME"
                            | "BAKU_CONFIG"
                            | "BAKU_RUNTIME_DIR"
                            | "BAKU_STATE_DIR"
                            | "BAKU_FRAME_STORE"
                    ),
                "invalid or reserved environment name"
            );
        }
        ensure!(
            !self.workers.is_empty() || !self.providers.is_empty(),
            "configure at least one paired worker or cloud provider; use a local CPU worker for loopback"
        );
        ensure!(!self.workloads.is_empty(), "missing workload");
        let mut names = HashSet::new();
        for name in self
            .workers
            .iter()
            .map(|l| &l.name)
            .chain(self.providers.iter().map(|p| &p.name))
            .chain(self.watchers.iter().map(|w| &w.name))
            .chain(self.workloads.iter().map(|w| &w.name))
        {
            ensure!(
                safe(name) && name.len() <= 64 && names.insert(name),
                "unsafe or duplicate topology name"
            );
        }
        for l in &self.workers {
            ensure!(
                matches!((l.transport.as_str(), l.host.as_str()), ("local", "local"))
                    || (l.transport == "ssh" && l.host != "local" && host(&l.host)),
                "invalid transport for {}",
                l.name
            );
            ensure!(
                device(&l.device) && bin(&l.ba_bin),
                "invalid device or binary for {}",
                l.name
            );
            let mut faults = HashSet::new();
            for f in &l.faults {
                ensure!(
                    matches!(
                        f.as_str(),
                        "flap" | "stale_freeze" | "sigkill" | "child_kill"
                    ) && faults.insert(f),
                    "invalid or repeated fault for {}",
                    l.name
                );
            }
        }
        let mut count = 0;
        for w in &self.watchers {
            ensure!(
                bin(&w.binary) && (1..=64).contains(&w.count),
                "invalid watcher {}",
                w.name
            );
            match w.kind.as_str() {
                "unix" => ensure!(w.host == "local", "unix watcher must run on Home"),
                "iroh" | "baku_ui" => ensure!(
                    self.workers.iter().any(|l| l.host == w.host),
                    "watcher needs a paired worker"
                ),
                _ => anyhow::bail!("unknown watcher type"),
            }
            if w.kind != "baku_ui" {
                count += w.count;
            }
        }
        ensure!((30..=64).contains(&count), "configure 30–64 watch streams");
        let mut budget = 0.0;
        for p in &self.providers {
            ensure!(
                p.max_usd_per_hour.is_finite()
                    && p.max_usd_per_hour > 0.0
                    && p.max_usd > 0.0
                    && (1..=32).contains(&p.count),
                "invalid provider limits"
            );
            budget += p.max_usd;
            ensure!(
                p.api_key_env.starts_with("BAKU_")
                    && p.api_key_env.ends_with("_API_KEY")
                    && env_key(&p.api_key_env)
                    && safe(&p.preset)
                    && safe(&p.funding_project),
                "invalid provider or funding project"
            );
            if let Some(region) = &p.cloud_region {
                ensure!(valid_cloud_region(region), "invalid provider cloud_region");
            }
            if let Some(volume) = &p.cloud_volume {
                ensure!(valid_cloud_volume(volume), "invalid provider cloud_volume");
            }
            match p.builtin.as_str() {
                "runpod" => ensure!(
                    p.image
                        .split_once("@sha256:")
                        .is_some_and(|(name, d)| !name.is_empty()
                            && d.len() == 64
                            && d.bytes().all(|b| b.is_ascii_hexdigit())),
                    "pin the worker image by digest"
                ),
                "custom" => ensure!(
                    p.provider_file.as_deref().is_some_and(|s| !s.is_empty())
                        && p.origin
                            .as_deref()
                            .is_some_and(|s| s.starts_with("https://"))
                        && p.list_cmd.as_deref().is_some_and(|s| !s.trim().is_empty())
                        && p.delete_cmd
                            .as_ref()
                            .or(p.delete_hook.as_ref())
                            .is_some_and(|s| !s.trim().is_empty()),
                    "custom provider needs provider_file, HTTPS origin, list_cmd and delete_cmd or delete_hook"
                ),
                _ => anyhow::bail!("unknown provider"),
            }
        }
        ensure!(
            budget <= run.max_usd,
            "combined provider caps exceed run budget"
        );
        for w in &self.workloads {
            ensure!(
                matches!(w.scene.as_str(), "synthetic" | "physics")
                    || w.scene.ends_with(".blend")
                    || w.scene.ends_with(".blood"),
                "invalid scene"
            );
            ensure!(
                (4..=65536).contains(&w.width)
                    && (4..=65536).contains(&w.height)
                    && (16384..=64000000).contains(&(u64::from(w.width) * u64::from(w.height))),
                "scene dimensions outside distributed-render limits"
            );
            ensure!(
                (1..=16777216).contains(&w.samples)
                    && (2..=100000).contains(&w.frames)
                    && (1..=10000).contains(&w.chunk_size)
                    && matches!(w.calibration.as_str(), "default" | "strict" | "off"),
                "invalid render settings"
            );
        }
        Ok(())
    }
}

fn safe(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}
fn host(s: &str) -> bool {
    s.split_once('@')
        .map_or_else(|| safe(s), |(user, machine)| safe(user) && safe(machine))
}
fn bin(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./+".contains(&b))
}
fn env_key(s: &str) -> bool {
    !s.is_empty()
        && !s.as_bytes()[0].is_ascii_digit()
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}
fn device(s: &str) -> bool {
    matches!(s, "CPU" | "CUDA" | "METAL" | "OPTIX")
}

pub fn canonical_scenario(raw: &str) -> Option<&'static str> {
    match raw.trim() {
        "F1" => Some("F1"),
        "F2" => Some("F2"),
        "F3" => Some("F3"),
        "F4" => Some("F4"),
        "F5" => Some("F5"),
        "F6" => Some("F6"),
        "F7" => Some("F7"),
        "F8" => Some("F8"),
        "F9" => Some("F9"),
        "F10" => Some("F10"),
        "F11" => Some("F11"),
        "G1" | "async_late_join_p2p_swarm" => Some("G1"),
        "G2" | "cloud_only_and_crosscheck_fault" => Some("G2"),
        "G3" | "high_rtt_bdp_and_ttl_renewal" | "residential_uplink_high_rtt" => Some("G3"),
        "G4" | "nonblocking_status_storm" => Some("G4"),
        "G5" | "short_job_upload_eta_guard" => Some("G5"),
        "G6" | "runpod_region_and_volume_wiring" => Some("G6"),
        "G7" | "portable_ext_p2p_chaos" => Some("G7"),
        "G8" | "reconcile_null_id_wedge_chaos" => Some("G8"),
        "G9" | "lan_peer_cloud_broker" => Some("G9"),
        "G10" | "cloud_in_dc_remote_run" => Some("G10"),
        "G11" | "remote_run_p2p_kill_telemetry" => Some("G11"),
        "G12" | "url_ext_and_multi_cluster_p2p" => Some("G12"),
        "G13" | "udp_loss_jitter_and_cut_chaos" => Some("G13"),
        "H1" | "warm_exr_chaos" => Some("H1"),
        "H2" | "preview_bku1_chaos" => Some("H2"),
        "H3" | "physics_farm_chaos" => Some("H3"),
        "H4" | "dual_role_frame_chaos" => Some("H4"),
        _ => None,
    }
}

fn valid_cloud_region(s: &str) -> bool {
    let trimmed = s.trim();
    !trimmed.is_empty()
        && trimmed.len() <= 256
        && trimmed.split(',').all(|part| {
            !part.is_empty()
                && part.len() <= 64
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        })
}

fn valid_cloud_volume(s: &str) -> bool {
    let (id, mount) = match s.split_once(':') {
        Some((id, mount)) => (id, Some(mount)),
        None => (s, None),
    };
    let id_ok = (1..=128).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    let mount_ok = mount.is_none_or(|m| {
        (2..=128).contains(&m.len())
            && m.starts_with('/')
            && !m.ends_with('/')
            && !m.contains("//")
            && !m.split('/').any(|seg| matches!(seg, "." | ".."))
            && m.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.'))
    });
    id_ok && mount_ok
}

pub(crate) fn fault_id(fault: &str) -> &'static str {
    match fault {
        "flap" => "F1",
        "stale_freeze" => "F2",
        _ => "F3",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn examples_and_budget_boundaries() {
        let cfg = Config::local_only();
        assert!(cfg.providers.is_empty());
        Config::parse(&serde_json::to_string(&cfg).unwrap()).unwrap();
        let mut hybrid = Config::parse(include_str!("../examples/hybrid-lan-cloud.toml")).unwrap();
        hybrid.run.max_usd = 0.0;
        assert!(hybrid.validate().is_err());
        hybrid.providers.clear();
        hybrid.workers[0].host = "-V".into();
        assert!(hybrid.validate().is_err());
    }

    #[test]
    fn new_gate_aliases_and_cloud_placement_options_validate() {
        let mut cfg = Config::local_only();
        cfg.run.scenarios = vec![
            "G1".into(),
            "cloud_only_and_crosscheck_fault".into(),
            "residential_uplink_high_rtt".into(),
            "nonblocking_status_storm".into(),
            "short_job_upload_eta_guard".into(),
            "runpod_region_and_volume_wiring".into(),
            "G7".into(),
            "portable_ext_p2p_chaos".into(),
            "G9".into(),
            "lan_peer_cloud_broker".into(),
            "G10".into(),
            "cloud_in_dc_remote_run".into(),
            "G11".into(),
            "remote_run_p2p_kill_telemetry".into(),
        ];
        cfg.validate().unwrap();
        assert_eq!(canonical_scenario("lan_peer_cloud_broker"), Some("G9"));
        assert_eq!(canonical_scenario("cloud_in_dc_remote_run"), Some("G10"));
        assert_eq!(
            canonical_scenario("remote_run_p2p_kill_telemetry"),
            Some("G11")
        );

        let mut hybrid = Config::parse(include_str!("../examples/hybrid-lan-cloud.toml")).unwrap();
        hybrid.providers[0].cloud_region = Some("EU-RO-1,EU-NL-1".into());
        hybrid.providers[0].cloud_volume = Some("vol_eu_01:/runpod-volume".into());
        hybrid.providers[0].cloud_only = true;
        hybrid.validate().unwrap();

        hybrid.providers[0].cloud_region = Some("../bad".into());
        assert!(hybrid.validate().is_err());
        hybrid.providers[0].cloud_region = Some("EU".into());
        hybrid.providers[0].cloud_volume = Some("vol_eu_01:../escape".into());
        assert!(hybrid.validate().is_err());
    }

    #[test]
    fn h_scenarios_cloud_only_and_blood_workloads_validate() {
        let mut cfg = Config::local_only();
        cfg.run.scenarios = vec![
            "H1".into(),
            "warm_exr_chaos".into(),
            "H2".into(),
            "preview_bku1_chaos".into(),
            "H3".into(),
            "physics_farm_chaos".into(),
            "H4".into(),
            "dual_role_frame_chaos".into(),
        ];
        cfg.validate().unwrap();
        assert_eq!(canonical_scenario("warm_exr_chaos"), Some("H1"));
        assert_eq!(canonical_scenario("preview_bku1_chaos"), Some("H2"));
        assert_eq!(canonical_scenario("physics_farm_chaos"), Some("H3"));
        assert_eq!(canonical_scenario("dual_role_frame_chaos"), Some("H4"));
        assert_eq!(canonical_scenario("portable_ext_p2p_chaos"), Some("G7"));
        assert_eq!(canonical_scenario("reconcile_null_id_wedge_chaos"), Some("G8"));
        assert_eq!(canonical_scenario("H99"), None);
        let mut g8_local = Config::local_only();
        g8_local.run.scenarios = vec!["G8".into()];
        assert!(g8_local.validate().is_err());
        let mut g8_cloud = Config::parse(include_str!("../examples/cloud-only.toml")).unwrap();
        g8_cloud.run.scenarios = vec!["G8".into(), "reconcile_null_id_wedge_chaos".into()];
        g8_cloud.validate().unwrap();

        cfg.workloads[0].scene = "physics".into();
        cfg.validate().unwrap();
        cfg.workloads[0].scene = "/assets/shot.blood".into();
        cfg.validate().unwrap();
        cfg.workloads[0].scene = "/assets/legacy.js".into();
        assert!(cfg.validate().is_err());

        let mut cloud_only = Config::parse(include_str!("../examples/cloud-only.toml")).unwrap();
        assert!(cloud_only.workers.is_empty());
        assert!(!cloud_only.providers.is_empty());
        assert!(cloud_only.providers[0].cloud_only);
        cloud_only.providers.clear();
        assert!(cloud_only.validate().is_err());
    }

    #[test]
    fn hybrid_example_primary_workload_sized_for_gpu_fault_windows() {
        let hybrid = Config::parse(include_str!("../examples/hybrid-lan-cloud.toml")).unwrap();
        let primary = &hybrid.workloads[0];
        assert_eq!((primary.width, primary.height), (1280, 720));
        assert_eq!(primary.samples, 256);
        assert_eq!(primary.frames, 120);
    }
}
