//! Canonical cluster locality for hierarchical P2P routing.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

pub const ENV_CLUSTER_ID: &str = "BAKU_CLUSTER_ID";
pub const ENV_CLUSTER_PROVIDER: &str = "BAKU_CLOUD_PROVIDER";
pub const ENV_CLUSTER_REGION: &str = "BAKU_CLOUD_REGION";
pub const LAN_CLUSTER: &str = "lan";
pub const DEFAULT_CLOUD_CLUSTER: &str = "cloud:default";
pub const MAX_CLUSTER_ID_LEN: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Locality {
    pub cluster_id: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SourceTier {
    SameCluster = 0,
    CrossDc = 1,
    CrossLanWan = 2,
}

impl Default for Locality {
    fn default() -> Self {
        Self::lan()
    }
}

impl Locality {
    pub fn lan() -> Self {
        Self {
            cluster_id: LAN_CLUSTER.to_owned(),
        }
    }

    pub fn default_cloud() -> Self {
        Self {
            cluster_id: DEFAULT_CLOUD_CLUSTER.to_owned(),
        }
    }

    pub fn cloud(provider: &str, region: Option<&str>) -> Result<Self> {
        let provider = provider.trim();
        let region = region.map(str::trim).filter(|region| !region.is_empty());
        let raw = match region {
            Some(region) => format!("cloud:{provider}:{region}"),
            None => format!("cloud:{provider}"),
        };
        Self::parse(&raw)
    }

    pub fn parse(raw: &str) -> Result<Self> {
        let cluster_id = raw.trim().to_ascii_lowercase();
        ensure!(
            !cluster_id.is_empty() && cluster_id.len() <= MAX_CLUSTER_ID_LEN,
            "cluster id must be 1..={MAX_CLUSTER_ID_LEN} bytes"
        );
        ensure!(
            cluster_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-')),
            "cluster id contains invalid characters"
        );
        ensure!(
            !cluster_id.starts_with(':')
                && !cluster_id.ends_with(':')
                && !cluster_id.contains("::"),
            "cluster id contains an empty colon segment"
        );
        Ok(Self { cluster_id })
    }

    pub fn is_lan(&self) -> bool {
        self.cluster_id == LAN_CLUSTER
    }

    pub fn is_remote(&self) -> bool {
        !self.is_lan()
    }

    pub fn same_cluster(&self, other: &Self) -> bool {
        self.cluster_id == other.cluster_id
    }

    pub fn from_env_or_default(is_cloud: bool) -> Self {
        let env = |name: &str| {
            std::env::var(name)
                .ok()
                .filter(|value| !value.trim().is_empty())
        };
        if let Some(raw) = env(ENV_CLUSTER_ID)
            && let Ok(locality) = Self::parse(&raw)
        {
            return locality;
        }
        if let Some(provider) = env(ENV_CLUSTER_PROVIDER) {
            let region = env(ENV_CLUSTER_REGION);
            if let Ok(locality) = Self::cloud(&provider, region.as_deref()) {
                return locality;
            }
        }
        if let Some(dc) = env("RUNPOD_DC_ID")
            && let Ok(locality) = Self::cloud("runpod", Some(&dc))
        {
            return locality;
        }
        if is_cloud {
            Self::default_cloud()
        } else {
            Self::lan()
        }
    }
}

pub fn source_tier(consumer: &Locality, source: &Locality) -> SourceTier {
    if consumer.same_cluster(source) {
        SourceTier::SameCluster
    } else if consumer.is_remote() && source.is_remote() {
        SourceTier::CrossDc
    } else {
        SourceTier::CrossLanWan
    }
}

pub fn source_tier_str(consumer: &str, source: &str) -> SourceTier {
    if consumer == source {
        SourceTier::SameCluster
    } else if consumer != LAN_CLUSTER && source != LAN_CLUSTER {
        SourceTier::CrossDc
    } else {
        SourceTier::CrossLanWan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_canonicalizes_and_validates() -> Result<()> {
        let loc = Locality::parse("  Cloud:RunPod:US-KS-2  ")?;
        assert_eq!(loc.cluster_id, "cloud:runpod:us-ks-2");
        assert_eq!(Locality::parse(" LAN ")?, Locality::lan());
        assert_eq!(Locality::parse("a.b_c-d:e")?.cluster_id, "a.b_c-d:e");
        assert!(Locality::parse("").is_err());
        assert!(Locality::parse("   ").is_err());
        assert!(Locality::parse(":cloud").is_err());
        assert!(Locality::parse("cloud:").is_err());
        assert!(Locality::parse("cloud::x").is_err());
        assert!(Locality::parse("cloud x").is_err());
        assert!(Locality::parse("cloud/x").is_err());
        assert!(Locality::parse(&"a".repeat(MAX_CLUSTER_ID_LEN + 1)).is_err());
        assert_eq!(
            Locality::parse(&"a".repeat(MAX_CLUSTER_ID_LEN))?
                .cluster_id
                .len(),
            MAX_CLUSTER_ID_LEN
        );
        assert_eq!(
            Locality::cloud("runpod", Some("US-KS-2"))?.cluster_id,
            "cloud:runpod:us-ks-2"
        );
        assert_eq!(Locality::cloud("aws", None)?.cluster_id, "cloud:aws");
        assert_eq!(Locality::cloud("aws", Some("  "))?.cluster_id, "cloud:aws");
        assert_eq!(Locality::default(), Locality::lan());
        assert_eq!(Locality::default_cloud().cluster_id, DEFAULT_CLOUD_CLUSTER);
        Ok(())
    }

    #[test]
    fn lan_and_remote_classification() {
        let lan = Locality::lan();
        let cloud = Locality::default_cloud();
        assert!(lan.is_lan());
        assert!(!lan.is_remote());
        assert!(!cloud.is_lan());
        assert!(cloud.is_remote());
        assert!(lan.same_cluster(&Locality::parse("lan").unwrap()));
        assert!(!lan.same_cluster(&cloud));
    }

    #[test]
    fn source_tier_classifies_same_dc_and_wan() {
        let lan = Locality::lan();
        let a = Locality::parse("cloud:runpod:us-ks-2").unwrap();
        let b = Locality::parse("cloud:runpod:eu-ro-1").unwrap();
        assert_eq!(source_tier(&a, &a), SourceTier::SameCluster);
        assert_eq!(source_tier(&a, &b), SourceTier::CrossDc);
        assert_eq!(source_tier(&lan, &a), SourceTier::CrossLanWan);
        assert_eq!(source_tier(&a, &lan), SourceTier::CrossLanWan);
        assert_eq!(source_tier(&lan, &lan), SourceTier::SameCluster);
        assert_eq!(
            source_tier_str(&a.cluster_id, &a.cluster_id),
            SourceTier::SameCluster
        );
        assert_eq!(
            source_tier_str(&a.cluster_id, &b.cluster_id),
            SourceTier::CrossDc
        );
        assert_eq!(
            source_tier_str(LAN_CLUSTER, &a.cluster_id),
            SourceTier::CrossLanWan
        );
        assert_eq!(
            source_tier_str(&a.cluster_id, LAN_CLUSTER),
            SourceTier::CrossLanWan
        );
    }
}
