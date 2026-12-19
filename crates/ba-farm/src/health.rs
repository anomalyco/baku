//! Provider-agnostic machine health probing and disconnect grace timing.
//!
//! Zero vendor-specific logic lives here. Cloud providers wire their generic
//! declarative status endpoints into [`HealthProbe`] (or push observations via
//! `Home::report_cloud_health`). LAN peers without a cloud provider default to
//! [`HealthStatus::Unknown`], which preserves the full disconnect grace window.
use iroh::EndpointId;
use std::{future::Future, pin::Pin, sync::Arc, time::Duration};

/// Minimum disconnect grace window (seconds) before declaring an unreachable
/// worker permanently gone when provider health is `Healthy` or `Unknown`.
pub const MIN_DISCONNECT_GRACE_SECS: u64 = 60;

/// Default disconnect grace window (seconds).
pub const DEFAULT_DISCONNECT_GRACE_SECS: u64 = 60;

/// How often Home re-probes provider health while a worker is reconnecting.
pub const HEALTH_PROBE_INTERVAL: Duration = Duration::from_secs(5);

/// Hard timeout for a single provider health probe callback so a slow or
/// unreachable provider API can never stall the broker.
pub const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// Provider-agnostic health verdict for a farm worker machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HealthStatus {
    /// Machine is confirmed alive and healthy by the backing provider.
    Healthy,
    /// Machine is confirmed unhealthy, degraded or failed by the provider.
    Unhealthy,
    /// Machine is confirmed terminated, deleted or missing by the provider.
    Terminated,
    /// No provider exists (e.g. LAN worker) or provider health is inconclusive.
    #[default]
    Unknown,
}

impl HealthStatus {
    /// Stable lowercase wire/telemetry string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Unhealthy => "unhealthy",
            Self::Terminated => "terminated",
            Self::Unknown => "unknown",
        }
    }

    /// Strict closed-set parser for IPC / admin health reports.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "healthy" => Some(Self::Healthy),
            "unhealthy" => Some(Self::Unhealthy),
            "terminated" => Some(Self::Terminated),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }

    /// True only when the provider positively confirms the machine is dead or
    /// unhealthy and cannot recover its in-flight render work.
    pub const fn is_dead(self) -> bool {
        matches!(self, Self::Unhealthy | Self::Terminated)
    }
}

/// Sanitized query passed to a [`HealthProbe`]. Never carries bearer tokens,
/// credentials, routes or scene metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HealthQuery {
    /// Authenticated peer public key identity.
    pub peer: EndpointId,
    /// Optional 32-char lowercase hex cloud invitation ID, if cloud-provisioned.
    pub cloud_invite: Option<String>,
}

/// Provider-agnostic async health probe callback.
pub type HealthProbe =
    Arc<dyn Fn(HealthQuery) -> Pin<Box<dyn Future<Output = HealthStatus> + Send>> + Send + Sync>;

/// Default probe used when no provider callback is installed (e.g. LAN workers).
pub fn default_probe() -> HealthProbe {
    Arc::new(|_| Box::pin(std::future::ready(HealthStatus::Unknown)))
}

/// Enforce the generous production grace floor (>= 60 seconds).
pub fn clamp_grace(duration: Duration) -> Duration {
    duration.max(Duration::from_secs(MIN_DISCONNECT_GRACE_SECS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn health_status_closed_vocabulary_and_dead_classification() {
        for (raw, expected, dead) in [
            ("healthy", Some(HealthStatus::Healthy), false),
            ("unhealthy", Some(HealthStatus::Unhealthy), true),
            ("terminated", Some(HealthStatus::Terminated), true),
            ("unknown", Some(HealthStatus::Unknown), false),
            ("HEALTHY", None, false),
            ("running", None, false),
            ("", None, false),
            ("bkt1_secret", None, false),
        ] {
            let parsed = HealthStatus::parse(raw);
            assert_eq!(parsed, expected);
            if let Some(status) = parsed {
                assert_eq!(status.as_str(), raw);
                assert_eq!(status.is_dead(), dead);
            }
        }
    }

    #[test]
    fn disconnect_grace_enforces_at_least_sixty_seconds() {
        const { assert!(MIN_DISCONNECT_GRACE_SECS >= 60) };
        const { assert!(DEFAULT_DISCONNECT_GRACE_SECS >= 60) };
        assert_eq!(clamp_grace(Duration::from_secs(0)), Duration::from_secs(60));
        assert_eq!(
            clamp_grace(Duration::from_secs(15)),
            Duration::from_secs(60)
        );
        assert_eq!(
            clamp_grace(Duration::from_secs(90)),
            Duration::from_secs(90)
        );
    }
}