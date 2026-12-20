//! Reuse the broker's live trust (including revocations) and the endpoint's
//! authenticated path cache. Pending invites and pinned routes are not grants.
use crate::channels::ChannelLimiter;
use crate::{Id, broker::Home, endpoint::Network, trust::Trust};
use anyhow::{Context, Result, ensure};
use ba_protocol::watch::ALPN;
use iroh::{
    Endpoint, EndpointAddr, EndpointId, endpoint::Connection, protocol::DynProtocolHandler,
};
use std::sync::{Arc, Mutex};

/// Explicit, full identity keys only. This narrows live pairing/session grants,
/// never substitutes for them. An absent entry always means inspect.
#[derive(Clone, Default, serde::Deserialize)]
#[serde(transparent)]
pub struct ControlGrants(std::collections::BTreeSet<String>);
impl ControlGrants {
    pub fn contains(&self, id: EndpointId) -> bool {
        self.0.contains(&id.to_string())
    }
}

/// A session pairing alone never grants the entire roster (other sessions,
/// node identities and provider spend). Home policy uses exact public keys:
/// `{"farm_peers":{"<64 hex>":"watch"}}`. Neither role bypasses pairing or
/// generation checks. Farm admins can also control their granted sessions.
#[derive(Clone, Copy, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FarmRole {
    Watch,
    FarmAdmin,
}

#[derive(Clone, Default, serde::Deserialize)]
#[serde(transparent)]
pub struct FarmGrants(std::collections::BTreeMap<EndpointId, FarmRole>);
impl FarmGrants {
    pub fn watches(&self, id: EndpointId) -> bool {
        self.0.contains_key(&id)
    }
    pub fn administers(&self, id: EndpointId) -> bool {
        matches!(self.0.get(&id), Some(FarmRole::FarmAdmin))
    }
}

#[derive(Clone)]
pub struct Peers(Source);

#[derive(Clone)]
enum Source {
    Home(Home),
    Worker(Arc<Mutex<Trust>>, Network),
}

impl Peers {
    pub fn home(home: Home) -> Self {
        Self(Source::Home(home))
    }
    pub fn broker(&self) -> Option<&Home> {
        if let Source::Home(home) = &self.0 {
            Some(home)
        } else {
            None
        }
    }
    pub fn is_home(&self) -> bool {
        matches!(self.0, Source::Home(_))
    }
    pub fn worker(trust: Arc<Mutex<Trust>>, net: Network) -> Self {
        Self(Source::Worker(trust, net))
    }

    fn with<T>(&self, f: impl FnOnce(&Trust) -> T) -> T {
        match &self.0 {
            Source::Home(home) => f(&home.lock().trust),
            Source::Worker(t, _) => f(&t.lock().unwrap()),
        }
    }
    /// For the authenticated local chooser only. Never send the pairing graph to peers.
    pub fn paired_ids(&self) -> Vec<String> {
        self.with(|t| t.peers().into_iter().map(|id| id.to_string()).collect())
    }
    pub fn admitted(&self, id: EndpointId) -> bool {
        self.with(|t| t.admitted(id))
    }
    pub fn allowed(&self, id: EndpointId, session: &str, generation: Option<Id>) -> bool {
        match &self.0 {
            Source::Home(_) => {
                generation.is_some_and(|g| self.with(|t| t.watch_allowed(id, session, g)))
            }
            Source::Worker(..) => self.admitted(id),
        }
    }
    /// The router owns the handler. A weak back reference avoids keeping
    /// either the endpoint or the trust store alive after shutdown.
    pub fn register(&self, service: Arc<dyn DynProtocolHandler>) {
        self.with(|t| *t.channels.handler.lock().unwrap() = Some(Arc::downgrade(&service)));
    }

    pub fn channels(&self, id: EndpointId) -> Result<Arc<ChannelLimiter>> {
        self.with(|t| {
            ensure!(t.admitted(id), "not paired");
            Ok(t.channels.peer(id))
        })
    }

    pub fn incoming(&self, conn: &Connection) -> Result<Arc<ChannelLimiter>> {
        self.with(|t| {
            let id = conn.remote_id();
            ensure!(t.admitted(id), "not paired");
            let channels = t.channels.peer(id);
            match conn.alpn() {
                ALPN => channels.session(conn, true)?,
                crate::wire::ALPN
                | crate::wire::SWARM_ALPN
                | crate::wire::METERED_ALPN
                | crate::wire::BSG1_ALPN => channels.enable(conn)?,
                _ => anyhow::bail!("unsupported ALPN"),
            }
            Ok(channels)
        })
    }

    /// Prefer the authenticated render link. Coalesce concurrent dials when
    /// only a session route exists. Never replay a request after writing.
    pub async fn connect(
        &self,
        ep: &Endpoint,
        addr: EndpointAddr,
        channels: &Arc<ChannelLimiter>,
    ) -> Result<Connection> {
        let id = addr.id;
        ensure!(Arc::ptr_eq(channels, &self.channels(id)?), "stale pairing");
        if let Some(conn) = channels.route() {
            return Ok(conn);
        }
        let _dial = channels.dial.lock().await;
        if let Some(conn) = channels.route() {
            return Ok(conn);
        }
        let conn = ep.connect(addr, ALPN).await?;
        self.with(|t| {
            if conn.remote_id() != id
                || conn.alpn() != ALPN
                || !t.admitted(id)
                || !Arc::ptr_eq(channels, &t.channels.peer(id))
            {
                conn.close(2u32.into(), b"denied");
                anyhow::bail!("peer denied");
            }
            channels.session(&conn, false)?;
            Ok(conn)
        })
    }

    pub fn resolve(&self, prefix: &str) -> Result<EndpointAddr> {
        ensure!(
            !prefix.is_empty() && prefix.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid peer"
        );
        let prefix = prefix.to_ascii_lowercase();
        self.with(|trust| {
            let mut ids = trust
                .peers()
                .into_iter()
                .filter(|id| id.to_string().starts_with(&prefix));
            let id = ids.next().context("not paired")?;
            ensure!(ids.next().is_none(), "ambiguous peer");
            match &self.0 {
                Source::Home(_) => Ok(EndpointAddr::new(id)),
                Source::Worker(_, network) => {
                    let mut addr = trust.home().filter(|a| a.id == id).context("not paired")?;
                    addr.addrs.retain(|a| network.permitted(a));
                    Ok(addr)
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::Role;

    #[test]
    fn farm_roles_use_exact_public_keys_and_dont_grant_each_other_control() {
        let admin = iroh::SecretKey::generate().public();
        let viewer = iroh::SecretKey::generate().public();
        let roles: FarmGrants = serde_json::from_value(serde_json::json!({
            admin.to_string(): "farm-admin", viewer.to_string(): "watch"
        }))
        .unwrap();
        assert!(roles.watches(admin) && roles.administers(admin));
        assert!(roles.watches(viewer) && !roles.administers(viewer));
        assert!(!roles.watches(iroh::SecretKey::generate().public()));
        assert!(serde_json::from_str::<FarmGrants>(r#"{"short":"watch"}"#).is_err());
    }

    #[test]
    fn unknown_pending_and_revoked_are_not_session_peers() {
        let d = tempfile::tempdir().unwrap();
        let trust = Arc::new(Mutex::new(Trust::open(d.path(), Role::Worker).unwrap()));
        let peers = Peers::worker(trust.clone(), Network::default());
        let key = iroh::SecretKey::from_bytes(&[7; 32]).public();
        let id = key.to_string();
        let prefix = &id[..8];
        assert!(!peers.admitted(key));
        assert!(peers.resolve(prefix).is_err());
        let addr = EndpointAddr::new(key).with_ip_addr("192.168.1.1:12345".parse().unwrap());
        trust.lock().unwrap().pin(addr).unwrap();
        assert!(!peers.allowed(key, "shot", None));
        assert!(peers.resolve(prefix).is_err());
        trust.lock().unwrap().paired(key).unwrap();
        assert_eq!(peers.resolve(prefix).unwrap().id, key);
        assert!(peers.allowed(key, "shot", None));
        assert!(trust.lock().unwrap().revoke(&id).unwrap());
        assert!(!peers.allowed(key, "shot", None));
        assert!(peers.resolve(prefix).is_err());
    }
}
