//! Reuse the broker's live trust (including revocations) and the endpoint's
//! authenticated path cache. Pending invites and pinned routes are not grants.
use crate::{Id, broker::Home, endpoint::Network, trust::Trust};
use anyhow::{Context, Result, ensure};
use iroh::{EndpointAddr, EndpointId};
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
    pub fn admitted(&self, id: EndpointId) -> bool {
        self.with(|t| t.admitted(id))
    }
    pub fn allowed(&self, id: EndpointId, generation: Option<Id>) -> bool {
        match &self.0 {
            Source::Home(_) => generation.is_some_and(|g| self.with(|t| t.allowed(id, g))),
            Source::Worker(..) => self.admitted(id),
        }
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
        assert!(!peers.allowed(key, None));
        assert!(peers.resolve(prefix).is_err());
        trust.lock().unwrap().paired(key).unwrap();
        assert_eq!(peers.resolve(prefix).unwrap().id, key);
        assert!(peers.allowed(key, None));
        assert!(trust.lock().unwrap().revoke(&id).unwrap());
        assert!(!peers.allowed(key, None));
        assert!(peers.resolve(prefix).is_err());
    }
}
