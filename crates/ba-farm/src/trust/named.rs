//! The configuration trust store is the revocation authority. This second,
//! state-local index can only narrow its random grant IDs. A name is never a
//! filename, and a copied index cannot authorize another runtime or state root.
use super::{EndpointAddr, EndpointId, Id, Invite, MAX_STATE_BYTES, Role, Trust, secure};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    nonce: Id,
    // Per-peer document generations are for watch/control only. They
    // expire on shutdown even though the named render permission survives.
    documents: BTreeMap<EndpointId, Id>,
}

type Index = BTreeMap<String, Binding>;

#[derive(Clone)]
pub struct Names {
    dir: PathBuf,
    scope: crate::Hash,
}

impl Names {
    pub fn new(state: &Path, runtime: &Path, config: &Path, file: &Path) -> Self {
        let mut domain = b"baku/farm/names/1".to_vec();
        for path in [state, runtime, config, file] {
            domain.push(0);
            domain.extend_from_slice(path.as_os_str().as_encoded_bytes());
        }
        let scope = crate::sha256(&domain);
        Self {
            dir: state.join(format!("names-{}", hex::encode(scope))),
            scope,
        }
    }

    pub fn scope(&self) -> crate::Hash {
        self.scope
    }

    fn id(&self, name: &str, binding: &Binding) -> Id {
        let hash =
            crate::sha256(&[self.scope.as_slice(), &binding.nonce, name.as_bytes()].concat());
        hash[..16].try_into().unwrap()
    }

    fn read(&self) -> Result<Index> {
        ensure!(!self.dir.is_symlink(), "invalid grant directory");
        let Some(bytes) = secure::read(&self.dir, "sessions.json", MAX_STATE_BYTES)? else {
            return Ok(Index::new());
        };
        Ok(serde_json::from_slice(&bytes)?)
    }

    fn save(&self, index: &Index) -> Result<()> {
        let bytes = serde_json::to_vec(index)?;
        ensure!(bytes.len() <= MAX_STATE_BYTES, "too many named grants");
        secure::write_atomic(&self.dir, "sessions.json", &bytes)
    }

    pub fn lookup(&self, name: &str) -> Result<Option<Id>> {
        Ok(self.read()?.get(name).map(|binding| self.id(name, binding)))
    }
}

pub(super) struct Named {
    names: Names,
    _lock: super::StoreLock,
}

impl Trust {
    pub fn with_names(mut self, names: Names) -> Result<Self> {
        ensure!(self.role == Role::Home, "only home grants names");
        secure::prepare_dir(&names.dir)?;
        let lock = secure::lock(&names.dir)?;
        self.named = Some(Named { names, _lock: lock });
        self.prune_names()?;
        Ok(self)
    }

    // Invalidation commits in the trust store first. Even a crash between
    // writes cannot turn an orphaned name or pending invitation into access.
    pub(super) fn prune_names(&mut self) -> Result<()> {
        let Some(named) = &mut self.named else {
            return Ok(());
        };
        let mut changed = false;
        let mut index = named.names.read()?;
        index.retain(|name, binding| {
            let grant = named.names.id(name, binding);
            binding.documents.retain(|peer, _| {
                let keep =
                    self.state.peers.iter().any(|p| {
                        p.id == *peer && p.revoked_at.is_none() && p.grants.contains(&grant)
                    }) || self
                        .state
                        .invites
                        .iter()
                        .any(|i| i.worker == *peer && i.grant == grant && i.live());
                changed |= !keep;
                keep
            });
            !binding.documents.is_empty()
        });
        if changed {
            named.names.save(&index)?;
        }
        Ok(())
    }

    pub fn host_named(
        &mut self,
        worker: EndpointId,
        name: &str,
        document: Id,
        addr: EndpointAddr,
    ) -> Result<Option<Invite>> {
        self.prune_names()?;
        let named = self.named.as_mut().context("missing name store")?;
        let mut next = named.names.read()?;
        let binding = next.entry(name.to_owned()).or_insert_with(|| Binding {
            nonce: crate::random(),
            documents: BTreeMap::new(),
        });
        binding.documents.insert(worker, document);
        let grant = named.names.id(name, binding);
        // Commit the index before granting authority. A row alone gives
        // neither network admission nor permission to read a document.
        named.names.save(&next)?;
        let result = self.host(worker, grant, addr);
        self.prune_names()?;
        result
    }

    pub(super) fn scoped(&self, peer: EndpointId, grant: Id) -> bool {
        self.named.as_ref().is_none_or(|named| {
            named.names.read().is_ok_and(|index| {
                index.iter().any(|(name, b)| {
                    b.documents.contains_key(&peer) && named.names.id(name, b) == grant
                })
            })
        })
    }

    pub(crate) fn watch_allowed(&self, peer: EndpointId, session: &str, document: Id) -> bool {
        let Some(named) = &self.named else {
            return self.allowed(peer, document);
        };
        named.names.read().is_ok_and(|index| {
            index.get(session).is_some_and(|b| {
                b.documents.get(&peer) == Some(&document)
                    && self.allowed(peer, named.names.id(session, b))
            })
        })
    }

    pub(crate) fn unhost(&mut self, peer: EndpointId, name: &str) -> Result<bool> {
        let named = self.named.as_ref().context("missing name store")?;
        let index = named.names.read()?;
        let Some(binding) = index.get(name).filter(|b| b.documents.contains_key(&peer)) else {
            return Ok(false);
        };
        let grant = named.names.id(name, binding);
        self.update(|state| {
            state
                .invites
                .retain(|i| i.worker != peer || i.grant != grant);
            if let Some(p) = state.peers.iter_mut().find(|p| p.id == peer) {
                p.grants.retain(|id| *id != grant);
            }
            Ok(())
        })?;
        // End old streams without telling the remote to erase its pairing or cache.
        self.channels.disconnect(peer);
        self.prune_names()?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::{SecretKey, TransportAddr};

    #[test]
    fn missing_index_cannot_be_recreated_from_an_unrelated_host() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let base = tmp.path();
        let config = base.join("config");
        let names = Names::new(
            base,
            &base.join("runtime"),
            &config,
            &config.join("config.json"),
        );
        let mut trust = Trust::open(&config, Role::Home)?.with_names(names.clone())?;
        let peer = SecretKey::generate().public();
        let addr =
            EndpointAddr::from_parts(trust.id(), [TransportAddr::Ip("127.0.0.1:4433".parse()?)]);
        let doc = crate::random();
        let invite = trust.host_named(peer, "shot", doc, addr.clone())?.unwrap();
        trust.redeem(peer, invite.id, invite.token)?;
        let grant = names.lookup("shot")?.unwrap();
        assert!(trust.allowed(peer, grant));
        assert!(trust.watch_allowed(peer, "shot", doc));
        std::fs::remove_file(names.dir.join("sessions.json"))?;
        assert!(!trust.allowed(peer, grant));
        assert!(!trust.watch_allowed(peer, "shot", doc));
        trust.host_named(
            SecretKey::generate().public(),
            "another",
            crate::random(),
            addr,
        )?;
        assert!(names.lookup("shot")?.is_none());
        assert!(!trust.allowed(peer, grant));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn grant_index_rejects_links() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let base = tmp.path();
        let names = Names::new(base, base, base, base);
        secure::prepare_dir(&names.dir)?;
        secure::write_atomic(base, "other", b"{}")?;
        std::os::unix::fs::symlink(base.join("other"), names.dir.join("sessions.json"))?;
        assert!(names.lookup("shot").is_err());
        Ok(())
    }
    #[test]
    fn upgrade_and_last_unhost_preserve_pairing_not_authority() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let config = tmp.path().join("config");
        let names = Names::new(tmp.path(), tmp.path(), &config, &config.join("config.json"));
        let mut trust = Trust::open(&config, Role::Home)?;
        let peer = SecretKey::generate().public();
        let addr =
            EndpointAddr::from_parts(trust.id(), [TransportAddr::Ip("127.0.0.1:4433".parse()?)]);
        let legacy = crate::random();
        let ticket = trust.host(peer, legacy, addr.clone())?.unwrap();
        trust.redeem(peer, ticket.id, ticket.token)?;
        let mut trust = trust.with_names(names.clone())?;
        assert!(!trust.admitted(peer));
        assert!(!trust.allowed(peer, legacy));
        for name in ["first", "second"] {
            assert!(
                trust
                    .host_named(peer, name, crate::random(), addr.clone())?
                    .is_none()
            );
            let grant = names.lookup(name)?.unwrap();
            assert!(trust.allowed(peer, grant));
            assert!(trust.unhost(peer, name)?);
            drop(trust);
            trust = Trust::open(&config, Role::Home)?.with_names(names.clone())?;
            assert!(!trust.admitted(peer));
            assert!(!trust.allowed(peer, grant));
            assert!(names.lookup(name)?.is_none());
        }
        assert!(trust.revoke(&peer.to_string())?);
        assert!(
            trust
                .host_named(peer, "third", crate::random(), addr)?
                .is_some()
        );
        assert!(!trust.admitted(peer));
        Ok(())
    }

    #[test]
    fn named_capacity_never_corrupts_a_reopened_pairing() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let config = tmp.path().join("config");
        let names = Names::new(tmp.path(), tmp.path(), &config, &config.join("config.json"));
        let mut trust = Trust::open(&config, Role::Home)?.with_names(names.clone())?;
        let peer = SecretKey::generate().public();
        let addr =
            EndpointAddr::from_parts(trust.id(), [TransportAddr::Ip("127.0.0.1:4433".parse()?)]);
        let invite = trust
            .host_named(peer, "shot", crate::random(), addr.clone())?
            .unwrap();
        trust.redeem(peer, invite.id, invite.token)?;
        for n in 1..super::super::MAX_GRANTS {
            trust.host_named(peer, &format!("shot{n}"), crate::random(), addr.clone())?;
        }
        assert!(
            trust
                .host_named(peer, "over", crate::random(), addr.clone())
                .is_err()
        );
        assert!(names.lookup("over")?.is_none());
        drop(trust);
        let mut trust = Trust::open(&config, Role::Home)?.with_names(names.clone())?;
        assert!(trust.unhost(peer, "shot")?);
        assert!(
            trust
                .host_named(peer, "over", crate::random(), addr)?
                .is_none()
        );
        Ok(())
    }
}
