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
    pub fn new(state: &Path, runtime: &Path, config: &Path) -> Self {
        let mut domain = b"baku/farm/names/1".to_vec();
        for path in [state, runtime, config] {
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
    index: Index,
    _lock: super::StoreLock,
}

impl Trust {
    pub fn with_names(mut self, names: Names) -> Result<Self> {
        ensure!(self.role == Role::Home, "only home grants names");
        secure::prepare_dir(&names.dir)?;
        let lock = secure::lock(&names.dir)?;
        let index = names.read()?;
        self.named = Some(Named {
            names,
            index,
            _lock: lock,
        });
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
        named.index.retain(|name, binding| {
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
            named.names.save(&named.index)?;
        }
        Ok(())
    }

    pub(crate) fn host_named(
        &mut self,
        worker: EndpointId,
        name: &str,
        document: Id,
        addr: EndpointAddr,
    ) -> Result<Option<Invite>> {
        self.prune_names()?;
        let named = self.named.as_mut().context("missing name store")?;
        let mut next = named.index.clone();
        let binding = next.entry(name.to_owned()).or_insert_with(|| Binding {
            nonce: crate::random(),
            documents: BTreeMap::new(),
        });
        binding.documents.insert(worker, document);
        let grant = named.names.id(name, binding);
        // Commit the index before granting authority. A row alone gives
        // neither network admission nor permission to read a document.
        named.names.save(&next)?;
        named.index = next;
        let result = self.host(worker, grant, addr);
        self.prune_names()?;
        result
    }

    pub(super) fn scoped(&self, peer: EndpointId, grant: Id) -> bool {
        self.named.as_ref().is_none_or(|named| {
            named.index.iter().any(|(name, b)| {
                b.documents.contains_key(&peer) && named.names.id(name, b) == grant
            })
        })
    }

    pub(crate) fn watch_allowed(&self, peer: EndpointId, document: Id) -> bool {
        let Some(named) = &self.named else {
            return self.allowed(peer, document);
        };
        named.index.iter().any(|(name, b)| {
            b.documents.get(&peer) == Some(&document) && self.allowed(peer, named.names.id(name, b))
        })
    }

    pub(crate) fn unhost(&mut self, peer: EndpointId, name: &str) -> Result<bool> {
        let named = self.named.as_ref().context("missing name store")?;
        let Some(binding) = named
            .index
            .get(name)
            .filter(|b| b.documents.contains_key(&peer))
        else {
            return Ok(false);
        };
        let grant = named.names.id(name, binding);
        self.update(|state| {
            state
                .invites
                .retain(|i| i.worker != peer || i.grant != grant);
            if let Some(p) = state.peers.iter_mut().find(|p| p.id == peer) {
                p.grants.retain(|id| *id != grant);
                if p.grants.is_empty() {
                    p.paired_at = None;
                    p.routes.clear();
                    p.revoked_at = Some(super::invite::now_unix());
                }
            }
            Ok(())
        })?;
        if !self.admitted(peer) {
            self.channels.revoke(peer);
        }
        self.prune_names()?;
        Ok(true)
    }
}
