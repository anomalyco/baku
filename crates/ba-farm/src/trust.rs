//! Persistent role identity, pairing grants and the single-writer farm trust store.
//!
//! One `Trust` value per installation and role owns that installation's persistent Ed25519
//! endpoint key, the `workers.json` allowlist and a lock file in the private directory the
//! caller chose (the platform config folder, never a temporary or network fallback). Opening it
//! takes an exclusive lock for the lifetime of the value, so one identity has exactly one writer;
//! it refuses foreign, corrupt or world-accessible state, resumes or creates the key without ever
//! regenerating it silently, and invalidates every pending invitation, because a token only lives
//! as long as the process that issued it. Every mutation is durable before it is reported: the
//! state is rewritten through a private temporary file, fsynced and atomically renamed.
//!
//! A home authorizes one session generation per invited worker. A worker trusts exactly one home
//! and remembers a pinned home before it asks to pair, so an interrupted handshake resumes instead
//! of trusting whoever answers next.

use std::collections::BTreeSet;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use iroh::{EndpointAddr, EndpointId, SecretKey, TransportAddr};
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;

use crate::invite::{self, Invite};
use crate::{Hash, Id};

#[cfg(any(target_os = "macos", all(test, unix)))]
mod keychain;
mod named;
pub use named::Names;

/// Version of the on-disk trust store.
const STORE_VERSION: u8 = 1;
/// File names inside the private directory.
const STATE_FILE: &str = "workers.json";
const KEY_FILE: &str = "identity.key";
const LOCK_FILE: &str = "lock";
/// Largest accepted state file, checked before parsing.
const MAX_STATE_BYTES: usize = 256 * 1024;
/// Largest accepted key file, checked before parsing.
const MAX_KEY_BYTES: usize = 512;
/// Header and checksum of the identity key file.
const KEY_MAGIC: &[u8] = b"baku.farm.identity.v1\n";
const KEY_SECRET_LEN: usize = 32;
/// Bounds on a single store, far above anything an operator pairs.
const MAX_GRANTS: usize = 64;
const MAX_INVITES: usize = 64;

/// Which side of a pairing this installation is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Keeps the Blender session, the allowlist and the only issuer of invitations.
    Home,
    /// Renders for one paired home and holds no session grants of its own.
    Worker,
}

impl Role {
    /// The role a paired counterpart must have.
    pub fn counterpart(self) -> Self {
        match self {
            Self::Home => Self::Worker,
            Self::Worker => Self::Home,
        }
    }

    /// Lowercase name used in messages and in the store.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Home => "home",
            Self::Worker => "worker",
        }
    }
}

/// A counterpart pairing completed with, or a durable revocation tombstone.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Peer {
    id: EndpointId,
    role: Role,
    /// Session generations this home authorized. Always empty on a worker.
    #[serde(with = "id_hex::vec")]
    grants: Vec<Id>,
    /// Unix seconds the pairing completed. The worker's only trust marker.
    paired_at: Option<u64>,
    /// Routing hints learned from the authenticated counterpart.
    routes: BTreeSet<TransportAddr>,
    /// Unix seconds all grants were withdrawn. Kept, never silently revived.
    revoked_at: Option<u64>,
}

/// An outstanding invitation. Only the digest of the token is stored.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct InviteRecord {
    #[serde(with = "id_hex")]
    id: Id,
    worker: EndpointId,
    #[serde(with = "id_hex")]
    grant: Id,
    #[serde(with = "hash_hex")]
    token_digest: Hash,
    expires_at: u64,
    /// Monotonic deadline, set in the issuing process and never loaded from disk.
    #[serde(skip)]
    deadline: Option<Instant>,
}

impl InviteRecord {
    /// Live means both the absolute expiry and the monotonic deadline are in the future.
    fn live(&self) -> bool {
        let now = invite::now_unix();
        self.deadline
            .is_some_and(|deadline| Instant::now() < deadline)
            && now >= self.expires_at.saturating_sub(invite::TTL_SECS)
            && now < self.expires_at
    }
}

/// A home a worker pinned before it sent its pairing request, kept for resume.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PendingHome {
    id: EndpointId,
    routes: BTreeSet<TransportAddr>,
    at: u64,
}

/// Everything that is persisted. The on-disk schema is validated in full before use.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stored {
    v: u8,
    role: Role,
    self_id: EndpointId,
    epoch: u64,
    #[serde(default)]
    peers: Vec<Peer>,
    #[serde(default)]
    invites: Vec<InviteRecord>,
    #[serde(default)]
    pending_home: Option<PendingHome>,
}

type CurrentGenerations = dyn Fn(&[Id]) -> std::io::Result<BTreeSet<Id>> + Send + Sync;

#[cfg(unix)]
struct StoreLock(File);

#[cfg(unix)]
impl Drop for StoreLock {
    fn drop(&mut self) {
        // flock belongs to the open file description. A concurrent fork can
        // retain it until exec despite O_CLOEXEC, delaying a close-only unlock.
        let _ = self.0.unlock();
    }
}

#[cfg(not(unix))]
type StoreLock = File;

/// This installation's identity, role, grants and pending invitations.
pub struct Trust {
    pub(crate) channels: crate::channels::Registry,
    dir: PathBuf,
    role: Role,
    key: SecretKey,
    /// The exclusive lock; released when this value is dropped.
    _lock: StoreLock,
    state: Stored,
    named: Option<named::Named>,
    current_generations: Option<Box<CurrentGenerations>>,
}

// The supervisor holds one `Trust` behind a mutex from any thread.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<Trust>();
};

impl Trust {
    /// Open (or create) the trust store in `dir` for `role`.
    ///
    /// Fails closed: a second writer, foreign permissions or ownership, a network filesystem, a
    /// corrupt file, a key that does not match the store, or a store of the other role are all
    /// errors. Pending invitations from an earlier process are invalidated here.
    pub fn open(dir: &Path, role: Role) -> Result<Self> {
        #[cfg(target_os = "macos")]
        let migrate = || keychain::migrate(dir, role, keychain::read_item);
        #[cfg(not(target_os = "macos"))]
        let migrate = || Ok(None);
        Self::open_with(dir, role, |dir| load_or_create_key(dir, migrate))
    }

    /// Tear supplies the fixture key. The real store,
    /// exclusive lock and identity/role checks still run on every reopen.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fixture(dir: &Path, role: Role, seed: Hash) -> Result<Self> {
        Self::open_with(dir, role, |_| Ok(SecretKey::from_bytes(&seed)))
    }

    fn open_with(
        dir: &Path,
        role: Role,
        identity: impl FnOnce(&Path) -> Result<SecretKey>,
    ) -> Result<Self> {
        let dir = dir.to_path_buf();
        secure::prepare_dir(&dir)?;
        let lock = secure::lock(&dir)?;
        let key = identity(&dir)?;
        let state = load_state(&dir, role, key.public())?;
        let mut trust = Self {
            channels: Default::default(),
            dir,
            role,
            key,
            _lock: lock,
            state,
            current_generations: None,
            named: None,
        };
        if !trust.state.invites.is_empty() {
            // A token is only good in the process that issued it: restart kills it.
            trust.update(|state| {
                state.invites.clear();
                Ok(())
            })?;
        }
        Ok(trust)
    }

    /// The persistent endpoint key of this installation.
    pub fn key(&self) -> SecretKey {
        self.key.clone()
    }

    /// Install the home supervisor's inventory. Without an authoritative
    /// inventory no generation can safely be discarded to make space.
    pub fn with_current_generations(
        mut self,
        current: impl Fn(&[Id]) -> std::io::Result<BTreeSet<Id>> + Send + Sync + 'static,
    ) -> Self {
        self.current_generations = Some(Box::new(current));
        self
    }

    /// The public endpoint identity derived from the persistent key.
    pub fn id(&self) -> EndpointId {
        self.key.public()
    }

    pub(crate) fn is_home(&self) -> bool {
        self.role == Role::Home
    }

    /// A legacy, unhosted or revoked LAN identity is still reserved. In
    /// particular, it cannot bridge a disposable link into a durable one.
    pub(crate) fn may_bind_cloud(&self, peer: EndpointId) -> bool {
        self.role == Role::Home
            && peer != self.id()
            && !self.state.peers.iter().any(|p| p.id == peer)
            && !self.pending(peer)
    }

    pub(crate) fn unused_worker(&self) -> bool {
        self.role == Role::Worker
            && self.state.peers.is_empty()
            && self.state.pending_home.is_none()
    }

    /// Generation of this trust state. Advances on every durable mutation.
    pub fn epoch(&self) -> u64 {
        self.state.epoch
    }

    /// Installation lifetime (including upgrades) follows durable pairing,
    /// not the subset of peers admitted in the currently selected state.
    /// A pre-upgrade pairing can stay available for explicit re-hosting
    /// without inheriting a named grant.
    pub fn active(&self) -> bool {
        self.state.peers.iter().any(|p| {
            p.revoked_at.is_none()
                && match self.role {
                    Role::Home => !p.grants.is_empty(),
                    Role::Worker => p.paired_at.is_some(),
                }
        }) || self.state.invites.iter().any(InviteRecord::live)
            || (self.role == Role::Worker && self.state.pending_home.is_some())
    }

    /// Whether `peer` may act for session `generation`.
    ///
    /// On a home this is the per-session grant. A worker does not keep session generations: its
    /// one paired home is authorized for the work it offers.
    pub fn allowed(&self, peer: EndpointId, generation: Id) -> bool {
        let Some(entry) = self.live_peer(peer) else {
            return false;
        };
        match self.role {
            Role::Home => entry.grants.contains(&generation) && self.scoped(peer, generation),
            Role::Worker => entry.paired_at.is_some(),
        }
    }

    /// Whether `peer` holds a live grant (a home's worker, or a worker's paired home).
    pub fn admitted(&self, peer: EndpointId) -> bool {
        self.live_peer(peer)
            .is_some_and(|entry| self.entry_admitted(entry))
    }

    /// Whether an unexpired invitation or pinned pairing for `peer` is outstanding.
    pub fn pending(&self, peer: EndpointId) -> bool {
        if self
            .state
            .invites
            .iter()
            .any(|invite| invite.worker == peer && invite.live())
        {
            return true;
        }
        self.role == Role::Worker
            && self
                .state
                .pending_home
                .as_ref()
                .is_some_and(|home| home.id == peer)
            && !self.admitted(peer)
    }

    /// Live counterpart identities, sorted by public key so the order never depends on history.
    pub fn peers(&self) -> Vec<EndpointId> {
        let mut peers: Vec<EndpointId> = self
            .state
            .peers
            .iter()
            .filter(|entry| entry.revoked_at.is_none() && self.entry_admitted(entry))
            .map(|entry| entry.id)
            .collect();
        peers.sort();
        peers
    }

    /// Authorize session `generation` on `worker`, issuing the one ticket it needs.
    ///
    /// Returns `Ok(None)` when the worker is already trusted and only the session grant had to be
    /// added locally. Any earlier outstanding ticket for the same worker is invalidated, and a
    /// revoked worker is never silently re-trusted: it receives a fresh ticket and must redeem it.
    pub fn host(
        &mut self,
        worker: EndpointId,
        generation: Id,
        addr: EndpointAddr,
    ) -> Result<Option<Invite>> {
        ensure!(
            self.role == Role::Home,
            "only a home installation hosts workers; this is a {}",
            self.role.as_str()
        );
        ensure!(
            worker != self.id(),
            "a home cannot host its own endpoint identity"
        );
        ensure!(
            addr.id == self.id(),
            "an invitation must carry this home's endpoint address"
        );
        invite::check_routes(&addr.addrs)?;

        // Explicit hosting may add a name to an already paired installation,
        // including after unhosting its last name or upgrading from document grants.
        // Paired identity alone never admits a connection or a render.
        if let Some(peer) = self.live_peer(worker).filter(|p| p.paired_at.is_some()) {
            if peer.grants.contains(&generation) {
                return Ok(None);
            }
            // Replace the grants in a single durable mutation. In particular
            // a worker whose last document was destroyed stays paired while
            // the new generation is added. Never evict a live grant.
            let mut grants = peer.grants.clone();
            grants.push(generation);
            if let Some(current) = &self.current_generations {
                let live = current(&grants)?;
                ensure!(
                    live.contains(&generation),
                    "session generation changed during host"
                );
                grants.retain(|id| live.contains(id));
            }
            ensure!(
                grants.len() <= MAX_GRANTS,
                "worker {} already holds {MAX_GRANTS} session grants",
                worker.fmt_short()
            );
            self.update(|state| {
                state
                    .peers
                    .iter_mut()
                    .find(|entry| entry.id == worker)
                    .context("worker disappeared from the trust store")?
                    .grants = grants;
                Ok(())
            })?;
            return Ok(None);
        }

        ensure!(
            self.state.invites.len() < MAX_INVITES,
            "there are already {MAX_INVITES} pending invitations; revoke one first"
        );
        let token: Hash = crate::random();
        let id: Id = crate::random();
        let expires_at = invite::now_unix().saturating_add(invite::TTL_SECS);
        let ticket = Invite::issue(&self.key, addr, worker, id, token, expires_at)?;
        let digest = invite_digest(&id, &token);
        let deadline = Instant::now()
            .checked_add(Duration::from_secs(invite::TTL_SECS))
            .ok_or_else(|| {
                anyhow!("the monotonic clock cannot represent the invitation deadline")
            })?;
        self.update(|state| {
            state.invites.retain(|invite| invite.worker != worker);
            state.invites.push(InviteRecord {
                id,
                worker,
                grant: generation,
                token_digest: digest,
                expires_at,
                deadline: Some(deadline),
            });
            Ok(())
        })?;
        Ok(Some(ticket))
    }

    /// Consume the invitation that `worker` presents and persist its grant.
    ///
    /// The comparison is constant time, the invite is consumed exactly once and nothing is
    /// reported until the allowlist is durable. Redeeming a ticket for a revoked worker is the
    /// operator's explicit re-pair: the tombstone is cleared and only the newly authorized
    /// generation is granted. A resume without a fresh ticket stays refused.
    pub fn redeem(&mut self, worker: EndpointId, invite_id: Id, token: Hash) -> Result<()> {
        ensure!(
            self.role == Role::Home,
            "only a home installation redeems invitations"
        );
        let record = self
            .state
            .invites
            .iter()
            .find(|record| record.id == invite_id)
            .ok_or_else(|| anyhow!("no pending invitation {}", hex::encode(invite_id)))?;
        ensure!(
            record.worker == worker,
            "this invitation admits a different worker identity"
        );
        ensure!(record.live(), "the invitation has expired");
        let digest = invite_digest(&invite_id, &token);
        ensure!(
            bool::from(record.token_digest.as_slice().ct_eq(&digest)),
            "the invitation token does not match"
        );
        let generation = record.grant;
        if let Some(peer) = self.live_peer(worker) {
            ensure!(
                peer.grants.len() < MAX_GRANTS || peer.grants.contains(&generation),
                "session grant capacity reached"
            );
        }
        let now = invite::now_unix();
        self.update(|state| {
            state.invites.retain(|record| record.id != invite_id);
            match state.peers.iter_mut().find(|entry| entry.id == worker) {
                Some(entry) => {
                    entry.revoked_at = None;
                    entry.paired_at = Some(now);
                    if !entry.grants.contains(&generation) {
                        entry.grants.push(generation);
                    }
                }
                None => state.peers.push(Peer {
                    id: worker,
                    role: Role::Worker,
                    grants: vec![generation],
                    paired_at: Some(now),
                    routes: BTreeSet::new(),
                    revoked_at: None,
                }),
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Revoke a peer by endpoint id hex, or an outstanding invitation by invite id hex.
    ///
    /// Returns whether anything was revoked. All grants to the peer, its pending invitations and a
    /// worker's pinned or paired home are removed; the tombstone and the epoch advance stay.
    pub fn revoke(&mut self, id: &str) -> Result<bool> {
        let removed = match parse_target(id)? {
            Target::Peer(peer) => {
                let removed = self.revoke_peer(peer)?;
                if removed {
                    self.channels.revoke(peer);
                }
                Ok(removed)
            }
            Target::Invitation(invitation) => self.revoke_invitation(invitation),
        }?;
        self.prune_names()?;
        Ok(removed)
    }

    /// Remember the home a worker is about to pair with. Persisted before any request is sent.
    pub fn pin(&mut self, addr: EndpointAddr) -> Result<()> {
        ensure!(
            self.role == Role::Worker,
            "only a worker pins a home; this is a {}",
            self.role.as_str()
        );
        ensure!(
            addr.id != self.id(),
            "a worker cannot pin its own endpoint identity"
        );
        invite::check_routes(&addr.addrs)?;
        let paired = self
            .state
            .peers
            .iter()
            .find(|entry| entry.revoked_at.is_none() && entry.paired_at.is_some())
            .map(|entry| entry.id);
        let (home, routes) = (addr.id, addr.addrs);
        if let Some(paired) = paired {
            ensure!(
                paired == home,
                "a different home is already paired; revoke it before pinning another"
            );
            self.update(|state| {
                if let Some(entry) = state.peers.iter_mut().find(|entry| entry.id == paired) {
                    entry.routes = routes;
                }
                Ok(())
            })?;
            return Ok(());
        }
        let at = invite::now_unix();
        self.update(|state| {
            state.pending_home = Some(PendingHome {
                id: home,
                routes,
                at,
            });
            Ok(())
        })
    }

    /// Commit the pairing with the pinned home, after the home acknowledged it.
    ///
    /// This is also the only way back from a revoked home: a fresh ticket pinned it again. A
    /// worker that was revoked never resumes the old identity without one.
    pub fn paired(&mut self, home: EndpointId) -> Result<()> {
        ensure!(
            self.role == Role::Worker,
            "only a worker completes pairing; this is a {}",
            self.role.as_str()
        );
        let paired = self
            .state
            .peers
            .iter()
            .find(|entry| entry.revoked_at.is_none() && entry.paired_at.is_some())
            .map(|entry| entry.id);
        if let Some(paired) = paired {
            ensure!(
                paired == home,
                "this worker is already paired with another home"
            );
            return Ok(());
        }
        let pending = self
            .state
            .pending_home
            .clone()
            .ok_or_else(|| anyhow!("no pinned home is waiting to be paired"))?;
        ensure!(
            pending.id == home,
            "the pinned home is a different endpoint identity"
        );
        let now = invite::now_unix();
        self.update(|state| {
            state.pending_home = None;
            match state.peers.iter_mut().find(|entry| entry.id == home) {
                Some(entry) => {
                    entry.revoked_at = None;
                    entry.paired_at = Some(now);
                    entry.routes = pending.routes;
                }
                None => state.peers.push(Peer {
                    id: home,
                    role: Role::Home,
                    grants: Vec::new(),
                    paired_at: Some(now),
                    routes: pending.routes,
                    revoked_at: None,
                }),
            }
            Ok(())
        })
    }

    /// A first dial pins a route before any acknowledgement. It can be
    /// resumed after a lost reply, but is not proof of a completed join.
    pub fn is_paired(&self) -> bool {
        self.role == Role::Worker
            && self
                .state
                .peers
                .iter()
                .any(|p| p.revoked_at.is_none() && p.paired_at.is_some())
    }

    /// The home a worker is paired with, or the pinned home it still has to pair with.
    pub fn home(&self) -> Option<EndpointAddr> {
        if self.role != Role::Worker {
            return None;
        }
        if let Some(entry) = self
            .state
            .peers
            .iter()
            .find(|entry| entry.revoked_at.is_none() && entry.paired_at.is_some())
        {
            return Some(EndpointAddr::from_parts(
                entry.id,
                entry.routes.iter().cloned(),
            ));
        }
        self.state
            .pending_home
            .as_ref()
            .map(|home| EndpointAddr::from_parts(home.id, home.routes.iter().cloned()))
    }

    fn live_peer(&self, id: EndpointId) -> Option<&Peer> {
        self.state
            .peers
            .iter()
            .find(|entry| entry.id == id && entry.revoked_at.is_none())
    }

    fn entry_admitted(&self, entry: &Peer) -> bool {
        if entry.revoked_at.is_some() {
            return false;
        }
        match self.role {
            Role::Home => entry.grants.iter().any(|g| self.scoped(entry.id, *g)),
            Role::Worker => entry.paired_at.is_some(),
        }
    }

    fn revoke_peer(&mut self, peer: EndpointId) -> Result<bool> {
        ensure!(
            peer != self.id(),
            "a trust store cannot revoke this installation's own identity"
        );
        let known = self.state.peers.iter().any(|entry| {
            entry.id == peer
                && (entry.revoked_at.is_none()
                    || !entry.grants.is_empty()
                    || entry.paired_at.is_some())
        });
        let invited = self
            .state
            .invites
            .iter()
            .any(|invite| invite.worker == peer);
        let pinned = self
            .state
            .pending_home
            .as_ref()
            .is_some_and(|home| home.id == peer);
        if !known && !invited && !pinned {
            return Ok(false);
        }
        let now = invite::now_unix();
        let role = self.role.counterpart();
        self.update(|state| {
            state.invites.retain(|invite| invite.worker != peer);
            if let Some(entry) = state.peers.iter_mut().find(|entry| entry.id == peer) {
                entry.grants.clear();
                entry.paired_at = None;
                entry.routes.clear();
                entry.revoked_at = Some(now);
            } else {
                state.peers.push(Peer {
                    id: peer,
                    role,
                    grants: Vec::new(),
                    paired_at: None,
                    routes: BTreeSet::new(),
                    revoked_at: Some(now),
                });
            }
            if state
                .pending_home
                .as_ref()
                .is_some_and(|home| home.id == peer)
            {
                state.pending_home = None;
            }
            Ok(())
        })?;
        Ok(true)
    }

    fn revoke_invitation(&mut self, invitation: Id) -> Result<bool> {
        if self.role != Role::Home {
            return Ok(false);
        }
        if !self
            .state
            .invites
            .iter()
            .any(|invite| invite.id == invitation)
        {
            return Ok(false);
        }
        self.update(|state| {
            state.invites.retain(|invite| invite.id != invitation);
            Ok(())
        })?;
        Ok(true)
    }

    /// Apply a change and persist it. A failed write leaves the previous state in memory.
    fn update(&mut self, change: impl FnOnce(&mut Stored) -> Result<()>) -> Result<()> {
        let before = self.state.clone();
        change(&mut self.state)?;
        self.state.epoch = self.state.epoch.saturating_add(1).max(1);
        if let Err(error) = self.persist() {
            self.state = before;
            return Err(error);
        }
        Ok(())
    }

    fn persist(&self) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(&self.state)?;
        ensure!(
            bytes.len() <= MAX_STATE_BYTES,
            "the farm trust store would exceed {MAX_STATE_BYTES} bytes"
        );
        secure::write_atomic(&self.dir, STATE_FILE, &bytes)
    }
}

impl fmt::Debug for Trust {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Trust")
            .field("role", &self.role)
            .field("id", &self.id().fmt_short().to_string())
            .field("epoch", &self.state.epoch)
            .field("peers", &self.peers().len())
            .field(
                "pending",
                &self.state.invites.iter().filter(|i| i.live()).count(),
            )
            .finish_non_exhaustive()
    }
}

/// Identifies what a `revoke` argument names.
enum Target {
    Peer(EndpointId),
    Invitation(Id),
}

fn parse_target(text: &str) -> Result<Target> {
    let text = text.trim();
    ensure!(
        !text.is_empty(),
        "expected a worker endpoint id or an invite id"
    );
    let bytes = hex::decode(text).map_err(|_| {
        anyhow!(
            "'{text}' is neither an endpoint id (64 hex digits) nor an invite id (32 hex digits)"
        )
    })?;
    match bytes.len() {
        32 => {
            let raw: [u8; 32] = bytes
                .as_slice()
                .try_into()
                .map_err(|_| anyhow!("not an endpoint id"))?;
            match EndpointId::from_bytes(&raw) {
                Ok(peer) => Ok(Target::Peer(peer)),
                Err(_) => bail!("'{text}' is not a valid endpoint id"),
            }
        }
        16 => {
            let raw: [u8; 16] = bytes
                .as_slice()
                .try_into()
                .map_err(|_| anyhow!("not an invite id"))?;
            Ok(Target::Invitation(raw))
        }
        other => {
            bail!("'{text}' decodes to {other} bytes; expected 32 (endpoint id) or 16 (invite id)")
        }
    }
}

/// The only stored form of an invitation token: SHA-256 over domain, invite id and token.
fn invite_digest(id: &Id, token: &Hash) -> Hash {
    let mut bytes = Vec::with_capacity(invite::DOMAIN.len() + id.len() + token.len());
    bytes.extend_from_slice(invite::DOMAIN);
    bytes.extend_from_slice(id);
    bytes.extend_from_slice(token);
    crate::sha256(&bytes)
}

/// Load this installation's endpoint key from its private file, or create it on a fresh install.
///
/// Only absence permits migration. An unreadable or corrupt key must never fall back to a
/// different identity, even if a legacy marker survived an interrupted migration.
fn load_or_create_key(
    dir: &Path,
    migrate: impl FnOnce() -> Result<Option<SecretKey>>,
) -> Result<SecretKey> {
    if let Some(bytes) = secure::read(dir, KEY_FILE, MAX_KEY_BYTES)? {
        return parse_key(&bytes, KEY_MAGIC);
    }
    if let Some(key) = migrate()? {
        return Ok(key);
    }
    ensure!(
        !has_store(dir)?,
        "{} exists but the identity key {} is missing; refusing to create a new farm identity for \
         an existing trust store. Restore the key, or deliberately remove the store to start over",
        dir.join(STATE_FILE).display(),
        dir.join(KEY_FILE).display()
    );
    create_key(dir, &SecretKey::generate())
}

fn create_key(dir: &Path, key: &SecretKey) -> Result<SecretKey> {
    secure::create_new(dir, KEY_FILE, &encode_key(key))?;
    let path = dir.join(KEY_FILE);
    let stored = secure::read(dir, KEY_FILE, MAX_KEY_BYTES)?
        .ok_or_else(|| anyhow!("{} vanished after it was written", path.display()))?;
    let parsed = parse_key(&stored, KEY_MAGIC)?;
    ensure!(
        parsed.to_bytes() == key.to_bytes(),
        "{} does not hold the key that was just written",
        path.display()
    );
    Ok(parsed)
}

/// Whether a trust store exists in `dir`, read through the private storage checks.
fn has_store(dir: &Path) -> Result<bool> {
    Ok(secure::read(dir, STATE_FILE, MAX_STATE_BYTES)?.is_some())
}

fn encode_key(key: &SecretKey) -> Vec<u8> {
    let secret = key.to_bytes();
    let mut bytes = Vec::with_capacity(KEY_MAGIC.len() + KEY_SECRET_LEN + 32);
    bytes.extend_from_slice(KEY_MAGIC);
    bytes.extend_from_slice(&secret);
    let digest = crate::sha256(&bytes);
    bytes.extend_from_slice(&digest);
    bytes
}

fn parse_key(bytes: &[u8], magic: &[u8]) -> Result<SecretKey> {
    let expected = magic.len() + KEY_SECRET_LEN + 32;
    ensure!(
        bytes.len() == expected,
        "the identity key has {} bytes, expected {expected}",
        bytes.len()
    );
    ensure!(
        bytes.starts_with(magic),
        "the identity key has a foreign header"
    );
    let (body, digest) = bytes.split_at(magic.len() + KEY_SECRET_LEN);
    ensure!(
        bool::from(crate::sha256(body).as_slice().ct_eq(digest)),
        "the identity key is corrupt (checksum mismatch); restore the original key or start a new installation"
    );
    let secret: [u8; KEY_SECRET_LEN] = body[magic.len()..]
        .try_into()
        .map_err(|_| anyhow!("the identity key is truncated"))?;
    Ok(SecretKey::from_bytes(&secret))
}

fn load_state(dir: &Path, role: Role, self_id: EndpointId) -> Result<Stored> {
    let Some(bytes) = secure::read(dir, STATE_FILE, MAX_STATE_BYTES)? else {
        let state = Stored {
            v: STORE_VERSION,
            role,
            self_id,
            epoch: 1,
            peers: Vec::new(),
            invites: Vec::new(),
            pending_home: None,
        };
        let encoded = encode_state(&state)?;
        secure::create_new(dir, STATE_FILE, &encoded)?;
        return Ok(state);
    };
    parse_state(&bytes, dir, role, self_id)
}

fn parse_state(bytes: &[u8], dir: &Path, role: Role, self_id: EndpointId) -> Result<Stored> {
    let state: Stored = serde_json::from_slice(bytes).with_context(|| {
        format!(
            "the farm trust store {} is corrupt; refusing to guess at it",
            dir.join(STATE_FILE).display()
        )
    })?;
    validate(&state, role, self_id, dir)?;
    Ok(state)
}

fn encode_state(state: &Stored) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec_pretty(state)?;
    ensure!(
        bytes.len() <= MAX_STATE_BYTES,
        "the farm trust store would exceed {MAX_STATE_BYTES} bytes"
    );
    Ok(bytes)
}

fn validate(state: &Stored, role: Role, self_id: EndpointId, dir: &Path) -> Result<()> {
    let path = dir.join(STATE_FILE);
    let path = path.display();
    ensure!(
        state.v == STORE_VERSION,
        "{path} has version {}, expected {STORE_VERSION}",
        state.v
    );
    ensure!(
        state.role == role,
        "{path} belongs to a {} installation; this process is a {}",
        state.role.as_str(),
        role.as_str()
    );
    ensure!(
        state.self_id == self_id,
        "{path} belongs to another endpoint identity; restore the matching identity.key or use a fresh directory"
    );
    ensure!(state.epoch >= 1, "{path} records a zero epoch");

    let mut ids = BTreeSet::new();
    for peer in &state.peers {
        ensure!(
            ids.insert(*peer.id.as_bytes()),
            "{path} lists peer {} twice",
            peer.id.fmt_short()
        );
        ensure!(
            peer.id != self_id,
            "{path} lists this installation as a peer"
        );
        ensure!(
            peer.role == role.counterpart(),
            "{path} records {} as a {} peer, but a {} store holds {} peers",
            peer.id.fmt_short(),
            peer.role.as_str(),
            role.as_str(),
            role.counterpart().as_str()
        );
        ensure!(
            peer.grants.len() <= MAX_GRANTS,
            "{path} records too many session grants for {}",
            peer.id.fmt_short()
        );
        invite::check_routes(&peer.routes).with_context(|| {
            format!(
                "{path} records an unsafe route for peer {}",
                peer.id.fmt_short()
            )
        })?;
        if peer.revoked_at.is_some() {
            ensure!(
                peer.grants.is_empty() && peer.paired_at.is_none(),
                "{path} keeps a live grant for revoked peer {}",
                peer.id.fmt_short()
            );
        }
    }

    let mut invites = BTreeSet::new();
    for record in &state.invites {
        ensure!(
            role == Role::Home,
            "{path} holds invitations in a worker store"
        );
        ensure!(
            invites.insert(record.id),
            "{path} lists invitation {} twice",
            hex::encode(record.id)
        );
        ensure!(record.worker != self_id, "{path} invites this installation");
        ensure!(
            record.expires_at > 0,
            "{path} holds an invitation without an expiry"
        );
    }

    match (&state.pending_home, role) {
        (Some(home), Role::Worker) => {
            ensure!(
                home.id != self_id,
                "{path} pins this installation as its home"
            );
            invite::check_routes(&home.routes)
                .with_context(|| format!("{path} pins an unsafe home route"))?;
        }
        (Some(_), Role::Home) => bail!("{path} pins a home in a home store"),
        (None, _) => {}
    }
    Ok(())
}

/// Lowercase hex for `[u8; 16]` ids in the store.
mod id_hex {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &crate::Id, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&hex::encode(&value[..]))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<crate::Id, D::Error> {
        let text = String::deserialize(deserializer)?;
        decode(&text).map_err(serde::de::Error::custom)
    }

    fn decode(text: &str) -> Result<crate::Id, &'static str> {
        let bytes = hex::decode(text).map_err(|_| "expected hex digits")?;
        <[u8; 16]>::try_from(bytes.as_slice()).map_err(|_| "expected 32 hex digits")
    }

    pub mod vec {
        use serde::{Deserialize, Deserializer, Serializer, ser::SerializeSeq};

        pub fn serialize<S: Serializer>(
            value: &[crate::Id],
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            let mut seq = serializer.serialize_seq(Some(value.len()))?;
            for id in value {
                seq.serialize_element(&hex::encode(&id[..]))?;
            }
            seq.end()
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Vec<crate::Id>, D::Error> {
            let texts = Vec::<String>::deserialize(deserializer)?;
            texts
                .iter()
                .map(|text| super::decode(text).map_err(serde::de::Error::custom))
                .collect()
        }
    }
}

/// Lowercase hex for `[u8; 32]` hashes in the store.
mod hash_hex {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &crate::Hash, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&hex::encode(&value[..]))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<crate::Hash, D::Error> {
        let text = String::deserialize(deserializer)?;
        let bytes =
            hex::decode(&text).map_err(|_| serde::de::Error::custom("expected hex digits"))?;
        <[u8; 32]>::try_from(bytes.as_slice())
            .map_err(|_| serde::de::Error::custom("expected 64 hex digits"))
    }
}

/// Private local storage: owner-only directory, files and an exclusive lock.
#[cfg(unix)]
mod secure {
    use std::fs::{File, OpenOptions};
    use std::io::{self, Read, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::path::Path;

    #[cfg(target_os = "linux")]
    use std::ffi::CString;
    #[cfg(target_os = "linux")]
    use std::os::unix::ffi::OsStrExt;

    use anyhow::{Context, Result, bail, ensure};

    /// Directory mode: only the owner may list or enter.
    const PRIVATE_DIR: u32 = 0o700;
    /// File mode: only the owner may read or write.
    const PRIVATE_FILE: u32 = 0o600;
    /// Refuse flags shared by every open: never follow a planted link, never leak the descriptor.
    const PRIVATE_OPEN: i32 = libc::O_NOFOLLOW | libc::O_CLOEXEC;

    /// Create the directory if needed and make it owner-only, local and owned by this user.
    pub fn prepare_dir(dir: &Path) -> Result<()> {
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(PRIVATE_DIR)
            .create(dir)
            .with_context(|| format!("create the farm trust directory {}", dir.display()))?;
        let meta =
            std::fs::symlink_metadata(dir).with_context(|| format!("inspect {}", dir.display()))?;
        ensure!(
            meta.file_type().is_dir(),
            "{} is not a directory; farm trust needs a private folder",
            dir.display()
        );
        ensure!(
            meta.uid() == effective_uid(),
            "{} belongs to another user; farm trust needs a folder owned by this user",
            dir.display()
        );
        if let Some(fs) = network_fs(dir) {
            bail!(
                "{} is on {fs}, a network filesystem; farm trust needs private local storage",
                dir.display()
            );
        }
        if meta.permissions().mode() & 0o7777 != PRIVATE_DIR {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(PRIVATE_DIR))
                .with_context(|| format!("restrict {} to its owner", dir.display()))?;
        }
        Ok(())
    }

    /// Take the store's exclusive lock without waiting. Held until the guard is dropped.
    pub fn lock(dir: &Path) -> Result<super::StoreLock> {
        let path = dir.join(super::LOCK_FILE);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(PRIVATE_FILE)
            .custom_flags(PRIVATE_OPEN)
            .open(&path)
            .with_context(|| format!("open the farm trust lock {}", path.display()))?;
        verify_private(&file, &path)?;
        // SAFETY: flock(2) on a descriptor this process owns.
        let code = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if code != 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::WouldBlock {
                bail!(
                    "another ba-farm broker already uses {}; one identity has exactly one writer",
                    dir.display()
                );
            }
            return Err(error).with_context(|| format!("lock {}", path.display()));
        }
        Ok(super::StoreLock(file))
    }

    /// Read a private file, or `None` when it does not exist yet.
    pub fn read(dir: &Path, name: &str, max: usize) -> Result<Option<Vec<u8>>> {
        let path = dir.join(name);
        let file = match OpenOptions::new()
            .read(true)
            // A FIFO must reach the regular-file check without waiting for a writer.
            .custom_flags(PRIVATE_OPEN | libc::O_NONBLOCK)
            .open(&path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error).with_context(|| format!("open {}", path.display())),
        };
        verify_private(&file, &path)?;
        let meta = file.metadata()?;
        ensure!(meta.is_file(), "{} is not a regular file", path.display());
        ensure!(
            meta.len() <= max as u64,
            "{} is larger than {max} bytes",
            path.display()
        );
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        file.take(max as u64 + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() <= max,
            "{} grew while it was read",
            path.display()
        );
        Ok(Some(bytes))
    }

    /// Write a private file through a synced temporary file and an atomic rename.
    pub fn write_atomic(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
        let path = dir.join(name);
        let temp = dir.join(format!(".{name}.{}.tmp", hex::encode(crate::random::<8>())));
        let written = (|| -> Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(PRIVATE_FILE)
                .custom_flags(PRIVATE_OPEN)
                .open(&temp)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temp, &path)?;
            sync_dir(dir)
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(&temp);
        }
        written.with_context(|| format!("write {}", path.display()))
    }

    /// Create a private file that must not exist yet.
    pub fn create_new(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
        let path = dir.join(name);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(PRIVATE_FILE)
            .custom_flags(PRIVATE_OPEN)
            .open(&path)
            .with_context(|| format!("create {}", path.display()))?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        sync_dir(dir)
    }

    fn sync_dir(dir: &Path) -> Result<()> {
        File::open(dir)
            .and_then(|handle| handle.sync_all())
            .with_context(|| format!("sync {}", dir.display()))
    }

    /// A trust file must be a regular, singly linked file owned by this user with owner-only mode.
    fn verify_private(file: &File, path: &Path) -> Result<()> {
        let meta = file.metadata()?;
        ensure!(meta.is_file(), "{} is not a regular file", path.display());
        ensure!(
            meta.uid() == effective_uid(),
            "{} belongs to another user; farm trust needs files owned by this user",
            path.display()
        );
        ensure!(
            meta.nlink() == 1,
            "{} has {} hard links; farm trust needs a private regular file",
            path.display(),
            meta.nlink()
        );
        let mode = meta.permissions().mode() & 0o777;
        ensure!(
            mode & 0o077 == 0,
            "{} has mode {mode:04o}; farm trust needs owner-only access (remove group and other permissions)",
            path.display()
        );
        Ok(())
    }

    fn effective_uid() -> u32 {
        // SAFETY: geteuid(2) takes no arguments and cannot fail.
        unsafe { libc::geteuid() }
    }

    /// The network filesystem type of `dir`, if it is one farm trust must refuse.
    #[cfg(target_os = "linux")]
    fn network_fs(dir: &Path) -> Option<String> {
        let path = CString::new(dir.as_os_str().as_bytes()).ok()?;
        // SAFETY: statfs(2) fills a zeroed struct this process owns.
        let mut fs: libc::statfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statfs(path.as_ptr(), &mut fs) } != 0 {
            return None;
        }
        // Magic numbers from linux/magic.h; f_type's width differs between Linux targets.
        #[allow(clippy::unnecessary_cast)]
        let name = match fs.f_type as i64 {
            0x6969 => "nfs",
            0x517b => "smb",
            0xff53_4d42 => "cifs",
            0xfe53_4d42 => "smb2",
            0x0102_1997 => "9p",
            0x00c3_6400 => "ceph",
            0x5346_414f => "afs",
            0x0bd0_0bd0 => "lustre",
            0x4750_4653 => "gpfs",
            0x6573_5546 => "fuse",
            _ => return None,
        };
        Some(name.to_string())
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    fn network_fs(dir: &Path) -> Option<String> {
        let path = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
        // SAFETY: statfs(2) fills a zeroed struct this process owns; f_fstypename is a C string.
        let mut fs: libc::statfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statfs(path.as_ptr(), &mut fs) } != 0 {
            return None;
        }
        let name = unsafe { std::ffi::CStr::from_ptr(fs.f_fstypename.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        matches!(
            name.as_str(),
            "nfs" | "smbfs" | "afpfs" | "webdav" | "cifs" | "macfuse" | "osxfuse"
        )
        .then_some(name)
    }
}

/// Windows keeps the same interface with a protected DACL, a share-mode lock and DPAPI sealing.
#[cfg(windows)]
#[path = "trust/windows.rs"]
mod secure;

/// No secure credential storage is implemented on this platform yet: fail closed rather than write
/// a key with permissive permissions.
#[cfg(not(any(unix, windows)))]
mod secure {
    use std::fs::File;
    use std::path::Path;

    use anyhow::{Result, bail};

    const UNSUPPORTED: &str = "secure farm trust storage is not implemented on this platform; refusing to create an identity or grants";

    pub fn prepare_dir(_dir: &Path) -> Result<()> {
        bail!(UNSUPPORTED)
    }

    pub fn lock(_dir: &Path) -> Result<File> {
        bail!(UNSUPPORTED)
    }

    pub fn read(_dir: &Path, _name: &str, _max: usize) -> Result<Option<Vec<u8>>> {
        bail!(UNSUPPORTED)
    }

    pub fn write_atomic(_dir: &Path, _name: &str, _bytes: &[u8]) -> Result<()> {
        bail!(UNSUPPORTED)
    }

    pub fn create_new(_dir: &Path, _name: &str, _bytes: &[u8]) -> Result<()> {
        bail!(UNSUPPORTED)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn dir() -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix("baku-farm-trust-")
            .tempdir()
            .expect("temp dir")
    }

    fn worker() -> EndpointId {
        SecretKey::generate().public()
    }

    fn generation() -> Id {
        crate::random()
    }

    fn home_addr(key: &SecretKey) -> EndpointAddr {
        EndpointAddr::from_parts(
            key.public(),
            [TransportAddr::Ip(
                "127.0.0.1:4433".parse().expect("socket address"),
            )],
        )
    }

    fn endpoint_hex(id: EndpointId) -> String {
        hex::encode(id.as_bytes())
    }

    #[test]
    fn opens_a_private_store_and_resumes_the_identity() {
        let tmp = dir();
        let first = Trust::open(tmp.path(), Role::Home).expect("open");
        let id = first.id();
        assert_eq!(id, first.key().public());
        assert!(first.epoch() >= 1);
        assert!(!first.active());
        assert!(first.peers().is_empty());
        let epoch = first.epoch();
        drop(first);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let meta = std::fs::metadata(tmp.path()).expect("dir");
            assert_eq!(meta.permissions().mode() & 0o777, 0o700);
            for name in [STATE_FILE, KEY_FILE, LOCK_FILE] {
                let meta = std::fs::metadata(tmp.path().join(name)).expect(name);
                assert_eq!(
                    meta.permissions().mode() & 0o777,
                    0o600,
                    "{name} is not owner-only"
                );
            }
        }

        let second = Trust::open(tmp.path(), Role::Home).expect("reopen");
        assert_eq!(second.id(), id);
        assert!(second.epoch() >= epoch);
    }

    #[test]
    fn reuses_identity_from_a_replaced_executable() {
        const CHILD_ID: &str = "BA_FARM_TEST_EXPECTED_ID";
        let exe = std::env::current_exe().unwrap();
        if let Ok(expected) = std::env::var(CHILD_ID) {
            let root = exe.parent().unwrap().join("config");
            let worker = Trust::open(&root, Role::Worker).unwrap();
            assert_eq!(worker.id().to_string(), expected);
            return;
        }

        let tmp = tempfile::tempdir_in(exe.parent().unwrap()).unwrap();
        let root = tmp.path().join("config");
        let id = Trust::open(&root, Role::Worker).unwrap().id();
        let replacement = tmp.path().join("updated-broker");
        // On Linux a concurrent fork can inherit a copy's writer until exec (ETXTBSY).
        #[cfg(target_os = "linux")]
        std::fs::hard_link(exe, &replacement).unwrap();
        #[cfg(not(target_os = "linux"))]
        std::fs::copy(exe, &replacement).unwrap();
        let output = std::process::Command::new(replacement)
            .env(CHILD_ID, id.to_string())
            .args([
                "--exact",
                "trust::tests::reuses_identity_from_a_replaced_executable",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{output:?}"
        );
    }

    #[test]
    fn refuses_a_second_writer() {
        let tmp = dir();
        let first = Trust::open(tmp.path(), Role::Home).expect("open");
        // Model a descriptor inherited by a parallel sandbox launcher before exec.
        let _inherited = first._lock.0.try_clone().expect("dup lock");
        let error = Trust::open(tmp.path(), Role::Home).expect_err("second writer");
        assert!(error.to_string().contains("one writer"), "{error}");
        drop(first);
        Trust::open(tmp.path(), Role::Home).expect("after release");
    }

    #[test]
    fn hosts_and_redeems_exactly_once() {
        let tmp = dir();
        let mut home = Trust::open(tmp.path(), Role::Home).expect("open");
        let key = home.key();
        let worker = worker();
        let first_session = generation();

        let invite = home
            .host(worker, first_session, home_addr(&key))
            .expect("host")
            .expect("a ticket for an unknown worker");
        assert!(home.active());
        assert!(home.pending(worker));
        assert!(!home.admitted(worker));
        assert!(!home.allowed(worker, first_session));
        assert!(home.peers().is_empty());

        let decoded = Invite::decode(&invite.encode(), worker).expect("decode");
        assert_eq!(decoded, invite);

        home.redeem(worker, invite.id, [0u8; 32])
            .expect_err("a wrong token must not pair");
        home.redeem(worker, crate::random(), invite.token)
            .expect_err("a wrong invite id must not pair");
        assert!(!home.admitted(worker));

        home.redeem(worker, invite.id, invite.token)
            .expect("redeem");
        assert!(home.admitted(worker));
        assert!(home.allowed(worker, first_session));
        assert!(!home.allowed(worker, generation()));
        assert!(!home.pending(worker));
        assert_eq!(home.peers(), vec![worker]);
        home.redeem(worker, invite.id, invite.token)
            .expect_err("a redeemed invite is consumed");

        let second_session = generation();
        assert!(
            home.host(worker, second_session, home_addr(&key))
                .expect("host again")
                .is_none(),
            "a trusted worker is authorized locally without a ticket"
        );
        assert!(home.allowed(worker, second_session));
        assert!(home.allowed(worker, first_session));

        drop(home);
        let home = Trust::open(tmp.path(), Role::Home).expect("reopen");
        assert!(home.admitted(worker));
        assert!(home.allowed(worker, second_session));
        assert_eq!(home.peers(), vec![worker]);
    }

    #[test]
    fn hosting_replaces_the_previous_ticket() {
        let tmp = dir();
        let mut home = Trust::open(tmp.path(), Role::Home).expect("open");
        let key = home.key();
        let worker = worker();
        let addr = home_addr(&key);
        let first = home
            .host(worker, generation(), addr.clone())
            .expect("host")
            .expect("ticket");
        let second = home
            .host(worker, generation(), addr)
            .expect("host")
            .expect("ticket");
        assert_ne!(first.token, second.token);
        assert_ne!(first.id, second.id);
        home.redeem(worker, first.id, first.token)
            .expect_err("the replaced ticket must not pair");
        home.redeem(worker, second.id, second.token)
            .expect("the current ticket pairs");
        assert!(home.admitted(worker));
    }

    #[test]
    fn invitations_die_with_the_process_and_with_time() {
        let tmp = dir();
        let mut home = Trust::open(tmp.path(), Role::Home).expect("open");
        let key = home.key();
        let addr = home_addr(&key);
        let worker = worker();

        let invite = home
            .host(worker, generation(), addr.clone())
            .expect("host")
            .expect("ticket");
        drop(home);
        let mut home = Trust::open(tmp.path(), Role::Home).expect("reopen");
        assert!(!home.pending(worker), "restart invalidated the invitation");
        assert!(!home.active());
        home.redeem(worker, invite.id, invite.token)
            .expect_err("a pre-restart token must not pair");

        let invite = home
            .host(worker, generation(), addr.clone())
            .expect("host")
            .expect("ticket");
        home.state.invites[0].deadline = Some(Instant::now() - Duration::from_secs(1));
        assert!(!home.pending(worker), "the monotonic deadline passed");
        home.redeem(worker, invite.id, invite.token)
            .expect_err("an expired invitation must not pair");

        let invite = home
            .host(worker, generation(), addr)
            .expect("host")
            .expect("ticket");
        home.state.invites[0].expires_at = invite::now_unix() - 1;
        assert!(!home.pending(worker), "the absolute expiry passed");
        home.redeem(worker, invite.id, invite.token)
            .expect_err("an expired invitation must not pair");
        assert!(!home.admitted(worker));
    }

    #[test]
    fn revokes_by_endpoint_and_invite_id() {
        let tmp = dir();
        let mut home = Trust::open(tmp.path(), Role::Home).expect("open");
        let key = home.key();
        let addr = home_addr(&key);
        let trusted = worker();
        let invited = worker();

        let ticket = home
            .host(trusted, generation(), addr.clone())
            .expect("host")
            .expect("ticket");
        home.redeem(trusted, ticket.id, ticket.token)
            .expect("redeem");
        let pending = home
            .host(invited, generation(), addr)
            .expect("host")
            .expect("ticket");
        let epoch = home.epoch();

        assert!(
            home.revoke(&hex::encode(pending.id).to_uppercase())
                .expect("revoke invite")
        );
        assert!(!home.pending(invited));
        assert!(home.admitted(trusted), "revoking an invite keeps peers");
        assert!(!home.revoke(&hex::encode(pending.id)).expect("revoke again"));

        assert!(home.revoke(&endpoint_hex(trusted)).expect("revoke peer"));
        assert!(!home.admitted(trusted));
        assert!(!home.allowed(trusted, crate::random()));
        assert!(home.peers().is_empty());
        assert!(!home.active());
        assert!(home.epoch() > epoch);
        assert!(!home.revoke(&endpoint_hex(trusted)).expect("revoke again"));

        let own = endpoint_hex(home.id());
        assert!(home.revoke(&own).is_err(), "revoking itself is refused");
        assert!(home.revoke("nonsense").is_err());
        let unknown = "00".repeat(16);
        assert!(!home.revoke(&unknown).expect("unknown invite"));

        drop(home);
        let home = Trust::open(tmp.path(), Role::Home).expect("reopen");
        assert!(home.peers().is_empty(), "the tombstone holds");
    }

    #[test]
    fn interrupted_join_keeps_the_route_but_needs_a_ticket() {
        let tmp = dir();
        let addr = home_addr(&SecretKey::generate());
        let mut worker = Trust::open(tmp.path(), Role::Worker).unwrap();
        worker.pin(addr.clone()).unwrap();
        drop(worker);
        let mut worker = Trust::open(tmp.path(), Role::Worker).unwrap();
        assert!(!worker.is_paired());
        assert_eq!(worker.home(), Some(addr.clone()));
        worker.paired(addr.id).unwrap();
        assert!(worker.is_paired());
        worker.revoke(&addr.id.to_string()).unwrap();
        assert!(!worker.is_paired());
    }

    #[test]
    fn a_worker_pins_one_home_and_resumes_it() {
        let tmp = dir();
        let mut worker = Trust::open(tmp.path(), Role::Worker).expect("open");
        let home = SecretKey::generate();
        let addr = home_addr(&home);
        assert!(worker.home().is_none());
        assert!(!worker.active());

        worker.pin(addr.clone()).expect("pin");
        assert!(worker.pending(home.public()));
        assert_eq!(worker.home(), Some(addr.clone()));
        assert!(worker.active());
        assert!(!worker.admitted(home.public()));
        drop(worker);

        let mut worker = Trust::open(tmp.path(), Role::Worker).expect("reopen");
        assert_eq!(
            worker.home(),
            Some(addr.clone()),
            "the pinned home survives a restart"
        );
        worker.paired(home.public()).expect("paired");
        assert!(worker.admitted(home.public()));
        assert!(worker.allowed(home.public(), crate::random()));
        assert_eq!(worker.home(), Some(addr.clone()));
        assert!(!worker.pending(home.public()));
        assert_eq!(worker.peers(), vec![home.public()]);

        let other = SecretKey::generate();
        assert!(
            worker.pin(home_addr(&other)).is_err(),
            "one worker trusts one home"
        );
        assert!(worker.paired(other.public()).is_err());
        assert!(worker.paired(home.public()).is_ok(), "re-pairing is benign");

        assert!(worker.revoke(&endpoint_hex(home.public())).expect("revoke"));
        assert!(!worker.admitted(home.public()));
        assert!(worker.home().is_none());
        assert!(!worker.active());
        assert!(!worker.revoke(&endpoint_hex(home.public())).expect("again"));
        drop(worker);

        let worker = Trust::open(tmp.path(), Role::Worker).expect("reopen");
        assert!(!worker.active());
    }

    #[test]
    fn refuses_foreign_roles_and_corrupt_state() {
        let tmp = dir();
        drop(Trust::open(tmp.path(), Role::Home).expect("open"));
        let error = Trust::open(tmp.path(), Role::Worker).expect_err("role mismatch");
        assert!(error.to_string().contains("home installation"), "{error}");

        let state = tmp.path().join(STATE_FILE);
        std::fs::write(&state, b"{not json").expect("write");
        let error = Trust::open(tmp.path(), Role::Home).expect_err("corrupt json");
        assert!(error.to_string().contains("corrupt"), "{error}");

        std::fs::write(&state, b"").expect("write");
        assert!(Trust::open(tmp.path(), Role::Home).is_err());
    }

    #[test]
    fn refuses_unknown_state_fields() {
        let tmp = dir();
        drop(Trust::open(tmp.path(), Role::Home).expect("open"));
        let state = tmp.path().join(STATE_FILE);
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&state).expect("read")).expect("json");
        value["surprise"] = serde_json::json!(true);
        std::fs::write(&state, serde_json::to_vec_pretty(&value).expect("json")).expect("write");
        let error = Trust::open(tmp.path(), Role::Home).expect_err("unknown field");
        assert!(error.to_string().contains("corrupt"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn refuses_permissive_state() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = dir();
        drop(Trust::open(tmp.path(), Role::Home).expect("open"));
        let state = tmp.path().join(STATE_FILE);
        std::fs::set_permissions(&state, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        let error = Trust::open(tmp.path(), Role::Home).expect_err("permissive state");
        assert!(error.to_string().contains("owner-only"), "{error}");
    }

    #[test]
    fn refuses_exposed_and_symlinked_keys_without_fallback() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let tmp = dir();
        let root = tmp.path();
        drop(Trust::open(root, Role::Worker).unwrap());
        let key = root.join(KEY_FILE);
        let backup = root.join("original");
        let open = || load_or_create_key(root, || panic!("must not attempt migration"));
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(open().unwrap_err().to_string().contains("owner-only"));
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::rename(&key, &backup).unwrap();
        symlink(&backup, &key).unwrap();
        assert!(open().is_err());
        assert!(key.is_symlink());
    }

    #[test]
    fn never_regenerates_a_damaged_key() {
        let tmp = dir();
        let first = Trust::open(tmp.path(), Role::Home).expect("open");
        let id = first.id();
        drop(first);

        let path = tmp.path().join(KEY_FILE);
        let original = std::fs::read(&path).expect("read key");
        let mut damaged = original.clone();
        let last = damaged.len() - 1;
        damaged[last] ^= 1;
        std::fs::write(&path, &damaged).expect("write key");
        let error = Trust::open(tmp.path(), Role::Home).expect_err("damaged key");
        assert!(error.to_string().contains("corrupt"), "{error}");
        assert_eq!(
            std::fs::read(&path).expect("read key"),
            damaged,
            "the key file must not be rewritten"
        );

        std::fs::write(&path, &original).expect("restore");
        let again = Trust::open(tmp.path(), Role::Home).expect("restored key");
        assert_eq!(again.id(), id);
    }

    #[test]
    fn host_rejects_foreign_and_unsafe_addresses() {
        let tmp = dir();
        let mut home = Trust::open(tmp.path(), Role::Home).expect("open");
        let key = home.key();
        let worker = worker();
        assert!(
            home.host(worker, generation(), home_addr(&SecretKey::generate()))
                .is_err(),
            "a foreign home address is refused"
        );
        assert!(
            home.host(key.public(), generation(), home_addr(&key))
                .is_err(),
            "a home cannot host itself"
        );
        let unsafe_addr = EndpointAddr::from_parts(
            key.public(),
            [TransportAddr::Ip(
                "0.0.0.0:4433".parse().expect("socket address"),
            )],
        );
        assert!(
            home.host(worker, generation(), unsafe_addr).is_err(),
            "an unsafe route is refused"
        );
        assert!(!home.pending(worker));
        assert!(!home.active());
    }

    #[test]
    fn roles_do_not_cross() {
        let tmp = dir();
        let home_dir = tmp.path().join("home");
        let worker_dir = tmp.path().join("worker");
        let mut home = Trust::open(&home_dir, Role::Home).expect("home");
        let mut worker_store = Trust::open(&worker_dir, Role::Worker).expect("worker");
        let peer = worker();
        let addr = home_addr(&home.key());
        assert!(
            worker_store.host(peer, generation(), addr.clone()).is_err(),
            "a worker never hosts"
        );
        assert!(home.pin(addr).is_err(), "a home never pins a home");
        assert!(home.paired(peer).is_err(), "a home never pairs");
        assert!(worker_store.redeem(peer, generation(), [0u8; 32]).is_err());
        assert!(home.home().is_none());
    }

    #[test]
    fn persists_only_digests_and_leaves_no_temporaries() {
        let tmp = dir();
        let mut home = Trust::open(tmp.path(), Role::Home).expect("open");
        let key = home.key();
        let worker = worker();
        let invite = home
            .host(worker, generation(), home_addr(&key))
            .expect("host")
            .expect("ticket");

        let state = std::fs::read_to_string(tmp.path().join(STATE_FILE)).expect("state");
        let value: serde_json::Value = serde_json::from_str(&state).expect("json");
        assert_eq!(value["v"], 1);
        assert_eq!(value["role"], "home");
        assert!(state.contains("token_digest"), "{state}");
        assert!(
            state.contains(&hex::encode(invite_digest(&invite.id, &invite.token))),
            "the digest of the token is stored"
        );
        assert!(
            !state.contains(&hex::encode(invite.token)),
            "a raw token was persisted"
        );
        assert!(
            !state.contains("127.0.0.1"),
            "a raw route was persisted with the invitation"
        );

        home.redeem(worker, invite.id, invite.token)
            .expect("redeem");
        let state = std::fs::read_to_string(tmp.path().join(STATE_FILE)).expect("state");
        assert!(!state.contains(&hex::encode(invite.token)));
        assert!(state.contains("paired_at"), "{state}");

        let names: Vec<String> = std::fs::read_dir(tmp.path())
            .expect("dir")
            .map(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(names.len(), 3, "unexpected files: {names:?}");
        assert!(
            names.iter().all(|name| !name.ends_with(".tmp")),
            "a temporary file survived: {names:?}"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let meta = std::fs::metadata(tmp.path().join(STATE_FILE)).expect("state");
            assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        }
    }
    #[test]
    fn refuses_a_missing_key_for_an_existing_store() {
        let tmp = dir();
        drop(Trust::open(tmp.path(), Role::Home).expect("open"));
        let key = tmp.path().join(KEY_FILE);
        std::fs::remove_file(&key).expect("remove the key file");
        let error = Trust::open(tmp.path(), Role::Home).expect_err("missing key");
        assert!(error.to_string().contains("refusing to create"), "{error}");
        assert!(!key.exists(), "a replacement key was written");
    }

    #[test]
    fn rehosting_a_revoked_worker_needs_a_fresh_ticket() {
        let tmp = dir();
        let mut home = Trust::open(tmp.path(), Role::Home).expect("open");
        let key = home.key();
        let addr = home_addr(&key);
        let worker = worker();

        let first_session = generation();
        let first = home
            .host(worker, first_session, addr.clone())
            .expect("host")
            .expect("ticket");
        home.redeem(worker, first.id, first.token).expect("redeem");
        assert!(home.allowed(worker, first_session));
        assert!(home.revoke(&endpoint_hex(worker)).expect("revoke"));
        assert!(!home.admitted(worker));
        assert!(!home.allowed(worker, first_session));
        assert!(home.peers().is_empty());

        let second_session = generation();
        let second = home
            .host(worker, second_session, addr)
            .expect("host again")
            .expect("a revoked worker gets a new ticket, never a silent grant");
        assert_ne!(second.id, first.id);
        assert_ne!(second.token, first.token);
        assert!(home.pending(worker));
        assert!(!home.admitted(worker));
        home.redeem(worker, first.id, first.token)
            .expect_err("the pre-revoke ticket stays dead");
        home.redeem(worker, second.id, second.token)
            .expect("an explicit re-host pairs again");
        assert!(home.admitted(worker));
        assert!(home.allowed(worker, second_session));
        assert!(!home.allowed(worker, first_session));
        assert_eq!(home.peers(), vec![worker]);
    }

    #[test]
    fn a_worker_repaired_after_revoke_needs_a_fresh_ticket() {
        let tmp = dir();
        let mut worker = Trust::open(tmp.path(), Role::Worker).expect("open");
        let home = SecretKey::generate();
        let addr = home_addr(&home);

        worker.pin(addr.clone()).expect("pin");
        worker.paired(home.public()).expect("paired");
        assert!(worker.admitted(home.public()));

        assert!(worker.revoke(&endpoint_hex(home.public())).expect("revoke"));
        assert!(worker.home().is_none(), "a revoked home is never resumed");
        assert!(!worker.pending(home.public()));
        assert!(!worker.admitted(home.public()));
        assert!(!worker.active());
        assert!(
            worker.home().is_none(),
            "a join without a ticket has nothing to resume"
        );

        worker.pin(addr.clone()).expect("pin after revoke");
        assert_eq!(worker.home(), Some(addr.clone()));
        assert!(worker.pending(home.public()));
        worker.paired(home.public()).expect("pair after revoke");
        assert!(worker.admitted(home.public()));
        assert!(worker.allowed(home.public(), crate::random()));
        assert_eq!(worker.home(), Some(addr));
        drop(worker);

        let worker = Trust::open(tmp.path(), Role::Worker).expect("reopen");
        assert!(worker.admitted(home.public()));
        assert!(worker.active());
    }

    #[test]
    fn debug_does_not_print_the_full_identity() {
        let tmp = dir();
        let trust = Trust::open(tmp.path(), Role::Home).expect("open");
        let text = format!("{trust:?}");
        assert!(text.contains("Home"), "{text}");
        assert!(!text.contains(&endpoint_hex(trust.id())), "{text}");
    }
}
