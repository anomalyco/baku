//! Run-scoped, self-contained P2P CAS authority on `baku/seed/1`: workers
//! verify Home's signed `RunToken` offline on every stream. No hash oracle.
use crate::{
    CancellationToken, Hash, Id,
    endpoint::Network,
    leases::Owner,
    link::{Fence, HomeLinkHandle, Link, LinkGrantSender, LinkSwarmCtx, Revoker},
    locality::{LAN_CLUSTER, Locality, SourceTier, source_tier_str},
    manifest::{CHUNK_SIZE, Chunk, MAX_CHUNKS, MAX_DESCRIPTOR},
    store::Store,
    wire::SeedFailure,
};
use anyhow::{Context, Result, ensure};
use futures_lite::StreamExt;
use iroh::{
    Endpoint, EndpointAddr, EndpointId, SecretKey, Signature, TransportAddr,
    endpoint::{Connection, RecvStream, SendStream, VarInt},
    protocol::{AcceptError, ProtocolHandler, RouterBuilder},
};
use iroh_blobs::{
    get::fsm,
    protocol::GetRequest,
    util::{AsyncWriteSendStream, AsyncWriteSendStreamExtra},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncWrite, Sink},
    sync::{Notify, Semaphore},
    time::{Instant, timeout},
};
pub(crate) const ALPN: &[u8] = b"baku/seed/1";
const DOMAIN: &[u8] = b"baku/swarm-token/v2\0";
pub(crate) const TTL: u64 = 86_400;
pub(crate) const STATUS_OK: u8 = 0;
pub(crate) const STATUS_NOT_FOUND: u8 = 1;
pub(crate) const STATUS_UNAUTHORIZED: u8 = 2;
pub(crate) const STATUS_REVOKED: u8 = 3;
pub(crate) const STATUS_RELAY_BUDGET: u8 = 4;
const FETCH: Duration = Duration::from_secs(90);
const PUNCH: Duration = Duration::from_secs(5);
const DIAL_RELAY: Duration = Duration::from_secs(15);
/// Transient failure cooldown base/max; corrupt Bao proofs quarantine forever.
const QUARANTINE_BASE: Duration = Duration::from_secs(1);
const QUARANTINE_MAX: Duration = Duration::from_secs(15);
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap()
}
fn punch_budget(conn: &Connection) -> Duration {
    match crate::endpoint::path(conn).1 {
        Some(rtt) => (rtt * 12).clamp(Duration::from_secs(1), PUNCH),
        None => PUNCH,
    }
}
fn non_direct(conn: &Connection) -> bool {
    crate::endpoint::path(conn).0 != "direct"
}
fn on_stream_done(
    joined: std::result::Result<StreamDone, tokio::task::JoinError>,
    idle_until: &mut Instant,
) -> bool {
    match joined {
        Ok(StreamDone::Close) => true,
        Ok(StreamDone::Continue) => {
            *idle_until = Instant::now() + FETCH * 2;
            false
        }
        Err(_) => false,
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RunToken {
    pub run: Id,
    pub issued: u64,
    pub peers: Vec<(EndpointAddr, u64)>,
    pub producer: Option<EndpointId>,
    /// Optional canonical cluster IDs parallel to `peers` (empty = single cluster).
    pub clusters: Vec<String>,
    /// True for isolated auxiliary `SeedChunks` grants (cross-run CAS / ext fan-out).
    pub aux: bool,
}
impl RunToken {
    pub(crate) fn sign(&self, key: &SecretKey) -> Result<Vec<u8>> {
        let mut body = DOMAIN.to_vec();
        body.extend(postcard::to_allocvec(self)?);
        body.extend(key.sign(&body).to_bytes());
        ensure!(body.len() <= crate::wire::MAX_GRANT, "grant too large");
        Ok(body)
    }
    pub(crate) fn verify(
        bytes: &[u8],
        home: EndpointId,
        expected_run: Option<Id>,
        local: Owner,
    ) -> Result<(Self, [u8; 64])> {
        ensure!(bytes.len() <= crate::wire::MAX_GRANT, "grant too large");
        let split = bytes.len().checked_sub(64).context("short token")?;
        let (message, sig) = bytes.split_at(split);
        let sig: [u8; 64] = sig.try_into()?;
        home.verify(message, &Signature::from_bytes(&sig))?;
        let body = message.strip_prefix(DOMAIN).context("wrong domain")?;
        let (token, rest): (Self, &[u8]) = postcard::take_from_bytes(body)?;
        ensure!(rest.is_empty(), "trailing token bytes");
        if let Some(run) = expected_run {
            ensure!(token.run == run, "wrong run");
        }
        let unique = token
            .peers
            .iter()
            .map(|(a, _)| a.id)
            .collect::<BTreeSet<_>>();
        ensure!(
            (2..=ba_protocol::farm::MAX_PEERS).contains(&unique.len())
                && unique.len() == token.peers.len()
                && token.producer.is_none_or(|id| unique.contains(&id))
                && token
                    .peers
                    .iter()
                    .any(|(a, e)| a.id.as_bytes() == &local.peer && *e == local.epoch),
            "wrong authority"
        );
        ensure!(
            token.clusters.is_empty() || token.clusters.len() == token.peers.len(),
            "cluster list mismatch"
        );
        Ok((token, sig))
    }
    pub(crate) fn cluster_of(&self, idx: usize) -> &str {
        self.clusters
            .get(idx)
            .map(String::as_str)
            .unwrap_or(LAN_CLUSTER)
    }
    pub(crate) fn is_multi_cluster(&self) -> bool {
        self.clusters.len() == self.peers.len()
            && self
                .clusters
                .first()
                .is_some_and(|first| self.clusters.iter().any(|c| c != first))
    }
    #[cfg(test)]
    pub(crate) fn verify_peer(&self, remote: EndpointId, local: EndpointId) -> bool {
        remote != local && self.peers.iter().any(|(a, _)| a.id == remote)
    }
    pub(crate) fn contains_peer(&self, id: EndpointId, epoch: u64) -> bool {
        self.peers.iter().any(|(a, e)| a.id == id && *e == epoch)
    }
}
pub(crate) fn unique_sorted(chunks: &[Chunk]) -> Vec<Chunk> {
    let mut out = chunks.to_vec();
    out.sort_unstable_by_key(|c| (std::cmp::Reverse(c.len), c.blake3));
    out.dedup_by_key(|c| c.blake3);
    out
}
#[cfg(feature = "test-hooks")]
pub(crate) fn stripes(leaves: &[Chunk], peers: usize) -> BTreeMap<Hash, usize> {
    leaves
        .iter()
        .enumerate()
        .map(|(i, c)| (c.blake3, i % peers))
        .collect()
}
#[cfg(feature = "test-hooks")]
fn primaries(token: &RunToken, leaves: &[Chunk]) -> BTreeMap<Hash, usize> {
    let mut primary = stripes(leaves, token.peers.len().max(1));
    if let Some(i) = token
        .peers
        .iter()
        .position(|(a, _)| Some(a.id) == token.producer)
    {
        for slot in primary.values_mut() {
            *slot = i;
        }
    }
    primary
}

/// Returns `None` if `peer_id` is an origin/primary for `hash` (fetches from
/// Home, or IS `token.producer`), or `Some(parent_idx)` in `token.peers`.
/// When all peers are in one cluster, preserves exact `producer` / `stripes`.
fn parent_for(
    token: &RunToken,
    leaves: &[Chunk],
    hash: Hash,
    peer_id: EndpointId,
) -> Option<usize> {
    let peer_idx = token.peers.iter().position(|(a, _)| a.id == peer_id)?;
    if token.aux || !token.is_multi_cluster() {
        if let Some(producer) = token.producer {
            let prod_idx = token.peers.iter().position(|(a, _)| a.id == producer)?;
            return (prod_idx != peer_idx).then_some(prod_idx);
        }
        let pos = leaves.iter().position(|c| c.blake3 == hash)?;
        let prod_idx = pos % token.peers.len().max(1);
        return (prod_idx != peer_idx).then_some(prod_idx);
    }
    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for idx in 0..token.peers.len() {
        groups.entry(token.cluster_of(idx)).or_default().push(idx);
    }
    for members in groups.values_mut() {
        members.sort_by(|a, b| token.peers[*a].0.id.cmp(&token.peers[*b].0.id));
    }
    let peer_cluster = token.cluster_of(peer_idx);
    let peer_members = &groups[peer_cluster];
    let peer_gw = peer_members[0];
    let first_remote_cluster = groups.keys().copied().find(|&c| c != LAN_CLUSTER);
    if let Some(producer) = token.producer {
        let prod_idx = token.peers.iter().position(|(a, _)| a.id == producer)?;
        if peer_idx == prod_idx {
            return None;
        }
        let prod_cluster = token.cluster_of(prod_idx);
        if peer_cluster == prod_cluster {
            return Some(prod_idx);
        }
        if peer_idx != peer_gw {
            return Some(peer_gw);
        }
        if prod_cluster != LAN_CLUSTER {
            return Some(prod_idx);
        }
        if first_remote_cluster == Some(peer_cluster) {
            return Some(prod_idx);
        }
        return first_remote_cluster.map(|rc| groups[rc][0]);
    }
    if peer_cluster == LAN_CLUSTER {
        let pos = leaves.iter().position(|c| c.blake3 == hash)?;
        let owner_idx = peer_members[pos % peer_members.len()];
        return (owner_idx != peer_idx).then_some(owner_idx);
    }
    let origin_cluster = first_remote_cluster?;
    let origin_gw = groups[origin_cluster][0];
    if peer_cluster == origin_cluster {
        return (peer_idx != origin_gw).then_some(origin_gw);
    }
    if peer_idx == peer_gw {
        Some(origin_gw)
    } else {
        Some(peer_gw)
    }
}
pub(crate) type SignedSeedChunks = (Vec<u8>, Vec<u8>, Arc<RelayScope>);

#[derive(Default)]
pub(crate) struct RelayScope {
    pub members: Vec<Hash>,
    pub leaves: Mutex<BTreeMap<Hash, (u32, u32)>>,
}
impl RelayScope {
    fn recipient_bit(&self, recipient: Hash) -> Option<u32> {
        const _: () = assert!(ba_protocol::farm::MAX_PEERS <= 32);
        let index = self.members.iter().position(|id| *id == recipient)?;
        1u32.checked_shl(index.try_into().ok()?)
    }
    fn sender_bit(&self, sender: Hash, recipient: Hash) -> Option<u32> {
        if sender == recipient || !self.members.contains(&sender) {
            return None;
        }
        self.recipient_bit(recipient)
    }
    pub fn receipt(&self, sender: Hash, recipient: Hash, leaf: Hash) -> Option<bool> {
        let bit = self.sender_bit(sender, recipient)?;
        let entries = lock(&self.leaves);
        let (_, spent) = entries.get(&leaf)?;
        Some(*spent & bit != 0)
    }
    pub fn charge(
        &self,
        sender: Hash,
        recipient: Hash,
        leaf: Hash,
        traffic: &crate::transfer::Traffic,
    ) -> bool {
        let Some(bit) = self.sender_bit(sender, recipient) else {
            return false;
        };
        let mut entries = lock(&self.leaves);
        let Some((len, spent)) = entries.get_mut(&leaf) else {
            return false;
        };
        if traffic.charge_mesh_relay(u64::from(*len)).is_err() {
            return false;
        }
        *spent |= bit;
        true
    }
    pub fn add_leaves(&self, chunks: &[Chunk]) {
        let mut entries = lock(&self.leaves);
        for c in chunks {
            entries.entry(c.blake3).or_insert((c.len, 0));
        }
    }
}
pub(crate) fn sign_seed_chunks_grant(
    run: Id,
    peers: &[(EndpointAddr, u64)],
    chunks: &[Chunk],
    producer: EndpointId,
    key: &SecretKey,
) -> Result<Option<SignedSeedChunks>> {
    if !(2..=ba_protocol::farm::MAX_PEERS).contains(&peers.len())
        || !peers.iter().any(|(a, _)| a.id == producer)
    {
        return Ok(None);
    }
    let leaves = unique_sorted(chunks);
    if leaves.is_empty() {
        return Ok(None);
    }
    let chunks_bytes = postcard::to_allocvec(&leaves)?;
    if chunks_bytes.len() > MAX_DESCRIPTOR {
        return Ok(None);
    }
    let token = RunToken {
        run,
        issued: crate::invite::now_unix(),
        peers: peers.to_vec(),
        producer: Some(producer),
        clusters: Vec::new(),
        aux: true,
    };
    let Ok(grant_payload) = token.sign(key) else {
        return Ok(None);
    };
    let scope = Arc::new(RelayScope {
        members: peers.iter().map(|(a, _)| *a.id.as_bytes()).collect(),
        leaves: Mutex::new(leaves.iter().map(|c| (c.blake3, (c.len, 0))).collect()),
    });
    Ok(Some((grant_payload, chunks_bytes, scope)))
}
#[derive(Default)]
pub(crate) struct Plan {
    pub participants: BTreeMap<Owner, EndpointAddr>,
    pub localities: BTreeMap<Owner, Locality>,
    pub solo_stagers: BTreeSet<Owner>,
    senders: BTreeMap<Owner, LinkGrantSender>,
    member_order: Vec<Hash>,
    pub succeeded: u64,
    pub failed: u64,
    pub reasons: BTreeMap<&'static str, u64>,
    pub scope: Arc<RelayScope>,
    signed: Option<Vec<u8>>,
    signed_producer: Option<EndpointId>,
    issued_at: Option<Instant>,
    last_grant_payload: Option<Vec<u8>>,
    signatures: Vec<[u8; 64]>,
    needs_upgrade_push: bool,
    active: BTreeMap<Owner, Revoker>,
    grant_cancel: CancellationToken,
    closed: bool,
}
impl Plan {
    pub fn skipped(&mut self, reason: &'static str) {
        *self.reasons.entry(reason).or_default() += 1;
    }
    pub fn note_solo_stager(&mut self, owner: Owner) {
        if self.participants.contains_key(&owner) {
            self.solo_stagers.insert(owner);
        }
    }
    pub fn cancel_token(&self) -> CancellationToken {
        self.grant_cancel.clone()
    }
    pub fn has_active(&self, owner: Owner) -> bool {
        self.active.contains_key(&owner)
    }
    pub fn leave(&mut self, owner: Owner) {
        self.solo_stagers.remove(&owner);
        self.localities.remove(&owner);
        self.senders.remove(&owner);
        self.active.remove(&owner);
        if self.participants.remove(&owner).is_none() || self.signatures.is_empty() {
            return;
        }
        // Fence the old roster immediately so a terminated or revoked peer
        // cannot keep using it and survivors abort in-flight fetches to a dead
        // peer instead of waiting for the full fetch timeout. Keep the plan
        // open (and survivor senders registered) so a fresh token can be
        // issued for the remaining cohort or a replacement worker.
        self.grant_cancel.cancel();
        self.active.clear();
        self.signed = None;
        self.last_grant_payload = None;
        self.needs_upgrade_push = self.participants.len() >= 2;
    }
    pub fn rebind_participant(&mut self, old: Owner, new: Owner, route: Option<EndpointAddr>) {
        if old.peer != new.peer {
            return;
        }
        self.senders.remove(&old);
        self.active.remove(&old);
        if self.solo_stagers.remove(&old) {
            self.solo_stagers.insert(new);
        }
        if let Some(locality) = self.localities.remove(&old) {
            self.localities.insert(new, locality);
        }
        if let Some(addr) = self.participants.remove(&old) {
            self.participants.insert(new, route.unwrap_or(addr));
            if old.epoch != new.epoch && self.signed.is_some() {
                self.signed = None;
                self.needs_upgrade_push = true;
            }
        }
    }
    pub fn verify_mesh(&self, relay: EndpointId, source: EndpointId, sig: &[u8; 64]) -> bool {
        use subtle::ConstantTimeEq;
        !self.closed
            && !self.grant_cancel.is_cancelled()
            && relay != source
            && self
                .signatures
                .iter()
                .any(|expected| bool::from(sig.ct_eq(expected)))
            && self.participants.values().any(|a| a.id == relay)
            && self.participants.values().any(|a| a.id == source)
    }
    pub fn revoke(&mut self) {
        self.closed = true;
        self.grant_cancel.cancel();
        self.senders.clear();
        self.active.clear();
    }
    pub fn join(&mut self, owner: Owner, addr: EndpointAddr) {
        if self.closed {
            return;
        }
        let already = self.participants.contains_key(&owner);
        if !already && self.participants.len() >= ba_protocol::farm::MAX_PEERS {
            return;
        }
        if !self.member_order.contains(&owner.peer) {
            if self.member_order.len() >= ba_protocol::farm::MAX_PEERS {
                return;
            }
            self.member_order.push(owner.peer);
        }
        let changed = self.participants.get(&owner) != Some(&addr);
        let prev = self.participants.insert(owner, addr);
        if (prev.is_none() || changed) && self.signed.is_some() {
            self.signed = None;
            self.needs_upgrade_push = true;
        }
    }
    pub fn refresh_route(&mut self, owner: Owner, addr: EndpointAddr) {
        if !self.closed
            && let Some(existing) = self.participants.get_mut(&owner)
            && *existing != addr
        {
            *existing = addr;
            if self.signed.is_some() {
                self.signed = None;
                self.needs_upgrade_push = true;
            }
        }
    }
    pub fn set_locality(&mut self, owner: Owner, loc: Locality) {
        if self.localities.get(&owner) == Some(&loc) {
            return;
        }
        self.localities.insert(owner, loc);
        if self.participants.contains_key(&owner) && self.signed.is_some() {
            self.signed = None;
            self.needs_upgrade_push = true;
        }
    }
    pub fn register_sender(
        &mut self,
        run: Id,
        owner: Owner,
        sender: LinkGrantSender,
        relay: Arc<std::sync::atomic::AtomicU64>,
    ) {
        if self.closed || !self.participants.contains_key(&owner) {
            return;
        }
        if let Some(payload) = self.last_grant_payload.clone()
            && !self.active.contains_key(&owner)
            && let Ok(revoker) = sender.grant(run, payload, relay, self.scope.clone())
        {
            self.active.insert(owner, revoker);
        }
        self.senders.insert(owner, sender);
    }
    pub fn register_leaves(&mut self, chunks: &[Chunk]) {
        self.scope.add_leaves(chunks);
    }
    #[allow(clippy::too_many_arguments)]
    pub fn send(
        &mut self,
        link: &Link,
        run: Id,
        owner: Owner,
        chunks: &[Chunk],
        producer: Option<EndpointId>,
        key: &SecretKey,
        relay: Arc<std::sync::atomic::AtomicU64>,
    ) -> Result<bool> {
        let Some(grant) = self.issue(run, owner, chunks, producer, key)? else {
            return Ok(false);
        };
        self.reasons.remove("no_sibling");
        self.last_grant_payload = Some(grant.clone());
        if self.needs_upgrade_push || self.active.len() + 1 < self.participants.len() {
            self.needs_upgrade_push = false;
            let siblings: Vec<Owner> = self
                .participants
                .keys()
                .copied()
                .filter(|p| *p != owner)
                .collect();
            for sibling in siblings {
                if let Some(revoker) = self.active.get_mut(&sibling) {
                    let _ = revoker.upgrade(grant.clone(), relay.clone(), self.scope.clone());
                } else if let Some(sender) = self.senders.get(&sibling)
                    && let Ok(revoker) =
                        sender.grant(run, grant.clone(), relay.clone(), self.scope.clone())
                {
                    self.active.insert(sibling, revoker);
                }
            }
        }
        if let Some(revoker) = self.active.get_mut(&owner) {
            revoker.upgrade(grant, relay, self.scope.clone())?;
        } else {
            let revoker = link.grant(run, grant, relay, self.scope.clone())?;
            self.active.insert(owner, revoker);
        }
        Ok(true)
    }
    fn issue(
        &mut self,
        run: Id,
        owner: Owner,
        chunks: &[Chunk],
        producer: Option<EndpointId>,
        key: &SecretKey,
    ) -> Result<Option<Vec<u8>>> {
        if self.closed
            || !(2..=ba_protocol::farm::MAX_PEERS).contains(&self.participants.len())
            || !self.participants.contains_key(&owner)
        {
            return Ok(None);
        }
        self.scope.add_leaves(chunks);
        let now_inst = Instant::now();
        let stale = self.issued_at.is_some_and(|ts| {
            now_inst.saturating_duration_since(ts) >= Duration::from_secs(TTL / 2)
        });
        let producer_changed = self.signed.is_some() && self.signed_producer != producer;
        if self.signed.is_none() || stale || producer_changed {
            if self.grant_cancel.is_cancelled() {
                self.grant_cancel = crate::CancellationToken::new();
            }
            let mut members = self.member_order.clone();
            for p in self.participants.keys() {
                if !members.contains(&p.peer) {
                    members.push(p.peer);
                }
            }
            let leaf_map = lock(&self.scope.leaves).clone();
            let issued = crate::invite::now_unix();
            let token = RunToken {
                run,
                issued: if stale {
                    issued.saturating_add(1)
                } else {
                    issued
                },
                peers: self
                    .participants
                    .iter()
                    .map(|(id, a)| (a.clone(), id.epoch))
                    .collect(),
                producer,
                clusters: self
                    .participants
                    .keys()
                    .map(|owner| {
                        self.localities
                            .get(owner)
                            .map(|loc| loc.cluster_id.clone())
                            .unwrap_or_else(|| LAN_CLUSTER.to_owned())
                    })
                    .collect(),
                aux: false,
            };
            if DOMAIN.len() + postcard::to_allocvec(&token)?.len() + 64 > crate::wire::MAX_GRANT {
                return Ok(None);
            }
            let signed = token.sign(key)?;
            let sig: [u8; 64] = signed[signed.len() - 64..].try_into()?;
            if !self.signatures.contains(&sig) {
                self.signatures.push(sig);
            }
            self.scope = Arc::new(RelayScope {
                members,
                leaves: Mutex::new(leaf_map),
            });
            self.issued_at = Some(now_inst);
            self.signed_producer = producer;
            self.signed = Some(signed);
            if stale || producer_changed {
                self.needs_upgrade_push = true;
            }
        }
        Ok(Some(self.signed.as_ref().unwrap().clone()))
    }
    #[cfg(feature = "test-hooks")]
    pub fn signature_count(&self) -> usize {
        self.signatures.len()
    }
    #[cfg(feature = "test-hooks")]
    pub fn wave(
        &mut self,
        run: Id,
        owner: Owner,
        chunks: &[Chunk],
        key: &SecretKey,
    ) -> Result<Vec<EndpointId>> {
        let encoded = self
            .issue(run, owner, chunks, None, key)?
            .context("no swarm")?;
        let (token, _) = RunToken::verify(&encoded, key.public(), Some(run), owner)?;
        let leaves = unique_sorted(chunks);
        let primary = primaries(&token, &leaves);
        Ok(chunks
            .iter()
            .map(|c| token.peers[primary[&c.blake3]].0.id)
            .collect())
    }
}
fn grant_live(
    tok: &CancellationToken,
    home: &Connection,
    deadline: Instant,
    fence: &Fence,
) -> bool {
    !tok.is_cancelled()
        && home.close_reason().is_none()
        && Instant::now() < deadline
        && Instant::now() < fence.deadline()
}
async fn await_stopped(
    cancel: &CancellationToken,
    home: &Connection,
    deadline: Instant,
    fence: &Fence,
) {
    let until = deadline.min(fence.deadline());
    if cancel.is_cancelled() || home.close_reason().is_some() || Instant::now() >= until {
        return;
    }
    tokio::select! {
        biased;
        _ = cancel.cancelled() => {}
        _ = home.closed() => {}
        _ = tokio::time::sleep_until(until) => {}
    }
}
pub(crate) struct Active {
    local: EndpointId,
    local_epoch: u64,
    raw_token: Arc<[u8]>,
    token: RunToken,
    signature: [u8; 64],
    deadline: Instant,
    home: Connection,
    fence: Fence,
    is_aux: bool,
    aux_leaves: Option<Arc<BTreeMap<Hash, Chunk>>>,
}
impl Active {
    fn live(&self) -> bool {
        grant_live(&self.fence.cancel, &self.home, self.deadline, &self.fence)
    }
    async fn stopped(&self) {
        await_stopped(&self.fence.cancel, &self.home, self.deadline, &self.fence).await;
    }
    fn permits(&self, id: EndpointId) -> bool {
        self.live() && self.token.peers.iter().any(|(a, _)| a.id == id)
    }
    fn accepts(&self, id: EndpointId, signature: &[u8; 64]) -> bool {
        use subtle::ConstantTimeEq;
        self.permits(id) && bool::from(signature.ct_eq(&self.signature))
    }
}
pub(crate) struct MeshRelayGrant {
    local: EndpointId,
    run: Id,
    signature: [u8; 64],
    peers: BTreeSet<EndpointId>,
    home: Connection,
    home_addr: EndpointAddr,
    fence: Fence,
    deadline: Instant,
}
impl MeshRelayGrant {
    fn live(&self) -> bool {
        grant_live(
            &self.fence.mesh_cancel,
            &self.home,
            self.deadline,
            &self.fence,
        )
    }
    async fn stopped(&self) {
        await_stopped(
            &self.fence.mesh_cancel,
            &self.home,
            self.deadline,
            &self.fence,
        )
        .await;
    }
    fn has_member(&self, id: EndpointId) -> bool {
        self.live() && id != self.local && self.peers.contains(&id)
    }
    fn accepts(&self, id: EndpointId, run: Id, signature: &[u8; 64]) -> bool {
        use subtle::ConstantTimeEq;
        self.has_member(id) && self.run == run && bool::from(signature.ct_eq(&self.signature))
    }
}
#[derive(Clone, Debug)]
pub(crate) struct MeshGrantInfo {
    pub run: Id,
    pub signature: [u8; 64],
    pub peers: Vec<EndpointAddr>,
    pub home: EndpointId,
    pub expires: Instant,
}
#[derive(Clone, Default)]
pub(crate) struct Service(Arc<Registry>);
#[derive(Default)]
struct RunCas {
    expected: Mutex<Vec<Chunk>>,
    ready: Mutex<BTreeMap<Hash, Chunk>>,
    staging_complete: AtomicBool,
    published: Notify,
}
type PinnedSet = BTreeMap<Hash, Chunk>;
fn remember<T: Eq>(queue: &mut VecDeque<T>, items: impl IntoIterator<Item = T>, cap: usize) {
    for item in items {
        if !queue.contains(&item) {
            if queue.len() >= cap {
                queue.pop_front();
            }
            queue.push_back(item);
        }
    }
}
fn cancel_active(active: &Active, runs: &mut Vec<Id>, sigs: &mut Vec<[u8; 64]>) {
    active.fence.cancel.cancel();
    active.fence.mesh_cancel.cancel();
    runs.push(active.token.run);
    sigs.push(active.signature);
}
#[derive(Default)]
struct Registry {
    actives: Mutex<Vec<Arc<Active>>>,
    run_cas: Mutex<BTreeMap<Id, Arc<RunCas>>>,
    pinned_remote: Mutex<BTreeMap<String, PinnedSet>>,
    pinned_exts: Mutex<BTreeMap<Hash, PinnedSet>>,
    home_link: Mutex<Option<(HomeLinkHandle, EndpointAddr)>>,
    local_id: Mutex<Option<EndpointId>>,
    revoked_runs: Mutex<VecDeque<Id>>,
    revoked_sigs: Mutex<VecDeque<[u8; 64]>>,
    mesh_relay: Mutex<Option<Arc<MeshRelayGrant>>>,
    mesh_grant: Mutex<Option<MeshGrantInfo>>,
    installed: Notify,
    enabled: AtomicBool,
}
const MAX_PEER_STREAMS: usize = 4;
struct Handler {
    service: Service,
    cache: Arc<Store>,
    slots: Semaphore,
    serve_streams: Arc<Semaphore>,
    handshakes: Arc<Semaphore>,
}
struct MeshRelayHandler {
    service: Service,
    endpoint: Endpoint,
    net: Network,
    slots: Semaphore,
    handshakes: Semaphore,
    handshaking_peers: Arc<Mutex<BTreeSet<EndpointId>>>,
    active_peers: Arc<Mutex<BTreeSet<EndpointId>>>,
}
impl std::fmt::Debug for MeshRelayHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MeshRelay")
    }
}
struct PeerGuard {
    peers: Arc<Mutex<BTreeSet<EndpointId>>>,
    id: EndpointId,
}
impl Drop for PeerGuard {
    fn drop(&mut self) {
        lock(&self.peers).remove(&self.id);
    }
}
impl MeshRelayHandler {
    async fn forward(&self, conn: &Connection) -> Result<(), (u32, &'static [u8])> {
        let source = conn.remote_id();
        if !self.service.has_live_mesh_member(source) {
            return Err((2, b"denied"));
        }
        let (peer_tx, peer_rx, hello) = {
            let _handshake = self
                .handshakes
                .try_acquire()
                .map_err(|_| (1, b"busy" as &'static [u8]))?;
            if !lock(&self.handshaking_peers).insert(source) {
                return Err((1, b"busy"));
            }
            let _hs = PeerGuard {
                peers: self.handshaking_peers.clone(),
                id: source,
            };
            let hello = timeout(crate::mesh::MESH_HANDSHAKE_TIMEOUT, async {
                let (peer_tx, mut peer_rx) = conn.accept_bi().await?;
                let mut raw = [0u8; crate::mesh::MESH_HELLO_LEN];
                peer_rx.read_exact(&mut raw).await?;
                let hello = crate::mesh::MeshHello::decode(&raw)?;
                Ok::<_, anyhow::Error>((peer_tx, peer_rx, hello))
            })
            .await;
            match hello {
                Ok(Ok(hello)) => hello,
                _ => return Err((2, b"invalid")),
            }
        };
        let Some(grant) = self.service.admit_mesh(source, hello.run, &hello.grant_sig) else {
            return Err((2, b"denied"));
        };
        let _slot = self
            .slots
            .try_acquire()
            .map_err(|_| (1, b"busy" as &'static [u8]))?;
        if !lock(&self.active_peers).insert(source) {
            return Err((1, b"duplicate"));
        }
        let _guard = PeerGuard {
            peers: self.active_peers.clone(),
            id: source,
        };
        let mut home_addr = grant.home_addr.clone();
        home_addr.addrs.retain(|a| self.net.permitted(a));
        if home_addr.is_empty() && !self.net.mdns {
            return Err((1, b"home_unreachable"));
        }
        let budget = crate::mesh::MESH_HANDSHAKE_TIMEOUT;
        let upstream = crate::mesh::MESH_UPSTREAM_ALPN;
        let Ok(Ok(home)) = timeout(budget, self.endpoint.connect(home_addr, upstream)).await else {
            return Err((1, b"home_unreachable"));
        };
        if home.remote_id() != grant.home.remote_id() || home.alpn() != upstream {
            home.close(2u32.into(), b"wrong_home");
            return Err((1, b"home_unreachable"));
        }
        let Ok(Ok((mut home_tx, home_rx))) = timeout(budget, home.open_bi()).await else {
            home.close(1u32.into(), b"home_unreachable");
            return Err((1, b"home_unreachable"));
        };
        let header = crate::mesh::MeshUpstreamHeader {
            version: crate::mesh::MESH_VERSION,
            hop_count: crate::mesh::MESH_HOP_COUNT,
            run: hello.run,
            source,
            grant_sig: hello.grant_sig,
        };
        let written = timeout(budget, home_tx.write_all(&header.encode())).await;
        if written.ok().and_then(Result::ok).is_none() {
            home.close(1u32.into(), b"home_write");
            return Err((1, b"home_write"));
        }
        crate::mesh::pump_1hop(peer_rx, peer_tx, home_rx, home_tx, grant.stopped()).await;
        home.close(0u32.into(), b"end");
        Ok(())
    }
}
impl ProtocolHandler for MeshRelayHandler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let (code, msg) = self.forward(&conn).await.err().unwrap_or((0, b"end"));
        conn.close(code.into(), msg);
        Ok(())
    }
}
impl std::fmt::Debug for Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Swarm")
    }
}
struct SinkSend(Sink);
impl AsyncWriteSendStreamExtra for SinkSend {
    fn inner(&mut self) -> &mut (impl AsyncWrite + Unpin + Send) {
        &mut self.0
    }
    fn reset(&mut self, _code: VarInt) -> std::io::Result<()> {
        Ok(())
    }
    async fn stopped(&mut self) -> std::io::Result<Option<VarInt>> {
        Ok(None)
    }
    fn id(&self) -> u64 {
        0
    }
}
#[derive(Debug)]
enum SeedReceiveError {
    Quarantined,
    Status(u8),
    Corrupt,
    Io(anyhow::Error),
}
impl SeedReceiveError {
    fn io(err: impl Into<anyhow::Error>) -> Self {
        Self::Io(err.into())
    }
}
struct SeedHeader {
    token: Vec<u8>,
    caller_epoch: u64,
    blake3: [u8; 32],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamDone {
    Continue,
    Close,
}
fn seed_header_bytes(token: &[u8], caller_epoch: u64, blake3: [u8; 32]) -> Result<Vec<u8>> {
    ensure!(
        !token.is_empty() && token.len() <= crate::wire::MAX_GRANT,
        "invalid token length"
    );
    let mut header = Vec::with_capacity(4 + token.len() + 40);
    header.extend_from_slice(&(token.len() as u32).to_le_bytes());
    header.extend_from_slice(token);
    header.extend_from_slice(&caller_epoch.to_le_bytes());
    header.extend_from_slice(&blake3);
    Ok(header)
}
async fn read_seed_header(rx: &mut RecvStream) -> Result<SeedHeader> {
    let mut raw = [0u8; 4];
    rx.read_exact(&mut raw).await?;
    let len = u32::from_le_bytes(raw) as usize;
    ensure!(
        len > 0 && len <= crate::wire::MAX_GRANT,
        "invalid token length"
    );
    let mut token = vec![0u8; len];
    rx.read_exact(&mut token).await?;
    let mut epoch = [0u8; 8];
    let mut blake3 = [0u8; 32];
    rx.read_exact(&mut epoch).await?;
    rx.read_exact(&mut blake3).await?;
    ensure!(
        rx.read_to_end(0).await?.is_empty(),
        "trailing request bytes"
    );
    Ok(SeedHeader {
        token,
        caller_epoch: u64::from_le_bytes(epoch),
        blake3,
    })
}
fn status_failure(status: u8) -> SeedFailure {
    match status {
        STATUS_NOT_FOUND => SeedFailure::NotFound,
        STATUS_UNAUTHORIZED => SeedFailure::Unauthorized,
        STATUS_REVOKED => SeedFailure::Revoked,
        STATUS_RELAY_BUDGET => SeedFailure::RelayBudget,
        _ => SeedFailure::Transfer,
    }
}
async fn send_status(mut tx: SendStream, status: u8) -> StreamDone {
    let _ = tx.write_all(&[status]).await;
    let _ = tx.finish();
    StreamDone::Continue
}
async fn send_close_status(mut tx: SendStream, status: u8) -> StreamDone {
    let _ = tx.write_all(&[status]).await;
    let _ = tx.finish();
    let _ = timeout(Duration::from_millis(500), tx.stopped()).await;
    StreamDone::Close
}
async fn run_stream(
    service: Service,
    cache: Arc<Store>,
    conn: Connection,
    tx: SendStream,
    mut rx: RecvStream,
    handshake: Option<tokio::sync::OwnedSemaphorePermit>,
) -> StreamDone {
    let Ok(Ok(header)) = timeout(crate::link::HELLO, read_seed_header(&mut rx)).await else {
        drop(handshake);
        return send_close_status(tx, STATUS_UNAUTHORIZED).await;
    };
    drop(handshake);
    drop(rx);
    match service.admit_token(conn.remote_id(), &header.token, header.caller_epoch) {
        Ok(active) => serve_stream(&service, &cache, &active, &conn, tx, &header).await,
        Err(status) => send_close_status(tx, status).await,
    }
}
fn reset_stream(tx: &mut SendStream) -> StreamDone {
    let _ = tx.reset(1u32.into());
    StreamDone::Continue
}
async fn send_within(tx: &mut SendStream, bytes: &[u8]) -> Option<StreamDone> {
    match timeout(FETCH, tx.write_all(bytes)).await {
        Ok(Ok(())) => None,
        Ok(Err(iroh::endpoint::WriteError::Stopped(_))) => Some(StreamDone::Continue),
        _ => Some(reset_stream(tx)),
    }
}
async fn serve_chunk(
    service: &Service,
    active: &Active,
    hash: Hash,
    caller: EndpointId,
) -> Result<Chunk, u8> {
    let token = &active.token;
    let (run, local) = (token.run, active.local);
    let mut absent_deadline = None;
    loop {
        if !active.live() {
            return Err(STATUS_REVOKED);
        }
        let rc = lock(&service.0.run_cas).get(&run).cloned();
        if let Some(c) = rc
            .as_ref()
            .and_then(|rc| lock(&rc.ready).get(&hash).copied())
        {
            return Ok(c);
        }
        if let Some(c) = service.find_pinned_remote(&hash) {
            return Ok(c);
        }
        if let Some(c) = service.find_pinned_ext(&hash) {
            return Ok(c);
        }
        if token.producer == Some(local)
            && let Some(c) = active
                .aux_leaves
                .as_ref()
                .and_then(|m| m.get(&hash).copied())
        {
            return Ok(c);
        }
        let Some(rc) = rc else {
            let is_gateway_for_caller = token.is_multi_cluster()
                && token.producer.is_some()
                && parent_for(token, &[], hash, caller)
                    .is_some_and(|i| token.peers[i].0.id == local);
            let may_wait = if token.aux {
                token.producer == Some(local)
            } else {
                token
                    .producer
                    .is_none_or(|p| p == local && !service.has_pinned_remote())
                    || is_gateway_for_caller
            };
            if !may_wait {
                return Err(STATUS_NOT_FOUND);
            }
            let deadline =
                *absent_deadline.get_or_insert_with(|| Instant::now() + crate::link::HELLO);
            if Instant::now() >= deadline {
                return Err(STATUS_NOT_FOUND);
            }
            let notified = service.0.installed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if lock(&service.0.run_cas).contains_key(&run)
                || service.find_pinned_remote(&hash).is_some()
                || service.find_pinned_ext(&hash).is_some()
            {
                continue;
            }
            tokio::select! {
                biased;
                _ = active.stopped() => return Err(STATUS_REVOKED),
                _ = notified => {}
                _ = tokio::time::sleep_until(deadline) => {
                    return Err(STATUS_NOT_FOUND);
                }
            }
            continue;
        };
        absent_deadline = None;
        if active.is_aux {
            return Err(STATUS_NOT_FOUND);
        }
        let expected = lock(&rc.expected).clone();
        let in_expected = expected.iter().any(|c| c.blake3 == hash);
        let is_parent = parent_for(token, &expected, hash, caller)
            .is_some_and(|i| token.peers[i].0.id == local);
        if rc.staging_complete.load(Ordering::Acquire) || !in_expected || !is_parent {
            return Err(STATUS_NOT_FOUND);
        }
        let notified = rc.published.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if let Some(c) = lock(&rc.ready).get(&hash).copied() {
            return Ok(c);
        }
        if rc.staging_complete.load(Ordering::Acquire) {
            return Err(STATUS_NOT_FOUND);
        }
        tokio::select! {
            biased;
            _ = active.stopped() => return Err(STATUS_REVOKED),
            res = timeout(FETCH, notified) => if res.is_err() {
                return Err(STATUS_NOT_FOUND);
            },
        }
    }
}
async fn serve_stream(
    service: &Service,
    cache: &Store,
    active: &Arc<Active>,
    conn: &Connection,
    mut tx: SendStream,
    header: &SeedHeader,
) -> StreamDone {
    if !active.token.contains_peer(active.local, active.local_epoch) {
        return send_close_status(tx, STATUS_UNAUTHORIZED).await;
    }
    let hash = header.blake3;
    let chunk = match serve_chunk(service, active, hash, conn.remote_id()).await {
        Ok(chunk) => chunk,
        Err(STATUS_REVOKED) => return send_close_status(tx, STATUS_REVOKED).await,
        Err(s) => return send_status(tx, s).await,
    };
    if !active.live() {
        return send_close_status(tx, STATUS_REVOKED).await;
    }
    if !cache.has_local(&chunk).await {
        return send_status(tx, STATUS_NOT_FOUND).await;
    }
    let mut charged = false;
    if non_direct(conn) {
        if active
            .fence
            .reserve_relay(*conn.remote_id().as_bytes(), hash)
            .await
            .is_err()
        {
            return send_status(tx, STATUS_RELAY_BUDGET).await;
        }
        charged = true;
    }
    if !active.live() {
        return send_close_status(tx, STATUS_REVOKED).await;
    }
    if let Some(done) = send_within(&mut tx, &[STATUS_OK]).await {
        return done;
    }
    let mut parts = cache.export(chunk).into_byte_stream();
    loop {
        let bytes = match timeout(FETCH, parts.next()).await {
            Ok(Some(Ok(bytes))) => bytes,
            Ok(None) => break,
            _ => return reset_stream(&mut tx),
        };
        if !charged && non_direct(conn) {
            if active
                .fence
                .reserve_relay(*conn.remote_id().as_bytes(), hash)
                .await
                .is_err()
            {
                return reset_stream(&mut tx);
            }
            charged = true;
        }
        if !active.live() {
            return reset_stream(&mut tx);
        }
        if let Some(done) = send_within(&mut tx, &bytes).await {
            return done;
        }
    }
    let _ = tx.finish();
    StreamDone::Continue
}
impl ProtocolHandler for Handler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let Ok(handshake) = self.handshakes.clone().try_acquire_owned() else {
            return Ok(());
        };
        let mut handshake = Some(handshake);
        let Ok(_slot) = self.slots.try_acquire() else {
            return Ok(());
        };
        if non_direct(&conn) {
            let _ = timeout(
                punch_budget(&conn),
                conn.paths_stream()
                    .wait_any(|p| p.is_selected() && p.is_ip()),
            )
            .await;
        }
        let per_conn = Arc::new(Semaphore::new(MAX_PEER_STREAMS));
        let mut tasks = tokio::task::JoinSet::new();
        let mut idle = Instant::now()
            + if handshake.is_some() {
                crate::link::HELLO
            } else {
                FETCH * 2
            };
        'serving: loop {
            while let Some(j) = tasks.try_join_next() {
                if on_stream_done(j, &mut idle) {
                    break 'serving;
                }
            }
            let accept = conn.accept_bi();
            tokio::pin!(accept);
            let (tx, rx) = loop {
                tokio::select! {
                    biased;
                    j = tasks.join_next(), if !tasks.is_empty() => {
                        if let Some(j) = j && on_stream_done(j, &mut idle) {
                            break 'serving;
                        }
                    }
                    _ = tokio::time::sleep_until(idle), if tasks.is_empty() => break 'serving,
                    res = &mut accept => match res {
                        Ok(pair) => break pair,
                        Err(_) => break 'serving,
                    },
                }
            };
            idle = Instant::now() + FETCH * 2;
            let (conn_permit, global_permit) = loop {
                let acquire = async {
                    let c = per_conn.clone().acquire_owned().await?;
                    let g = self.serve_streams.clone().acquire_owned().await?;
                    Ok::<_, tokio::sync::AcquireError>((c, g))
                };
                tokio::pin!(acquire);
                let got = tokio::select! {
                    biased;
                    j = tasks.join_next(), if !tasks.is_empty() => {
                        if let Some(j) = j && on_stream_done(j, &mut idle) {
                            break 'serving;
                        }
                        None
                    }
                    res = &mut acquire => Some(res),
                };
                if let Some(res) = got {
                    match res {
                        Ok(p) => break p,
                        Err(_) => break 'serving,
                    }
                }
            };
            let handshake = handshake.take();
            let (service, cache, conn2) = (self.service.clone(), self.cache.clone(), conn.clone());
            tasks.spawn(async move {
                let _permits = (conn_permit, global_permit);
                run_stream(service, cache, conn2, tx, rx, handshake).await
            });
        }
        tasks.abort_all();
        conn.close(0u32.into(), b"end");
        Ok(())
    }
}
impl Service {
    pub fn enabled(&self) -> bool {
        self.0.enabled.load(Ordering::Relaxed)
    }
    pub fn set_home_link(
        &self,
        local: EndpointId,
        handle: HomeLinkHandle,
        home_addr: EndpointAddr,
    ) {
        *lock(&self.0.local_id) = Some(local);
        *lock(&self.0.home_link) = Some((handle, home_addr));
    }
    pub fn set_local_id(&self, id: EndpointId) {
        *lock(&self.0.local_id) = Some(id);
    }
    pub fn has_live_mesh_member(&self, peer: EndpointId) -> bool {
        lock(&self.0.mesh_relay)
            .as_ref()
            .is_some_and(|g| g.has_member(peer))
    }
    pub fn admit_mesh(
        &self,
        peer: EndpointId,
        run: Id,
        sig: &[u8; 64],
    ) -> Option<Arc<MeshRelayGrant>> {
        let mut guard = lock(&self.0.mesh_relay);
        let live = guard.as_ref().filter(|g| g.live()).cloned();
        if live.is_none() {
            *guard = None;
        }
        live.filter(|g| g.accepts(peer, run, sig))
    }
    pub fn mesh_grant(&self, run: Id) -> Option<MeshGrantInfo> {
        lock(&self.0.mesh_grant)
            .as_ref()
            .filter(|g| g.run == run && Instant::now() < g.expires)
            .cloned()
    }
    pub fn clear_mesh_grant(&self, run: Option<Id>) {
        let (mut runs, mut sigs) = (Vec::new(), Vec::new());
        let mut actives = lock(&self.0.actives);
        actives.retain(|a| {
            if run.is_none_or(|r| r == a.token.run) {
                cancel_active(a, &mut runs, &mut sigs);
                false
            } else {
                a.live()
            }
        });
        drop(actives);
        runs.extend(run);
        remember(&mut lock(&self.0.revoked_runs), runs, 256);
        remember(&mut lock(&self.0.revoked_sigs), sigs, 512);
        let mut cas = lock(&self.0.run_cas);
        if let Some(target) = run {
            cas.remove(&target);
        } else {
            cas.clear();
        }
        drop(cas);
        if run.is_none() {
            lock(&self.0.pinned_remote).clear();
            *lock(&self.0.home_link) = None;
        }
        let matches = |id: Id| run.is_none_or(|target| target == id);
        let mut grant = lock(&self.0.mesh_grant);
        if grant.as_ref().is_some_and(|g| matches(g.run)) {
            *grant = None;
        }
        drop(grant);
        let mut relay = lock(&self.0.mesh_relay);
        if relay.as_ref().is_some_and(|g| matches(g.run))
            && let Some(old) = relay.take()
        {
            old.fence.mesh_cancel.cancel();
        }
        drop(relay);
        self.0.installed.notify_waiters();
    }
    pub fn register(
        &self,
        router: RouterBuilder,
        endpoint: Endpoint,
        net: Network,
        cache: Arc<Store>,
    ) -> RouterBuilder {
        *lock(&self.0.local_id) = Some(endpoint.id());
        self.0.enabled.store(true, Ordering::Relaxed);
        let max = ba_protocol::farm::MAX_PEERS;
        let swarm = Handler {
            service: self.clone(),
            cache,
            slots: Semaphore::new(max),
            serve_streams: Arc::new(Semaphore::new(max * MAX_PEER_STREAMS)),
            handshakes: Arc::new(Semaphore::new(max * 2)),
        };
        let mesh = MeshRelayHandler {
            service: self.clone(),
            endpoint,
            net,
            slots: Semaphore::new(max),
            handshakes: Semaphore::new(max * 2),
            handshaking_peers: Default::default(),
            active_peers: Default::default(),
        };
        router
            .accept(ALPN, swarm)
            .accept(crate::mesh::MESH_ALPN, mesh)
    }
    fn run_cas(&self, run: Id) -> Arc<RunCas> {
        let mut map = lock(&self.0.run_cas);
        map.entry(run)
            .or_insert_with(|| Arc::new(RunCas::default()))
            .clone()
    }
    fn upsert_expected(&self, run: Id, chunks: &[Chunk], reset_stage: bool) -> Arc<RunCas> {
        let sorted = unique_sorted(chunks);
        let rc = self.run_cas(run);
        if !sorted.is_empty() {
            let mut expected = lock(&rc.expected);
            if expected.is_empty() {
                *expected = sorted;
            } else {
                let mut combined = expected.clone();
                combined.extend(sorted);
                *expected = unique_sorted(&combined);
            }
        }
        if reset_stage {
            rc.staging_complete.store(false, Ordering::Release);
        }
        rc
    }
    pub fn begin_run_stage(
        &self,
        local: EndpointId,
        home_addr: EndpointAddr,
        run: Id,
        chunks: &[Chunk],
    ) {
        *lock(&self.0.local_id) = Some(local);
        if let Some((_, addr)) = lock(&self.0.home_link).as_mut() {
            *addr = home_addr;
        }
        let rc = self.upsert_expected(run, chunks, true);
        rc.published.notify_waiters();
        self.0.installed.notify_waiters();
    }
    pub fn finish_run_stage(&self, run: Id) {
        if let Some(rc) = lock(&self.0.run_cas).get(&run).cloned() {
            rc.staging_complete.store(true, Ordering::Release);
            rc.published.notify_waiters();
        }
    }
    pub fn publish_chunk(&self, run: Id, chunk: Chunk) {
        let rc = self.run_cas(run);
        lock(&rc.ready).insert(chunk.blake3, chunk);
        rc.published.notify_waiters();
    }
    pub fn set_pinned_remote(&self, session_id: &str, chunks: &[Chunk]) {
        let map: PinnedSet = chunks.iter().map(|c| (c.blake3, *c)).collect();
        lock(&self.0.pinned_remote).insert(session_id.to_string(), map);
        self.0.installed.notify_waiters();
    }
    pub fn set_pinned_ext(&self, blake3: Hash, chunks: &[Chunk]) {
        let map: PinnedSet = chunks.iter().map(|c| (c.blake3, *c)).collect();
        lock(&self.0.pinned_exts).insert(blake3, map);
        self.0.installed.notify_waiters();
    }
    fn find_pinned_remote(&self, hash: &Hash) -> Option<Chunk> {
        lock(&self.0.pinned_remote)
            .values()
            .find_map(|m| m.get(hash).copied())
    }
    pub fn find_pinned_ext(&self, hash: &Hash) -> Option<Chunk> {
        lock(&self.0.pinned_exts)
            .values()
            .find_map(|m| m.get(hash).copied())
    }
    fn has_pinned_remote(&self) -> bool {
        lock(&self.0.pinned_remote).values().any(|m| !m.is_empty())
    }
    pub fn upgrade_from_link(&self, ctx: LinkSwarmCtx, run: Id, grant: &[u8]) -> Result<()> {
        let local = (*lock(&self.0.local_id))
            .or_else(|| lock(&self.0.actives).last().map(|a| a.local))
            .unwrap_or_else(|| ctx.conn.remote_id());
        let home_addr = lock(&self.0.home_link)
            .as_ref()
            .map(|(_, a)| a.clone())
            .unwrap_or_else(|| EndpointAddr::new(ctx.conn.remote_id()));
        self.install_active(
            &ctx.conn, ctx.epoch, ctx.fence, local, home_addr, run, grant,
        )
        .map(|_| ())
    }
    pub fn install_seed_chunks(
        &self,
        ctx: LinkSwarmCtx,
        run: Id,
        grant: &[u8],
        chunks_bytes: &[u8],
    ) -> Result<()> {
        ensure!(
            chunks_bytes.len() <= MAX_DESCRIPTOR,
            "seed chunks descriptor too large"
        );
        let chunks: Vec<Chunk> = postcard::from_bytes(chunks_bytes)?;
        ensure!(
            !chunks.is_empty() && chunks.len() <= MAX_CHUNKS,
            "seed chunks count outside 1..={MAX_CHUNKS}"
        );
        for chunk in &chunks {
            ensure!(
                (1..=CHUNK_SIZE).contains(&chunk.len),
                "seed chunk length {} outside 1..={CHUNK_SIZE}",
                chunk.len
            );
        }
        ensure!(
            postcard::to_allocvec(&chunks)?.as_slice() == chunks_bytes,
            "non-canonical seed chunks"
        );
        let LinkSwarmCtx { conn, epoch, fence } = ctx;
        let local = (*lock(&self.0.local_id)).context("seed chunks without local id")?;
        let owner = Owner::new(*local.as_bytes(), epoch);
        let (token, signature) = RunToken::verify(grant, conn.remote_id(), Some(run), owner)?;
        ensure!(!lock(&self.0.revoked_sigs).contains(&signature), "revoked");
        lock(&self.0.revoked_runs).retain(|r| *r != run);
        let ttl = Duration::from_secs(TTL);
        fence.install(ttl);
        let deadline = Instant::now() + ttl;
        let leaf_map: BTreeMap<Hash, Chunk> = chunks.iter().map(|c| (c.blake3, *c)).collect();
        if token.producer == Some(local) {
            let rc = self.run_cas(run);
            lock(&rc.ready).extend(leaf_map.iter().map(|(k, v)| (*k, *v)));
            rc.staging_complete.store(true, Ordering::Release);
            rc.published.notify_waiters();
        }
        let active = Arc::new(Active {
            local,
            local_epoch: epoch,
            raw_token: Arc::from(grant),
            token,
            signature,
            deadline,
            home: conn,
            fence,
            is_aux: true,
            aux_leaves: Some(Arc::new(leaf_map)),
        });
        ensure!(active.live(), "revoked");
        self.push_active(active);
        self.0.installed.notify_waiters();
        Ok(())
    }
    fn push_active(&self, active: Arc<Active>) {
        let run = active.token.run;
        let signature = active.signature;
        let mut actives = lock(&self.0.actives);
        actives.retain(|a| a.live() && !(a.token.run == run && a.signature == signature));
        actives.push(active);
    }
    #[allow(clippy::too_many_arguments)]
    fn install_active(
        &self,
        conn: &Connection,
        epoch: u64,
        fence: Fence,
        local: EndpointId,
        home_addr: EndpointAddr,
        run: Id,
        grant: &[u8],
    ) -> Result<Arc<Active>> {
        let owner = Owner::new(*local.as_bytes(), epoch);
        let (token, signature) = RunToken::verify(grant, conn.remote_id(), Some(run), owner)?;
        ensure!(!lock(&self.0.revoked_sigs).contains(&signature), "revoked");
        lock(&self.0.revoked_runs).retain(|r| *r != run);
        let ttl = Duration::from_secs(TTL);
        fence.install(ttl);
        let deadline = Instant::now() + ttl;
        let active = Arc::new(Active {
            local,
            local_epoch: epoch,
            raw_token: Arc::from(grant),
            token: token.clone(),
            signature,
            deadline,
            home: conn.clone(),
            fence: fence.clone(),
            is_aux: false,
            aux_leaves: None,
        });
        ensure!(active.live(), "revoked");
        let mesh_deadline = deadline.min(fence.deadline());
        let peers: Vec<_> = token.peers.iter().map(|(a, _)| a.clone()).collect();
        let mesh_info = MeshGrantInfo {
            run,
            signature,
            peers: peers.iter().filter(|a| a.id != local).cloned().collect(),
            home: conn.remote_id(),
            expires: mesh_deadline,
        };
        let relay = Arc::new(MeshRelayGrant {
            local,
            run,
            signature,
            peers: peers.into_iter().map(|a| a.id).collect(),
            home: conn.clone(),
            home_addr,
            fence,
            deadline: mesh_deadline,
        });
        self.push_active(active.clone());
        *lock(&self.0.mesh_relay) = Some(relay);
        *lock(&self.0.mesh_grant) = Some(mesh_info);
        self.0.installed.notify_waiters();
        Ok(active)
    }
    fn admit_token(
        &self,
        remote: EndpointId,
        raw: &[u8],
        caller_epoch: u64,
    ) -> std::result::Result<Arc<Active>, u8> {
        let handle = lock(&self.0.home_link)
            .as_ref()
            .map(|(h, _)| h.clone())
            .ok_or(STATUS_UNAUTHORIZED)?;
        if handle.conn.close_reason().is_some() {
            return Err(STATUS_REVOKED);
        }
        let local = (*lock(&self.0.local_id)).ok_or(STATUS_UNAUTHORIZED)?;
        let owner = Owner::new(*local.as_bytes(), handle.epoch);
        let (token, signature) = RunToken::verify(raw, handle.conn.remote_id(), None, owner)
            .map_err(|_| STATUS_UNAUTHORIZED)?;
        if remote == local || !token.contains_peer(remote, caller_epoch) {
            return Err(STATUS_UNAUTHORIZED);
        }
        if lock(&self.0.revoked_sigs).contains(&signature)
            || lock(&self.0.revoked_runs).contains(&token.run)
        {
            return Err(STATUS_REVOKED);
        }
        let mut actives = lock(&self.0.actives);
        actives.retain(|a| a.live());
        let existing = actives
            .iter()
            .rev()
            .find(|a| {
                a.token.run == token.run
                    && a.signature == signature
                    && a.accepts(remote, &signature)
            })
            .cloned();
        drop(actives);
        if let Some(existing) = existing {
            return Ok(existing);
        }
        let is_aux = token.aux;
        let fence = if is_aux {
            handle.aux_fence_for_run(token.run)
        } else {
            handle.fence_for_run(token.run)
        }
        .ok_or(STATUS_REVOKED)?;
        let ttl = Duration::from_secs(TTL);
        fence.ensure_installed(ttl);
        let active = Arc::new(Active {
            local,
            local_epoch: handle.epoch,
            raw_token: Arc::from(raw),
            token,
            signature,
            deadline: Instant::now() + ttl,
            home: handle.conn.clone(),
            fence,
            is_aux,
            aux_leaves: None,
        });
        if !active.live() {
            return Err(STATUS_REVOKED);
        }
        self.push_active(active.clone());
        self.0.installed.notify_waiters();
        Ok(active)
    }
    pub fn install(
        &self,
        link: &Link,
        local: EndpointId,
        home_addr: EndpointAddr,
        run: Id,
        grant: &[u8],
        chunks: &[Chunk],
    ) -> Result<Session> {
        let fence = link.fence(run)?;
        if !chunks.is_empty() {
            self.upsert_expected(run, chunks, false);
        }
        Ok(self.session_from_active(
            self.install_active(&link.conn, link.epoch, fence, local, home_addr, run, grant)?,
        ))
    }
    fn session_from_active(&self, active: Arc<Active>) -> Session {
        let expected = lock(&self.0.run_cas)
            .get(&active.token.run)
            .map(|rc| lock(&rc.expected).clone())
            .unwrap_or_default();
        let local_idx = active
            .token
            .peers
            .iter()
            .position(|(a, _)| a.id == active.local)
            .unwrap_or(0);
        let primary: BTreeMap<Hash, usize> = expected
            .iter()
            .map(|chunk| {
                let owner = parent_for(&active.token, &expected, chunk.blake3, active.local)
                    .unwrap_or(local_idx);
                (chunk.blake3, owner)
            })
            .collect();
        Session {
            service: self.clone(),
            active,
            primary,
            links: Default::default(),
            routes: Default::default(),
            state: Mutex::new(SessionState::default()),
        }
    }
    pub fn session_for_run(&self, run: Id) -> Option<Session> {
        let active = {
            let mut actives = lock(&self.0.actives);
            actives.retain(|a| a.live());
            actives
                .iter()
                .rev()
                .find(|a| !a.is_aux && a.token.run == run)
                .cloned()?
        };
        Some(self.session_from_active(active))
    }
    pub fn seed_sessions_for_run(&self, run: Id) -> Vec<Session> {
        let actives = {
            let mut actives = lock(&self.0.actives);
            actives.retain(|a| a.live());
            actives
                .iter()
                .filter(|a| a.is_aux && a.token.run == run && a.aux_leaves.is_some())
                .cloned()
                .collect::<Vec<_>>()
        };
        actives
            .into_iter()
            .map(|active| {
                let producer_idx = active
                    .token
                    .producer
                    .and_then(|p| active.token.peers.iter().position(|(a, _)| a.id == p))
                    .unwrap_or(0);
                let primary: BTreeMap<Hash, usize> = active
                    .aux_leaves
                    .as_ref()
                    .map(|leaves| leaves.keys().map(|&hash| (hash, producer_idx)).collect())
                    .unwrap_or_default();
                Session {
                    service: self.clone(),
                    active,
                    primary,
                    links: Default::default(),
                    routes: Default::default(),
                    state: Mutex::new(SessionState::default()),
                }
            })
            .collect()
    }
    pub fn latest_signature(&self, run: Id) -> Option<[u8; 64]> {
        lock(&self.0.actives)
            .iter()
            .rev()
            .find(|a| !a.is_aux && a.token.run == run && a.live())
            .map(|a| a.signature)
    }
    pub fn installed_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.0.installed.notified()
    }
}
#[derive(Clone, Copy, Debug)]
struct PeerFailure {
    count: u8,
    last_conn_id: Option<usize>,
    /// `None` = permanently quarantined for this token (corrupt Bao proof,
    /// unauthorized or revoked). `Some(until)` = transiently cooled down until
    retry_at: Option<Instant>,
}
impl PeerFailure {
    fn is_quarantined(&self, now: Instant) -> bool {
        self.retry_at.is_none_or(|until| now < until)
    }
    fn cooldown(count: u8) -> Duration {
        let shift = u32::from(count.saturating_sub(1)).min(4);
        QUARANTINE_BASE
            .saturating_mul(1u32 << shift)
            .min(QUARANTINE_MAX)
    }
}
#[derive(Default)]
struct SessionState {
    failed: BTreeMap<EndpointId, PeerFailure>,
    last: BTreeMap<EndpointId, (SeedFailure, u8)>,
}
impl SessionState {
    fn entry(&mut self, peer: EndpointId, now: Instant) -> &mut PeerFailure {
        self.failed.entry(peer).or_insert(PeerFailure {
            count: 0,
            last_conn_id: None,
            retry_at: Some(now),
        })
    }
    fn quarantined(&self, peer: EndpointId, now: Instant) -> bool {
        self.failed
            .get(&peer)
            .is_some_and(|f| f.is_quarantined(now))
    }
    fn mark_last(&mut self, peer: EndpointId, reason: SeedFailure) {
        let count = self.last.get(&peer).map_or(0, |(_, c)| c.saturating_add(1));
        self.last.insert(peer, (reason, count));
    }
    fn fail(
        &mut self,
        peer: EndpointId,
        failed_id: Option<usize>,
        now: Instant,
        reason: SeedFailure,
        retry_at: Option<Instant>,
    ) {
        let entry = self.entry(peer, now);
        entry.count = entry.count.saturating_add(1);
        if retry_at.is_none() {
            entry.count = entry.count.max(2);
        }
        entry.last_conn_id = failed_id;
        entry.retry_at = retry_at;
        let count = entry.count;
        self.last.insert(peer, (reason, count));
    }
    fn transient(
        &mut self,
        peer: EndpointId,
        failed_id: Option<usize>,
        now: Instant,
        reason: SeedFailure,
        allow_immediate: bool,
    ) {
        let entry = self.entry(peer, now);
        if entry.retry_at.is_some() && (failed_id.is_none() || entry.last_conn_id != failed_id) {
            entry.count = entry.count.saturating_add(1);
            entry.last_conn_id = failed_id;
            let retry = if entry.count == 1 && failed_id.is_some() && allow_immediate {
                now
            } else {
                now + PeerFailure::cooldown(entry.count)
            };
            entry.retry_at = Some(retry);
        }
        let count = entry.count;
        self.last.insert(peer, (reason, count));
    }
}
struct Route {
    slots: Semaphore,
    dial: tokio::sync::Mutex<()>,
    progress: Notify,
}
pub(crate) struct Session {
    service: Service,
    active: Arc<Active>,
    primary: BTreeMap<Hash, usize>,
    links: Mutex<BTreeMap<EndpointId, Connection>>,
    routes: Mutex<BTreeMap<EndpointId, Arc<Route>>>,
    state: Mutex<SessionState>,
}
pub(crate) async fn probe<T>(
    stopped: impl Future<Output = ()>,
    budget: Duration,
    attempt: impl Future<Output = T>,
) -> Result<Result<T, tokio::time::error::Elapsed>, SeedFailure> {
    tokio::select! {
        biased;
        _ = stopped => Err(SeedFailure::Revoked),
        result = timeout(budget, attempt) => Ok(result),
    }
}
async fn probe_with_progress<T>(
    stopped: impl Future<Output = ()>,
    progress: &Notify,
    idle: Duration,
    attempt: impl Future<Output = T>,
) -> Result<Result<T, ()>, SeedFailure> {
    tokio::pin!(stopped);
    tokio::pin!(attempt);
    let mut deadline = Instant::now() + idle;
    loop {
        let tick = progress.notified();
        tokio::select! {
            biased;
            _ = &mut stopped => return Err(SeedFailure::Revoked),
            result = &mut attempt => return Ok(Ok(result)),
            _ = tick => deadline = Instant::now() + idle,
            _ = tokio::time::sleep_until(deadline) => return Ok(Err(())),
        }
    }
}
fn format_transport(addr: &TransportAddr) -> String {
    match addr {
        TransportAddr::Ip(ip) => ip.to_string(),
        TransportAddr::Relay(url) => format!("relay:{url}"),
        other => format!("{other:?}"),
    }
}
impl Session {
    pub fn signature(&self) -> [u8; 64] {
        self.active.signature
    }
    pub fn publish(&self, chunk: Chunk) {
        self.service.publish_chunk(self.active.token.run, chunk);
    }
    pub fn has_producer(&self) -> bool {
        self.active.token.producer.is_some()
    }
    fn parent_idx(&self, chunk: &Chunk) -> Option<usize> {
        if self.active.token.is_multi_cluster() && self.active.token.producer.is_some() {
            parent_for(&self.active.token, &[], chunk.blake3, self.active.local)
        } else if let Some(producer) = self.active.token.producer {
            self.active
                .token
                .peers
                .iter()
                .position(|(a, _)| a.id == producer)
                .filter(|&i| self.active.token.peers[i].0.id != self.active.local)
        } else {
            self.primary
                .get(&chunk.blake3)
                .copied()
                .filter(|&i| self.active.token.peers[i].0.id != self.active.local)
        }
    }
    pub fn primary(&self, chunk: &Chunk) -> bool {
        self.parent_idx(chunk).is_none()
    }
    pub fn primary_peer(&self, chunk: &Chunk) -> Option<EndpointId> {
        if let Some(idx) = self.parent_idx(chunk) {
            return Some(self.active.token.peers[idx].0.id);
        }
        if self.active.token.producer.is_some() {
            return Some(self.active.local);
        }
        self.primary
            .get(&chunk.blake3)
            .map(|&i| self.active.token.peers[i].0.id)
    }
    pub(crate) fn has_leaf(&self, blake3: &Hash) -> bool {
        self.active
            .aux_leaves
            .as_ref()
            .is_some_and(|m| m.contains_key(blake3))
            || self.primary.contains_key(blake3)
    }
    pub(crate) fn can_retry_peer(&self, chunk: &Chunk) -> Option<Duration> {
        if !self.active.live() {
            return None;
        }
        let peer = self.primary_peer(chunk)?;
        if peer == self.active.local {
            return None;
        }
        let now = Instant::now();
        lock(&self.state)
            .failed
            .get(&peer)
            .map_or(Some(Duration::ZERO), |f| {
                f.retry_at.map(|until| until.saturating_duration_since(now))
            })
    }
    pub(crate) fn is_peer_healthy(&self, chunk: &Chunk) -> bool {
        if !self.active.live() {
            return false;
        }
        self.primary_peer(chunk).is_some_and(|peer| {
            peer != self.active.local && !lock(&self.state).failed.contains_key(&peer)
        })
    }
    pub(crate) fn peer_failure_count(&self, chunk: &Chunk) -> u8 {
        self.primary_peer(chunk)
            .and_then(|peer| lock(&self.state).failed.get(&peer).map(|f| f.count))
            .unwrap_or(0)
    }
    pub fn describe_peers(&self, net: Network) -> String {
        let token = &self.active.token;
        let state = lock(&self.state);
        let local = self.active.local;
        let producer = token
            .peers
            .iter()
            .filter(|(a, _)| Some(a.id) == token.producer);
        let others = token
            .peers
            .iter()
            .filter(|(a, _)| Some(a.id) != token.producer && a.id != local);
        let mut out = Vec::new();
        for (addr, _) in producer.chain(others) {
            let routes: Vec<String> = addr
                .addrs
                .iter()
                .filter(|a| net.permitted(a) || addr.addrs.iter().all(|x| !net.permitted(x)))
                .map(format_transport)
                .collect();
            let routes = Some(routes.join(", "))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "none".to_string());
            let tag = if Some(addr.id) == token.producer {
                " (producer)"
            } else {
                ""
            };
            let error = state.last.get(&addr.id).map_or_else(String::new, |(r, n)| {
                format!(" last_error={} (failures={n})", r.name())
            });
            out.push(format!("peer={}{tag} routes=[{routes}]{error}", addr.id));
        }
        if out.is_empty() {
            "none".to_string()
        } else {
            out.join("; ")
        }
    }
    pub async fn fetch(
        &self,
        ep: &Endpoint,
        net: Network,
        chunk: Chunk,
    ) -> Result<(Vec<u8>, Hash, u32), SeedFailure> {
        let idx = self.parent_idx(&chunk).ok_or(SeedFailure::Grant)?;
        let reason = match self.pull(ep, net, chunk, idx, true).await {
            Ok(bytes) => return Ok(bytes),
            Err(reason) => reason,
        };
        if matches!(
            reason,
            SeedFailure::Revoked | SeedFailure::Unauthorized | SeedFailure::Grant
        ) {
            return Err(reason);
        }
        let other = {
            let now = Instant::now();
            let state = lock(&self.state);
            let links = lock(&self.links);
            let token = &self.active.token;
            let local_cluster = token
                .peers
                .iter()
                .position(|(a, _)| a.id == self.active.local)
                .map(|i| token.cluster_of(i))
                .unwrap_or(LAN_CLUSTER);
            let filter_wan = token.is_multi_cluster() && token.producer.is_none();
            token
                .peers
                .iter()
                .enumerate()
                .filter(|(i, (a, _))| {
                    *i != idx
                        && a.id != self.active.local
                        && !state.quarantined(a.id, now)
                        && (!filter_wan
                            || source_tier_str(local_cluster, token.cluster_of(*i))
                                != SourceTier::CrossLanWan)
                })
                .min_by_key(|(i, (a, _))| {
                    (
                        source_tier_str(local_cluster, token.cluster_of(*i)),
                        !links.contains_key(&a.id),
                    )
                })
                .map(|(i, _)| i)
                .ok_or(reason)?
        };
        self.pull(ep, net, chunk, other, false)
            .await
            .map_err(|_| reason)
    }
    fn live_link(&self, peer: EndpointId) -> Option<Connection> {
        lock(&self.links)
            .get(&peer)
            .filter(|c| c.close_reason().is_none())
            .cloned()
    }
    fn unlink_peer(&self, peer: EndpointId, failed_id: Option<usize>) {
        let mut links = lock(&self.links);
        let stale =
            failed_id.is_none_or(|cid| links.get(&peer).is_some_and(|c| c.stable_id() == cid));
        if stale {
            links.remove(&peer);
        }
    }
    fn pull_failed(
        &self,
        peer: EndpointId,
        failed_id: Option<usize>,
        now: Instant,
        primary: bool,
        err: SeedReceiveError,
    ) -> SeedFailure {
        match err {
            SeedReceiveError::Quarantined => SeedFailure::Quarantined,
            SeedReceiveError::Status(status) => {
                let reason = status_failure(status);
                match reason {
                    SeedFailure::NotFound => lock(&self.state).mark_last(peer, reason),
                    SeedFailure::Unauthorized | SeedFailure::Revoked => {
                        lock(&self.state).fail(peer, failed_id, now, reason, None);
                        self.unlink_peer(peer, failed_id);
                    }
                    SeedFailure::RelayBudget => {
                        lock(&self.state).fail(
                            peer,
                            failed_id,
                            now,
                            reason,
                            Some(now + QUARANTINE_MAX),
                        );
                    }
                    _ => {
                        lock(&self.state).transient(peer, failed_id, now, reason, true);
                        self.unlink_peer(peer, failed_id);
                    }
                }
                reason
            }
            SeedReceiveError::Corrupt => {
                lock(&self.state).fail(peer, failed_id, now, SeedFailure::Verification, None);
                self.unlink_peer(peer, failed_id);
                SeedFailure::Verification
            }
            SeedReceiveError::Io(e) => {
                if !primary && e.is::<fsm::AtBlobHeaderNextError>() {
                    return SeedFailure::Transfer;
                }
                lock(&self.state).transient(peer, failed_id, now, SeedFailure::Transfer, true);
                self.unlink_peer(peer, failed_id);
                if failed_id.is_none() {
                    SeedFailure::Unreachable
                } else {
                    SeedFailure::Transfer
                }
            }
        }
    }
    async fn pull(
        &self,
        ep: &Endpoint,
        net: Network,
        chunk: Chunk,
        idx: usize,
        primary: bool,
    ) -> Result<(Vec<u8>, Hash, u32), SeedFailure> {
        let mut addr = self.active.token.peers[idx].0.clone();
        let peer = addr.id;
        if peer == self.active.local || !self.active.live() {
            return Err(SeedFailure::Revoked);
        }
        let route = lock(&self.routes)
            .entry(peer)
            .or_insert_with(|| {
                Arc::new(Route {
                    slots: Semaphore::new(MAX_PEER_STREAMS),
                    dial: Default::default(),
                    progress: Notify::new(),
                })
            })
            .clone();
        let _peer_permit = tokio::select! {
            biased;
            _ = self.active.stopped() => return Err(SeedFailure::Revoked),
            p = route.slots.acquire() => p.map_err(|_| SeedFailure::Revoked)?,
        };
        if !self.active.live() {
            return Err(SeedFailure::Revoked);
        }
        if lock(&self.state).quarantined(peer, Instant::now()) {
            return Err(SeedFailure::Quarantined);
        }
        addr.addrs.retain(|a| net.permitted(a));
        if addr.is_empty() && !net.mdns {
            let now = Instant::now();
            let mut state = lock(&self.state);
            let entry = state.entry(peer, now);
            entry.count = entry.count.saturating_add(1);
            entry.retry_at = Some(now + QUARANTINE_MAX);
            let count = entry.count;
            state.last.insert(peer, (SeedFailure::Unreachable, count));
            return Err(SeedFailure::Unreachable);
        }
        let dial_budget = if net.relay {
            DIAL_RELAY
        } else {
            crate::link::HELLO
        };
        let used_conn_id = Mutex::new(None::<usize>);
        let attempt = async {
            let conn = if let Some(c) = self.live_link(peer) {
                c
            } else {
                let _dial = route.dial.lock().await;
                if let Some(c) = self.live_link(peer) {
                    c
                } else {
                    if lock(&self.state).quarantined(peer, Instant::now()) {
                        return Err(SeedReceiveError::Quarantined);
                    }
                    #[cfg(feature = "test-hooks")]
                    if crate::endpoint::is_direct_blocked(ep.id(), peer) {
                        return Err(SeedReceiveError::Io(anyhow::anyhow!(
                            "direct link partitioned"
                        )));
                    }
                    let c = timeout(dial_budget, ep.connect(addr, ALPN))
                        .await
                        .map_err(|_| SeedReceiveError::Io(anyhow::anyhow!("dial timeout")))?
                        .map_err(|e| SeedReceiveError::Io(e.into()))?;
                    if c.remote_id() != peer || c.alpn() != ALPN {
                        return Err(SeedReceiveError::Io(anyhow::anyhow!("wrong seeder")));
                    }
                    lock(&self.links).insert(peer, c.clone());
                    c
                }
            };
            *lock(&used_conn_id) = Some(conn.stable_id());
            let bytes = receive(
                &conn,
                self.active.raw_token.as_ref(),
                self.active.local_epoch,
                chunk,
            )
            .await?;
            Ok::<_, SeedReceiveError>((bytes, conn))
        };
        let budget = if primary {
            FETCH
        } else if net.relay {
            dial_budget + PUNCH + Duration::from_secs(4)
        } else {
            PUNCH
        };
        let result = if primary {
            probe_with_progress(self.active.stopped(), &route.progress, budget, attempt).await?
        } else {
            probe(self.active.stopped(), budget, attempt)
                .await?
                .map_err(|_| ())
        };
        let failed_id = *lock(&used_conn_id);
        let now = Instant::now();
        match result {
            Ok(Ok((bytes, conn))) => {
                lock(&self.state).failed.remove(&peer);
                lock(&self.state).last.remove(&peer);
                route.progress.notify_waiters();
                let rtt = crate::endpoint::path(&conn).1.unwrap_or_default();
                Ok((
                    bytes,
                    *peer.as_bytes(),
                    rtt.as_micros().min(u32::MAX as u128) as u32,
                ))
            }
            Ok(Err(err)) => Err(self.pull_failed(peer, failed_id, now, primary, err)),
            Err(()) => {
                if !primary {
                    return Err(SeedFailure::Timeout);
                }
                lock(&self.state).transient(peer, failed_id, now, SeedFailure::Timeout, false);
                self.unlink_peer(peer, failed_id);
                Err(SeedFailure::Timeout)
            }
        }
    }
}
async fn decode_seed_body(
    rx: RecvStream,
    chunk: Chunk,
) -> std::result::Result<Vec<u8>, SeedReceiveError> {
    let request = GetRequest::blob(iroh_blobs::Hash::from(chunk.blake3));
    let get = fsm::AtConnected::new(
        Instant::now(),
        rx,
        AsyncWriteSendStream::new(SinkSend(tokio::io::sink())),
        request,
        Default::default(),
    );
    let fsm::ConnectedNext::StartRoot(root) = get.next().await.map_err(SeedReceiveError::io)?
    else {
        return Err(SeedReceiveError::io(anyhow::anyhow!("no blob")));
    };
    let (content, size) = root.next().next().await.map_err(SeedReceiveError::io)?;
    if size != u64::from(chunk.len) {
        return Err(SeedReceiveError::io(anyhow::anyhow!("wrong peer length")));
    }
    // Bao verifies every parent and block before returning it. Only then
    let (_, bytes) = content
        .concatenate_into_vec()
        .await
        .map_err(|_| SeedReceiveError::Corrupt)?;
    chunk.check(&bytes).map_err(|_| SeedReceiveError::Corrupt)?;
    Ok(bytes)
}
async fn receive(
    conn: &Connection,
    raw_token: &[u8],
    caller_epoch: u64,
    chunk: Chunk,
) -> std::result::Result<Vec<u8>, SeedReceiveError> {
    let header =
        seed_header_bytes(raw_token, caller_epoch, chunk.blake3).map_err(SeedReceiveError::Io)?;
    let (mut tx, mut rx) = conn.open_bi().await.map_err(SeedReceiveError::io)?;
    tx.write_all(&header).await.map_err(SeedReceiveError::io)?;
    tx.finish().map_err(SeedReceiveError::io)?;
    drop(tx);
    let mut status = [0u8; 1];
    rx.read_exact(&mut status)
        .await
        .map_err(SeedReceiveError::io)?;
    if status[0] != STATUS_OK {
        return Err(SeedReceiveError::Status(status[0]));
    }
    decode_seed_body(rx, chunk).await
}
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn sign_test_run_token(
    key: &SecretKey,
    run: Id,
    issued: u64,
    peers: Vec<(EndpointAddr, u64)>,
    producer: Option<EndpointId>,
) -> Result<Vec<u8>> {
    RunToken {
        run,
        issued,
        peers,
        producer,
        clusters: Vec::new(),
        aux: false,
    }
    .sign(key)
}
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) async fn raw_seed_fetch(
    ep: &Endpoint,
    addr: EndpointAddr,
    token: &[u8],
    caller_epoch: u64,
    chunk: Chunk,
) -> Result<std::result::Result<Vec<u8>, u8>> {
    let conn = ep.connect(addr, ALPN).await?;
    let result = receive(&conn, token, caller_epoch, chunk).await;
    conn.close(0u32.into(), b"end");
    match result {
        Ok(bytes) => Ok(Ok(bytes)),
        Err(SeedReceiveError::Status(status)) => Ok(Err(status)),
        Err(SeedReceiveError::Io(e)) => Err(e),
        Err(SeedReceiveError::Corrupt | SeedReceiveError::Quarantined) => {
            Err(anyhow::anyhow!("corrupt peer response"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{channels::ChannelLimiter, link::Hello, wire::Message};
    use std::sync::atomic::AtomicU64;
    fn run_token(
        key: &SecretKey,
        run: Id,
        issued: u64,
        peer: &EndpointAddr,
        worker: &EndpointAddr,
        producer: Option<EndpointId>,
    ) -> Result<Vec<u8>> {
        sign_test_run_token(
            key,
            run,
            issued,
            vec![(peer.clone(), 1), (worker.clone(), 1)],
            producer,
        )
    }
    async fn fetch_chunk(
        peer: &Endpoint,
        addr: &EndpointAddr,
        token: &[u8],
        epoch: u64,
        chunk: Chunk,
    ) -> Result<Vec<u8>> {
        let r = raw_seed_fetch(peer, addr.clone(), token, epoch, chunk).await?;
        r.map_err(|code| anyhow::anyhow!("status {code}"))
    }
    async fn status(
        peer: &Endpoint,
        addr: &EndpointAddr,
        token: &[u8],
        epoch: u64,
        chunk: Chunk,
    ) -> Result<u8> {
        match raw_seed_fetch(peer, addr.clone(), token, epoch, chunk).await? {
            Ok(_) => anyhow::bail!("unexpected success"),
            Err(code) => Ok(code),
        }
    }
    async fn within(
        peer: &Endpoint,
        addr: &EndpointAddr,
        token: &[u8],
        epoch: u64,
        chunk: Chunk,
    ) -> Result<u8> {
        timeout(
            Duration::from_secs(1),
            status(peer, addr, token, epoch, chunk),
        )
        .await?
    }

    async fn metered_links() -> Result<(Endpoint, Endpoint, Link, Link)> {
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let worker_ep = net.bind(SecretKey::generate()).await?;
        let home_ep = net.bind(SecretKey::generate()).await?;
        home_ep.set_alpns(vec![crate::wire::METERED_ALPN.to_vec()]);
        let (client, server) = tokio::try_join!(
            async {
                worker_ep
                    .connect(net.address(&home_ep)?, crate::wire::METERED_ALPN)
                    .await
                    .map_err(anyhow::Error::from)
            },
            async {
                home_ep
                    .accept()
                    .await
                    .context("home accept")?
                    .await
                    .map_err(anyhow::Error::from)
            },
        )?;
        let left = Arc::new(ChannelLimiter::default());
        let right = Arc::new(ChannelLimiter::default());
        let mut a = Hello::new(client.clone(), true, left.render(&client)?).await?;
        a.writer
            .send(
                &mut a.send,
                &Message::Resume {
                    client_nonce: [7; 16],
                },
            )
            .await?;
        let mut b = Hello::new(server.clone(), false, right.render(&server)?).await?;
        b.reader.recv(&mut b.recv).await?;
        Ok((worker_ep, home_ep, a.finish(1), b.finish(1)))
    }
    #[test]
    fn overfull_wave_retains_a_verifiable_roster_and_unique_credit_bits() -> Result<()> {
        let mut plan = Plan::default();
        let mut workers = Vec::new();
        for _ in 0..=ba_protocol::farm::MAX_PEERS {
            let id = SecretKey::generate().public();
            let owner = Owner::new(*id.as_bytes(), 1);
            plan.join(owner, id.into());
            workers.push(owner);
        }
        assert_eq!(plan.participants.len(), 32);
        let key = SecretKey::generate();
        let leaves = [Chunk::new(b"seed")];
        assert!(
            plan.issue([1; 16], workers[32], &leaves, None, &key)?
                .is_none()
        );
        let signed = plan
            .issue([1; 16], workers[0], &leaves, None, &key)?
            .unwrap();
        RunToken::verify(&signed, key.public(), Some([1; 16]), workers[31])?;
        let scope = Arc::get_mut(&mut plan.scope).unwrap();
        let from = scope.members[1];
        let traffic = crate::transfer::Traffic::default();
        scope.members.push(workers[32].peer);
        for (index, allowed) in [(31, true), (32, false), (0, true), (31, true)] {
            assert_eq!(
                scope.charge(from, scope.members[index], leaves[0].blake3, &traffic),
                allowed
            );
        }
        assert_eq!(
            traffic.relay_bytes.load(std::sync::atomic::Ordering::Relaxed),
            3 * u64::from(leaves[0].len)
        );
        assert_eq!(
            scope.receipt(from, scope.members[31], leaves[0].blake3),
            Some(true)
        );
        // Once the run's relay byte budget is exhausted, further retries are rejected.
        traffic
            .relay_bytes
            .store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
        assert!(!scope.charge(from, scope.members[31], leaves[0].blake3, &traffic));
        Ok(())
    }
    #[test]
    fn signature_binds_run_generation_roster_and_exact_leaf_set() -> Result<()> {
        let home = SecretKey::generate();
        let member = SecretKey::generate().public();
        let other = SecretKey::generate().public();
        let stranger = SecretKey::generate().public();
        let owner = Owner::new(*member.as_bytes(), 7);
        let mut token = RunToken {
            run: [5; 16],
            issued: crate::invite::now_unix(),
            peers: vec![(member.into(), 7), (other.into(), 8)],
            producer: Some(member),
            clusters: Vec::new(),
            aux: false,
        };
        let signed = token.sign(&home)?;
        let check = |bytes: &[u8], run: Id, local: Owner| {
            RunToken::verify(bytes, home.public(), Some(run), local)
        };
        check(&signed, token.run, owner)?;
        assert!(check(&signed, [4; 16], owner).is_err());
        assert!(check(&signed, token.run, Owner::new(*member.as_bytes(), 8)).is_err());
        assert!(check(&signed, token.run, Owner::new(*stranger.as_bytes(), 7)).is_err());
        assert!(
            RunToken::verify(
                &token.sign(&SecretKey::generate())?,
                home.public(),
                Some(token.run),
                owner
            )
            .is_err()
        );
        let mut tampered = signed.clone();
        tampered[DOMAIN.len()] ^= 1;
        assert!(check(&tampered, token.run, owner).is_err());
        let mut tampered_issued = signed.clone();
        tampered_issued[DOMAIN.len() + 16] ^= 1;
        assert!(check(&tampered_issued, token.run, owner).is_err());
        token.issued = token.issued.saturating_sub(TTL);
        check(&token.sign(&home)?, token.run, owner)?;
        let mut body = DOMAIN.to_vec();
        body.extend(postcard::to_allocvec(&token)?);
        body.push(0);
        let mut trailing = body.clone();
        trailing.extend(home.sign(&body).to_bytes());
        assert!(check(&trailing, token.run, owner).is_err());
        let mut dup = token.clone();
        dup.peers = vec![(member.into(), 7), (member.into(), 8)];
        assert!(check(&dup.sign(&home)?, token.run, owner).is_err());
        let mut solo = token.clone();
        solo.peers = vec![(member.into(), 7)];
        assert!(check(&solo.sign(&home)?, token.run, owner).is_err());
        let mut bad_producer = token.clone();
        bad_producer.producer = Some(stranger);
        assert!(check(&bad_producer.sign(&home)?, token.run, owner).is_err());
        let mut bad_clusters = token.clone();
        bad_clusters.clusters = vec![LAN_CLUSTER.to_owned()];
        assert!(check(&bad_clusters.sign(&home)?, token.run, owner).is_err());
        assert!(token.verify_peer(other, member));
        assert!(!token.verify_peer(member, member));
        assert!(token.contains_peer(member, 7));
        assert!(!token.contains_peer(member, 8));
        let mut too_many = token.clone();
        too_many.peers = (0..=ba_protocol::farm::MAX_PEERS)
            .map(|_| (EndpointAddr::new(SecretKey::generate().public()), 1))
            .collect();
        too_many.peers[0] = (member.into(), 7);
        assert!(check(&too_many.sign(&home)?, token.run, owner).is_err());
        Ok(())
    }
    #[test]
    fn unique_sorted_dedups_and_plan_accepts_empty_or_duplicate_chunks() -> Result<()> {
        let a = Chunk::new(b"alpha");
        let b = Chunk::new(b"bb");
        let c = Chunk::new(b"ccc");
        let sorted = unique_sorted(&[a, b, a, c]);
        assert_eq!(sorted.len(), 3);
        assert_eq!(
            sorted.iter().map(|c| c.len).collect::<Vec<_>>(),
            vec![5, 3, 2]
        );
        assert!(sorted.windows(2).all(|w| {
            (std::cmp::Reverse(w[0].len), w[0].blake3) <= (std::cmp::Reverse(w[1].len), w[1].blake3)
        }));
        let key = SecretKey::generate();
        let a_id = SecretKey::generate().public();
        let b_id = SecretKey::generate().public();
        let owner_a = Owner::new(*a_id.as_bytes(), 1);
        let owner_b = Owner::new(*b_id.as_bytes(), 2);
        let mut plan = Plan::default();
        plan.join(owner_a, a_id.into());
        plan.join(owner_b, b_id.into());
        let run = [0x44; 16];
        let empty = plan.issue(run, owner_a, &[], None, &key)?.unwrap();
        RunToken::verify(&empty, key.public(), Some(run), owner_a)?;
        assert_eq!(plan.signatures.len(), 1);
        plan.register_leaves(&[a, b, a, c]);
        {
            let leaves = lock(&plan.scope.leaves);
            assert!(leaves.contains_key(&a.blake3));
            assert!(leaves.contains_key(&b.blake3));
            assert!(leaves.contains_key(&c.blake3));
        }
        assert_eq!(plan.signatures.len(), 1);
        let again = plan
            .issue(run, owner_a, &[a, b, a, c], None, &key)?
            .unwrap();
        assert_eq!(empty, again);
        assert_eq!(plan.signatures.len(), 1);
        Ok(())
    }
    #[test]
    fn plan_resigns_when_producer_or_route_changes() -> Result<()> {
        let home = SecretKey::generate();
        let a = SecretKey::generate().public();
        let b = SecretKey::generate().public();
        let owner_a = Owner::new(*a.as_bytes(), 1);
        let owner_b = Owner::new(*b.as_bytes(), 2);
        let leaves = [Chunk::new(b"resign-leaf")];
        let run = [0x33; 16];
        let mut plan = Plan::default();
        plan.join(
            owner_a,
            EndpointAddr::new(a).with_ip_addr("127.0.0.1:4001".parse()?),
        );
        plan.join(
            owner_b,
            EndpointAddr::new(b).with_ip_addr("127.0.0.1:4002".parse()?),
        );
        let g1 = plan.issue(run, owner_a, &leaves, None, &home)?.unwrap();
        let (v1, sig1) = RunToken::verify(&g1, home.public(), Some(run), owner_a)?;
        assert_eq!(v1.producer, None);
        let g2 = plan.issue(run, owner_a, &leaves, Some(b), &home)?.unwrap();
        let (v2, sig2) = RunToken::verify(&g2, home.public(), Some(run), owner_a)?;
        assert_eq!(v2.producer, Some(b));
        assert_ne!(sig1, sig2);
        let relayed = EndpointAddr::new(b)
            .with_ip_addr("127.0.0.1:4002".parse()?)
            .with_relay_url("https://relay.example.invalid/".parse()?);
        plan.refresh_route(owner_b, relayed);
        assert!(plan.needs_upgrade_push);
        let g3 = plan.issue(run, owner_a, &leaves, Some(b), &home)?.unwrap();
        let (v3, sig3) = RunToken::verify(&g3, home.public(), Some(run), owner_a)?;
        assert_ne!(sig2, sig3);
        let b_addr = &v3.peers.iter().find(|(p, _)| p.id == b).unwrap().0;
        assert!(
            b_addr
                .addrs
                .iter()
                .any(|t| matches!(t, iroh::TransportAddr::Relay(_))),
            "refreshed token must include relay URL"
        );
        let past = Instant::now()
            .checked_sub(Duration::from_secs(TTL))
            .unwrap();
        plan.issued_at = Some(past);
        plan.needs_upgrade_push = false;
        let g4 = plan.issue(run, owner_a, &leaves, Some(b), &home)?.unwrap();
        let (_, sig4) = RunToken::verify(&g4, home.public(), Some(run), owner_a)?;
        assert_ne!(sig3, sig4);
        assert!(plan.needs_upgrade_push);
        let count = plan.signatures.len();
        let extra = [Chunk::new(b"late-extension")];
        let g5 = plan.issue(run, owner_a, &extra, Some(b), &home)?.unwrap();
        let (_, sig5) = RunToken::verify(&g5, home.public(), Some(run), owner_a)?;
        assert_eq!(sig4, sig5);
        assert_eq!(plan.signatures.len(), count);
        assert!(lock(&plan.scope.leaves).contains_key(&extra[0].blake3));
        Ok(())
    }
    #[tokio::test]
    async fn swarm_token_is_clock_independent_for_p2p_seeding() -> Result<()> {
        let (a, b, client, server) = crate::channels::loopback().await?;
        let home_key = a.secret_key().clone();
        let dir = tempfile::tempdir()?;
        let cache = Store::open(dir.path()).await?;
        let data = b"clock-independent-p2p-payload";
        let leaf = Chunk::new(data);
        cache.put(&leaf, data).await?;
        let service = Service::default();
        let run = [0x22; 16];
        let ttl = Duration::from_secs(TTL);
        let owner_b = Owner::new(*b.id().as_bytes(), 1);
        let other = EndpointAddr::new(SecretKey::generate().public());
        let home_addr = EndpointAddr::new(a.id());
        service.begin_run_stage(b.id(), home_addr.clone(), run, &[leaf]);
        service.publish_chunk(run, leaf);
        let install = |epoch: u64, fence: Fence, run: Id, grant: &[u8]| {
            service.install_active(&server, epoch, fence, b.id(), home_addr.clone(), run, grant)
        };
        let base = crate::invite::now_unix();
        for issued in [
            0,
            base.saturating_sub(86_400),
            base.saturating_sub(3_600),
            base.saturating_add(3_600),
            base.saturating_add(86_400),
            u64::MAX,
        ] {
            let token = RunToken {
                run,
                issued,
                peers: vec![(EndpointAddr::new(b.id()), 1), (other.clone(), 1)],
                producer: Some(b.id()),
                clusters: Vec::new(),
                aux: false,
            };
            let signed = token.sign(&home_key)?;
            let (verified, sig) = RunToken::verify(&signed, home_key.public(), Some(run), owner_b)?;
            assert_eq!(verified.producer, Some(b.id()));
            let expected_sig: [u8; 64] = signed[signed.len() - 64..].try_into()?;
            assert_eq!(sig, expected_sig);
            assert!(install(99, Fence::default(), run, &signed).is_err());
            assert!(install(1, Fence::default(), [0x99; 16], &signed).is_err());
            let forged = token.sign(&SecretKey::generate())?;
            assert!(install(1, Fence::default(), run, &forged).is_err());
            let revoked = Fence::default();
            revoked.cancel.cancel();
            assert!(install(1, revoked, run, &signed).is_err());
            let fence = Fence::default();
            let before = Instant::now();
            let active = install(1, fence.clone(), run, &signed)?;
            let after = Instant::now();
            assert!(active.deadline >= before + ttl && active.deadline <= after + ttl);
            assert!(fence.deadline() >= before + ttl && fence.deadline() <= after + ttl);
            assert!(!active.permits(SecretKey::generate().public()));
            let serve = async {
                let (tx, mut rx) = server.accept_bi().await?;
                let header = read_seed_header(&mut rx).await?;
                let done = serve_stream(&service, &cache, &active, &server, tx, &header).await;
                Ok::<_, anyhow::Error>(done)
            };
            let fetched = async { receive(&client, &signed, 1, leaf).await };
            let (served, received) = timeout(Duration::from_secs(5), async {
                tokio::join!(serve, fetched)
            })
            .await?;
            served?;
            assert_eq!(received.unwrap(), data);
            fence.cancel.cancel();
            assert!(!active.permits(client.remote_id()));
            let serve = async {
                let (tx, mut rx) = server.accept_bi().await?;
                let header = read_seed_header(&mut rx).await?;
                serve_stream(&service, &cache, &active, &server, tx, &header).await;
                Ok::<_, anyhow::Error>(())
            };
            let fetched = async { receive(&client, &signed, 1, leaf).await };
            let (served, received) = timeout(Duration::from_secs(5), async {
                tokio::join!(serve, fetched)
            })
            .await?;
            served?;
            assert!(matches!(
                received.unwrap_err(),
                SeedReceiveError::Status(STATUS_REVOKED)
            ));
            let expiring_fence = Fence::default();
            let expiring = install(1, expiring_fence.clone(), run, &signed)?;
            assert!(expiring.live());
            expiring_fence.install(Duration::ZERO);
            assert!(!expiring.live());
        }
        cache.close().await
    }
    #[tokio::test]
    async fn zero_push_race_serves_with_explicit_statuses_and_revoked_sigs() -> Result<()> {
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let (worker_ep, home_ep, worker_link, home_link) = metered_links().await?;
        let dir = tempfile::tempdir()?;
        let cache = Arc::new(Store::open(dir.path()).await?);
        let service = Service::default();
        let home_addr = net.address(&home_ep)?;
        let upgrade_svc = service.clone();
        let revoke_svc = service.clone();
        worker_link.set_swarm_hooks(
            Arc::new(move |ctx, run, grant| {
                let _ = upgrade_svc.upgrade_from_link(ctx, run, &grant);
            }),
            Arc::new(move |run| {
                revoke_svc.clear_mesh_grant(run);
            }),
        );
        let router = service
            .register(
                iroh::protocol::Router::builder(worker_ep.clone()),
                worker_ep.clone(),
                net,
                cache.clone(),
            )
            .spawn();
        service.set_home_link(worker_ep.id(), worker_link.home_handle(), home_addr.clone());
        let peer_ep = net.bind(SecretKey::generate()).await?;
        let peer_addr = net.address(&peer_ep)?;
        let worker_addr = net.address(&worker_ep)?;
        let (p, a) = (&peer_ep, &worker_addr);
        let home_key = home_ep.secret_key().clone();
        let payload = b"zero-push-race-payload";
        let leaf = Chunk::new(payload);
        cache.put(&leaf, payload).await?;
        let run = [0x51; 16];
        let make = |key: &SecretKey, run, issued, producer| {
            run_token(key, run, issued, &peer_addr, &worker_addr, producer)
        };
        let token = |run, issued, producer| make(&home_key, run, issued, producer);
        let old_token = token(run, 123, Some(worker_ep.id()))?;
        service.begin_run_stage(worker_ep.id(), home_addr.clone(), run, &[leaf]);
        let fetch = raw_seed_fetch(&peer_ep, worker_addr.clone(), &old_token, 1, leaf);
        let publish = async {
            tokio::time::sleep(Duration::from_millis(60)).await;
            service.publish_chunk(run, leaf);
        };
        let (fetched, ()) = timeout(Duration::from_secs(5), async {
            tokio::join!(fetch, publish)
        })
        .await?;
        let bytes = fetched?.map_err(|code| anyhow::anyhow!("status {code}"))?;
        assert_eq!(bytes, payload);
        let foreign = make(&SecretKey::generate(), run, 124, Some(worker_ep.id()))?;
        assert_eq!(status(p, a, &foreign, 1, leaf).await?, STATUS_UNAUTHORIZED);
        assert_eq!(
            status(p, a, &old_token, 99, leaf).await?,
            STATUS_UNAUTHORIZED
        );
        service.clear_mesh_grant(Some(run));
        assert_eq!(status(p, a, &old_token, 1, leaf).await?, STATUS_REVOKED);
        let new_token = token(run, 125, Some(worker_ep.id()))?;
        let new_sig: [u8; 64] = new_token[new_token.len() - 64..].try_into()?;
        let _ = worker_link.take_offer_swarm(run)?;
        let _revoker = home_link.grant(
            run,
            new_token.clone(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(RelayScope::default()),
        )?;
        timeout(Duration::from_secs(5), async {
            loop {
                if service.latest_signature(run) == Some(new_sig) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await?;
        service.begin_run_stage(worker_ep.id(), home_addr.clone(), run, &[leaf]);
        service.publish_chunk(run, leaf);
        let bytes = fetch_chunk(p, a, &new_token, 1, leaf).await?;
        assert_eq!(bytes, payload);
        assert_eq!(status(p, a, &old_token, 1, leaf).await?, STATUS_REVOKED);
        let run2 = [0x52; 16];
        let token2 = token(run2, 1, Some(worker_ep.id()))?;
        service.begin_run_stage(worker_ep.id(), home_addr.clone(), run2, &[leaf]);
        service.finish_run_stage(run2);
        assert_eq!(within(p, a, &token2, 1, leaf).await?, STATUS_NOT_FOUND);
        let private = Chunk::new(b"private-unrelated");
        cache.put(&private, b"private-unrelated").await?;
        let run3 = [0x53; 16];
        let token3 = token(run3, 2, Some(worker_ep.id()))?;
        service.begin_run_stage(worker_ep.id(), home_addr.clone(), run3, &[leaf]);
        service.finish_run_stage(run3);
        assert_eq!(within(p, a, &token3, 1, private).await?, STATUS_NOT_FOUND);
        let run4 = [0x54; 16];
        let token4 = token(run4, 3, Some(peer_addr.id))?;
        service.begin_run_stage(worker_ep.id(), home_addr.clone(), run4, &[leaf]);
        assert_eq!(within(p, a, &token4, 1, leaf).await?, STATUS_NOT_FOUND);
        drop(_revoker);
        let _ = router.shutdown().await;
        cache.close().await
    }
    #[tokio::test]
    async fn finishing_a_seed_does_not_cancel_the_next_fragmented_request() -> Result<()> {
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let (worker_ep, home_ep, worker_link, _home_link) = metered_links().await?;
        let dir = tempfile::tempdir()?;
        let cache = Arc::new(Store::open(dir.path()).await?);
        let payload = b"pipeline";
        let leaf = Chunk::new(payload);
        cache.put(&leaf, payload).await?;
        let service = Service::default();
        let home_addr = net.address(&home_ep)?;
        let router = service
            .register(
                iroh::protocol::Router::builder(worker_ep.clone()),
                worker_ep.clone(),
                net,
                cache.clone(),
            )
            .spawn();
        service.set_home_link(worker_ep.id(), worker_link.home_handle(), home_addr.clone());
        let peer_ep = net.bind(SecretKey::generate()).await?;
        let worker_addr = net.address(&worker_ep)?;
        let peer_addr = net.address(&peer_ep)?;
        let run = [0x61; 16];
        let token = run_token(
            home_ep.secret_key(),
            run,
            7,
            &peer_addr,
            &worker_addr,
            Some(worker_ep.id()),
        )?;
        service.begin_run_stage(worker_ep.id(), home_addr, run, &[leaf]);
        let conn = peer_ep.connect(worker_addr, ALPN).await?;
        let first = receive(&conn, &token, 1, leaf);
        let second = async {
            tokio::time::sleep(Duration::from_millis(40)).await;
            let (mut tx2, rx2) = conn.open_bi().await?;
            let header = seed_header_bytes(&token, 1, leaf.blake3)?;
            let mid = header.len() / 2;
            tx2.write_all(&header[..mid]).await?;
            tokio::time::sleep(Duration::from_millis(40)).await;
            service.publish_chunk(run, leaf);
            Ok::<_, anyhow::Error>((tx2, rx2, header, mid))
        };
        let (first_res, second_res) = timeout(Duration::from_secs(5), async {
            tokio::join!(first, second)
        })
        .await?;
        assert_eq!(first_res.unwrap(), payload);
        let (mut tx2, mut rx2, header, mid) = second_res?;
        tx2.write_all(&header[mid..]).await?;
        tx2.finish()?;
        drop(tx2);
        let mut status = [0u8; 1];
        rx2.read_exact(&mut status).await?;
        assert_eq!(status[0], STATUS_OK);
        assert_eq!(decode_seed_body(rx2, leaf).await.unwrap(), payload);
        drop(conn);
        let _ = router.shutdown().await;
        cache.close().await
    }
    #[tokio::test]
    async fn corrupt_bao_block_is_rejected_before_import() -> Result<()> {
        let (_a, _b, client, server) = crate::channels::loopback().await?;
        let dir = tempfile::tempdir()?;
        let cache = Store::open(dir.path()).await?;
        let payload = vec![91; 128 << 10];
        let chunk = Chunk::new(&payload);
        cache.put(&chunk, &payload).await?;
        let mut encoded = cache.export(chunk).bao_to_vec().await?;
        encoded[8192] ^= 1;
        let corrupt = async {
            let (mut tx, mut rx) = server.accept_bi().await?;
            rx.read_to_end(crate::wire::MAX_GRANT + 256).await?;
            tx.write_all(&[STATUS_OK]).await?;
            tx.write_all(&encoded[..32 << 10]).await?;
            Ok::<_, anyhow::Error>(tx)
        };
        let token = [0u8; 16];
        let (_held, err) = timeout(FETCH, async {
            tokio::join!(corrupt, receive(&client, &token, 0, chunk))
        })
        .await?;
        let _held = _held?;
        assert!(matches!(err.unwrap_err(), SeedReceiveError::Corrupt));
        cache.close().await
    }
    #[test]
    fn active_run_ttl_covers_slow_uplinks_and_high_rtt_punch_scales() {
        const {
            assert!(TTL >= 600);
            assert!(PUNCH.as_secs() >= 5);
        }
    }
    fn cluster_group(cluster: &str, count: usize) -> (Vec<(EndpointAddr, u64)>, Vec<String>) {
        let mut ids: Vec<_> = (0..count).map(|_| SecretKey::generate().public()).collect();
        ids.sort_unstable();
        (
            ids.into_iter()
                .map(|id| (EndpointAddr::new(id), 1))
                .collect(),
            vec![cluster.to_owned(); count],
        )
    }
    fn three_cluster_token(producer: Option<EndpointId>) -> RunToken {
        let (lan_peers, lan_clusters) = cluster_group(LAN_CLUSTER, 2);
        let (a_peers, a_clusters) = cluster_group("cloud:a", 2);
        let (b_peers, b_clusters) = cluster_group("cloud:b", 2);
        RunToken {
            run: [0x77; 16],
            issued: 1,
            peers: lan_peers
                .into_iter()
                .chain(a_peers)
                .chain(b_peers)
                .collect(),
            producer,
            clusters: lan_clusters
                .into_iter()
                .chain(a_clusters)
                .chain(b_clusters)
                .collect(),
            aux: false,
        }
    }
    #[test]
    fn hierarchical_parent_for_routes_per_cluster() {
        let leaves = [Chunk::new(b"leaf")];
        let hash = leaves[0].blake3;
        let mut token = three_cluster_token(None);
        let ids: Vec<_> = token.peers.iter().map(|(a, _)| a.id).collect();
        let id = |idx: usize| ids[idx];
        assert_eq!(parent_for(&token, &leaves, hash, id(0)), None);
        assert_eq!(parent_for(&token, &leaves, hash, id(1)), Some(0));
        assert_eq!(parent_for(&token, &leaves, hash, id(2)), None);
        assert_eq!(parent_for(&token, &leaves, hash, id(3)), Some(2));
        assert_eq!(parent_for(&token, &leaves, hash, id(4)), Some(2));
        assert_eq!(parent_for(&token, &leaves, hash, id(5)), Some(4));

        token.producer = Some(id(2));
        assert_eq!(parent_for(&token, &[], hash, id(0)), Some(2));
        assert_eq!(parent_for(&token, &[], hash, id(1)), Some(0));
        assert_eq!(parent_for(&token, &[], hash, id(2)), None);
        assert_eq!(parent_for(&token, &[], hash, id(3)), Some(2));
        assert_eq!(parent_for(&token, &[], hash, id(4)), Some(2));
        assert_eq!(parent_for(&token, &[], hash, id(5)), Some(4));

        token.producer = Some(id(0));
        assert_eq!(parent_for(&token, &[], hash, id(0)), None);
        assert_eq!(parent_for(&token, &[], hash, id(1)), Some(0));
        assert_eq!(parent_for(&token, &[], hash, id(2)), Some(0));
        assert_eq!(parent_for(&token, &[], hash, id(3)), Some(2));
        assert_eq!(parent_for(&token, &[], hash, id(4)), Some(2));
        assert_eq!(parent_for(&token, &[], hash, id(5)), Some(4));
    }
}
