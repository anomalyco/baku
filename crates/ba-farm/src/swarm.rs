//! One ephemeral, home-installed authority per offer. This is deliberately
//! not BlobsProtocol: there is no hash oracle, collection or range API.
//! The issuer commits to a list of verified leaves, independent of source.
use crate::{
    Hash, Id,
    endpoint::Network,
    leases::Owner,
    link::{Fence, Link, LinkGrantSender, LinkSwarmCtx, Revoker},
    manifest::Chunk,
    store::Store,
    wire::SeedFailure,
};
use anyhow::{Context, Result, ensure};
use futures_lite::StreamExt;
use iroh::{
    Endpoint, EndpointAddr, EndpointId, SecretKey, Signature,
    endpoint::{Connection, RecvStream, SendStream},
    protocol::{AcceptError, ProtocolHandler, RouterBuilder},
};
use iroh_blobs::{
    get::fsm,
    protocol::{GetRequest, Request},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::{Notify, Semaphore},
    time::{Instant, timeout},
};

const ALPN: &[u8] = b"baku/seed/1";
const DOMAIN: &[u8] = b"baku/swarm-grant/v1\0";
/// Run-scoped swarm grant lifetime (24 h, matching `mesh_deadline`). Active
/// grants are still revoked immediately on run completion, cancel, or peer
/// eviction via `RevokeSwarm` / `grant_cancel` / `fence`; this only prevents
/// multi-gigabyte uploads over slow home uplinks from expiring mid-staging.
pub(crate) const TTL: u64 = 86_400;
/// Idle silence watchdog between peer chunk deliveries / publications. Reset
/// whenever the peer publishes or delivers any chunk, so a slow 25 Mbit/s
/// primary uplink or 10–30 s network hiccup never triggers false quarantine.
const FETCH: Duration = Duration::from_secs(90);
const PUNCH: Duration = Duration::from_secs(5);
/// Cold WAN/relay-assisted P2P dial budget (relay rendezvous + hole-punch +
/// TLS handshake under concurrent staging load). Non-relay LAN/loopback keeps
/// the tighter `link::HELLO` (5 s).
const DIAL_RELAY: Duration = Duration::from_secs(15);
/// Initial per-peer cooldown after a transient P2P dial/transfer/timeout
/// failure; doubles on consecutive failures up to `QUARANTINE_MAX` so a peer
/// is never permanently quarantined for an entire multi-GB job (only corrupt
/// Bao proofs quarantine permanently for the grant).
const QUARANTINE_BASE: Duration = Duration::from_secs(1);
const QUARANTINE_MAX: Duration = Duration::from_secs(15);
type Selection = (u32, u32, u32);

fn punch_budget(conn: &Connection) -> Duration {
    match crate::endpoint::path(conn).1 {
        Some(rtt) => (rtt * 12).clamp(Duration::from_secs(1), PUNCH),
        None => PUNCH,
    }
}

#[derive(Serialize, Deserialize)]
struct SwarmGrant {
    run: Id,
    // Opaque issuer timestamp kept for `baku/swarm-grant/v1` wire
    // compatibility. Workers never compare this against their local wall
    // clock; grant lifetime is enforced strictly with a local monotonic
    // `Instant` from acceptance plus explicit revocation / Home disconnect.
    issued: u64,
    peers: Vec<(EndpointAddr, u64)>,
    // Commitment to the exact ordered allowlist (both digests and length).
    // Deriving it from the authenticated manifest keeps even 64 GiB offers
    // inside one control frame. A slice excludes lease-private samples.
    allowed_hashes: Hash,
    // A previously verified producer can seed the entire set from its CAS.
    // With no known producer, stripe the cold misses across the cohort.
    producer: Option<EndpointId>,
}

pub(crate) fn allowed(chunks: &[Chunk], (prefix, start, end): Selection) -> Result<Vec<Chunk>> {
    ensure!(
        prefix <= start && start <= end && end as usize <= chunks.len(),
        "invalid shared leaves"
    );
    let mut shared = chunks[..prefix as usize].to_vec();
    shared.extend_from_slice(&chunks[start as usize..end as usize]);
    shared.sort_unstable_by_key(|c| (std::cmp::Reverse(c.len), c.blake3));
    shared.dedup_by_key(|c| c.blake3);
    Ok(shared)
}

/// Primary choice depends only on the signed roster and content, never
/// the location of the source. Repeated leaves share one primary.
pub(crate) fn stripes(leaves: &[Chunk], peers: usize) -> BTreeMap<Hash, usize> {
    leaves
        .iter()
        .enumerate()
        .map(|(i, c)| (c.blake3, i % peers))
        .collect()
}

fn commitment(leaves: &[Chunk]) -> Result<Hash> {
    Ok(crate::sha256(&postcard::to_allocvec(leaves)?))
}

impl SwarmGrant {
    fn primaries(&self, leaves: &[Chunk]) -> BTreeMap<Hash, usize> {
        let n = self.peers.len();
        let mut primary = stripes(leaves, n);
        if let Some(i) = self
            .peers
            .iter()
            .position(|(addr, _)| Some(addr.id) == self.producer)
        {
            for slot in primary.values_mut() {
                *slot = i;
            }
        }
        primary
    }

    fn sign(&self, key: &SecretKey) -> Result<Vec<u8>> {
        let mut body = DOMAIN.to_vec();
        body.extend(postcard::to_allocvec(self)?);
        body.extend(key.sign(&body).to_bytes());
        Ok(body)
    }

    fn verify(
        bytes: &[u8],
        home: EndpointId,
        run: Id,
        local: Owner,
        leaves: &[Chunk],
    ) -> Result<(Self, [u8; 64])> {
        let split = bytes.len().checked_sub(64).context("short capability")?;
        let (message, sig) = bytes.split_at(split);
        let sig: [u8; 64] = sig.try_into()?;
        home.verify(message, &Signature::from_bytes(&sig))?;
        let grant: Self =
            postcard::from_bytes(message.strip_prefix(DOMAIN).context("wrong domain")?)?;
        let unique = grant
            .peers
            .iter()
            .map(|(a, _)| a.id)
            .collect::<BTreeSet<_>>();
        ensure!(
            grant.run == run
                && (2..=ba_protocol::farm::MAX_PEERS).contains(&unique.len())
                && unique.len() == grant.peers.len()
                && grant.producer.is_none_or(|id| unique.contains(&id))
                && grant
                    .peers
                    .iter()
                    .any(|(a, e)| a.id.as_bytes() == &local.peer && *e == local.epoch)
                && grant.allowed_hashes == commitment(leaves)?,
            "wrong authority"
        );
        Ok((grant, sig))
    }
}

/// No path, file mapping, or assumption that the issuer stores the bytes.
/// The same grant can describe a worker-produced set of verified leaves.
pub(crate) struct SeedManifest<'a> {
    pub chunks: &'a [Chunk],
    pub shared: Option<Selection>,
    pub producer: Option<EndpointId>,
}

/// Derived once from the same roster and allowed leaves as the signed grant.
/// Home prices the leaf itself. Even concurrent or replayed requests from
/// different senders cannot spend twice for the same recipient and hash.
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

    pub fn receipt(&self, sender: Hash, recipient: Hash, leaf: Hash) -> Option<bool> {
        if !self.members.contains(&sender) || sender == recipient {
            return None;
        }
        let bit = self.recipient_bit(recipient)?;
        let entries = self.leaves.lock().unwrap();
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
        let Some(bit) = self.recipient_bit(recipient) else {
            return false;
        };
        if sender == recipient || !self.members.contains(&sender) {
            return false;
        }
        let mut entries = self.leaves.lock().unwrap();
        let Some((len, spent)) = entries.get_mut(&leaf) else {
            return false;
        };
        if *spent & bit != 0 || traffic.charge_mesh_relay(u64::from(*len)).is_err() {
            return false;
        }
        *spent |= bit;
        true
    }
}

/// Assemble one cohort of concurrent and late-joining offers, not the trust roster.
#[derive(Default)]
pub(crate) struct Plan {
    pub participants: BTreeMap<Owner, EndpointAddr>,
    pub solo_stagers: BTreeSet<Owner>,
    senders: BTreeMap<Owner, LinkGrantSender>,
    member_order: Vec<Hash>,
    has_scope_leaves: bool,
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
    grant_cancel: crate::CancellationToken,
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

    pub fn cancel_token(&self) -> crate::CancellationToken {
        self.grant_cancel.clone()
    }

    pub fn leave(&mut self, owner: Owner) {
        self.solo_stagers.remove(&owner);
        self.senders.remove(&owner);
        self.active.remove(&owner);
        if self.participants.remove(&owner).is_some() && !self.signatures.is_empty() {
            if self.participants.len() >= 2 {
                // Re-sign an updated grant for the remaining healthy cohort
                // instead of killing P2P for surviving siblings.
                self.signed = None;
                self.needs_upgrade_push = true;
            } else {
                // Drop active revokers when fewer than 2 peers remain, while
                // keeping the plan open if a replacement worker joins later.
                self.active.clear();
                self.signed = None;
                self.last_grant_payload = None;
            }
        }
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
        if let Some(old_addr) = self.participants.remove(&old) {
            self.participants.insert(new, route.unwrap_or(old_addr));
            // The signed grant embeds each participant's connection epoch;
            // re-sign on the next offer so the reconnected peer verifies cleanly.
            if old.epoch != new.epoch && self.signed.is_some() {
                self.signed = None;
                self.needs_upgrade_push = true;
            }
        }
    }

    pub fn verify_mesh(&self, relay: EndpointId, source: EndpointId, sig: &[u8; 64]) -> bool {
        use subtle::ConstantTimeEq;
        if self.closed
            || self.grant_cancel.is_cancelled()
            || relay == source
            || self.signatures.is_empty()
        {
            return false;
        }
        if !self
            .signatures
            .iter()
            .any(|expected| bool::from(sig.ct_eq(expected)))
        {
            return false;
        }
        let has_relay = self.participants.values().any(|a| a.id == relay);
        let has_source = self.participants.values().any(|a| a.id == source);
        has_relay && has_source
    }

    pub fn revoke(&mut self) {
        self.closed = true;
        self.grant_cancel.cancel();
        self.senders.clear();
        self.active.clear();
    }

    pub fn join(&mut self, owner: Owner, addr: EndpointAddr) {
        // Extra workers beyond MAX_PEERS still stage from Home. Never sign a
        // roster larger than a worker can verify or meter. Late-joining cloud
        // pods within MAX_PEERS invalidate the cached signature so the next
        // issue() signs an upgraded SwarmGrant and pushes it to earlier peers.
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

    /// Update an already-joined participant's live route (e.g. after relay
    /// discovery or NAT path migration) and invalidate any cached grant if the
    /// advertised address set changed.
    pub fn refresh_route(&mut self, owner: Owner, addr: EndpointAddr) {
        if self.closed {
            return;
        }
        if let Some(existing) = self.participants.get_mut(&owner)
            && *existing != addr
        {
            *existing = addr;
            if self.signed.is_some() {
                self.signed = None;
                self.needs_upgrade_push = true;
            }
        }
    }

    /// Register a peer's control-stream grant sender strictly AFTER its
    /// Message::Offer has been queued so dynamic Message::Swarm upgrades
    /// never race ahead of Offer.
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

    /// Sign and push an ephemeral per-slice `SwarmGrant` for a remote delta
    /// `SimSlice` (without replacing or revoking the run's base offer grant).
    /// Also adds the slice's leaves to `self.scope` so relay-assisted P2P
    /// transfers stay metered and authorized.
    #[allow(clippy::too_many_arguments)]
    pub fn send_slice(
        &mut self,
        link: &Link,
        run: Id,
        owner: Owner,
        chunks: &[Chunk],
        producer: Option<EndpointId>,
        key: &SecretKey,
        relay: Arc<std::sync::atomic::AtomicU64>,
    ) -> Result<bool> {
        if self.closed
            || !(2..=ba_protocol::farm::MAX_PEERS).contains(&self.participants.len())
            || !self.participants.contains_key(&owner)
        {
            return Ok(false);
        }
        let len = chunks.len() as u32;
        let selection = (len, len, len);
        let leaves = allowed(chunks, selection)?;
        if leaves.is_empty() {
            return Ok(false);
        }
        {
            let mut entries = self.scope.leaves.lock().unwrap();
            for c in &leaves {
                entries.entry(c.blake3).or_insert((c.len, 0));
            }
        }
        let grant = SwarmGrant {
            run,
            issued: crate::invite::now_unix(),
            allowed_hashes: commitment(&leaves)?,
            peers: self
                .participants
                .iter()
                .map(|(id, a)| (a.clone(), id.epoch))
                .collect(),
            producer,
        };
        let signed = grant.sign(key)?;
        let sig: [u8; 64] = signed[signed.len() - 64..].try_into()?;
        if !self.signatures.contains(&sig) {
            self.signatures.push(sig);
        }
        let mut payload = postcard::to_allocvec(&selection)?;
        payload.extend_from_slice(&signed);
        if payload.len() > crate::wire::MAX_GRANT {
            return Ok(false);
        }
        // Push to the producer (seeder) so it immediately authorizes serving
        // this delta slice's chunks from its CAS even while rendering another frame.
        if let Some(prod_id) = producer {
            let prod_owners: Vec<Owner> = self
                .participants
                .iter()
                .filter(|(o, a)| a.id == prod_id && **o != owner)
                .map(|(o, _)| *o)
                .collect();
            for prod_owner in prod_owners {
                if let Some(revoker) = self.active.get_mut(&prod_owner) {
                    let _ = revoker.upgrade(payload.clone(), relay.clone(), self.scope.clone());
                } else if let Some(sender) = self.senders.get(&prod_owner)
                    && let Ok(revoker) =
                        sender.grant(run, payload.clone(), relay.clone(), self.scope.clone())
                {
                    self.active.insert(prod_owner, revoker);
                }
            }
        }
        // Push to the requesting sibling right before Message::SimSlice.
        if let Some(revoker) = self.active.get_mut(&owner) {
            revoker.upgrade(payload, relay, self.scope.clone())?;
        } else {
            self.active
                .insert(owner, link.grant(run, payload, relay, self.scope.clone())?);
        }
        Ok(true)
    }

    pub fn send(
        &mut self,
        link: &Link,
        run: Id,
        owner: Owner,
        manifest: SeedManifest<'_>,
        key: &SecretKey,
        relay: Arc<std::sync::atomic::AtomicU64>,
    ) -> Result<bool> {
        let Some(grant) = self.issue(run, owner, manifest, key)? else {
            return Ok(false);
        };
        // Clear any earlier solo-boot "no_sibling" skip once a sibling upgrades
        // the run into an active P2P swarm.
        self.reasons.remove("no_sibling");
        self.last_grant_payload = Some(grant.clone());
        if self.needs_upgrade_push || self.active.len() + 1 < self.participants.len() {
            self.needs_upgrade_push = false;
            let siblings: Vec<Owner> = self
                .participants
                .keys()
                .copied()
                .filter(|peer_owner| *peer_owner != owner)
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
            // Re-issuing a grant on a subsequent offer for the same peer/run:
            // upgrade in place rather than dropping the old Revoker (whose Drop
            // sends RevokeSwarm and would tear down the sibling's active grant).
            revoker.upgrade(grant, relay, self.scope.clone())?;
        } else {
            self.active
                .insert(owner, link.grant(run, grant, relay, self.scope.clone())?);
        }
        Ok(true)
    }

    fn issue(
        &mut self,
        run: Id,
        owner: Owner,
        manifest: SeedManifest<'_>,
        key: &SecretKey,
    ) -> Result<Option<Vec<u8>>> {
        if self.closed
            || !(2..=ba_protocol::farm::MAX_PEERS).contains(&self.participants.len())
            || !self.participants.contains_key(&owner)
        {
            return Ok(None);
        }
        let len = manifest.chunks.len() as u32;
        let selection = manifest.shared.unwrap_or((len, len, len));
        let now_inst = Instant::now();
        let stale_ttl = self.issued_at.is_some_and(|ts| {
            now_inst.saturating_duration_since(ts) >= Duration::from_secs(TTL / 2)
        });
        let producer_changed = self.signed.is_some() && self.signed_producer != manifest.producer;
        if self.signed.is_none() || stale_ttl || producer_changed {
            let leaves = allowed(manifest.chunks, selection)?;
            if leaves.is_empty() {
                return Ok(None);
            }
            let leaf_map = if self.has_scope_leaves {
                self.scope.leaves.lock().unwrap().clone()
            } else {
                self.has_scope_leaves = true;
                leaves.iter().map(|c| (c.blake3, (c.len, 0))).collect()
            };
            let mut members = self.member_order.clone();
            for p in self.participants.keys() {
                if !members.contains(&p.peer) {
                    members.push(p.peer);
                }
            }
            self.scope = Arc::new(RelayScope {
                members,
                leaves: Mutex::new(leaf_map),
            });
            let grant = SwarmGrant {
                run,
                issued: crate::invite::now_unix(),
                allowed_hashes: commitment(&leaves)?,
                peers: self
                    .participants
                    .iter()
                    .map(|(id, a)| (a.clone(), id.epoch))
                    .collect(),
                producer: manifest.producer,
            };
            let signed = grant.sign(key)?;
            let sig: [u8; 64] = signed[signed.len() - 64..].try_into()?;
            if !self.signatures.contains(&sig) {
                self.signatures.push(sig);
            }
            self.issued_at = Some(now_inst);
            self.signed_producer = manifest.producer;
            self.signed = Some(signed);
            if stale_ttl || producer_changed {
                self.needs_upgrade_push = true;
            }
        }
        let mut grant = postcard::to_allocvec(&selection)?;
        grant.extend_from_slice(self.signed.as_ref().unwrap());
        if grant.len() > crate::wire::MAX_GRANT {
            return Ok(None);
        }
        Ok(Some(grant))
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
            .issue(
                run,
                owner,
                SeedManifest {
                    chunks,
                    shared: None,
                    producer: None,
                },
                key,
            )?
            .context("no swarm")?;
        let (selection, bytes) = postcard::take_from_bytes(&encoded)?;
        let leaves = allowed(chunks, selection)?;
        let (grant, _) = SwarmGrant::verify(bytes, key.public(), run, owner, &leaves)?;
        let primary = grant.primaries(&leaves);
        Ok(chunks
            .iter()
            .map(|c| grant.peers[primary[&c.blake3]].0.id)
            .collect())
    }
}

pub(crate) struct Active {
    local: EndpointId,
    grant: SwarmGrant,
    signature: [u8; 64],
    deadline: Instant,
    home: Connection,
    fence: crate::link::Fence,
    // Only publish leaves verified during this offer. Unlisted keys never
    // reach the store, even for a valid member with a genuine signature.
    ready: Mutex<BTreeMap<Hash, Chunk>>,
    published: Notify,
    primary: BTreeMap<Hash, usize>,
}

impl Active {
    fn live(&self) -> bool {
        !self.fence.cancel.is_cancelled()
            && self.home.close_reason().is_none()
            && Instant::now() < self.deadline
            && Instant::now() < self.fence.deadline()
    }
    async fn stopped(&self) {
        while self.live() {
            tokio::select! {
                _=self.fence.cancel.cancelled()=>break,
                _=self.home.closed()=>break,
                _=tokio::time::sleep_until(self.deadline.min(self.fence.deadline()))=>(),
            }
        }
    }
    fn permits(&self, id: EndpointId) -> bool {
        self.live() && self.grant.peers.iter().any(|(a, _)| a.id == id)
    }
    fn accepts(&self, id: EndpointId, signature: &[u8; 64]) -> bool {
        use subtle::ConstantTimeEq;
        self.permits(id) && bool::from(signature.ct_eq(&self.signature))
    }

    async fn serve(
        &self,
        conn: &Connection,
        cache: &Store,
        mut tx: SendStream,
        mut rx: RecvStream,
        signature: [u8; 64],
    ) -> Result<()> {
        // Match the canonical single-blob Get by bytes, never deserialize
        // arbitrary range sets or collection requests on this service.
        ensure!(
            self.accepts(conn.remote_id(), &signature),
            "unknown capability"
        );
        let mut hash = [0; 32];
        rx.read_exact(&mut hash).await?;
        let seed = *self.primary.get(&hash).context("unlisted leaf")?;
        let blob = iroh_blobs::Hash::from(hash);
        let expected = postcard::to_allocvec(&Request::Get(GetRequest::blob(blob)))?;
        ensure!(
            rx.read_to_end(expected.len()).await? == expected,
            "invalid request"
        );
        let chunk = loop {
            let ready = self.published.notified();
            if let Some(chunk) = self.ready.lock().unwrap().get(&hash).copied() {
                break chunk;
            }
            // Only the primary can wait for an independent Home credit.
            // A secondary serves already-verified copies or returns NotFound.
            if self.grant.peers[seed].0.id != self.local {
                tx.finish()?;
                return Ok(());
            }
            // Progress-based wait: every newly published leaf wakes `ready`
            // and resets the idle timer while this primary streams from Home.
            timeout(FETCH, ready)
                .await
                .context("primary seed idle timeout")?;
        };
        ensure!(self.live(), "revoked");
        // Meter the full leaf once, including direct -> relay migration.
        // Legacy links cannot reserve credit and remain direct-only.
        let mut charged = false;
        let mut parts = cache.export(chunk).into_byte_stream();
        while let Some(bytes) = timeout(FETCH, parts.next())
            .await
            .context("seed export idle timeout")?
        {
            if !charged && crate::endpoint::path(conn).0 != "direct" {
                if self
                    .fence
                    .reserve_relay(*conn.remote_id().as_bytes(), hash)
                    .await
                    .is_err()
                {
                    // Reset only this uncredited leaf. Other streams may
                    // already have independent credits on this connection.
                    let _ = tx.reset(1u32.into());
                    return Ok(());
                }
                charged = true;
            }
            ensure!(self.live(), "revoked");
            match timeout(FETCH, tx.write_all(&bytes?))
                .await
                .context("seed write idle timeout")?
            {
                // The recipient abandoned a speculative backup. Preserve
                // unrelated primary streams sharing this connection.
                Err(iroh::endpoint::WriteError::Stopped(_)) => return Ok(()),
                result => result?,
            }
        }
        tx.finish()?;
        Ok(())
    }
}

/// Run-scoped 1-hop mesh relay authority held strongly by `Service` until
/// `RevokeSwarm`, `Cancel`, Home disconnect, or `mesh_deadline` — independent
/// of offer-scoped `Release` so a fast sibling keeps relaying for partitioned
/// peers until the run finishes.
pub(crate) struct MeshRelayGrant {
    local: EndpointId,
    run: Id,
    signature: [u8; 64],
    peers: BTreeSet<EndpointId>,
    home: Connection,
    home_addr: EndpointAddr,
    fence: crate::link::Fence,
    deadline: Instant,
}

impl MeshRelayGrant {
    fn live(&self) -> bool {
        !self.fence.mesh_cancel.is_cancelled()
            && self.home.close_reason().is_none()
            && Instant::now() < self.deadline
            && Instant::now() < self.fence.deadline()
    }

    async fn stopped(&self) {
        while self.live() {
            tokio::select! {
                _ = self.fence.mesh_cancel.cancelled() => break,
                _ = self.home.closed() => break,
                _ = tokio::time::sleep_until(self.deadline.min(self.fence.deadline())) => (),
            }
        }
    }

    fn has_member(&self, id: EndpointId) -> bool {
        self.live() && id != self.local && self.peers.contains(&id)
    }

    fn accepts(&self, id: EndpointId, run: Id, signature: &[u8; 64]) -> bool {
        use subtle::ConstantTimeEq;
        self.has_member(id) && self.run == run && bool::from(signature.ct_eq(&self.signature))
    }
}

/// Local copy of a Home-signed swarm grant's sibling routing info so a
/// disconnected worker can still dial a sibling over `MESH_ALPN` while Home
/// holds its grace window. Cleared on revoke, cancel or run completion.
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

struct RunStage {
    run: Id,
    local: EndpointId,
    home_addr: EndpointAddr,
    chunks: Vec<Chunk>,
    ready: BTreeMap<Hash, Chunk>,
}

#[derive(Default)]
struct Registry {
    actives: Mutex<Vec<Arc<Active>>>,
    run_stage: Mutex<Option<RunStage>>,
    pending_upgrade: Mutex<Option<(LinkSwarmCtx, Id, Vec<u8>)>>,
    /// Per-slice `Message::Swarm` grants that arrived before the corresponding
    /// `Message::SimSlice` manifest was decoded on a sibling worker.
    pending_slice_grants: Mutex<std::collections::VecDeque<(LinkSwarmCtx, Id, Vec<u8>)>>,
    /// Producer-known leaf allowlists keyed by `commitment(leaves)` so the
    /// seeder pod can verify & serve Home-signed base or delta `SwarmGrant`s
    /// immediately from its pinned local CAS.
    known_leaves: Mutex<BTreeMap<Hash, Vec<Chunk>>>,
    local_id: Mutex<Option<EndpointId>>,
    mesh_relay: Mutex<Option<Arc<MeshRelayGrant>>>,
    mesh_grant: Mutex<Option<MeshGrantInfo>>,
    installed: Notify,
    enabled: std::sync::atomic::AtomicBool,
}
/// Maximum concurrent bi-directional chunk streams served per peer connection.
const MAX_PEER_STREAMS: usize = 4;

struct Handler {
    service: Service,
    cache: Arc<Store>,
    slots: Semaphore,
    serve_streams: Arc<Semaphore>,
    handshakes: Semaphore,
    pending: Semaphore,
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
        self.peers.lock().unwrap().remove(&self.id);
    }
}

impl ProtocolHandler for MeshRelayHandler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let source = conn.remote_id();
        // Pre-auth peer check BEFORE consuming any handshake slot.
        if !self.service.has_live_mesh_member(source) {
            conn.close(2u32.into(), b"denied");
            return Ok(());
        }
        let (peer_tx, peer_rx, hello) = {
            let Ok(_handshake) = self.handshakes.try_acquire() else {
                conn.close(1u32.into(), b"busy");
                return Ok(());
            };
            {
                let mut hs = self.handshaking_peers.lock().unwrap();
                if !hs.insert(source) {
                    conn.close(1u32.into(), b"busy");
                    return Ok(());
                }
            }
            let _hs_guard = PeerGuard {
                peers: self.handshaking_peers.clone(),
                id: source,
            };
            let Ok(Ok((peer_tx, peer_rx, hello))) =
                timeout(crate::mesh::MESH_HANDSHAKE_TIMEOUT, async {
                    let (peer_tx, mut peer_rx) = conn.accept_bi().await?;
                    let mut raw = [0u8; crate::mesh::MESH_HELLO_LEN];
                    peer_rx.read_exact(&mut raw).await?;
                    let hello = crate::mesh::MeshHello::decode(&raw)?;
                    Ok::<_, anyhow::Error>((peer_tx, peer_rx, hello))
                })
                .await
            else {
                conn.close(2u32.into(), b"invalid");
                return Ok(());
            };
            (peer_tx, peer_rx, hello)
        };
        let Some(relay_grant) = self.service.admit_mesh(source, hello.run, &hello.grant_sig) else {
            conn.close(2u32.into(), b"denied");
            return Ok(());
        };
        let Ok(_slot) = self.slots.try_acquire() else {
            conn.close(1u32.into(), b"busy");
            return Ok(());
        };
        {
            let mut set = self.active_peers.lock().unwrap();
            if !set.insert(source) {
                conn.close(1u32.into(), b"duplicate");
                return Ok(());
            }
        }
        let _guard = PeerGuard {
            peers: self.active_peers.clone(),
            id: source,
        };
        // Strictly 1-hop: ONLY connect to our pinned authenticated Home on
        // dedicated `MESH_UPSTREAM_ALPN`. Never dial another peer.
        let mut home_addr = relay_grant.home_addr.clone();
        home_addr.addrs.retain(|a| self.net.permitted(a));
        if home_addr.is_empty() && !self.net.mdns {
            conn.close(1u32.into(), b"home_unreachable");
            return Ok(());
        }
        let Ok(Ok(home_conn)) = timeout(
            crate::mesh::MESH_HANDSHAKE_TIMEOUT,
            self.endpoint
                .connect(home_addr, crate::mesh::MESH_UPSTREAM_ALPN),
        )
        .await
        else {
            conn.close(1u32.into(), b"home_unreachable");
            return Ok(());
        };
        if home_conn.remote_id() != relay_grant.home.remote_id()
            || home_conn.alpn() != crate::mesh::MESH_UPSTREAM_ALPN
        {
            home_conn.close(2u32.into(), b"wrong_home");
            conn.close(1u32.into(), b"home_unreachable");
            return Ok(());
        }
        let Ok(Ok((mut home_tx, home_rx))) =
            timeout(crate::mesh::MESH_HANDSHAKE_TIMEOUT, home_conn.open_bi()).await
        else {
            home_conn.close(1u32.into(), b"home_unreachable");
            conn.close(1u32.into(), b"home_unreachable");
            return Ok(());
        };
        let header = crate::mesh::MeshUpstreamHeader {
            version: crate::mesh::MESH_VERSION,
            hop_count: crate::mesh::MESH_HOP_COUNT,
            run: hello.run,
            source,
            grant_sig: hello.grant_sig,
        };
        if timeout(
            crate::mesh::MESH_HANDSHAKE_TIMEOUT,
            home_tx.write_all(&header.encode()),
        )
        .await
        .ok()
        .and_then(Result::ok)
        .is_none()
        {
            home_conn.close(1u32.into(), b"home_write");
            conn.close(1u32.into(), b"home_write");
            return Ok(());
        }
        crate::mesh::pump_1hop(peer_rx, peer_tx, home_rx, home_tx, relay_grant.stopped()).await;
        home_conn.close(0u32.into(), b"end");
        conn.close(0u32.into(), b"end");
        Ok(())
    }
}

impl std::fmt::Debug for Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Swarm")
    }
}

async fn request(conn: &Connection) -> Result<(SendStream, RecvStream, [u8; 64])> {
    let (tx, mut rx) = conn.accept_bi().await?;
    let mut signature = [0; 64];
    rx.read_exact(&mut signature).await?;
    Ok((tx, rx, signature))
}

impl Handler {
    async fn admit(&self, id: EndpointId, signature: &[u8; 64]) -> Option<Arc<Active>> {
        let registry = &self.service.0;
        let current = || {
            let mut actives = registry.actives.lock().unwrap();
            actives.retain(|a| a.live());
            actives
                .iter()
                .rev()
                .find(|a| a.accepts(id, signature))
                .cloned()
        };
        // A previous offer may still be live. Match the presented capability,
        // not merely the endpoint, before consuming any serving capacity.
        let installed = registry.installed.notified();
        if let Some(active) = current() {
            return Some(active);
        }
        // Fast primaries can race installation at their neighbours. Pending
        // admissions are bounded independently of authenticated send slots.
        let _pending = self.pending.try_acquire().ok()?;
        timeout(crate::link::HELLO, installed).await.ok()?;
        current()
    }
}

impl ProtocolHandler for Handler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let first = {
            let Ok(_handshake) = self.handshakes.try_acquire() else {
                return Ok(());
            };
            // Bound header reads separately from admission and bulk credits.
            let Ok(Ok(first)) = timeout(crate::link::HELLO, request(&conn)).await else {
                return Ok(());
            };
            first
        };
        let Some(active) = self.admit(conn.remote_id(), &first.2).await else {
            return Ok(());
        };
        let Ok(_slot) = self.slots.try_acquire() else {
            return Ok(());
        };
        // Give hole punching one bounded head start per connection, not
        // per leaf. Keep relay-only transports usable after this deadline.
        if crate::endpoint::path(&conn).0 != "direct" {
            let _ = timeout(
                punch_budget(&conn),
                conn.paths_stream()
                    .wait_any(|p| p.is_selected() && p.is_ip()),
            )
            .await;
        }
        // Bounded concurrent chunk streams per peer connection (and globally),
        // eliminating head-of-line blocking across striped chunks while never
        // holding a home transfer credit or store lock over the wire.
        let per_conn = Arc::new(Semaphore::new(MAX_PEER_STREAMS));
        let mut tasks = tokio::task::JoinSet::new();
        let mut pending = Some(first);
        'serving: loop {
            while let Some(joined) = tasks.try_join_next() {
                if !matches!(joined, Ok(Ok(()))) {
                    tasks.abort_all();
                    conn.close(0u32.into(), b"end");
                    return Ok(());
                }
            }
            let next = match pending.take() {
                Some(first) => first,
                None => {
                    // request() owns a stream once accept_bi returns. A sibling
                    // finishing during a fragmented signature must not drop it
                    // and make the requester quarantine a healthy seeder.
                    // Only enforce the idle accept timeout when no stream is
                    // actively serving, so slow active transfers are never killed.
                    let incoming = request(&conn);
                    tokio::pin!(incoming);
                    let mut idle_until = Instant::now() + FETCH * 2;
                    loop {
                        tokio::select! {
                            biased;
                            _ = active.stopped() => break 'serving,
                            joined = tasks.join_next(), if !tasks.is_empty() => {
                                if !matches!(joined, Some(Ok(Ok(())))) {
                                    break 'serving;
                                }
                                idle_until = Instant::now() + FETCH * 2;
                            }
                            _ = tokio::time::sleep_until(idle_until), if tasks.is_empty() => {
                                break 'serving;
                            }
                            req = &mut incoming => match req {
                                Ok(item) => break item,
                                Err(_) => break 'serving,
                            }
                        }
                    }
                }
            };
            let (conn_permit, global_permit) = tokio::select! {
                biased;
                _ = active.stopped() => break,
                permits = async {
                    let c = per_conn.clone().acquire_owned().await?;
                    let g = self.serve_streams.clone().acquire_owned().await?;
                    Ok::<_, tokio::sync::AcquireError>((c, g))
                } => match permits {
                    Ok(p) => p,
                    Err(_) => break,
                }
            };
            let active = active.clone();
            let cache = self.cache.clone();
            let conn = conn.clone();
            tasks.spawn(async move {
                let _conn_permit = conn_permit;
                let _global_permit = global_permit;
                let (tx, rx, signature) = next;
                tokio::select! {
                    biased;
                    _ = active.stopped() => Ok(()),
                    res = active.serve(&conn, &cache, tx, rx, signature) => res,
                }
            });
        }
        tasks.abort_all();
        conn.close(0u32.into(), b"end");
        Ok(())
    }
}

impl Service {
    pub fn enabled(&self) -> bool {
        self.0.enabled.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn has_live_mesh_member(&self, peer: EndpointId) -> bool {
        self.0
            .mesh_relay
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|g| g.has_member(peer))
    }

    pub fn admit_mesh(
        &self,
        peer: EndpointId,
        run: Id,
        sig: &[u8; 64],
    ) -> Option<Arc<MeshRelayGrant>> {
        let mut guard = self.0.mesh_relay.lock().unwrap();
        let live = guard.as_ref().filter(|g| g.live()).cloned();
        if live.is_none() {
            *guard = None;
            return None;
        }
        live.filter(|g| g.accepts(peer, run, sig))
    }

    pub fn mesh_grant(&self, run: Id) -> Option<MeshGrantInfo> {
        let guard = self.0.mesh_grant.lock().unwrap();
        guard
            .as_ref()
            .filter(|g| g.run == run && Instant::now() < g.expires)
            .cloned()
    }

    pub fn clear_mesh_grant(&self, run: Option<Id>) {
        {
            let mut actives = self.0.actives.lock().unwrap();
            match run {
                None => {
                    for a in actives.drain(..) {
                        a.fence.cancel.cancel();
                        a.fence.mesh_cancel.cancel();
                    }
                }
                Some(target) => {
                    actives.retain(|a| {
                        if a.grant.run == target {
                            a.fence.cancel.cancel();
                            a.fence.mesh_cancel.cancel();
                            false
                        } else {
                            a.live()
                        }
                    });
                }
            }
        }
        {
            let mut stage = self.0.run_stage.lock().unwrap();
            if run.is_none() || stage.as_ref().is_some_and(|s| Some(s.run) == run) {
                *stage = None;
            }
        }
        {
            let mut pending = self.0.pending_upgrade.lock().unwrap();
            if run.is_none() || pending.as_ref().is_some_and(|(_, r, _)| Some(*r) == run) {
                *pending = None;
            }
        }
        {
            let mut slice_pending = self.0.pending_slice_grants.lock().unwrap();
            if let Some(target) = run {
                slice_pending.retain(|(_, r, _)| *r != target);
            } else {
                slice_pending.clear();
            }
        }
        {
            let mut guard = self.0.mesh_grant.lock().unwrap();
            if run.is_none() || guard.as_ref().is_some_and(|g| Some(g.run) == run) {
                *guard = None;
            }
        }
        {
            let mut guard = self.0.mesh_relay.lock().unwrap();
            if (run.is_none() || guard.as_ref().is_some_and(|g| Some(g.run) == run))
                && let Some(old) = guard.take()
            {
                old.fence.mesh_cancel.cancel();
            }
        }
    }

    pub fn register(
        &self,
        router: RouterBuilder,
        endpoint: Endpoint,
        net: Network,
        cache: Arc<Store>,
    ) -> RouterBuilder {
        *self.0.local_id.lock().unwrap() = Some(endpoint.id());
        self.0
            .enabled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        router
            .accept(
                ALPN,
                Handler {
                    service: self.clone(),
                    cache,
                    slots: Semaphore::new(ba_protocol::farm::MAX_PEERS),
                    serve_streams: Arc::new(Semaphore::new(
                        ba_protocol::farm::MAX_PEERS * MAX_PEER_STREAMS,
                    )),
                    handshakes: Semaphore::new(ba_protocol::farm::MAX_PEERS * 2),
                    pending: Semaphore::new(ba_protocol::farm::MAX_PEERS),
                },
            )
            .accept(
                crate::mesh::MESH_ALPN,
                MeshRelayHandler {
                    service: self.clone(),
                    endpoint,
                    net,
                    slots: Semaphore::new(ba_protocol::farm::MAX_PEERS),
                    handshakes: Semaphore::new(ba_protocol::farm::MAX_PEERS * 2),
                    handshaking_peers: Default::default(),
                    active_peers: Default::default(),
                },
            )
    }

    /// Record the current run's verified manifest chunks on this worker so any
    /// dynamic Message::Swarm upgrade arriving mid-stage or during rendering
    /// can verify the grant and immediately expose all already-cached leaves.
    pub fn begin_run_stage(
        &self,
        local: EndpointId,
        home_addr: EndpointAddr,
        run: Id,
        chunks: &[Chunk],
    ) {
        {
            let mut stage = self.0.run_stage.lock().unwrap();
            let same_run = stage.as_ref().is_some_and(|s| s.run == run);
            if !same_run {
                *stage = Some(RunStage {
                    run,
                    local,
                    home_addr,
                    chunks: chunks.to_vec(),
                    ready: BTreeMap::new(),
                });
            }
        }
        let pending = {
            let mut guard = self.0.pending_upgrade.lock().unwrap();
            if guard.as_ref().is_some_and(|(_, r, _)| *r == run) {
                guard.take()
            } else {
                None
            }
        };
        if let Some((ctx, pending_run, grant)) = pending {
            let _ = self.upgrade_from_link(ctx, pending_run, &grant);
        }
    }

    /// Publish one verified, locally seedable chunk to the active run stage and
    /// every installed Active swarm authority for run.
    pub fn publish_chunk(&self, run: Id, chunk: Chunk) {
        {
            let mut stage = self.0.run_stage.lock().unwrap();
            if let Some(s) = stage.as_mut().filter(|s| s.run == run) {
                s.ready.insert(chunk.blake3, chunk);
            }
        }
        let actives = self.0.actives.lock().unwrap();
        for active in actives.iter() {
            if active.grant.run == run && active.primary.contains_key(&chunk.blake3) {
                active.ready.lock().unwrap().insert(chunk.blake3, chunk);
                active.published.notify_waiters();
            }
        }
    }

    /// Record a locally produced, CAS-pinned chunk set (full scene, base, or
    /// per-frame delta slice) so this seeder pod can verify and serve a
    /// Home-signed `SwarmGrant` for it immediately upon arrival.
    pub fn register_known_leaves(&self, chunks: &[Chunk]) {
        let len = chunks.len() as u32;
        let Ok(leaves) = allowed(chunks, (len, len, len)) else {
            return;
        };
        if leaves.is_empty() {
            return;
        }
        let Ok(digest) = commitment(&leaves) else {
            return;
        };
        let mut known = self.0.known_leaves.lock().unwrap();
        if known.len() >= 4096 && !known.contains_key(&digest) {
            // Bounded cap; drop oldest key if saturated across many warm edits.
            if let Some(first) = known.keys().next().copied() {
                known.remove(&first);
            }
        }
        known.insert(digest, leaves);
    }

    /// Peek a `SwarmGrant`'s `allowed_hashes` commitment without trusting it
    /// (full Ed25519 signature verification runs inside `install_active`).
    fn peek_allowed_hashes(grant: &[u8]) -> Option<Hash> {
        let (_sel, bytes) = postcard::take_from_bytes::<Selection>(grant).ok()?;
        let split = bytes.len().checked_sub(64)?;
        let (message, _) = bytes.split_at(split);
        let parsed: SwarmGrant = postcard::from_bytes(message.strip_prefix(DOMAIN)?).ok()?;
        Some(parsed.allowed_hashes)
    }

    /// Claim and verify a pending per-slice `Message::Swarm` grant whose
    /// `allowed_hashes` matches `chunks` (for remote delta `SimSlice` staging).
    pub fn take_slice_session(
        &self,
        local: EndpointId,
        home_addr: EndpointAddr,
        run: Id,
        chunks: &[Chunk],
    ) -> Option<Session> {
        let len = chunks.len() as u32;
        let leaves = allowed(chunks, (len, len, len)).ok()?;
        let expected_hash = commitment(&leaves).ok()?;
        let matched = {
            let mut q = self.0.pending_slice_grants.lock().unwrap();
            let pos = q
                .iter()
                .rposition(|(_, r, g)| *r == run && Self::peek_allowed_hashes(g) == Some(expected_hash))?;
            q.remove(pos)?
        };
        let (ctx, _, grant) = matched;
        let active = self
            .install_active(
                &ctx.conn,
                ctx.epoch,
                ctx.fence,
                local,
                home_addr,
                run,
                &grant,
                chunks,
                BTreeMap::new(),
            )
            .ok()?;
        Some(Session {
            active,
            links: Default::default(),
            routes: Default::default(),
            state: Mutex::new(SessionState {
                failed: Default::default(),
            }),
        })
    }

    /// Handle a dynamic Message::Swarm upgrade pushed over the control stream
    /// after Offer (either while staging or while rendering frames).
    pub fn upgrade_from_link(&self, ctx: LinkSwarmCtx, run: Id, grant: &[u8]) -> Result<()> {
        let stage_snapshot = {
            let stage = self.0.run_stage.lock().unwrap();
            stage
                .as_ref()
                .filter(|s| s.run == run)
                .map(|s| (s.local, s.home_addr.clone(), s.chunks.clone(), s.ready.clone()))
        };
        // First check if this grant matches a locally produced, CAS-pinned
        // chunk set (base or per-frame delta slice on the seeder pod).
        if let Some(hash) = Self::peek_allowed_hashes(grant)
            && let Some(known) = self.0.known_leaves.lock().unwrap().get(&hash).cloned()
        {
            let (local, home_addr) = stage_snapshot
                .as_ref()
                .map(|(l, h, _, _)| (*l, h.clone()))
                .unwrap_or_else(|| {
                    let local_id = (*self.0.local_id.lock().unwrap()).or_else(|| {
                        self.0.actives.lock().unwrap().last().map(|a| a.local)
                    });
                    (
                        local_id.unwrap_or_else(|| ctx.conn.remote_id()),
                        EndpointAddr::new(ctx.conn.remote_id()),
                    )
                });
            let ready: BTreeMap<Hash, Chunk> = known.iter().map(|c| (c.blake3, *c)).collect();
            if self
                .install_active(
                    &ctx.conn,
                    ctx.epoch,
                    ctx.fence.clone(),
                    local,
                    home_addr,
                    run,
                    grant,
                    &known,
                    ready,
                )
                .is_ok()
            {
                return Ok(());
            }
        }
        let Some((local, home_addr, chunks, ready)) = stage_snapshot else {
            // Manifest descriptor is still in flight; stash until begin_run_stage().
            *self.0.pending_upgrade.lock().unwrap() = Some((ctx, run, grant.to_vec()));
            return Ok(());
        };
        if self
            .install_active(
                &ctx.conn,
                ctx.epoch,
                ctx.fence.clone(),
                local,
                home_addr,
                run,
                grant,
                &chunks,
                ready,
            )
            .is_err()
        {
            // Likely a per-slice SwarmGrant arriving just ahead of Message::SimSlice.
            let mut q = self.0.pending_slice_grants.lock().unwrap();
            while q.len() >= 64 {
                q.pop_front();
            }
            q.push_back((ctx, run, grant.to_vec()));
        }
        Ok(())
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
        chunks: &[Chunk],
        initial_ready: BTreeMap<Hash, Chunk>,
    ) -> Result<Arc<Active>> {
        let (selection, bytes) = postcard::take_from_bytes(grant)?;
        let leaves = allowed(chunks, selection)?;
        let owner = Owner::new(*local.as_bytes(), epoch);
        let (grant, signature) = SwarmGrant::verify(bytes, conn.remote_id(), run, owner, &leaves)?;
        let primary = grant.primaries(&leaves);
        let ttl = Duration::from_secs(TTL);
        fence.install(ttl);
        let mesh_deadline = Instant::now() + ttl;
        let mesh_info = MeshGrantInfo {
            run,
            signature,
            peers: grant
                .peers
                .iter()
                .filter(|(a, _)| a.id != local)
                .map(|(a, _)| a.clone())
                .collect(),
            home: conn.remote_id(),
            expires: mesh_deadline,
        };
        let relay_grant = Arc::new(MeshRelayGrant {
            local,
            run,
            signature,
            peers: grant.peers.iter().map(|(a, _)| a.id).collect(),
            home: conn.clone(),
            home_addr,
            fence: fence.clone(),
            deadline: mesh_deadline,
        });
        let filtered_ready: BTreeMap<Hash, Chunk> = initial_ready
            .into_iter()
            .filter(|(hash, _)| primary.contains_key(hash))
            .collect();
        let active = Arc::new(Active {
            local,
            deadline: mesh_deadline,
            grant,
            signature,
            home: conn.clone(),
            fence,
            ready: Mutex::new(filtered_ready),
            published: Notify::new(),
            primary,
        });
        ensure!(active.live(), "revoked");
        {
            let mut actives = self.0.actives.lock().unwrap();
            actives.retain(|a| a.grant.run == run && a.live() && a.signature != signature);
            while actives.len() >= 256 {
                actives.remove(0);
            }
            actives.push(active.clone());
        }
        *self.0.mesh_relay.lock().unwrap() = Some(relay_grant);
        *self.0.mesh_grant.lock().unwrap() = Some(mesh_info);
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
        let initial_ready = self
            .0
            .run_stage
            .lock()
            .unwrap()
            .as_ref()
            .filter(|s| s.run == run)
            .map(|s| s.ready.clone())
            .unwrap_or_default();
        let fence = link.fence(run)?;
        let active = self.install_active(
            &link.conn,
            link.epoch,
            fence,
            local,
            home_addr,
            run,
            grant,
            chunks,
            initial_ready,
        )?;
        Ok(Session {
            active,
            links: Default::default(),
            routes: Default::default(),
            state: Mutex::new(SessionState {
                failed: Default::default(),
            }),
        })
    }

    /// Return a Session backed by the newest live Active grant installed
    /// for run (for example via a dynamic Message::Swarm upgrade received
    /// while Need(Manifest) or remote staging was already in flight).
    pub fn session_for_run(&self, run: Id) -> Option<Session> {
        let active = {
            let mut actives = self.0.actives.lock().unwrap();
            actives.retain(|a| a.live());
            actives.iter().rev().find(|a| a.grant.run == run).cloned()?
        };
        Some(Session {
            active,
            links: Default::default(),
            routes: Default::default(),
            state: Mutex::new(SessionState {
                failed: Default::default(),
            }),
        })
    }

    /// Signature of the newest live Active grant installed for run.
    pub fn latest_signature(&self, run: Id) -> Option<[u8; 64]> {
        let actives = self.0.actives.lock().unwrap();
        actives
            .iter()
            .rev()
            .find(|a| a.grant.run == run && a.live())
            .map(|a| a.signature)
    }

    /// Notification triggered whenever a new Active swarm grant is installed.
    pub fn installed_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.0.installed.notified()
    }
}

#[derive(Clone, Copy, Debug)]
struct PeerFailure {
    count: u8,
    last_conn_id: Option<usize>,
    /// `None` = permanently quarantined for this grant (corrupt Bao proof).
    /// `Some(until)` = transiently cooled down until `until`, after which a
    /// fresh probe dial is permitted.
    retry_at: Option<Instant>,
}

impl PeerFailure {
    fn is_quarantined(&self, now: Instant) -> bool {
        match self.retry_at {
            None => true,
            Some(until) => now < until,
        }
    }

    fn cooldown(count: u8) -> Duration {
        let shift = u32::from(count.saturating_sub(1)).min(4);
        QUARANTINE_BASE
            .saturating_mul(1u32 << shift)
            .min(QUARANTINE_MAX)
    }
}

struct SessionState {
    /// Independent per-peer failure tracking so one dropped connection only
    /// counts once across concurrent streams, and transient failures on some
    /// peers never permanently poison healthy peers or a long-running swarm.
    failed: BTreeMap<EndpointId, PeerFailure>,
}

enum PullError {
    Quarantined,
    Other(anyhow::Error),
}

impl<E: Into<anyhow::Error>> From<E> for PullError {
    fn from(err: E) -> Self {
        Self::Other(err.into())
    }
}

struct Route {
    slots: Semaphore,
    dial: tokio::sync::Mutex<()>,
    /// Fired whenever any stream from this peer delivers a verified leaf,
    /// resetting the idle watchdog for sibling streams queued behind it on a
    /// slow Home-to-primary uplink.
    progress: Notify,
}

pub(crate) struct Session {
    active: Arc<Active>,
    links: Mutex<BTreeMap<EndpointId, Connection>>,
    routes: Mutex<BTreeMap<EndpointId, Arc<Route>>>,
    state: Mutex<SessionState>,
}

impl Drop for Session {
    fn drop(&mut self) {
        // Run-scoped seeding remains live in Service across offer releases
        // until RevokeSwarm, Cancel, or Home disconnect cancels fence.
    }
}

/// One cancellable probe: revocation preempts even a ready response.
/// The timeout also covers a peer stalled before its first byte.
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

/// Progress-aware primary probe: resets the `idle` watchdog whenever `progress`
/// fires (another concurrent leaf from the same primary completed), while still
/// timing out cleanly if the primary goes completely silent for `idle`.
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
            _ = tick => {
                deadline = Instant::now() + idle;
            }
            _ = tokio::time::sleep_until(deadline) => return Ok(Err(())),
        }
    }
}

impl Session {
    pub fn signature(&self) -> [u8; 64] {
        self.active.signature
    }

    pub fn publish(&self, chunk: Chunk) {
        if self.active.primary.contains_key(&chunk.blake3) {
            self.active
                .ready
                .lock()
                .unwrap()
                .insert(chunk.blake3, chunk);
            self.active.published.notify_waiters();
        }
    }
    pub fn primary(&self, chunk: &Chunk) -> bool {
        self.active
            .primary
            .get(&chunk.blake3)
            .is_none_or(|&i| self.active.grant.peers[i].0.id == self.active.local)
    }
    pub fn primary_peer(&self, chunk: &Chunk) -> Option<EndpointId> {
        let idx = *self.active.primary.get(&chunk.blake3)?;
        Some(self.active.grant.peers[idx].0.id)
    }
    /// Remaining cooldown before `chunk`'s primary peer may be probed again,
    /// or `None` if the grant is dead or the peer is permanently quarantined
    /// (corrupt Bao proof).
    pub(crate) fn can_retry_peer(&self, chunk: &Chunk) -> Option<Duration> {
        if !self.active.live() {
            return None;
        }
        let peer = self.primary_peer(chunk)?;
        if peer == self.active.local {
            return None;
        }
        let now = Instant::now();
        let state = self.state.lock().unwrap();
        match state.failed.get(&peer) {
            None => Some(Duration::ZERO),
            Some(f) => f.retry_at.map(|until| until.saturating_duration_since(now)),
        }
    }
    /// True when `chunk`'s primary peer has no recorded failure in this session.
    pub(crate) fn is_peer_healthy(&self, chunk: &Chunk) -> bool {
        if !self.active.live() {
            return false;
        }
        let Some(peer) = self.primary_peer(chunk) else {
            return false;
        };
        peer != self.active.local && !self.state.lock().unwrap().failed.contains_key(&peer)
    }
    /// Consecutive failure count recorded for `chunk`'s primary peer.
    pub(crate) fn peer_failure_count(&self, chunk: &Chunk) -> u8 {
        let Some(peer) = self.primary_peer(chunk) else {
            return 0;
        };
        self.state
            .lock()
            .unwrap()
            .failed
            .get(&peer)
            .map_or(0, |f| f.count)
    }
    pub async fn fetch(
        &self,
        ep: &Endpoint,
        net: Network,
        chunk: Chunk,
    ) -> Result<(Vec<u8>, Hash, u32), SeedFailure> {
        let idx = *self
            .active
            .primary
            .get(&chunk.blake3)
            .ok_or(SeedFailure::Grant)?;
        let reason = match self.pull(ep, net, chunk, idx, true).await {
            Ok(bytes) => return Ok(bytes),
            Err(reason) => reason,
        };
        // A secondary never waits for a primary. Probe once, then return
        // the primary failure for a credited, non-recursive Home retry.
        let other = {
            let now = Instant::now();
            let state = self.state.lock().unwrap();
            let links = self.links.lock().unwrap();
            self.active
                .grant
                .peers
                .iter()
                .enumerate()
                .filter(|(i, (a, _))| {
                    *i != idx
                        && a.id != self.active.local
                        && !state
                            .failed
                            .get(&a.id)
                            .is_some_and(|f| f.is_quarantined(now))
                })
                .min_by_key(|(_, (a, _))| !links.contains_key(&a.id))
                .map(|(i, _)| i)
                .ok_or(reason)?
        };
        self.pull(ep, net, chunk, other, false)
            .await
            .map_err(|_| reason)
    }

    async fn pull(
        &self,
        ep: &Endpoint,
        net: Network,
        chunk: Chunk,
        idx: usize,
        primary: bool,
    ) -> Result<(Vec<u8>, Hash, u32), SeedFailure> {
        let mut addr = self.active.grant.peers[idx].0.clone();
        let peer = addr.id;
        if peer == self.active.local || !self.active.live() {
            return Err(SeedFailure::Revoked);
        }
        // Bound client concurrency per peer to MAX_PEER_STREAMS BEFORE starting
        // the FETCH timer so queued streams don't time out waiting on per_conn.
        // Coalesce concurrent dials to one primary, not the entire swarm:
        // an unreachable peer must not serialize other stripes behind it.
        let route = {
            self.routes
                .lock()
                .unwrap()
                .entry(peer)
                .or_insert_with(|| {
                    Arc::new(Route {
                        slots: Semaphore::new(MAX_PEER_STREAMS),
                        dial: Default::default(),
                        progress: Notify::new(),
                    })
                })
                .clone()
        };
        let _peer_permit = tokio::select! {
            biased;
            _ = self.active.stopped() => return Err(SeedFailure::Revoked),
            p = route.slots.acquire() => p.map_err(|_| SeedFailure::Revoked)?,
        };
        if !self.active.live() {
            return Err(SeedFailure::Revoked);
        }
        {
            let now = Instant::now();
            let state = self.state.lock().unwrap();
            if state
                .failed
                .get(&peer)
                .is_some_and(|f| f.is_quarantined(now))
            {
                return Err(SeedFailure::Quarantined);
            }
        }
        addr.addrs.retain(|a| net.permitted(a));
        if addr.is_empty() && !net.mdns {
            let now = Instant::now();
            let mut state = self.state.lock().unwrap();
            let entry = state.failed.entry(peer).or_insert(PeerFailure {
                count: 0,
                last_conn_id: None,
                retry_at: Some(now),
            });
            entry.count = entry.count.saturating_add(1);
            entry.retry_at = Some(now + QUARANTINE_MAX);
            return Err(SeedFailure::Unreachable);
        }
        let dial_budget = if net.relay {
            DIAL_RELAY
        } else {
            crate::link::HELLO
        };
        let used_conn_id: Arc<Mutex<Option<usize>>> = Default::default();
        let conn_tracker = used_conn_id.clone();
        let attempt = async {
            let existing = self
                .links
                .lock()
                .unwrap()
                .get(&peer)
                .filter(|c| c.close_reason().is_none())
                .cloned();
            let conn = if let Some(c) = existing {
                c
            } else {
                let _dial = route.dial.lock().await;
                let recheck = self
                    .links
                    .lock()
                    .unwrap()
                    .get(&peer)
                    .filter(|c| c.close_reason().is_none())
                    .cloned();
                if let Some(c) = recheck {
                    c
                } else {
                    let now = Instant::now();
                    if self
                        .state
                        .lock()
                        .unwrap()
                        .failed
                        .get(&peer)
                        .is_some_and(|f| f.is_quarantined(now))
                    {
                        return Err(PullError::Quarantined);
                    }
                    #[cfg(feature = "test-hooks")]
                    if crate::endpoint::is_direct_blocked(ep.id(), peer) {
                        return Err(PullError::Other(anyhow::anyhow!("direct link partitioned")));
                    }
                    let c = timeout(dial_budget, ep.connect(addr, ALPN)).await??;
                    if c.remote_id() != peer || c.alpn() != ALPN {
                        return Err(PullError::Other(anyhow::anyhow!("wrong seeder")));
                    }
                    self.links.lock().unwrap().insert(peer, c.clone());
                    c
                }
            };
            *conn_tracker.lock().unwrap() = Some(conn.stable_id());
            let bytes = receive(&conn, self.active.signature, chunk).await?;
            Ok::<_, PullError>((bytes, conn))
        };
        let budget = if primary {
            FETCH
        } else if net.relay {
            // A cold backup may need a dial, hole punching, a credit RTT
            // and a full 4 MiB body.
            dial_budget + PUNCH + Duration::from_secs(4)
        } else {
            PUNCH
        };
        let result: std::result::Result<
            std::result::Result<(Vec<u8>, Connection), PullError>,
            (),
        > = if primary {
            probe_with_progress(self.active.stopped(), &route.progress, budget, attempt).await?
        } else {
            probe(self.active.stopped(), budget, attempt)
                .await?
                .map_err(|_| ())
        };
        match result {
            Ok(Ok((bytes, conn))) => {
                self.state.lock().unwrap().failed.remove(&peer);
                route.progress.notify_waiters();
                let rtt = crate::endpoint::path(&conn).1.unwrap_or_default();
                Ok((
                    bytes,
                    *peer.as_bytes(),
                    rtt.as_micros().min(u32::MAX as u128) as u32,
                ))
            }
            Ok(Err(PullError::Quarantined)) => Err(SeedFailure::Quarantined),
            Ok(Err(PullError::Other(e))) if !primary && e.is::<fsm::AtBlobHeaderNextError>() => {
                Err(SeedFailure::Transfer)
            }
            failure => {
                let failed_id = *used_conn_id.lock().unwrap();
                let now = Instant::now();
                // A speculative deadline is not evidence that this peer
                // cannot serve its primary stripe. Keep the link and do
                // not quarantine the peer or abort concurrent primaries.
                if !primary && failure.is_err() {
                    return Err(SeedFailure::Timeout);
                }
                let is_decode = matches!(
                    failure,
                    Ok(Err(PullError::Other(ref e))) if e.is::<fsm::DecodeError>()
                );
                let mut state = self.state.lock().unwrap();
                let entry = state.failed.entry(peer).or_insert(PeerFailure {
                    count: 0,
                    last_conn_id: None,
                    retry_at: Some(now),
                });
                if is_decode {
                    // Corrupt Bao proof: permanently quarantine for this grant.
                    entry.count = entry.count.saturating_add(1).max(2);
                    entry.last_conn_id = failed_id;
                    entry.retry_at = None;
                } else if entry.retry_at.is_some()
                    && (failed_id.is_none() || entry.last_conn_id != failed_id)
                {
                    entry.count = entry.count.saturating_add(1);
                    entry.last_conn_id = failed_id;
                    if entry.count == 1 && failed_id.is_some() && failure.is_ok() {
                        // First transient drop of an established connection
                        // gets one immediate redial on a later leaf.
                        entry.retry_at = Some(now);
                    } else {
                        entry.retry_at = Some(now + PeerFailure::cooldown(entry.count));
                    }
                }
                // ABA-safe eviction: only remove `peer` if it still points to
                // the exact connection that failed.
                let mut links = self.links.lock().unwrap();
                if let Some(cid) = failed_id {
                    if links.get(&peer).is_some_and(|c| c.stable_id() == cid) {
                        links.remove(&peer);
                    }
                } else {
                    links.remove(&peer);
                }
                Err(match failure {
                    Err(_) => SeedFailure::Timeout,
                    _ if is_decode => SeedFailure::Verification,
                    _ if failed_id.is_none() => SeedFailure::Unreachable,
                    _ => SeedFailure::Transfer,
                })
            }
        }
    }
}

async fn receive(conn: &Connection, signature: [u8; 64], chunk: Chunk) -> Result<Vec<u8>> {
    let (mut tx, rx) = conn.open_bi().await?;
    tx.write_all(&signature).await?;
    tx.write_all(&chunk.blake3).await?;
    let request = GetRequest::blob(iroh_blobs::Hash::from(chunk.blake3));
    let get = fsm::AtConnected::new(Instant::now(), rx, tx, request, Default::default());
    let fsm::ConnectedNext::StartRoot(root) = get.next().await? else {
        anyhow::bail!("no blob")
    };
    let (content, size) = root.next().next().await?;
    ensure!(size == u64::from(chunk.len), "wrong peer length");
    // Bao verifies every parent and block before returning it. Only then
    // can the dual-digest checked leaf enter the CAS or private spool.
    let (_, bytes) = content.concatenate_into_vec().await?;
    chunk.check(&bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let manifest = || SeedManifest {
            chunks: &leaves,
            shared: None,
            producer: None,
        };
        assert!(
            plan.issue([1; 16], workers[32], manifest(), &key)?
                .is_none()
        );
        let signed = plan.issue([1; 16], workers[0], manifest(), &key)?.unwrap();
        let (_, bytes) = postcard::take_from_bytes::<Selection>(&signed)?;
        SwarmGrant::verify(bytes, key.public(), [1; 16], workers[31], &leaves)?;
        let scope = Arc::get_mut(&mut plan.scope).unwrap();
        let from = scope.members[1];
        let traffic = crate::transfer::Traffic::default();
        scope.members.push(workers[32].peer);
        for (index, allowed) in [(31, true), (32, false), (0, true), (31, false)] {
            assert_eq!(
                scope.charge(from, scope.members[index], leaves[0].blake3, &traffic),
                allowed
            );
        }
        Ok(())
    }

    #[test]
    fn signature_binds_run_generation_roster_and_exact_leaf_set() -> Result<()> {
        let home = SecretKey::generate();
        let member = SecretKey::generate().public();
        let other = SecretKey::generate().public();
        let stranger = SecretKey::generate().public();
        let owner = Owner::new(*member.as_bytes(), 7);
        let leaves = [Chunk::new(b"master"), Chunk::new(b"linked")];
        let mut grant = SwarmGrant {
            run: [5; 16],
            issued: crate::invite::now_unix(),
            peers: vec![(member.into(), 7), (other.into(), 8)],
            allowed_hashes: commitment(&leaves)?,
            producer: Some(member),
        };
        let signed = grant.sign(&home)?;
        let check = |bytes: &[u8], run, local, allow: &[Chunk]| {
            SwarmGrant::verify(bytes, home.public(), run, local, allow)
        };
        check(&signed, grant.run, owner, &leaves)?;
        assert!(check(&signed, [4; 16], owner, &leaves).is_err());
        assert!(
            check(
                &signed,
                grant.run,
                Owner::new(*member.as_bytes(), 8),
                &leaves
            )
            .is_err()
        );
        assert!(
            check(
                &signed,
                grant.run,
                Owner::new(*stranger.as_bytes(), 7),
                &leaves
            )
            .is_err()
        );
        assert!(check(&signed, grant.run, owner, &leaves[..1]).is_err());
        assert!(
            check(
                &grant.sign(&SecretKey::generate())?,
                grant.run,
                owner,
                &leaves
            )
            .is_err()
        );
        let mut tampered = signed.clone();
        tampered[DOMAIN.len()] ^= 1;
        assert!(check(&tampered, grant.run, owner, &leaves).is_err());
        // `issued` remains covered by the signature (tampering fails), while a
        // genuinely Home-signed grant with a different wall-clock `issued`
        // verifies without comparing against the worker's local clock.
        let mut tampered_issued = signed;
        tampered_issued[DOMAIN.len() + 16] ^= 1;
        assert!(check(&tampered_issued, grant.run, owner, &leaves).is_err());
        grant.issued = grant.issued.saturating_sub(TTL);
        check(&grant.sign(&home)?, grant.run, owner, &leaves)?;
        Ok(())
    }

    #[tokio::test]
    async fn capability_cannot_probe_another_cached_hash_or_survive_revoke() -> Result<()> {
        let (a, b, client, server) = crate::channels::loopback().await?;
        let dir = tempfile::tempdir()?;
        let cache = Store::open(dir.path()).await?;
        let (public, private) = (Chunk::new(b"this job"), Chunk::new(b"other job"));
        cache.put(&public, b"this job").await?;
        cache.put(&private, b"other job").await?;
        let grant = SwarmGrant {
            run: [3; 16],
            issued: crate::invite::now_unix(),
            peers: vec![(a.addr(), 1), (b.addr(), 2)],
            allowed_hashes: commitment(&[public])?,
            producer: None,
        };
        let signature = grant.sign(&SecretKey::generate())?;
        let signature: [u8; 64] = signature[signature.len() - 64..].try_into()?;
        let active = Active {
            local: b.id(),
            grant,
            signature,
            home: server.clone(),
            deadline: Instant::now() + FETCH,
            fence: {
                let fence = crate::link::Fence::default();
                fence.install(FETCH);
                fence
            },
            ready: Default::default(),
            published: Notify::new(),
            primary: BTreeMap::from([(public.blake3, 0)]),
        };
        // The requested hash is allowed and exists on disk, but a
        // secondary cannot wait on a peer or read until local publication.
        let (sent, miss) = timeout(Duration::from_secs(1), async {
            tokio::join!(
                async {
                    let (tx, rx, sig) = request(&server).await?;
                    active.serve(&server, &cache, tx, rx, sig).await
                },
                receive(&client, signature, public)
            )
        })
        .await?;
        sent?;
        assert!(miss.unwrap_err().is::<fsm::AtBlobHeaderNextError>());
        active.ready.lock().unwrap().insert(public.blake3, public);
        assert!(active.permits(client.remote_id()));
        assert!(!active.permits(SecretKey::generate().public()));
        for (token, chunk, ok) in [
            (signature, public, true),
            (signature, private, false),
            ([0; 64], public, false),
            (signature, public, false),
        ] {
            if !ok && chunk == public && token == signature {
                active.fence.cancel.cancel();
                assert!(!active.permits(client.remote_id()));
            }
            let send = async {
                let (tx, rx, signature) = request(&server).await?;
                active.serve(&server, &cache, tx, rx, signature).await
            };
            let (sent, received) = timeout(FETCH, async {
                tokio::join!(send, receive(&client, token, chunk))
            })
            .await?;
            assert_eq!(sent.is_ok(), ok);
            assert_eq!(received.is_ok(), ok);
        }
        cache.close().await
    }

    #[tokio::test]
    async fn pending_grant_does_not_occupy_a_seed_slot_or_pin_the_previous_offer() -> Result<()> {
        let (a, b, _client, home) = crate::channels::loopback().await?;
        let dir = tempfile::tempdir()?;
        let handler = Handler {
            cache: Arc::new(Store::open(dir.path()).await?),
            service: Service::default(),
            handshakes: Semaphore::new(1),
            pending: Semaphore::new(1),
            slots: Semaphore::new(1),
            serve_streams: Arc::new(Semaphore::new(MAX_PEER_STREAMS)),
        };
        let registry = &handler.service.0;
        let install = |n| {
            let active = Arc::new(Active {
                local: b.id(),
                grant: SwarmGrant {
                    run: [n; 16],
                    issued: crate::invite::now_unix(),
                    peers: vec![(a.addr(), 1), (b.addr(), 2)],
                    allowed_hashes: [0; 32],
                    producer: None,
                },
                home: home.clone(),
                deadline: Instant::now() + FETCH,
                fence: {
                    let fence = crate::link::Fence::default();
                    fence.install(FETCH);
                    fence
                },
                signature: [n; 64],
                ready: Default::default(),
                published: Notify::new(),
                primary: BTreeMap::new(),
            });
            registry.actives.lock().unwrap().push(active.clone());
            registry.installed.notify_waiters();
            active
        };
        let old = install(1);
        let pending = handler.admit(a.id(), &[2; 64]);
        tokio::pin!(pending);
        assert!(
            futures_lite::future::poll_once(&mut pending)
                .await
                .is_none()
        );
        assert_eq!(handler.slots.available_permits(), 1);
        assert_eq!(handler.handshakes.available_permits(), 1);
        assert!(
            handler
                .admit(SecretKey::generate().public(), &[1; 64])
                .await
                .is_none()
        );
        assert!(Arc::ptr_eq(
            &old,
            &handler.admit(a.id(), &[1; 64]).await.unwrap()
        ));
        let new = install(2);
        assert!(Arc::ptr_eq(&new, &pending.await.unwrap()));
        handler.cache.close().await
    }

    #[tokio::test]
    async fn finishing_a_seed_does_not_cancel_the_next_fragmented_request() -> Result<()> {
        let (a, b, client, server) = crate::channels::loopback().await?;
        let dir = tempfile::tempdir()?;
        let cache = Arc::new(Store::open(dir.path()).await?);
        let leaf = Chunk::new(b"pipeline");
        cache.put(&leaf, b"pipeline").await?;
        let service = Service::default();
        let handler = Handler {
            cache: cache.clone(),
            service: service.clone(),
            handshakes: Semaphore::new(1),
            pending: Semaphore::new(1),
            slots: Semaphore::new(1),
            serve_streams: Arc::new(Semaphore::new(MAX_PEER_STREAMS)),
        };
        let fence = crate::link::Fence::default();
        fence.install(FETCH);
        let active = Arc::new(Active {
            local: b.id(),
            grant: SwarmGrant {
                run: [1; 16],
                issued: crate::invite::now_unix(),
                peers: vec![(a.addr(), 1), (b.addr(), 2)],
                allowed_hashes: commitment(&[leaf])?,
                producer: None,
            },
            home: server.clone(),
            deadline: Instant::now() + FETCH,
            fence,
            signature: [7; 64],
            ready: Default::default(),
            published: Notify::new(),
            primary: BTreeMap::from([(leaf.blake3, 1)]),
        });
        service.0.actives.lock().unwrap().push(active.clone());
        let serve = handler.accept(server);
        let fetch = async {
            let first = receive(&client, active.signature, leaf);
            tokio::pin!(first);
            while handler.serve_streams.available_permits() == MAX_PEER_STREAMS {
                tokio::select! {
                    res = &mut first => anyhow::bail!("early response: {res:?}"),
                    _ = tokio::task::yield_now() => {}
                }
            }
            let (mut tx, rx) = client.open_bi().await?;
            tx.write_all(&active.signature[..32]).await?;
            // Fragment the next header across completion of the first Bao stream.
            tokio::time::sleep(Duration::from_millis(30)).await;
            active.ready.lock().unwrap().insert(leaf.blake3, leaf);
            active.published.notify_waiters();
            assert_eq!(first.await?, b"pipeline");
            tx.write_all(&active.signature[32..]).await?;
            tx.write_all(&leaf.blake3).await?;
            let request = GetRequest::blob(iroh_blobs::Hash::from(leaf.blake3));
            let get = fsm::AtConnected::new(Instant::now(), rx, tx, request, Default::default());
            let fsm::ConnectedNext::StartRoot(root) = get.next().await? else {
                anyhow::bail!("missing second leaf")
            };
            let (content, _) = root.next().next().await?;
            let (_, data) = content.concatenate_into_vec().await?;
            leaf.check(&data)
        };
        tokio::select! {
            result = serve => anyhow::bail!("seeder stopped: {result:?}"),
            result = timeout(Duration::from_secs(5), fetch) => result??,
        }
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
        // Do not finish the stream. The receiver must reject the first
        // corrupted Bao group without waiting for the tail or the deadline.
        let corrupt = async {
            let (mut tx, mut rx) = server.accept_bi().await?;
            rx.read_to_end(256).await?;
            tx.write_all(&encoded[..32 << 10]).await?;
            Ok::<_, anyhow::Error>(tx)
        };
        let (_held, err) = timeout(FETCH, async {
            tokio::join!(corrupt, receive(&client, [1; 64], chunk))
        })
        .await?;
        let _held = _held?;
        assert!(err.unwrap_err().is::<fsm::DecodeError>());
        cache.close().await
    }

    #[test]
    fn active_run_ttl_covers_slow_uplinks_and_high_rtt_punch_scales() {
        const {
            assert!(TTL >= 600);
            assert!(PUNCH.as_secs() >= 5);
        }
    }

    #[tokio::test]
    async fn swarm_grant_is_clock_independent_for_p2p_seeding() -> Result<()> {
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let home_key = SecretKey::generate();
        let home_ep = net.bind(home_key.clone()).await?;
        home_ep.set_alpns(vec![crate::wire::ALPN.to_vec()]);
        let (a, b, a_to_b, b_from_a) = crate::channels::loopback().await?;
        let (b_to_home, _home_from_b) = tokio::try_join!(
            async {
                b.connect(home_ep.addr(), crate::wire::ALPN)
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

        let dir = tempfile::tempdir()?;
        let cache = Store::open(dir.path()).await?;
        let data = b"clock-independent-p2p-payload";
        let leaf = Chunk::new(data);
        cache.put(&leaf, data).await?;

        let service = Service::default();
        let base = crate::invite::now_unix();
        let run = [0x22; 16];
        let selection: Selection = (1, 1, 1);
        let ttl = Duration::from_secs(TTL);
        let owner_a = Owner::new(*a.id().as_bytes(), 1);

        // Home clock behind/ahead of worker by ±1 hour, ±1 day, and extreme bounds.
        for issued in [
            0,
            base.saturating_sub(86_400),
            base.saturating_sub(3_600),
            base.saturating_add(3_600),
            base.saturating_add(86_400),
            u64::MAX,
        ] {
            let grant = SwarmGrant {
                run,
                issued,
                peers: vec![(a.addr(), 1), (b.addr(), 2)],
                allowed_hashes: commitment(&[leaf])?,
                producer: Some(b.id()),
            };
            let signed = grant.sign(&home_key)?;
            let (verified_a, sig) =
                SwarmGrant::verify(&signed, home_key.public(), run, owner_a, &[leaf])?;
            assert_eq!(verified_a.producer, Some(b.id()));

            let mut payload = postcard::to_allocvec(&selection)?;
            payload.extend_from_slice(&signed);

            // Wrong epoch, wrong run, wrong signer, and already-revoked fence fail closed.
            assert!(
                service
                    .install_active(
                        &b_to_home,
                        99,
                        Fence::default(),
                        b.id(),
                        home_ep.addr(),
                        run,
                        &payload,
                        &[leaf],
                        BTreeMap::new(),
                    )
                    .is_err()
            );
            assert!(
                service
                    .install_active(
                        &b_to_home,
                        2,
                        Fence::default(),
                        b.id(),
                        home_ep.addr(),
                        [0x99; 16],
                        &payload,
                        &[leaf],
                        BTreeMap::new(),
                    )
                    .is_err()
            );
            let mut forged = postcard::to_allocvec(&selection)?;
            forged.extend_from_slice(&grant.sign(&SecretKey::generate())?);
            assert!(
                service
                    .install_active(
                        &b_to_home,
                        2,
                        Fence::default(),
                        b.id(),
                        home_ep.addr(),
                        run,
                        &forged,
                        &[leaf],
                        BTreeMap::new(),
                    )
                    .is_err()
            );
            let revoked = Fence::default();
            revoked.cancel.cancel();
            assert!(
                service
                    .install_active(
                        &b_to_home,
                        2,
                        revoked,
                        b.id(),
                        home_ep.addr(),
                        run,
                        &payload,
                        &[leaf],
                        BTreeMap::new(),
                    )
                    .is_err()
            );

            // Valid install measures TTL strictly from the worker's monotonic Instant.
            let fence = Fence::default();
            let before = Instant::now();
            let active = service.install_active(
                &b_to_home,
                2,
                fence.clone(),
                b.id(),
                home_ep.addr(),
                run,
                &payload,
                &[leaf],
                BTreeMap::from([(leaf.blake3, leaf)]),
            )?;
            let after = Instant::now();
            assert!(active.deadline >= before + ttl && active.deadline <= after + ttl);
            assert!(fence.deadline() >= before + ttl && fence.deadline() <= after + ttl);

            // Real P2P Bao-verified seeding succeeds regardless of wall-clock skew.
            let (sent, received) = timeout(Duration::from_secs(5), async {
                tokio::join!(
                    async {
                        let (tx, rx, peer_sig) = request(&b_from_a).await?;
                        active.serve(&b_from_a, &cache, tx, rx, peer_sig).await
                    },
                    receive(&a_to_b, sig, leaf)
                )
            })
            .await?;
            sent?;
            assert_eq!(received?, data);

            // Explicit revocation and monotonic fence expiry still fail closed.
            fence.cancel.cancel();
            assert!(!active.permits(a.id()));
            let (sent, received) = timeout(Duration::from_secs(5), async {
                tokio::join!(
                    async {
                        let (tx, rx, peer_sig) = request(&b_from_a).await?;
                        active.serve(&b_from_a, &cache, tx, rx, peer_sig).await
                    },
                    receive(&a_to_b, sig, leaf)
                )
            })
            .await?;
            assert!(sent.is_err());
            assert!(received.is_err());

            let expiring_fence = Fence::default();
            let expiring = service.install_active(
                &b_to_home,
                2,
                expiring_fence.clone(),
                b.id(),
                home_ep.addr(),
                run,
                &payload,
                &[leaf],
                BTreeMap::new(),
            )?;
            assert!(expiring.live());
            expiring_fence.install(Duration::ZERO);
            assert!(!expiring.live());
        }

        cache.close().await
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
        plan.join(owner_a, EndpointAddr::new(a).with_ip_addr("127.0.0.1:4001".parse()?));
        plan.join(owner_b, EndpointAddr::new(b).with_ip_addr("127.0.0.1:4002".parse()?));

        let g1 = plan
            .issue(
                run,
                owner_a,
                SeedManifest {
                    chunks: &leaves,
                    shared: None,
                    producer: None,
                },
                &home,
            )?
            .unwrap();
        let (_, bytes1) = postcard::take_from_bytes::<Selection>(&g1)?;
        let (v1, sig1) = SwarmGrant::verify(bytes1, home.public(), run, owner_a, &leaves)?;
        assert_eq!(v1.producer, None);

        // Switching producer from None -> Some(b) must re-sign even with same roster.
        let g2 = plan
            .issue(
                run,
                owner_a,
                SeedManifest {
                    chunks: &leaves,
                    shared: None,
                    producer: Some(b),
                },
                &home,
            )?
            .unwrap();
        let (_, bytes2) = postcard::take_from_bytes::<Selection>(&g2)?;
        let (v2, sig2) = SwarmGrant::verify(bytes2, home.public(), run, owner_a, &leaves)?;
        assert_eq!(v2.producer, Some(b));
        assert_ne!(sig1, sig2);

        // Refreshing a participant's route (e.g. adding a relay URL) must also re-sign.
        let relayed = EndpointAddr::new(b)
            .with_ip_addr("127.0.0.1:4002".parse()?)
            .with_relay_url("https://relay.example.invalid/".parse()?);
        plan.refresh_route(owner_b, relayed);
        assert!(plan.needs_upgrade_push);
        let g3 = plan
            .issue(
                run,
                owner_a,
                SeedManifest {
                    chunks: &leaves,
                    shared: None,
                    producer: Some(b),
                },
                &home,
            )?
            .unwrap();
        let (_, bytes3) = postcard::take_from_bytes::<Selection>(&g3)?;
        let (v3, sig3) = SwarmGrant::verify(bytes3, home.public(), run, owner_a, &leaves)?;
        assert_ne!(sig2, sig3);
        let b_addr = &v3.peers.iter().find(|(p, _)| p.id == b).unwrap().0;
        assert!(
            b_addr
                .addrs
                .iter()
                .any(|t| matches!(t, iroh::TransportAddr::Relay(_))),
            "refreshed grant must include relay URL"
        );
        Ok(())
    }
}
