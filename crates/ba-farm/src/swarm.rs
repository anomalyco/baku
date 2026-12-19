//! One ephemeral, home-installed authority per offer. This is deliberately
//! not BlobsProtocol: there is no hash oracle, collection or range API.
//! The issuer commits to a list of verified leaves, independent of source.
use crate::{
    Hash, Id,
    endpoint::Network,
    leases::Owner,
    link::{Link, Revoker},
    manifest::Chunk,
    store::Store,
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
    sync::{Arc, Mutex, Weak},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    sync::{Notify, Semaphore},
    time::{Instant, timeout},
};

const ALPN: &[u8] = b"baku/seed/1";
const DOMAIN: &[u8] = b"baku/swarm-grant/v1\0";
const TTL: u64 = 180;
const FETCH: Duration = Duration::from_secs(30);
type Selection = (u32, u32, u32);

fn now() -> Result<u64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}

#[derive(Serialize, Deserialize)]
struct SwarmGrant {
    run: Id,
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
        grant.remaining()?;
        Ok((grant, sig))
    }

    fn remaining(&self) -> Result<Duration> {
        let age = now()?.checked_sub(self.issued).context("future grant")?;
        ensure!(age < TTL, "expired grant");
        Ok(Duration::from_secs(TTL - age))
    }
}

/// No path, file mapping, or assumption that the issuer stores the bytes.
/// The same grant can describe a worker-produced set of verified leaves.
pub(crate) struct SeedManifest<'a> {
    pub chunks: &'a [Chunk],
    pub shared: Option<Selection>,
    pub producer: Option<EndpointId>,
}

/// Assemble one cohort of actual concurrent offers, not the trust roster.
#[derive(Default)]
pub(crate) struct Plan {
    pub participants: BTreeMap<Owner, EndpointAddr>,
    signed: Option<Vec<u8>>,
    active: BTreeMap<Owner, Revoker>,
    closed: bool,
}

impl Plan {
    pub fn leave(&mut self, owner: Owner) {
        if self.participants.remove(&owner).is_some() && self.signed.is_some() {
            self.revoke();
        }
    }

    pub fn revoke(&mut self) {
        self.closed = true;
        self.active.clear();
    }

    pub fn join(&mut self, owner: Owner, addr: EndpointAddr) {
        if self.signed.is_none() && !self.closed {
            self.participants.insert(owner, addr);
        }
    }

    pub fn send(
        &mut self,
        link: &Link,
        run: Id,
        owner: Owner,
        manifest: SeedManifest<'_>,
        key: &SecretKey,
    ) -> Result<bool> {
        if self.closed
            || self.participants.len() < 2
            || !self.participants.contains_key(&owner)
            || self.active.contains_key(&owner)
        {
            return Ok(false);
        }
        let len = manifest.chunks.len() as u32;
        let selection = manifest.shared.unwrap_or((len, len, len));
        if self.signed.is_none() {
            let leaves = allowed(manifest.chunks, selection)?;
            if leaves.is_empty() {
                return Ok(false);
            }
            let grant = SwarmGrant {
                run,
                issued: now()?,
                allowed_hashes: commitment(&leaves)?,
                peers: self
                    .participants
                    .iter()
                    .map(|(id, a)| (a.clone(), id.epoch))
                    .collect(),
                producer: manifest.producer,
            };
            self.signed = Some(grant.sign(key)?);
        }
        let mut grant = postcard::to_allocvec(&selection)?;
        grant.extend_from_slice(self.signed.as_ref().unwrap());
        if grant.len() > crate::wire::MAX_GRANT {
            return Ok(false);
        }
        self.active.insert(owner, link.grant(run, grant)?);
        Ok(true)
    }
}

struct Active {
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
            ready.await;
        };
        ensure!(self.live(), "revoked");
        // Relays can introduce peers for hole punching, but never use
        // one as a bulk lane outside the broker's metered relay budget.
        conn.paths_stream()
            .wait_any(|p| p.is_selected() && p.is_ip())
            .await
            .context("no direct route")?;
        let mut parts = cache.export(chunk).into_byte_stream();
        while let Some(bytes) = parts.next().await {
            ensure!(
                self.live() && crate::endpoint::path(conn).0 == "direct",
                "peer path closed"
            );
            tx.write_all(&bytes?).await?;
        }
        tx.finish()?;
        Ok(())
    }
}

#[derive(Clone, Default)]
pub(crate) struct Service(Arc<Registry>);

#[derive(Default)]
struct Registry {
    active: Mutex<Weak<Active>>,
    installed: Notify,
    enabled: std::sync::atomic::AtomicBool,
}
struct Handler {
    service: Service,
    cache: Arc<Store>,
    slots: Semaphore,
    handshakes: Semaphore,
    pending: Semaphore,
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
            registry
                .active
                .lock()
                .unwrap()
                .upgrade()
                .filter(|a| a.accepts(id, signature))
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
        timeout(Duration::from_secs(1), installed).await.ok()?;
        current()
    }
}

impl ProtocolHandler for Handler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let first = {
            let Ok(_handshake) = self.handshakes.try_acquire() else {
                return Ok(());
            };
            let Ok(Ok(first)) = timeout(Duration::from_secs(1), request(&conn)).await else {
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
        // One outstanding read per connection, bounded globally. Nothing
        // here holds a home transfer credit or a store lock over the wire.
        let mut pending = Some(first);
        loop {
            tokio::select! {
                biased;
                _=active.stopped()=>break,
                result=timeout(FETCH*2,async {
                    let (tx,rx,signature)=match pending.take(){
                        Some(first)=>first,
                        None=>request(&conn).await?,
                    };
                    active.serve(&conn,&self.cache,tx,rx,signature).await
                })=>if !matches!(result,Ok(Ok(()))) {break},
            }
        }
        conn.close(0u32.into(), b"end");
        Ok(())
    }
}

impl Service {
    pub fn enabled(&self) -> bool {
        self.0.enabled.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn register(&self, router: RouterBuilder, cache: Arc<Store>) -> RouterBuilder {
        self.0
            .enabled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        router.accept(
            ALPN,
            Handler {
                service: self.clone(),
                cache,
                slots: Semaphore::new(ba_protocol::farm::MAX_PEERS),
                handshakes: Semaphore::new(ba_protocol::farm::MAX_PEERS * 2),
                pending: Semaphore::new(ba_protocol::farm::MAX_PEERS),
            },
        )
    }

    pub fn install(
        &self,
        link: &Link,
        local: EndpointId,
        run: Id,
        grant: &[u8],
        chunks: &[Chunk],
    ) -> Result<Session> {
        let (selection, bytes) = postcard::take_from_bytes(grant)?;
        let leaves = allowed(chunks, selection)?;
        let owner = Owner::new(*local.as_bytes(), link.epoch);
        let (grant, signature) =
            SwarmGrant::verify(bytes, link.conn.remote_id(), run, owner, &leaves)?;
        let n = grant.peers.len();
        let mut primary = stripes(&leaves, n);
        if let Some(i) = grant
            .peers
            .iter()
            .position(|(addr, _)| Some(addr.id) == grant.producer)
        {
            for slot in primary.values_mut() {
                *slot = i;
            }
        }
        // Never admit a stale signature. After installation the same
        // authenticated home may keep *this* run live through staging only.
        // Even continuous renewals cannot extend the offer's size ceiling.
        let fence = link.fence(run)?;
        fence.install(grant.remaining()?);
        let bytes = chunks.iter().map(|c| u64::from(c.len)).sum();
        let active = Arc::new(Active {
            local,
            deadline: Instant::now()
                + Duration::from_millis(crate::transfer::staging_ms(bytes).into()),
            grant,
            signature,
            home: link.conn.clone(),
            fence,
            ready: Default::default(),
            published: Notify::new(),
            primary,
        });
        ensure!(active.live(), "revoked");
        *self.0.active.lock().unwrap() = Arc::downgrade(&active);
        self.0.installed.notify_waiters();
        Ok(Session {
            active,
            links: Default::default(),
            failed: Default::default(),
            // Only failed probes spend this allowance. Charging successful
            // transfers here silently turned a slow swarm into N home copies.
            wait_left: FETCH,
        })
    }
}

pub(crate) struct Session {
    active: Arc<Active>,
    links: BTreeMap<EndpointId, Connection>,
    failed: BTreeMap<EndpointId, u8>,
    wait_left: Duration,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.active.fence.cancel.cancel();
    }
}

impl Session {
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
    pub async fn fetch(
        &mut self,
        ep: &Endpoint,
        net: Network,
        chunk: Chunk,
    ) -> Option<(Vec<u8>, Hash, u32)> {
        let idx = *self.active.primary.get(&chunk.blake3)?;
        if let Some(bytes) = self.pull(ep, net, chunk, idx, true).await {
            return Some(bytes);
        }
        // One bounded secondary probe, preferring an established route.
        // A miss goes straight to the ordinary credited Home path.
        let other = self
            .active
            .grant
            .peers
            .iter()
            .enumerate()
            .filter(|(i, (a, _))| {
                *i != idx && a.id != self.active.local && !self.failed.contains_key(&a.id)
            })
            .min_by_key(|(_, (a, _))| !self.links.contains_key(&a.id))
            .map(|(i, _)| i)?;
        self.pull(ep, net, chunk, other, false).await
    }

    async fn pull(
        &mut self,
        ep: &Endpoint,
        net: Network,
        chunk: Chunk,
        idx: usize,
        primary: bool,
    ) -> Option<(Vec<u8>, Hash, u32)> {
        let mut addr = self.active.grant.peers[idx].0.clone();
        let peer = addr.id;
        if peer == self.active.local
            || self.failed.get(&peer).is_some_and(|&count| count >= 2)
            || self.failed.len() >= 4
            || self.wait_left.is_zero()
            || !self.active.live()
        {
            return None;
        }
        addr.addrs.retain(|a| net.permitted(a));
        let attempt = async {
            let conn = if let Some(c) = self.links.get(&peer).filter(|c| c.close_reason().is_none())
            {
                c.clone()
            } else {
                let c = timeout(crate::link::HELLO, ep.connect(addr, ALPN)).await??;
                ensure!(c.remote_id() == peer && c.alpn() == ALPN, "wrong seeder");
                self.links.insert(peer, c.clone());
                c
            };
            conn.paths_stream()
                .wait_any(|p| p.is_selected() && p.is_ip())
                .await
                .context("no direct route")?;
            receive(&conn, self.active.signature, chunk).await
        };
        let start = Instant::now();
        let budget = if primary {
            FETCH
        } else {
            Duration::from_secs(1)
        };
        let result = tokio::select! {
            biased;
            _=self.active.stopped()=>return None,
            result=timeout(budget.min(self.wait_left),attempt)=>result,
        };
        match result {
            Ok(Ok(bytes)) => {
                self.failed.remove(&peer);
                let rtt = crate::endpoint::path(&self.links[&peer])
                    .1
                    .unwrap_or_default();
                Some((
                    bytes,
                    *peer.as_bytes(),
                    rtt.as_micros().min(u32::MAX as u128) as u32,
                ))
            }
            Ok(Err(e)) if !primary && e.is::<fsm::AtBlobHeaderNextError>() => None,
            failure => {
                self.wait_left = self.wait_left.saturating_sub(start.elapsed());
                // Quarantine a bad Bao proof or a stall immediately. A
                // transient disconnect gets one new dial on a later leaf.
                let count = self.failed.entry(peer).or_default();
                if matches!(failure,Ok(Err(ref e)) if !e.is::<fsm::DecodeError>()) {
                    *count += 1;
                } else {
                    *count = 2;
                }
                self.links.remove(&peer);
                None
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
    fn signature_binds_run_generation_roster_expiry_and_exact_leaf_set() -> Result<()> {
        let home = SecretKey::generate();
        let member = SecretKey::generate().public();
        let other = SecretKey::generate().public();
        let stranger = SecretKey::generate().public();
        let owner = Owner::new(*member.as_bytes(), 7);
        let leaves = [Chunk::new(b"master"), Chunk::new(b"linked")];
        let mut grant = SwarmGrant {
            run: [5; 16],
            issued: now()?,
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
        let mut tampered = signed;
        tampered[DOMAIN.len()] ^= 1;
        assert!(check(&tampered, grant.run, owner, &leaves).is_err());
        grant.issued -= TTL;
        assert!(check(&grant.sign(&home)?, grant.run, owner, &leaves).is_err());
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
            issued: now()?,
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
        };
        let registry = &handler.service.0;
        let install = |n| {
            let active = Arc::new(Active {
                local: b.id(),
                grant: SwarmGrant {
                    run: [n; 16],
                    issued: now().unwrap(),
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
            *registry.active.lock().unwrap() = Arc::downgrade(&active);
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
}
