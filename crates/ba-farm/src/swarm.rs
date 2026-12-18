//! One ephemeral, home-installed authority per offer. This is deliberately
//! not BlobsProtocol: there is no hash oracle, collection or range API.
//! The issuer commits to a list of verified leaves, independent of source.
use crate::{
    CancellationToken, Hash, Id,
    broker::Bundle,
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
const FETCH: Duration = Duration::from_secs(5);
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
}

fn allowed(chunks: &[Chunk], (prefix, start, end): Selection) -> Result<Vec<Chunk>> {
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
        bundle: &Bundle,
        key: &SecretKey,
    ) -> Result<bool> {
        if self.closed
            || self.participants.len() < 2
            || !self.participants.contains_key(&owner)
            || self.active.contains_key(&owner)
        {
            return Ok(false);
        }
        let len = bundle.manifest.chunks.len() as u32;
        let selection = bundle.view.as_ref().map_or((len, len, len), |v| v.shared);
        let leaves = allowed(&bundle.manifest.chunks, selection)?;
        if leaves.is_empty() {
            return Ok(false);
        }
        let signed = SwarmGrant {
            run,
            issued: now()?,
            allowed_hashes: commitment(&leaves)?,
            peers: self
                .participants
                .iter()
                .map(|(id, a)| (a.clone(), id.epoch))
                .collect(),
        };
        if self.signed.is_none() {
            self.signed = Some(signed.sign(key)?);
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
    grant: SwarmGrant,
    signature: [u8; 64],
    deadline: Instant,
    home: Connection,
    cancel: CancellationToken,
    // Only publish leaves verified during this offer. Unlisted keys never
    // reach the store, even for a valid member with a genuine signature.
    ready: Mutex<BTreeMap<Hash, Chunk>>,
    published: Notify,
    primary: BTreeMap<Hash, usize>,
}

impl Active {
    fn live(&self) -> bool {
        !self.cancel.is_cancelled()
            && self.home.close_reason().is_none()
            && Instant::now() < self.deadline
            && self.grant.remaining().is_ok()
    }
    async fn stopped(&self) {
        tokio::select! {
            _=self.cancel.cancelled()=>(),
            _=self.home.closed()=>(),
            _=tokio::time::sleep_until(self.deadline)=>(),
        }
    }
    fn permits(&self, id: EndpointId) -> bool {
        self.live() && self.grant.peers.iter().any(|(a, _)| a.id == id)
    }
    async fn serve(&self, cache: &Store, mut tx: SendStream, mut rx: RecvStream) -> Result<()> {
        // Match the canonical single-blob Get by bytes, never deserialize
        // arbitrary range sets or collection requests on this service.
        let mut signature = [0; 64];
        rx.read_exact(&mut signature).await?;
        ensure!(signature == self.signature, "unknown capability");
        let mut hash = [0; 32];
        rx.read_exact(&mut hash).await?;
        ensure!(self.primary.contains_key(&hash), "unlisted leaf");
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
            ready.await;
        };
        ensure!(self.live(), "revoked");
        let mut parts = cache.export(chunk).into_byte_stream();
        while let Some(bytes) = parts.next().await {
            ensure!(self.live(), "revoked");
            tx.write_all(&bytes?).await?;
        }
        tx.finish()?;
        Ok(())
    }
}

#[derive(Clone, Default)]
pub(crate) struct Service(Arc<Mutex<Weak<Active>>>);
struct Handler {
    service: Service,
    cache: Arc<Store>,
    slots: Semaphore,
}

impl std::fmt::Debug for Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Swarm")
    }
}

impl ProtocolHandler for Handler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let Some(active) = self.service.0.lock().unwrap().upgrade() else {
            return Ok(());
        };
        if !active.permits(conn.remote_id()) {
            return Ok(());
        }
        let Ok(_slot) = self.slots.try_acquire() else {
            return Ok(());
        };
        // One outstanding read per connection, bounded globally. Nothing
        // here holds a home transfer credit or a store lock over the wire.
        loop {
            tokio::select! {
                biased;
                _=active.stopped()=>break,
                result=timeout(FETCH*2,async {
                    let (tx,rx)=conn.accept_bi().await?;
                    active.serve(&self.cache,tx,rx).await
                })=>if !matches!(result,Ok(Ok(()))) {break},
            }
        }
        conn.close(0u32.into(), b"end");
        Ok(())
    }
}

impl Service {
    pub fn enabled(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }

    pub fn register(&self, router: RouterBuilder, cache: Arc<Store>) -> RouterBuilder {
        router.accept(
            ALPN,
            Handler {
                service: self.clone(),
                cache,
                slots: Semaphore::new(ba_protocol::farm::MAX_PEERS),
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
        let primary = leaves
            .into_iter()
            .enumerate()
            .map(|(i, c)| (c.blake3, i % n))
            .collect();
        let active = Arc::new(Active {
            deadline: Instant::now() + grant.remaining()?,
            grant,
            signature,
            home: link.conn.clone(),
            cancel: link.fence(),
            ready: Default::default(),
            published: Notify::new(),
            primary,
        });
        ensure!(active.live(), "revoked");
        *self.0.lock().unwrap() = Arc::downgrade(&active);
        Ok(Session {
            active,
            local,
            links: Default::default(),
            failed: Default::default(),
        })
    }
}

pub(crate) struct Session {
    active: Arc<Active>,
    local: EndpointId,
    links: BTreeMap<EndpointId, Connection>,
    failed: BTreeSet<EndpointId>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.active.cancel.cancel();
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
            .is_none_or(|&i| self.active.grant.peers[i].0.id == self.local)
    }
    pub async fn fetch(&mut self, ep: &Endpoint, net: Network, chunk: Chunk) -> Option<Vec<u8>> {
        let idx = *self.active.primary.get(&chunk.blake3)?;
        let mut addr = self.active.grant.peers[idx].0.clone();
        let peer = addr.id;
        if peer == self.local
            || self.failed.contains(&peer)
            || self.failed.len() >= 4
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
                let c = ep.connect(addr, ALPN).await?;
                ensure!(c.remote_id() == peer && c.alpn() == ALPN, "wrong seeder");
                self.links.insert(peer, c.clone());
                c
            };
            receive(&conn, self.active.signature, chunk).await
        };
        tokio::select! {
            biased;
            _=self.active.stopped()=>None,
            result=timeout(FETCH,attempt)=>match result {
                Ok(Ok(bytes))=>Some(bytes),
                _=>{
                    self.failed.insert(peer);
                    self.links.remove(&peer);
                    None
                }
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
