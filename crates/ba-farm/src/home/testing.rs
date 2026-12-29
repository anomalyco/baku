//! Tear's synchronous transport boundary. No sockets, runtime timers, test
//! credentials or renderer hooks enter the daemon. The production home owns
//! admission, offers, byte accounting, leases, decoding and durable receipts.
use super::{Cohort, Home, Kind, Lease, Manifest, Message, Offer, Owner, PeerLink, Reason};
use crate::{Hash, Id, Unit, invite, trust::Trust};
use anyhow::{Context, Result, ensure};
use iroh::EndpointId;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// A participant retains its previous identity after EOF so a test can
/// deliver a delayed request on the old connection.
#[derive(Clone, Copy)]
pub struct Participant {
    pub id: EndpointId,
    pub owner: Owner,
    cohort: Cohort,
}

impl Participant {
    pub fn new(id: EndpointId, cohort: Cohort) -> Self {
        Self {
            id,
            owner: Owner::new(*id.as_bytes(), 0),
            cohort,
        }
    }
}

pub struct Envelope(Offer);

impl Envelope {
    pub fn run(&self) -> Id {
        self.0.scope.run
    }

    pub fn descriptor_len(&self) -> usize {
        self.0.bundle.descriptor.len()
    }
}

pub struct Driver {
    pub home: Home,
    epoch: u64,
}

impl Driver {
    pub fn new(trust: Trust, dir: PathBuf, cohort: Cohort) -> Result<Self> {
        let mut home = Home::new(trust, dir, vec![cohort])?;
        Arc::get_mut(&mut home.0).unwrap().clock = Some(Mutex::new(Instant::now()));
        Ok(Self { home, epoch: 0 })
    }

    pub fn advance(&self, delta: Duration) {
        *self.home.0.clock.as_ref().unwrap().lock().unwrap() += delta;
    }

    /// Pair or resume with a previously authenticated transport identity.
    /// A refused capability advertisement never creates a ready lane.
    pub fn connect(&mut self, lane: &mut Participant, ticket: Option<&str>) -> Result<bool> {
        let admitted = self.connect_warming(lane, ticket)?;
        if admitted {
            self.credit(*lane, true)?;
        }
        Ok(admitted)
    }

    /// Register Caps(credit=0) without synthesizing a Ready message.
    pub fn connect_warming(
        &mut self,
        lane: &mut Participant,
        ticket: Option<&str>,
    ) -> Result<bool> {
        let message = if let Some(ticket) = ticket {
            let pairing = invite::pairing(ticket, lane.id)?;
            ensure!(pairing.addr.id == self.home.id(), "wrong home");
            pairing.message
        } else {
            Message::Resume {
                client_nonce: [0; 16],
            }
        };
        let (_, cloud) = self
            .home
            .authenticate(lane.id, message, Vec::new(), false)?;
        self.epoch += 1;
        lane.owner.epoch = self.epoch;
        let accepted = self.home.register(
            lane.id,
            lane.owner,
            lane.cohort,
            PeerLink::Controlled,
            ("fixture".into(), "linux".into()),
            cloud,
            None,
            None,
            crate::ext::ExtCaps::default(),
        )?;
        if accepted {
            self.home.credit(lane.id, lane.owner, None)?;
        }
        Ok(accepted)
    }

    pub fn credit(&self, lane: Participant, ready: bool) -> Result<()> {
        self.home.credit(lane.id, lane.owner, Some(ready))
    }

    pub fn disconnect(&self, lane: Participant) {
        self.home.disconnect(lane.id, lane.owner);
    }

    pub fn disconnect_unclean(&self, lane: Participant) -> bool {
        self.home.disconnect_unclean(lane.id, lane.owner)
    }

    pub fn report_health(&self, lane: Participant, status: crate::health::HealthStatus) -> bool {
        self.home.report_health(lane.id, status)
    }

    pub fn tick_grace(&self) -> Vec<EndpointId> {
        self.home.tick_grace()
    }

    pub async fn flush_reconnected(
        &self,
        lane: Participant,
        run: Id,
        attempt: Id,
        unit: Unit,
        png: Vec<u8>,
    ) -> Result<bool> {
        let digest = crate::sha256(&png);
        let outcome = self
            .home
            .commit_flush(run, lane.owner, attempt, unit, digest, png, 1_000)
            .await?;
        Ok(matches!(outcome, crate::broker::FlushCommit::Committed(_)))
    }

    pub fn connect_reconnecting(
        &mut self,
        lane: &mut Participant,
        mesh_relay: Option<EndpointId>,
    ) -> Result<bool> {
        let (_, cloud) = self.home.authenticate(
            lane.id,
            Message::Resume {
                client_nonce: [0; 16],
            },
            Vec::new(),
            false,
        )?;
        self.epoch += 1;
        lane.owner.epoch = self.epoch;
        let link = match mesh_relay {
            Some(relay) => PeerLink::Mesh {
                close: crate::CancellationToken::new(),
                relay,
            },
            None => PeerLink::Controlled,
        };
        self.home.register(
            lane.id,
            lane.owner,
            lane.cohort,
            link,
            ("fixture".into(), "linux".into()),
            cloud,
            None,
            None,
            crate::ext::ExtCaps::default(),
        )
    }

    pub fn offer(&self, lane: Participant) -> Result<Option<Envelope>> {
        Ok(self
            .home
            .select(lane.id, lane.owner, lane.cohort)?
            .map(Envelope))
    }

    /// Pull the descriptor and every chunk through the ordinary per-fetch
    /// authorization gate. In tests there are no cache hits on this route.
    pub fn fetch(&self, envelope: &Envelope) -> Result<Vec<u8>> {
        let o = &envelope.0;
        let descriptor = self.home.input(o, Kind::Manifest, 0)?;
        let manifest = Manifest::decode(descriptor)?;
        let mut scene = Vec::new();
        for (index, chunk) in manifest.chunks.iter().enumerate() {
            let bytes = self.home.input(o, Kind::Input, index as u32)?;
            chunk.check(bytes)?;
            scene.extend_from_slice(bytes);
        }
        manifest.verify(&scene)?;
        self.home.prepared(
            o,
            (scene.len() + descriptor.len()) as u64,
            scene.len() as u64,
            0,
        )?;
        Ok(scene)
    }

    pub fn take(&self, envelope: &Envelope) -> Result<Option<Lease>> {
        self.home.take(&envelope.0)
    }

    pub fn heartbeat(&self, envelope: &Envelope, attempt: Id) -> Result<()> {
        self.home.renew(&envelope.0, attempt)
    }

    pub fn expire(&self, run: Id) -> Result<Vec<Owner>> {
        let mut state = self.home.lock();
        let now = self.home.now();
        let owners = {
            let run = state.runs.get_mut(&run).context("no live run")?;
            run.scheduler.expire(now)
        };
        drop(state);
        self.home.0.changed.notify_waiters();
        Ok(owners)
    }

    pub fn yield_to_local(&self, envelope: &Envelope) {
        self.home.release(&envelope.0, Reason::LocalPriority, None);
    }

    /// The transport has delivered a complete, authenticated frame. A bad
    /// container must still fail the real home decoder and never be journaled.
    pub async fn deliver(
        &self,
        envelope: &Envelope,
        attempt: Id,
        unit: Unit,
        png: Vec<u8>,
    ) -> Result<Hash> {
        let o = &envelope.0;
        self.home
            .commit(o.scope.run, o.owner, attempt, unit, png, 1_000)
            .await
    }

    pub fn held(&self, run: Id, owner: Owner) -> Result<Vec<u32>> {
        let state = self.home.lock();
        let run = state.runs.get(&run).context("no live run")?;
        Ok(run.authority(owner).held_by(owner))
    }
}

/// One-byte status codes returned by the `baku/seed/1` server.
pub const SEED_STATUS_OK: u8 = crate::swarm::STATUS_OK;
pub const SEED_STATUS_NOT_FOUND: u8 = crate::swarm::STATUS_NOT_FOUND;
pub const SEED_STATUS_UNAUTHORIZED: u8 = crate::swarm::STATUS_UNAUTHORIZED;
pub const SEED_STATUS_REVOKED: u8 = crate::swarm::STATUS_REVOKED;
pub const SEED_STATUS_RELAY_BUDGET: u8 = crate::swarm::STATUS_RELAY_BUDGET;

/// Home's signing key for forging signed run tokens in integration tests.
pub fn home_key(home: &Home) -> iroh::SecretKey {
    home.lock().trust.key()
}

/// The active Home link epoch recorded for `peer`.
pub fn peer_epoch(home: &Home, peer: EndpointId) -> Option<u64> {
    home.lock().peers.get(&peer).map(|p| p.owner.epoch)
}

/// How many distinct run-token signatures Home has issued for `run`.
pub fn swarm_signature_count(home: &Home, run: Id) -> Option<usize> {
    home.lock()
        .runs
        .get(&run)
        .map(|r| r.swarm.signature_count())
}

/// Sign a self-contained `baku/seed/1` run token directly.
pub fn sign_run_token(
    key: &iroh::SecretKey,
    run: Id,
    issued: u64,
    peers: Vec<(iroh::EndpointAddr, u64)>,
    producer: Option<EndpointId>,
) -> Result<Vec<u8>> {
    crate::swarm::sign_test_run_token(key, run, issued, peers, producer)
}

/// Fetch one chunk (or observe the raw `baku/seed/1` status byte) without
/// any Home `Message::Swarm` push.
pub async fn raw_seed_fetch(
    ep: &iroh::Endpoint,
    addr: iroh::EndpointAddr,
    token: &[u8],
    caller_epoch: u64,
    chunk: crate::manifest::Chunk,
) -> Result<std::result::Result<Vec<u8>, u8>> {
    crate::swarm::raw_seed_fetch(ep, addr, token, caller_epoch, chunk).await
}

/// Deterministic, signed-list ordering used by real workers.
pub fn stripe_sources(chunks: &[crate::manifest::Chunk], peers: usize) -> Result<Vec<usize>> {
    ensure!((1..=ba_protocol::farm::MAX_PEERS).contains(&peers));
    let sorted = crate::swarm::unique_sorted(chunks);
    let stripes = crate::swarm::stripes(&sorted, peers);
    Ok(chunks.iter().map(|c| stripes[&c.blake3]).collect())
}

/// Read the actual projected wire leaves and expand the shared selection.
/// Used by the model to compare with its own frame-to-sample mapping.
pub fn projected_leaves(
    data: Vec<u8>,
    recipe: crate::Recipe,
    units: &[Unit],
) -> Result<(Vec<u8>, Vec<Hash>)> {
    let index = crate::slices::Index::parse(&data)?.context("no fluid index")?;
    let manifest = Manifest::from_bytes(&data, recipe)?;
    let descriptor = manifest.encode()?;
    let source = super::Bundle {
        scene: crate::broker::SceneBacking::Local(Arc::new(data)),
        manifest,
        digest: crate::sha256(&descriptor),
        descriptor,
        view: None,
        ext_tail: None,
    };
    let projected = index.project(&source, units)?;
    let view = projected.view.as_ref().context("no view")?;
    let manifest = Manifest::decode(&projected.descriptor)?;
    let (prefix, start, end) = view.shared;
    ensure!(
        prefix <= start && start <= end && (end as usize) <= manifest.chunks.len(),
        "invalid shared leaves"
    );
    let mut selected = manifest.chunks[..prefix as usize].to_vec();
    selected.extend_from_slice(&manifest.chunks[start as usize..end as usize]);
    let allowed = crate::swarm::unique_sorted(&selected);
    let mut spool = Vec::new();
    for i in 0..manifest.chunks.len() {
        spool.extend(view.leaf(source.local_bytes()?, i)?);
    }
    manifest.verify(&spool)?;
    Ok((spool, allowed.iter().map(|c| c.blake3).collect()))
}

/// One serialized uplink shared by every home-to-worker bulk stream.
#[derive(Clone)]
pub(crate) struct Uplink {
    next: std::sync::Arc<std::sync::Mutex<tokio::time::Instant>>,
    bytes_per_second: u32,
    wire_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl Uplink {
    pub(crate) async fn pace(&self, bytes: usize) {
        self.wire_bytes
            .fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        let due = {
            let mut next = self.next.lock().unwrap();
            *next = (*next).max(tokio::time::Instant::now())
                + std::time::Duration::from_secs_f64(
                    bytes as f64 / f64::from(self.bytes_per_second),
                );
            *next
        };
        tokio::time::sleep_until(due).await;
    }
}

pub fn throttle(home: &Home, bytes_per_second: u32) {
    assert!(bytes_per_second > 0);
    *home.0.uplink.lock().unwrap() = Some(Uplink {
        next: std::sync::Arc::new(std::sync::Mutex::new(tokio::time::Instant::now())),
        bytes_per_second,
        wire_bytes: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
    });
}

/// Exact payload wire bytes (post-compression) paced out through Home's
/// throttled uplink since the last [`throttle`] call.
pub fn uplink_bytes(home: &Home) -> u64 {
    home.0
        .uplink
        .lock()
        .unwrap()
        .as_ref()
        .map_or(0, |u| u.wire_bytes.load(std::sync::atomic::Ordering::Relaxed))
}

impl Driver {
    /// An authenticated Routes frame at the controlled transport boundary.
    pub fn advertise(&self, lane: Participant, addr: iroh::EndpointAddr) -> Result<()> {
        ensure!(addr.id == lane.id && !addr.is_empty());
        let mut s = self.home.lock();
        let peer = s.peers.get_mut(&lane.id).context("unregistered lane")?;
        ensure!(peer.owner == lane.owner);
        peer.route = Some(addr);
        Ok(())
    }

    /// Issue and verify the production signed wave after all selects.
    pub fn wave(&self, envelope: &Envelope) -> Result<Vec<EndpointId>> {
        let o = &envelope.0;
        let mut s = self.home.lock();
        self.home.authorize(&s, o)?;
        let key = s.trust.key();
        let run = s.runs.get_mut(&o.scope.run).context("missing run")?;
        run.swarm
            .wave(run.id, o.owner, &o.bundle.manifest.chunks, &key)
    }

    /// Controlled transport: None deliberately withholds the peer response.
    /// Use the production cancellation/timeout race and real Home credits.
    pub async fn resolve<'a>(
        &self,
        envelope: &'a Envelope,
        index: usize,
        response: Option<&'a [u8]>,
        deadline: Duration,
    ) -> Result<(&'a [u8], bool)> {
        let token = self
            .home
            .lock()
            .runs
            .get(&envelope.run())
            .context("missing run")?
            .swarm
            .cancel_token();
        let attempt = async {
            match response {
                Some(bytes) => bytes,
                None => std::future::pending().await,
            }
        };
        if let Ok(Ok(bytes)) = crate::swarm::probe(token.cancelled(), deadline, attempt).await {
            envelope.0.bundle.manifest.chunks[index].check(bytes)?;
            Ok((bytes, true))
        } else {
            Ok((self.leaf(envelope, index)?, false))
        }
    }

    pub fn descriptor(&self, envelope: &Envelope) -> Result<Manifest> {
        Manifest::decode(self.home.input(&envelope.0, Kind::Manifest, 0)?)
    }

    pub fn leaf<'a>(&self, envelope: &'a Envelope, index: usize) -> Result<&'a [u8]> {
        self.home.input(&envelope.0, Kind::Input, index.try_into()?)
    }

    pub fn prepared(&self, envelope: &Envelope, scene: &[u8], peer_bytes: u64) -> Result<()> {
        let o = &envelope.0;
        o.bundle.manifest.verify(scene)?;
        let misses = (scene.len() as u64)
            .checked_sub(peer_bytes)
            .context("invalid peer bytes")?;
        self.home.prepared(
            o,
            misses + envelope.descriptor_len() as u64,
            misses,
            peer_bytes,
        )
    }
}
