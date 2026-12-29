//! Home side of baku/render/1. Offers name one sealed bundle; even an
//! authenticated peer cannot enumerate or fetch the store by content hash.
use crate::{
    CancellationToken, Hash, Id, Unit,
    broker::{
        Bundle, CachedRemoteExt, Cohort, Home, Peer, PeerLink, PullSceneEvent,
        RemoteExtEntry, RemoteExtFailure, RemoteRunEvent, SceneBacking, SelectedRemoteOp,
        SelectedRemotePull, SelectedRemoteRun, State,
    },
    endpoint::{ALPN, Network},
    leases::{Lease, Owner},
    link::{BEAT, HEARTBEAT_MS, HELLO, Hello, LEASE_MS, Link},
    locality::{Locality, SourceTier, source_tier},
    manifest::{Chunk, Manifest},
    random,
    transfer::{Expected, Scope, Traffic},
    wire::{Kind, Message, Reason},
};
use anyhow::{Context, Result, bail, ensure};
use iroh::{
    EndpointAddr, EndpointId, SecretKey,
    endpoint::Connection,
    protocol::{AcceptError, ProtocolHandler, Router},
};
use iroh_tickets::{Ticket, endpoint::EndpointTicket};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};
use tokio::{io::AsyncWriteExt, time::timeout};

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod testing;

pub struct Server {
    router: Router,
    network: Network,
}

impl Server {
    pub fn endpoint(&self) -> iroh::Endpoint {
        self.router.endpoint().clone()
    }
    /// Persist the original ephemeral port so previously issued direct hints
    /// continue to work after a login restart without publishing to DNS.
    pub fn port(&self) -> Result<u16> {
        self.router
            .endpoint()
            .bound_sockets()
            .into_iter()
            .find(|s| s.is_ipv4())
            .map(|s| s.port())
            .context("no IPv4 transport")
    }
    pub fn address(&self) -> Result<EndpointAddr> {
        self.network.address(self.router.endpoint())
    }
    pub async fn shutdown(self) -> Result<()> {
        self.router.shutdown().await?;
        Ok(())
    }
}

#[derive(Clone)]
struct Handler {
    home: Home,
    network: Network,
    endpoint: iroh::Endpoint,
}

impl std::fmt::Debug for Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Render")
    }
}

impl ProtocolHandler for Handler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let peer = conn.remote_id();
        #[cfg(feature = "test-hooks")]
        if crate::endpoint::is_direct_blocked(self.endpoint.id(), peer) {
            conn.close(1u32.into(), b"partitioned");
            return Ok(());
        }
        let Ok(permit) = self.home.0.handshakes.try_acquire() else {
            return Ok(());
        };
        {
            let mut s = self.home.lock();
            if !self.home.accepts_render(&s, peer, conn.alpn()) {
                conn.close(2u32.into(), b"denied");
                return Ok(());
            }
            if !s.handshakes.insert(peer) {
                return Ok(());
            }
        }
        let hints = self
            .network
            .address(&self.endpoint)
            .ok()
            .map(|addr| EndpointTicket::new(addr).encode_bytes())
            .filter(|bytes| bytes.len() <= crate::wire::MAX_ROUTE_HINTS)
            .unwrap_or_default();
        let result = timeout(HELLO, self.home.handshake(conn.clone(), hints)).await;
        self.home.lock().handshakes.remove(&peer);
        drop(permit);
        let Ok(Ok((mut link, owner, cohort))) = result else {
            conn.close(1u32.into(), b"handshake");
            return Ok(());
        };
        // Failure in one untrusted conversation fences that peer's attempts.
        // No peer-supplied error string reaches an operator or the task log.
        let conv_res = self.home.conversation(&mut link, owner, cohort).await;
        let proto_err = link.protocol_error();
        // Only an actual transport/unexpected link drop (including a transient
        // QUIC stream reset or idle timeout before CONNECTION_CLOSE arrives)
        // earns the >= 60 s grace window. Home-initiated protocol/corruption
        // rejections, clean shutdowns (code 0 "end"), and revocations (code 2
        // "revoked") evict immediately.
        let transient_stream_err = conv_res.as_ref().err().is_some_and(|e| {
            e.chain().any(|cause| {
                cause.is::<iroh::endpoint::ConnectionError>()
                    || cause.is::<iroh::endpoint::WriteError>()
                    || cause.is::<iroh::endpoint::ReadError>()
                    || cause.is::<iroh::endpoint::ReadExactError>()
                    || cause.is::<tokio::time::error::Elapsed>()
            })
        });
        let transport_drop = !proto_err
            && match conn.close_reason() {
                None => transient_stream_err,
                Some(iroh::endpoint::ConnectionError::ApplicationClosed(c))
                    if (c.error_code == 0u32.into() && &c.reason[..] == b"end")
                        || (c.error_code == 2u32.into() && &c.reason[..] == b"revoked") =>
                {
                    false
                }
                Some(_) => true,
            };
        if !transport_drop {
            self.home.disconnect(peer, owner);
        } else if self.home.disconnect_unclean(peer, owner) {
            self.home.spawn_grace_monitor(peer, owner);
        }
        Ok(())
    }
}

/// Dedicated Home ALPN handler (`baku/mesh-upstream/1`) for 1-hop mesh relay
/// tunnels opened by live sibling workers. Completely isolated from control and
/// `BKU1` watch/edit multiplexing on the direct render connection.
#[derive(Clone)]
struct MeshUpstreamHandler {
    home: Home,
}

impl std::fmt::Debug for MeshUpstreamHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MeshUpstream")
    }
}

impl ProtocolHandler for MeshUpstreamHandler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let relay_peer = conn.remote_id();
        // Pre-auth check: only an active, admitted live peer may open a mesh upstream.
        let relay_live = {
            let s = self.home.lock();
            s.peers
                .get(&relay_peer)
                .is_some_and(|p| p.conn.open() && p.conn.relay_peer().is_none())
        };
        if !relay_live {
            conn.close(2u32.into(), b"denied");
            return Ok(());
        }
        let Ok(hs_permit) = self.home.0.mesh_handshakes.try_acquire() else {
            conn.close(1u32.into(), b"busy");
            return Ok(());
        };
        let Ok(Ok((tx, rx, header))) = timeout(crate::mesh::MESH_HANDSHAKE_TIMEOUT, async {
            let (tx, mut rx) = conn.accept_bi().await?;
            let mut raw = [0u8; crate::mesh::MESH_UPSTREAM_LEN];
            rx.read_exact(&mut raw).await?;
            let header = crate::mesh::MeshUpstreamHeader::decode(&raw)?;
            Ok::<_, anyhow::Error>((tx, rx, header))
        })
        .await
        else {
            drop(hs_permit);
            conn.close(2u32.into(), b"invalid");
            return Ok(());
        };
        let Ok(slot_permit) = self.home.0.mesh_slots.try_acquire() else {
            drop(hs_permit);
            conn.close(1u32.into(), b"busy");
            return Ok(());
        };
        drop(hs_permit);
        let _ = self
            .home
            .handle_mesh_stream(conn.clone(), rx, tx, relay_peer, header)
            .await;
        drop(slot_permit);
        conn.close(0u32.into(), b"end");
        Ok(())
    }
}

struct DirectFlush {
    run: Id,
    offer: Id,
    attempt: Id,
    ordinal: u32,
    frame: i32,
    profile: Hash,
    w: u32,
    h: u32,
    format: u8,
    len: u64,
    sha256: Hash,
    chunk_table_root: Hash,
    timing_ms: u64,
    outbox_remaining: u32,
}

struct Offer {
    reserved: Option<Lease>,
    slices: Option<Arc<crate::slices::Index>>,
    remote_slices: Option<Arc<crate::broker::RemoteSlices>>,
    /// Original unprojected full source bundle (retained when delta-slicing a
    /// BASIM001/BAFLUID1 run so each subsequent lease projects only its own
    /// delta sim-slice without re-staging the base .blend).
    slice_source: Option<Arc<Bundle>>,
    calibrate: bool,
    source: Hash,
    relay: Arc<std::sync::atomic::AtomicU64>,
    scope: Scope,
    bundle: Arc<Bundle>,
    ext_bundles: Vec<Arc<crate::ext::PackedBundle>>,
    remote_ext_specs: Vec<crate::ext::RemoteExtSpec>,
    cancel: CancellationToken,
    owner: Owner,
    peer: EndpointId,
    profile: Hash,
}

type ExtBuildResult = std::result::Result<CachedRemoteExt, RemoteExtFailure>;
type RemoteExtWatch = tokio::sync::watch::Receiver<Option<ExtBuildResult>>;
type RemoteExtWatchTx = tokio::sync::watch::Sender<Option<ExtBuildResult>>;
type RemoteExtSeeder = (
    EndpointId,
    Owner,
    EndpointAddr,
    crate::link::LinkGrantSender,
);
type InputSeederPlan = Vec<(
    EndpointId,
    Owner,
    EndpointAddr,
    crate::link::LinkGrantSender,
    Vec<Chunk>,
)>;

enum ExtEnsureOutcome {
    Ok,
    Rejected(String),
    Cancelled,
}

enum ExtStageEnd {
    Staged { blake3: Hash, peer_bytes: u64 },
    Failed(String),
    Cancelled,
}

struct ExtBuildGuard {
    home: Home,
    key: Hash,
    peer: EndpointId,
    owner: Owner,
    tx: RemoteExtWatchTx,
    completed: bool,
}

impl Drop for ExtBuildGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        {
            let mut s = self.home.lock();
            let mine = matches!(
                s.remote_exts.get(&self.key),
                Some(RemoteExtEntry::Building {
                    builder,
                    builder_owner,
                    ..
                }) if *builder == self.peer && *builder_owner == self.owner
            );
            if mine {
                s.remote_exts.remove(&self.key);
            }
        }
        self.home.0.changed.notify_waiters();
        let _ = self.tx.send(Some(Err(RemoteExtFailure {
            message: "extension builder disconnected".into(),
            retryable: true,
        })));
    }
}

struct InflightInputGuard {
    home: Home,
    run: Id,
    entries: Vec<(Hash, Arc<tokio::sync::Notify>)>,
    active: bool,
}

struct ExtClusterPullGuard {
    home: Home,
    key: Hash,
    cluster_id: String,
    puller: EndpointId,
    notify: Arc<tokio::sync::Notify>,
}

impl Drop for ExtClusterPullGuard {
    fn drop(&mut self) {
        {
            let mut s = self.home.lock();
            let key = (self.key, self.cluster_id.clone());
            if s.inflight_ext_cluster_pulls
                .get(&key)
                .is_some_and(|(puller, _)| *puller == self.puller)
            {
                s.inflight_ext_cluster_pulls.remove(&key);
            }
        }
        self.notify.notify_waiters();
    }
}

fn sync_swarm_localities(s: &mut State, run: Id) {
    let peers = &s.peers;
    let runs = &mut s.runs;
    let Some(run) = runs.get_mut(&run) else {
        return;
    };
    let localities: Vec<(Owner, Locality)> = run
        .swarm
        .participants
        .iter()
        .filter_map(|(&owner, addr)| {
            peers
                .get(&addr.id)
                .map(|p| (owner, p.locality.clone()))
        })
        .collect();
    for (owner, loc) in localities {
        run.swarm.set_locality(owner, loc);
    }
}

impl InflightInputGuard {
    fn release(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        {
            let mut s = self.home.lock();
            for (hash, _) in &self.entries {
                let empty = if let Some(entries) = s.inflight_input_chunks.get_mut(hash) {
                    entries.retain(|(rid, _, _, _)| *rid != self.run);
                    entries.is_empty()
                } else {
                    false
                };
                if empty {
                    s.inflight_input_chunks.remove(hash);
                }
            }
        }
        let mut notified: Vec<&Arc<tokio::sync::Notify>> = Vec::new();
        for (_, notify) in &self.entries {
            if !notified.iter().any(|n| Arc::ptr_eq(*n, notify)) {
                notify.notify_waiters();
                notified.push(notify);
            }
        }
        self.home.0.changed.notify_waiters();
    }
}

impl Drop for InflightInputGuard {
    fn drop(&mut self) {
        self.release();
    }
}

#[allow(clippy::large_enum_variant)]
enum DrivePrepare {
    Wait(std::pin::Pin<Box<tokio::sync::futures::OwnedNotified>>),
    Ready {
        seeder_plan: InputSeederPlan,
        peer_addr: Option<EndpointAddr>,
        secret: SecretKey,
        inflight: Vec<(Hash, Arc<tokio::sync::Notify>)>,
    },
}

impl Home {
    pub async fn listen(&self, network: Network) -> Result<Server> {
        self.listen_on(network, 0).await
    }

    pub async fn listen_on(&self, network: Network, port: u16) -> Result<Server> {
        self.listen_with(network, port, |router| router).await
    }

    pub async fn listen_with(
        &self,
        network: Network,
        port: u16,
        register: impl FnOnce(iroh::protocol::RouterBuilder) -> iroh::protocol::RouterBuilder,
    ) -> Result<Server> {
        let key = self.lock().trust.key();
        let ep = network.bind_on(key, port).await?;
        let handler = Handler {
            home: self.clone(),
            network,
            endpoint: ep.clone(),
        };
        let mesh_handler = MeshUpstreamHandler { home: self.clone() };
        let router = register(
            Router::builder(ep)
                .accept(crate::wire::BSG1_ALPN, handler.clone())
                .accept(crate::wire::METERED_ALPN, handler.clone())
                .accept(ALPN, handler)
                .accept(crate::mesh::MESH_UPSTREAM_ALPN, mesh_handler),
        )
        .spawn();
        Ok(Server { router, network })
    }

    fn accepts_render(&self, s: &State, peer: EndpointId, alpn: &[u8]) -> bool {
        if alpn == crate::wire::BSG1_ALPN {
            s.trust.admitted(peer) || s.trust.pending(peer)
        } else {
            self.can_handshake(s, peer)
        }
    }

    async fn handshake(
        &self,
        conn: Connection,
        route_hints: Vec<u8>,
    ) -> Result<(Link, Owner, Cohort)> {
        let peer = conn.remote_id();
        let control = {
            let s = self.lock();
            ensure!(self.accepts_render(&s, peer, conn.alpn()), "denied");
            s.trust.channels.peer(peer).render(&conn)?
        };
        let mut hello = Hello::new(conn.clone(), false, control).await?;
        let (_, message) = hello.reader.recv(&mut hello.recv).await?;
        let epoch = u64::from_be_bytes(random()).max(1);
        let owner = Owner {
            peer: *peer.as_bytes(),
            epoch,
        };
        let native_lane = conn.alpn() == crate::wire::BSG1_ALPN;
        let (reply, cloud) = self.authenticate(peer, message, route_hints, native_lane)?;
        hello.writer.set_epoch(epoch);
        hello.writer.send(&mut hello.send, &reply).await?;
        let mut link = hello.finish(epoch);
        let Message::Caps {
            names,
            ext_caps,
            abi,
            profile,
            device,
            caps_rev: 1,
            credit: 0..=1,
        } = link.recv().await?.1
        else {
            bail!("expected capabilities")
        };
        let native = if native_lane {
            let Message::Bsg1Caps(caps) = link.recv().await?.1 else {
                bail!("missing native capabilities");
            };
            caps.validate()?;
            ensure!(caps.gpu == device.backend(), "backend mismatch");
            Some(caps)
        } else {
            None
        };
        let route = if crate::wire::metered(conn.alpn()) {
            let Message::Routes { route_hints } = link.recv().await?.1 else {
                bail!("expected routes")
            };
            EndpointTicket::decode_bytes(&route_hints)
                .ok()
                .map(|t| t.endpoint_addr().clone())
                .filter(|addr| addr.id == peer && !addr.is_empty() && addr.addrs.len() <= 16)
        } else {
            None
        };
        let cohort = Cohort {
            abi,
            profile,
            device,
        };
        if self.register(
            peer,
            owner,
            cohort,
            PeerLink::Quic(conn),
            // Disposable endpoints never contribute free-form strings to
            // status, aliases or render receipts. Their public key is enough.
            if cloud.is_some() {
                Default::default()
            } else {
                names.unwrap_or_default()
            },
            cloud,
            route,
            native,
            ext_caps.unwrap_or_default(),
        )? {
            if cloud.is_none() {
                link.multiplex(&self.lock().trust, true);
            }
            return Ok((link, owner, cohort));
        }
        link.send(Message::Error {
            reason: Reason::AbiMismatch,
        })
        .await?;
        // Give the peer a brief window to read `AbiMismatch` and close before
        // dropping `link` sends `CONNECTION_CLOSE` ahead of the STREAM frame.
        let _ = timeout(Duration::from_millis(500), link.conn.closed()).await;
        bail!("abi_mismatch")
    }

    fn authenticate(
        &self,
        peer: EndpointId,
        message: Message,
        route_hints: Vec<u8>,
        native: bool,
    ) -> Result<(Message, Option<Id>)> {
        let mut s = self.lock();
        let (pairing, cloud) = match message {
            // Never consult or consume a cloud grant on the LAN-only ALPN.
            Message::Pair { invite_id, token } if native => {
                s.trust.redeem(peer, invite_id, token)?;
                (true, None)
            }
            Message::Resume { .. } if native => {
                ensure!(s.trust.admitted(peer), "no LAN grant");
                (false, None)
            }
            Message::Pair { invite_id, token } => {
                (true, self.pair(&mut s, peer, invite_id, token)?)
            }
            Message::Resume { .. } => (false, self.resume(&s, peer)?),
            _ => bail!("no grant"),
        };
        let route_hints = if cloud.is_some() { vec![] } else { route_hints };
        let reply = if pairing {
            Message::Paired {
                heartbeat_ms: HEARTBEAT_MS,
                lease_ms: LEASE_MS,
                route_hints,
            }
        } else {
            Message::Welcome {
                heartbeat_ms: HEARTBEAT_MS,
                lease_ms: LEASE_MS,
                route_hints,
            }
        };
        Ok((reply, cloud))
    }

    #[allow(clippy::too_many_arguments)]
    fn register(
        &self,
        peer: EndpointId,
        owner: Owner,
        cohort: Cohort,
        conn: PeerLink,
        (hostname, label): (String, String),
        cloud: Option<Id>,
        route: Option<EndpointAddr>,
        native: Option<crate::bsg::Capabilities>,
        ext_caps: crate::ext::ExtCaps,
    ) -> Result<bool> {
        let mut s = self.lock();
        self.register_locked(
            &mut s,
            peer,
            owner,
            cohort,
            conn,
            (hostname, label),
            cloud,
            route,
            native,
            ext_caps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_locked(
        &self,
        s: &mut State,
        peer: EndpointId,
        owner: Owner,
        cohort: Cohort,
        conn: PeerLink,
        (hostname, label): (String, String),
        cloud: Option<Id>,
        route: Option<EndpointAddr>,
        native: Option<crate::bsg::Capabilities>,
        ext_caps: crate::ext::ExtCaps,
    ) -> Result<bool> {
        ensure!(self.resume(s, peer)? == cloud, "revoked");
        if cloud.is_none() && (!hostname.is_empty() || !label.is_empty()) {
            let entry = s.known_names.entry(peer).or_default();
            if !hostname.is_empty() {
                entry.0.clone_from(&hostname);
            }
            if !label.is_empty() {
                entry.1.clone_from(&label);
            }
        }
        if !self.can_register_cohort(cohort) {
            s.reason = Some("abi_mismatch");
            if let Some(id) = cloud {
                s.reject_cloud_grant(id, "abi_mismatch");
            }
            self.0.changed.notify_waiters();
            return Ok(false);
        }
        // Never allow a 1-hop mesh tunnel to downgrade/clobber an open direct QUIC link.
        if conn.relay_peer().is_some()
            && s.peers
                .get(&peer)
                .is_some_and(|old| old.conn.open() && old.conn.relay_peer().is_none())
        {
            return Ok(false);
        }
        let now = self.now();
        let mut preserved_hits = 0u64;
        let mut preserved_input = 0u64;
        let mut preserved_last_scene = None;
        let mut preserved_peer_bytes = 0u64;
        let mut preserved_route = route.clone();
        let mut preserved_health = crate::health::HealthStatus::Unknown;
        let mut preserved_hostname = hostname;
        let mut preserved_label = label;
        let mut preserved_ext_caps = ext_caps;
        let mut preserved_locality = if cloud.is_some() {
            Locality::default_cloud()
        } else {
            Locality::lan()
        };
        s.forget_remote_ext_peer(peer);
        if let Some(old) = s.peers.remove(&peer) {
            let old_owner = if old.state == "reconnecting" {
                old.reconnecting_owner.unwrap_or(old.owner)
            } else {
                old.owner
            };
            let has_live_work = s.runs.values().any(|r| {
                !r.cancel.is_cancelled()
                    && !r.scheduler.complete()
                    && (!r.scheduler.held_by(old_owner).is_empty()
                        || r.swarm.participants.contains_key(&old_owner))
            });
            let upgrading_or_healing = old.cohort == cohort
                && old.native == native
                && old.cloud == cloud
                && (old.state == "reconnecting"
                    || old.conn.relay_peer().is_some()
                    || conn.relay_peer().is_some()
                    || has_live_work);
            if upgrading_or_healing {
                preserved_hits = old.hits;
                preserved_input = old.input;
                preserved_last_scene = old.last_scene;
                preserved_peer_bytes = old.peer_bytes;
                if old.cloud.is_some() == cloud.is_some() {
                    preserved_locality.clone_from(&old.locality);
                }
                if preserved_ext_caps.target.is_empty() {
                    preserved_ext_caps = old.ext_caps;
                }
                if preserved_route.is_none() {
                    preserved_route = old.route;
                }
                preserved_health = old.health_status;
                if preserved_hostname.is_empty() {
                    preserved_hostname = old.hostname;
                }
                if preserved_label.is_empty() {
                    preserved_label = old.label;
                }
                for r in s.runs.values_mut() {
                    r.drop_probe(old_owner);
                    if old.owner != old_owner {
                        r.drop_probe(old.owner);
                    }
                    let _ = r.scheduler.rebind_owner(old_owner, owner, now);
                    // A valid grace lease was rebound above. Anything still
                    // bound to the dead epoch is expired and must be reclaimed
                    // now, never left as a ghost visible to the new epoch.
                    r.release(old_owner);
                    if old.owner != old_owner {
                        r.release(old.owner);
                    }
                    r.swarm
                        .rebind_participant(old_owner, owner, preserved_route.clone());
                    if r.direct == Some(old_owner) || r.direct == Some(old.owner) {
                        r.direct = Some(owner);
                    }
                }
                old.conn.close(0, b"upgraded");
            } else {
                old.conn.close(1, b"replaced");
                for r in s.runs.values_mut() {
                    r.swarm.leave(old.owner);
                    r.release(old.owner);
                    if old.owner != old_owner {
                        r.swarm.leave(old_owner);
                        r.release(old_owner);
                    }
                }
            }
        }
        let relay_peer = conn.relay_peer().map(|id| *id.as_bytes());
        s.peers.insert(
            peer,
            Peer {
                native,
                ext_caps: preserved_ext_caps,
                meter: Default::default(),
                cloud,
                locality: preserved_locality,
                hostname: preserved_hostname,
                label: preserved_label,
                owner,
                conn,
                cohort,
                state: "warming",
                reason: None,
                refusal: None,
                hits: preserved_hits,
                input: preserved_input,
                last_scene: preserved_last_scene,
                route: preserved_route,
                grant_sender: None,
                cached_chunks: Default::default(),
                peer_bytes: preserved_peer_bytes,
                relay_peer,
                outbox_frames: 0,
                health_status: preserved_health,
                grace_deadline: None,
                reconnecting_owner: None,
            },
        );
        if let Some(id) = cloud {
            s.mark_cloud_registered(id);
        }
        self.0.changed.notify_waiters();
        Ok(true)
    }

    fn select(&self, peer: EndpointId, owner: Owner, cohort: Cohort) -> Result<Option<Offer>> {
        let mut s = self.lock();
        let lane = s.peers.get(&peer).context("fenced connection")?;
        ensure!(
            lane.owner == owner && lane.cohort == cohort,
            "fenced connection"
        );
        if lane.state != "idle" {
            return Ok(None);
        }
        // Do not let an unpinned hybrid run steal an idle worker ahead of a
        // queued pinned `--worker` waiter at the head of its FIFO line.
        let now = self.now();
        s.prune_waiters(peer, now);
        let has_pinned_waiter = s.has_waiters(peer);
        // Only indexed tracks reserve their physical slice during staging.
        // Ordinary cold workers don't hold back the local lane.
        for _ in 0..s.order.len() {
            let id = s.order.pop_front().context("missing run")?;
            s.order.push_back(id);
            let r = &s.runs[&id];
            if (r.direct.is_none() && has_pinned_waiter)
                || !r.can_delegate()
                || r.declined.contains(&owner.peer)
                || !self.allowed(&s, peer, owner, r)
            {
                continue;
            }
            if r.bundle.is_remote() {
                if !crate::broker::peer_metered(&s.peers[&peer].conn) {
                    continue;
                }
                // Eagerly register any live pinned seeder's route + grant sender
                // into `r.swarm` so siblings never sit idle waiting for the seeder
                // to take its own OfferRemote first.
                let seeder_entries: Vec<_> = r
                    .bundle
                    .remote_seeders()
                    .iter()
                    .filter_map(|seeder| {
                        let p = s.peers.get(seeder)?;
                        if !p.conn.open()
                            || !self.allowed(&s, *seeder, p.owner, r)
                            || r.declined.contains(seeder.as_bytes())
                        {
                            return None;
                        }
                        let route = effective_peer_route(*seeder, &p.route, &p.conn)?;
                        Some((*seeder, p.owner, route, p.grant_sender.clone(), r.relay.clone()))
                    })
                    .collect();
                if !seeder_entries.is_empty() {
                    for (seeder_id, _, route, _, _) in &seeder_entries {
                        if let Some(p) = s.peers.get_mut(seeder_id) {
                            p.route = Some(route.clone());
                        }
                    }
                    if let Some(run_mut) = s.runs.get_mut(&id) {
                        for (_, seeder_owner, route, sender, relay) in seeder_entries {
                            run_mut.swarm.join(seeder_owner, route);
                            if let Some(gs) = sender {
                                run_mut.swarm.register_sender(id, seeder_owner, gs, relay);
                            }
                        }
                    }
                    sync_swarm_localities(&mut s, id);
                }
            }
            let r = &s.runs[&id];
            // Conservative cold estimate. No global inventory exchange:
            // only a peer that proved the previous bundle prepared gets
            // a warm allowance. Keep relay overhead out of direct rates.
            let lane = &s.peers[&peer];
            let (path, rtt) = lane.conn.path();
            let relay = path != "direct";
            let warm = lane.last_scene == Some(r.bundle.digest);
            let missing = if let Some(index) = &r.slices {
                let units = r.scheduler.next_slice(owner, r.lanes(&s));
                index.estimate(warm, units, r.bundle.manifest.len)
            } else if warm {
                0
            } else {
                r.bundle.manifest.len
            };
            let rate = if relay { 4 << 20 } else { 64 << 20 };
            let first = r.scheduler.lane_estimate_s(owner, 1, missing, rate)
                + 3.0 * rtt.unwrap_or_default().as_secs_f64();
            let local = (r.scheduler.pending() + r.scheduler.in_flight()) as f64
                * r.scheduler.frame_seconds(Some(Owner::HOME));
            if !r.skips_home() && r.direct.is_none() && first > local {
                let run = s.runs.get_mut(&id).expect("active run");
                run.refusal.get_or_insert_with(|| serde_json::json!({
                    "reason":"transfer_slower_than_local", "worker":peer.to_string(),
                    "missing_bytes":missing, "estimated_worker_s":first, "remaining_local_s":local
                }));
                continue;
            }
            let calibrate = if r.skips_home() {
                r.spec.calibration != ba_protocol::farm::Calibration::Off
                    && r.remote_peer_count(&s) >= 2
            } else {
                r.direct.is_none()
                    && !self.exact(cohort, r.spec.recipe.device)
                    && r.spec.calibration != ba_protocol::farm::Calibration::Off
            };
            let (ext_bundles, remote_ext_specs) = if r.bundle.is_remote()
                && r.ext_bundles.is_empty()
                && r.remote_ext_specs.is_empty()
            {
                (Vec::new(), Vec::new())
            } else if r.bundle.manifest.bsg1_ocio().is_none()
                && !r.spec.extensions.bake_actors
                && !r.spec.extensions.required.is_empty()
            {
                if r.ext_bundles.contains_key(&peer) {
                    (
                        r.ext_bundles[&peer].clone(),
                        r.remote_ext_specs.get(&peer).cloned().unwrap_or_default(),
                    )
                } else {
                    let opts = self.ext_resolve_options(&r.spec.extensions.sources);
                    let peer_caps = [lane.ext_caps.clone()];
                    match crate::ext::resolve_plan_for_targets(
                        &r.spec.extensions.required,
                        &peer_caps,
                        &opts,
                    ) {
                        Ok(mut list) => {
                            let plan = list.pop().unwrap_or_default();
                            let run = s.runs.get_mut(&id).expect("active run");
                            run.ext_bundles.insert(peer, plan.local_bundles.clone());
                            run.remote_ext_specs
                                .insert(peer, plan.remote_specs.clone());
                            (plan.local_bundles, plan.remote_specs)
                        }
                        Err(err) => {
                            let run = s.runs.get_mut(&id).expect("active run");
                            run.declined.insert(owner.peer);
                            run.refusal.get_or_insert_with(|| {
                                serde_json::json!({
                                    "reason": "missing_extension",
                                    "worker": peer.to_string(),
                                    "detail": err.to_string(),
                                })
                            });
                            continue;
                        }
                    }
                }
            } else {
                (Vec::new(), Vec::new())
            };
            if !remote_ext_specs.is_empty()
                && !crate::broker::peer_metered(&s.peers[&peer].conn)
            {
                let run = s.runs.get_mut(&id).expect("active run");
                run.declined.insert(owner.peer);
                run.refusal.get_or_insert_with(|| {
                    serde_json::json!({
                        "reason": "missing_extension",
                        "worker": peer.to_string(),
                        "detail": "URL extension fetch requires METERED_ALPN worker",
                    })
                });
                continue;
            }
            let r = &s.runs[&id];
            let lane = &s.peers[&peer];
            let mut offer = Offer {
                reserved: None,
                slices: r.slices.clone(),
                remote_slices: r.remote_slices.clone(),
                slice_source: None,
                calibrate,
                source: r.bundle.digest,
                relay: r.relay.clone(),
                scope: Scope {
                    run: r.id,
                    offer: random(),
                    attempt: None,
                    ordinal: None,
                },
                bundle: r.bundle.for_device(cohort.device)?,
                ext_bundles,
                remote_ext_specs,
                cancel: r.cancel.clone(),
                owner,
                peer,
                profile: cohort.profile,
            };
            let route = effective_peer_route(peer, &lane.route, &lane.conn);
            if offer.slices.is_some() {
                let lanes = r.lanes(&s);
                let run = s.runs.get_mut(&id).context("missing run")?;
                if run.skips_home() && offer.calibrate {
                    if run.calibration_leader.is_none() {
                        run.calibration_leader = Some(owner.peer);
                        offer.calibrate = false;
                    } else if run.calibration_leader == Some(owner.peer) {
                        offer.calibrate = false;
                    }
                }
                let Some(lease) =
                    run.pull(owner, cohort.device, offer.calibrate, lanes, self.now())?
                else {
                    continue;
                };
                offer.reserved = Some(lease);
            }
            if let Some(route) = route {
                if let Some(p) = s.peers.get_mut(&peer) {
                    p.route = Some(route.clone());
                }
                s.runs.get_mut(&id).unwrap().swarm.join(owner, route);
            }
            sync_swarm_localities(&mut s, id);
            s.remember_lane(id, peer);
            {
                let p = s.peers.get_mut(&peer).context("fenced")?;
                // The offer owns this connection until Release. It isn't a
                // free warming lane while staging or waiting for a reference.
                p.state = "staging";
                p.meter.run = Some(id);
                p.reason = None;
                p.refusal = None;
            }
            self.0.changed.notify_waiters();
            return Ok(Some(offer));
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    async fn ensure_remote_exts_for_peer(
        &self,
        link: &mut Link,
        peer: EndpointId,
        owner: Owner,
        offer: Id,
        render_run: Option<Id>,
        specs: &[crate::ext::RemoteExtSpec],
        cancel: &CancellationToken,
    ) -> Result<ExtEnsureOutcome> {
        #[allow(clippy::large_enum_variant)]
        enum ExtAction {
            Stage(CachedRemoteExt),
            Wait(RemoteExtWatch),
            Build(RemoteExtWatchTx),
            WaitDc,
        }
        #[allow(clippy::large_enum_variant)]
        enum ExtStagePrep {
            Wait(std::pin::Pin<Box<tokio::sync::futures::OwnedNotified>>),
            Ready {
                candidates: Vec<(SourceTier, RemoteExtSeeder)>,
                peer_addr: EndpointAddr,
                secret: SecretKey,
                cluster_guard: Option<ExtClusterPullGuard>,
            },
        }
        #[allow(clippy::large_enum_variant)]
        enum ExtFetchEnd {
            Ready(CachedRemoteExt),
            Rejected(String),
            Cancelled,
        }
        #[allow(clippy::large_enum_variant)]
        enum PruneAction {
            Stage(CachedRemoteExt),
            Wait(RemoteExtWatch),
            Empty,
        }
        for spec in specs {
            if link.conn.alpn() != crate::wire::METERED_ALPN {
                return Ok(ExtEnsureOutcome::Rejected(
                    "URL extension fetch requires METERED_ALPN worker".to_owned(),
                ));
            }
            let key = crate::ext::canonical_remote_ext_key(spec);
            let mut waited_for_dc = false;
            'resolve: loop {
                let action = {
                    let mut s = self.lock();
                    let peer_loc = s
                        .peers
                        .get(&peer)
                        .map(|p| p.locality.clone())
                        .unwrap_or_default();
                    let live_seeders: Vec<(EndpointId, Owner)> = s
                        .peers
                        .iter()
                        .filter(|(_, p)| p.conn.open() && p.grant_sender.is_some())
                        .map(|(id, p)| (*id, p.owner))
                        .collect();
                    let pre = match s.remote_exts.get_mut(&key) {
                        Some(RemoteExtEntry::Ready(cached)) => {
                            cached
                                .seeders
                                .retain(|sid, sowner| live_seeders.contains(&(*sid, *sowner)));
                            if cached.seeders.is_empty() {
                                PruneAction::Empty
                            } else {
                                PruneAction::Stage(cached.clone())
                            }
                        }
                        Some(RemoteExtEntry::Building { rx, .. }) => {
                            PruneAction::Wait(rx.clone())
                        }
                        None => PruneAction::Empty,
                    };
                    let prefer_remote_builder = matches!(&pre, PruneAction::Empty)
                        && peer_loc.is_lan()
                        && !waited_for_dc
                        && render_run.is_some()
                        && s.peers.iter().any(|(sid, p)| {
                            *sid != peer
                                && p.conn.open()
                                && crate::broker::peer_metered(&p.conn)
                                && p.locality.is_remote()
                                && p.ext_caps.target == spec.target
                                && p.ext_caps.has_blood
                                && matches!(p.state, "idle" | "staging")
                        });
                    if prefer_remote_builder {
                        waited_for_dc = true;
                        s.remote_exts.remove(&key);
                        ExtAction::WaitDc
                    } else {
                        match pre {
                            PruneAction::Stage(cached) => ExtAction::Stage(cached),
                            PruneAction::Wait(rx) => ExtAction::Wait(rx),
                            PruneAction::Empty => {
                                s.remote_exts.remove(&key);
                                let (tx, rx) =
                                    tokio::sync::watch::channel::<Option<ExtBuildResult>>(None);
                                s.remote_exts.insert(
                                    key,
                                    RemoteExtEntry::Building {
                                        builder: peer,
                                        builder_owner: owner,
                                        rx,
                                    },
                                );
                                self.0.changed.notify_waiters();
                                ExtAction::Build(tx)
                            }
                        }
                    }
                };
                match action {
                    ExtAction::WaitDc => {
                        let changed = self.0.changed.notified();
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                return Ok(ExtEnsureOutcome::Cancelled);
                            }
                            _ = link.conn.closed() => bail!("disconnected"),
                            _ = timeout(Duration::from_millis(200), changed) => {}
                        }
                        continue 'resolve;
                    }
                    ExtAction::Wait(mut rx) => {
                        'wait: loop {
                            let current = rx.borrow().clone();
                            match current {
                                Some(Ok(_)) => break 'wait,
                                Some(Err(f)) if f.retryable => break 'wait,
                                Some(Err(f)) => {
                                    return Ok(ExtEnsureOutcome::Rejected(f.message));
                                }
                                None => {}
                            }
                            tokio::select! {
                                biased;
                                _ = cancel.cancelled() => {
                                    return Ok(ExtEnsureOutcome::Cancelled);
                                }
                                _ = link.conn.closed() => bail!("disconnected"),
                                res = rx.changed() => {
                                    if res.is_err() {
                                        break 'wait;
                                    }
                                }
                            }
                        }
                    }
                    ExtAction::Build(tx) => {
                        let mut guard = ExtBuildGuard {
                            home: self.clone(),
                            key,
                            peer,
                            owner,
                            tx,
                            completed: false,
                        };
                        let spec_bytes = crate::ext::encode_remote_ext_spec(spec)?;
                        let req_id = random();
                        link.send(Message::ExtFetch {
                            req_id,
                            offer,
                            spec: spec_bytes,
                        })
                        .await?;
                        let progress = Arc::new(std::sync::atomic::AtomicU64::new(0));
                        let fetch_progress = progress.clone();
                        let work = async {
                            loop {
                                let message = tokio::select! {
                                    biased;
                                    _ = cancel.cancelled() => {
                                        return Ok::<_, anyhow::Error>(ExtFetchEnd::Cancelled);
                                    }
                                    msg = link.recv() => msg?.1,
                                };
                                fetch_progress
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                match message {
                                    Message::Progress { attempt, .. } if attempt == req_id => {}
                                    Message::ExtReady {
                                        req_id: r,
                                        id,
                                        version,
                                        target,
                                        blake3,
                                        len,
                                        manifest_descriptor,
                                    } if r == req_id => {
                                        ensure!(id == spec.id, "remote extension id mismatch");
                                        ensure!(len > 0, "empty remote extension bundle");
                                        let manifest = Manifest::decode(&manifest_descriptor)?;
                                        ensure!(
                                            manifest.len == len,
                                            "remote extension manifest length mismatch"
                                        );
                                        ensure!(
                                            manifest.bsg1_ocio().is_none(),
                                            "remote extension manifest has native OCIO"
                                        );
                                        let cached = CachedRemoteExt {
                                            id,
                                            version,
                                            target,
                                            blake3,
                                            len,
                                            manifest,
                                            manifest_descriptor,
                                            seeders: BTreeMap::from([(peer, owner)]),
                                        };
                                        return Ok(ExtFetchEnd::Ready(cached));
                                    }
                                    Message::FailedDiagnostic {
                                        attempt,
                                        reason,
                                        diagnostic,
                                    } if attempt == req_id => {
                                        let detail = diagnostic.detail();
                                        let text = if detail.is_empty() {
                                            format!("remote worker failed: {reason:?}")
                                        } else {
                                            detail
                                        };
                                        return Ok(ExtFetchEnd::Rejected(text));
                                    }
                                    Message::Failed { attempt, reason } if attempt == req_id => {
                                        return Ok(ExtFetchEnd::Rejected(format!(
                                            "remote extension fetch failed: {reason:?}"
                                        )));
                                    }
                                    other => {
                                        bail!("unexpected message during ExtFetch: {other:?}");
                                    }
                                }
                            }
                        };
                        let end = transfer_with_progress(
                            work,
                            &progress,
                            |_| Ok(()),
                            STAGING_IDLE,
                        )
                        .await?;
                        match end {
                            ExtFetchEnd::Cancelled => {
                                return Ok(ExtEnsureOutcome::Cancelled);
                            }
                            ExtFetchEnd::Rejected(msg) => {
                                {
                                    let mut s = self.lock();
                                    let mine = matches!(
                                        s.remote_exts.get(&key),
                                        Some(RemoteExtEntry::Building {
                                            builder,
                                            builder_owner,
                                            ..
                                        }) if *builder == peer && *builder_owner == owner
                                    );
                                    if mine {
                                        s.remote_exts.remove(&key);
                                    }
                                }
                                guard.completed = true;
                                let _ = guard.tx.send(Some(Err(RemoteExtFailure {
                                    message: msg.clone(),
                                    retryable: false,
                                })));
                                self.0.changed.notify_waiters();
                                return Ok(ExtEnsureOutcome::Rejected(msg));
                            }
                            ExtFetchEnd::Ready(cached) => {
                                {
                                    let mut s = self.lock();
                                    s.remote_exts
                                        .insert(key, RemoteExtEntry::Ready(cached.clone()));
                                    if let Some(p) =
                                        s.peers.get_mut(&peer).filter(|p| p.owner == owner)
                                    {
                                        for chunk in &cached.manifest.chunks {
                                            p.cached_chunks.insert(chunk.blake3);
                                        }
                                    }
                                }
                                guard.completed = true;
                                let _ = guard.tx.send(Some(Ok(cached)));
                                self.0.changed.notify_waiters();
                                break 'resolve;
                            }
                        }
                    }
                    ExtAction::Stage(cached) => {
                        if cached.seeders.get(&peer) == Some(&owner) {
                            let req_id = random();
                            let seed_run = random();
                            link.send(Message::ExtStage {
                                run: seed_run,
                                req_id,
                                offer,
                                id: cached.id.clone(),
                                blake3: cached.blake3,
                                len: cached.len,
                                manifest_descriptor: cached.manifest_descriptor.clone(),
                            })
                            .await?;
                            match await_ext_stage(link, req_id, cancel).await? {
                                ExtStageEnd::Staged { blake3, peer_bytes } => {
                                    ensure!(
                                        blake3 == cached.blake3,
                                        "remote extension staging hash mismatch for {} {} ({})",
                                        cached.id,
                                        cached.version,
                                        cached.target
                                    );
                                    self.record_ext_staged(
                                        key,
                                        peer,
                                        peer,
                                        owner,
                                        &cached,
                                        render_run,
                                        peer_bytes,
                                    );
                                    break 'resolve;
                                }
                                ExtStageEnd::Cancelled => {
                                    return Ok(ExtEnsureOutcome::Cancelled);
                                }
                                ExtStageEnd::Failed(_) => {
                                    let mut s = self.lock();
                                    s.drop_remote_ext_seeder(key, peer, owner);
                                    drop(s);
                                    self.0.changed.notify_waiters();
                                    continue 'resolve;
                                }
                            }
                        }
                        let prep = {
                            let mut s = self.lock();
                            let peer_ok = s
                                .peers
                                .get(&peer)
                                .is_some_and(|p| p.owner == owner && p.conn.open());
                            if !peer_ok {
                                bail!("fenced");
                            }
                            let peer_loc = s
                                .peers
                                .get(&peer)
                                .map(|p| p.locality.clone())
                                .unwrap_or_default();
                            let mut candidates: Vec<(SourceTier, RemoteExtSeeder)> = Vec::new();
                            let mut drop_seeders: Vec<(EndpointId, Owner)> = Vec::new();
                            for (&sid, &sowner) in &cached.seeders {
                                if sid == peer {
                                    continue;
                                }
                                let Some(p) = s.peers.get(&sid) else {
                                    drop_seeders.push((sid, sowner));
                                    continue;
                                };
                                if p.owner != sowner
                                    || !p.conn.open()
                                    || p.grant_sender.is_none()
                                {
                                    drop_seeders.push((sid, sowner));
                                    continue;
                                }
                                let Some(route) =
                                    effective_peer_route(sid, &p.route, &p.conn)
                                else {
                                    drop_seeders.push((sid, sowner));
                                    continue;
                                };
                                let Some(sender) = p.grant_sender.clone() else {
                                    drop_seeders.push((sid, sowner));
                                    continue;
                                };
                                let tier = source_tier(&peer_loc, &p.locality);
                                candidates.push((tier, (sid, sowner, route, sender)));
                            }
                            candidates.sort_by_key(|(tier, candidate)| (*tier, candidate.0));
                            let has_same_cluster = candidates
                                .iter()
                                .any(|(tier, _)| matches!(tier, SourceTier::SameCluster));
                            let Some(peer_addr) = s
                                .peers
                                .get(&peer)
                                .filter(|p| p.owner == owner)
                                .and_then(|p| effective_peer_route(peer, &p.route, &p.conn))
                            else {
                                return Ok(ExtEnsureOutcome::Rejected(
                                    "worker has no route for P2P extension transfer"
                                        .to_owned(),
                                ));
                            };
                            for (_, (sid, _, route, _)) in &candidates {
                                if let Some(p) = s.peers.get_mut(sid) {
                                    p.route = Some(route.clone());
                                }
                            }
                            if let Some(p) = s.peers.get_mut(&peer) {
                                p.route = Some(peer_addr.clone());
                            }
                            for (sid, sowner) in drop_seeders {
                                s.drop_remote_ext_seeder(key, sid, sowner);
                            }
                            let secret = s.trust.key();
                            let wait = if !has_same_cluster
                                && let Some((puller, notify)) = s
                                    .inflight_ext_cluster_pulls
                                    .get(&(key, peer_loc.cluster_id.clone()))
                                && *puller != peer
                                && s.peers.get(puller).is_some_and(|p| p.conn.open())
                            {
                                let mut fut = Box::pin(notify.clone().notified_owned());
                                fut.as_mut().enable();
                                Some(fut)
                            } else {
                                None
                            };
                            if let Some(fut) = wait {
                                ExtStagePrep::Wait(fut)
                            } else {
                                let cluster_guard = if has_same_cluster {
                                    None
                                } else {
                                    let notify = Arc::new(tokio::sync::Notify::new());
                                    s.inflight_ext_cluster_pulls.insert(
                                        (key, peer_loc.cluster_id.clone()),
                                        (peer, notify.clone()),
                                    );
                                    Some(ExtClusterPullGuard {
                                        home: self.clone(),
                                        key,
                                        cluster_id: peer_loc.cluster_id.clone(),
                                        puller: peer,
                                        notify,
                                    })
                                };
                                ExtStagePrep::Ready {
                                    candidates,
                                    peer_addr,
                                    secret,
                                    cluster_guard,
                                }
                            }
                        };
                        let (candidates, peer_addr, secret, _cluster_guard) = match prep {
                            ExtStagePrep::Wait(mut fut) => {
                                tokio::select! {
                                    biased;
                                    _ = cancel.cancelled() => {
                                        return Ok(ExtEnsureOutcome::Cancelled);
                                    }
                                    _ = link.conn.closed() => bail!("disconnected"),
                                    _ = &mut fut => {}
                                }
                                continue 'resolve;
                            }
                            ExtStagePrep::Ready {
                                candidates,
                                peer_addr,
                                secret,
                                cluster_guard,
                            } => (candidates, peer_addr, secret, cluster_guard),
                        };
                        if candidates.is_empty() {
                            let mut s = self.lock();
                            let remove = s.remote_exts.get(&key).is_some_and(|entry| match entry {
                                RemoteExtEntry::Ready(entry) => entry.seeders.is_empty(),
                                _ => false,
                            });
                            if remove {
                                s.remote_exts.remove(&key);
                            }
                            drop(s);
                            self.0.changed.notify_waiters();
                            continue 'resolve;
                        }
                        let mut attempted = false;
                        let mut last_err: Option<String> = None;
                        let mut staged = false;
                        for (_, (sid, sowner, saddr, ssender)) in candidates {
                            let seed_run = random();
                            let Some((grant, chunks_bytes, scope)) =
                                crate::swarm::sign_seed_chunks_grant(
                                    seed_run,
                                    &[
                                        (saddr, sowner.epoch),
                                        (peer_addr.clone(), owner.epoch),
                                    ],
                                    &cached.manifest.chunks,
                                    sid,
                                    &secret,
                                )?
                            else {
                                let mut s = self.lock();
                                s.drop_remote_ext_seeder(key, sid, sowner);
                                continue;
                            };
                            let relay = Arc::new(std::sync::atomic::AtomicU64::new(0));
                            let Ok(r_seeder) = ssender.grant_seed_chunks(
                                seed_run,
                                grant.clone(),
                                chunks_bytes.clone(),
                                relay.clone(),
                                scope.clone(),
                            ) else {
                                let mut s = self.lock();
                                s.drop_remote_ext_seeder(key, sid, sowner);
                                continue;
                            };
                            let r_peer =
                                link.grant_seed_chunks(seed_run, grant, chunks_bytes, relay, scope)?;
                            let req_id = random();
                            link.send(Message::ExtStage {
                                run: seed_run,
                                req_id,
                                offer,
                                id: cached.id.clone(),
                                blake3: cached.blake3,
                                len: cached.len,
                                manifest_descriptor: cached.manifest_descriptor.clone(),
                            })
                            .await?;
                            attempted = true;
                            match await_ext_stage(link, req_id, cancel).await? {
                                ExtStageEnd::Cancelled => {
                                    drop(r_peer);
                                    drop(r_seeder);
                                    return Ok(ExtEnsureOutcome::Cancelled);
                                }
                                ExtStageEnd::Staged { blake3, peer_bytes } => {
                                    ensure!(
                                        blake3 == cached.blake3,
                                        "remote extension staging hash mismatch for {} {} ({})",
                                        cached.id,
                                        cached.version,
                                        cached.target
                                    );
                                    self.record_ext_staged(
                                        key,
                                        sid,
                                        peer,
                                        owner,
                                        &cached,
                                        render_run,
                                        peer_bytes,
                                    );
                                    drop(r_peer);
                                    drop(r_seeder);
                                    staged = true;
                                    break;
                                }
                                ExtStageEnd::Failed(msg) => {
                                    {
                                        let mut s = self.lock();
                                        s.drop_remote_ext_seeder(key, sid, sowner);
                                    }
                                    self.0.changed.notify_waiters();
                                    last_err = Some(msg);
                                    drop(r_peer);
                                    drop(r_seeder);
                                }
                            }
                        }
                        if staged {
                            break 'resolve;
                        }
                        if attempted {
                            let mut s = self.lock();
                            let empty = match s.remote_exts.get(&key) {
                                Some(RemoteExtEntry::Ready(entry)) => entry.seeders.is_empty(),
                                _ => true,
                            };
                            if empty {
                                if matches!(
                                    s.remote_exts.get(&key),
                                    Some(RemoteExtEntry::Ready(_))
                                ) {
                                    s.remote_exts.remove(&key);
                                }
                                drop(s);
                                self.0.changed.notify_waiters();
                                let message = match last_err {
                                    Some(message) => message,
                                    None => "remote extension seeding failed".to_owned(),
                                };
                                return Ok(ExtEnsureOutcome::Rejected(message));
                            }
                            drop(s);
                        }
                    }
                }
            }
        }
        Ok(ExtEnsureOutcome::Ok)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_ext_staged(
        &self,
        key: Hash,
        source: EndpointId,
        peer: EndpointId,
        owner: Owner,
        cached: &CachedRemoteExt,
        render_run: Option<Id>,
        peer_bytes: u64,
    ) {
        {
            let mut s = self.lock();
            if let Some(RemoteExtEntry::Ready(entry)) = s.remote_exts.get_mut(&key) {
                entry.seeders.insert(peer, owner);
            }
            if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                p.peer_bytes += peer_bytes;
                for chunk in &cached.manifest.chunks {
                    p.cached_chunks.insert(chunk.blake3);
                }
            }
            self.record_p2p_edge(&mut s, *source.as_bytes(), *peer.as_bytes(), peer_bytes);
            if let Some(rid) = render_run
                && let Some(r) = s.runs.get_mut(&rid)
            {
                r.peer_bytes += peer_bytes;
            }
        }
        self.0
            .pod_to_pod_bytes
            .fetch_add(peer_bytes, std::sync::atomic::Ordering::Relaxed);
        self.0.changed.notify_waiters();
    }

    async fn conversation(&self, link: &mut Link, owner: Owner, cohort: Cohort) -> Result<()> {
        let peer = link.conn.remote_id();
        {
            let mut s = self.lock();
            if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                p.grant_sender = Some(link.grant_sender());
            }
        }
        let mut ready = None;
        loop {
            let changed = self.0.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if ready == Some(true)
                && let Some(op) = self.select_remote_op(peer, owner, cohort)?
            {
                let op_id = match &op {
                    SelectedRemoteOp::Run(sel) => sel.id,
                    SelectedRemoteOp::Pull(sel) => sel.id,
                };
                let res = match op {
                    SelectedRemoteOp::Run(sel) => {
                        self.drive_remote_run(link, peer, owner, sel).await
                    }
                    SelectedRemoteOp::Pull(sel) => {
                        self.drive_pull_scene(link, peer, owner, sel).await
                    }
                };
                match res {
                    Ok(new_ready) => {
                        ready = Some(new_ready);
                        continue;
                    }
                    Err(err) => {
                        self.fail_remote_op(op_id, format!("{err:#}"));
                        return Err(err);
                    }
                }
            }
            if ready == Some(true)
                && let Some(mut offer) = self.select(peer, owner, cohort)?
            {
                if !offer.remote_ext_specs.is_empty() {
                    let outcome = self
                        .ensure_remote_exts_for_peer(
                            link,
                            peer,
                            owner,
                            offer.scope.offer,
                            Some(offer.scope.run),
                            &offer.remote_ext_specs,
                            &offer.cancel,
                        )
                        .await?;
                    match outcome {
                        ExtEnsureOutcome::Ok => {}
                        ExtEnsureOutcome::Rejected(msg) => {
                            self.release(&offer, Reason::Failed, None);
                            {
                                let mut s = self.lock();
                                if let Some(r) = s.runs.get_mut(&offer.scope.run) {
                                    r.declined.insert(owner.peer);
                                    r.refusal = Some(serde_json::json!({
                                        "reason": "missing_extension",
                                        "worker": peer.to_string(),
                                        "detail": msg,
                                    }));
                                }
                                if let Some(p) =
                                    s.peers.get_mut(&peer).filter(|p| p.owner == owner)
                                {
                                    p.state = "idle";
                                    p.meter.run = None;
                                    p.reason = None;
                                    p.refusal = None;
                                }
                            }
                            self.0.changed.notify_waiters();
                            ready = Some(true);
                            continue;
                        }
                        ExtEnsureOutcome::Cancelled => return Ok(()),
                    }
                }
                let cancelled = offer.cancel.clone();
                let stopped = tokio::select! {
                    biased;
                    _=cancelled.cancelled()=>true,
                    res=self.offer(link,&mut offer)=>{
                        if cancelled.is_cancelled() {
                            true
                        } else if let Err(err) = res {
                            if err.is::<crate::transfer::RelayBudget>() {
                                // Fence the partially consumed credit exchange and
                                // keep this lane from retrying the same run.
                                self.release(&offer, Reason::RelayBudget, None);
                            }
                            return Err(err);
                        } else {
                            false
                        }
                    }
                };
                if stopped {
                    // Fence first. Don't reuse a stream possibly in the middle of
                    // a credit exchange. A new Resume has a fresh epoch.
                    let _ = link
                        .send(Message::Cancel {
                            run: offer.scope.run,
                            attempt: None,
                        })
                        .await;
                    let _ = timeout(Duration::from_secs(5), async {
                        while let Ok((_, m)) = link.recv().await {
                            if matches!(m, Message::Stopped { .. }) {
                                break;
                            }
                        }
                    })
                    .await;
                    return Ok(());
                }
                link.send(Message::Release {
                    offer: offer.scope.offer,
                })
                .await?;
                {
                    let mut s = self.lock();
                    if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                        p.state = "warming";
                    }
                    self.0.changed.notify_waiters();
                }
                ready = None;
                continue;
            }
            let message = tokio::select! {
                _=&mut changed=>continue,
                msg=link.recv()=>msg?.1,
            };
            match message {
                Message::Error {
                    reason: reason @ (Reason::NoSandbox | Reason::CacheFull),
                } => {
                    {
                        let mut s = self.lock();
                        let p = s
                            .peers
                            .get_mut(&peer)
                            .filter(|p| p.owner == owner)
                            .context("fenced")?;
                        p.state = "unavailable";
                        p.reason = Some(if reason == Reason::CacheFull {
                            "cache_full"
                        } else {
                            "no_sandbox"
                        });
                        self.0.changed.notify_waiters();
                    }
                    return Ok(());
                }
                Message::FlushResult {
                    run,
                    offer,
                    attempt,
                    ordinal,
                    frame,
                    profile,
                    w,
                    h,
                    format,
                    len,
                    sha256,
                    chunk_table_root,
                    timing_ms,
                    outbox_remaining,
                } => {
                    self.handle_direct_flush(
                        link,
                        peer,
                        owner,
                        DirectFlush {
                            run,
                            offer,
                            attempt,
                            ordinal,
                            frame,
                            profile,
                            w,
                            h,
                            format,
                            len,
                            sha256,
                            chunk_table_root,
                            timing_ms,
                            outbox_remaining,
                        },
                    )
                    .await?;
                    continue;
                }
                Message::ResumeLease {
                    run,
                    attempt,
                    outbox_frames,
                    ..
                } => {
                    let renewed = {
                        let mut s = self.lock();
                        let now = self.now();
                        if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                            p.outbox_frames =
                                outbox_frames.min(crate::outbox::MAX_OUTBOX_ENTRIES as u32);
                        }
                        let renewed = s.runs.get_mut(&run).is_some_and(|r| {
                            if r.cancel.is_cancelled() {
                                return false;
                            }
                            let sched = r.authority_mut(owner);
                            if sched.renew(owner, attempt, now) {
                                true
                            } else {
                                sched.expire(now);
                                false
                            }
                        });
                        self.0.changed.notify_waiters();
                        renewed
                    };
                    if renewed {
                        link.send(Message::Renew {
                            attempt,
                            ttl_ms: LEASE_MS,
                        })
                        .await?;
                    } else {
                        link.send(Message::Cancel {
                            run,
                            attempt: Some(attempt),
                        })
                        .await?;
                    }
                    continue;
                }
                Message::Locality { cluster_id } => {
                    let loc = Locality::parse(&cluster_id)?;
                    {
                        let mut s = self.lock();
                        if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                            p.locality.clone_from(&loc);
                        }
                        for r in s.runs.values_mut() {
                            if r.swarm.participants.contains_key(&owner) {
                                r.swarm.set_locality(owner, loc.clone());
                            }
                        }
                    }
                    self.0.changed.notify_waiters();
                    continue;
                }
                Message::Cache {
                    offer,
                    used,
                    budget,
                } if crate::wire::metered(link.conn.alpn()) && offer == [0; 16] => {
                    {
                        let mut s = self.lock();
                        if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                            p.meter.used = used;
                            p.meter.budget = budget;
                        }
                    }
                    self.0.changed.notify_waiters();
                    continue;
                }
                Message::Ready {
                    lane: 0,
                    caps_rev: 1,
                    credit: credit @ 0..=1,
                } => {
                    ready = Some(credit == 1);
                    self.credit(peer, owner, Some(credit == 1))?;
                }
                Message::Warming => {
                    ready = None;
                    self.credit(peer, owner, None)?;
                }
                _ => bail!("expected ready"),
            }
        }
    }

    async fn handle_direct_flush(
        &self,
        link: &mut Link,
        peer: EndpointId,
        owner: Owner,
        f: DirectFlush,
    ) -> Result<()> {
        let clamped_outbox = f
            .outbox_remaining
            .min(crate::outbox::MAX_OUTBOX_ENTRIES as u32);
        {
            let mut s = self.lock();
            if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                p.outbox_frames = clamped_outbox;
            }
            self.0.changed.notify_waiters();
        }
        match self.classify_flush(peer, owner, f.run, f.attempt, f.ordinal, f.profile) {
            crate::broker::FlushCheck::Discard(reason) => {
                link.send(Message::FlushDiscard {
                    attempt: f.attempt,
                    ordinal: f.ordinal,
                    reason,
                })
                .await?;
                return Ok(());
            }
            crate::broker::FlushCheck::AlreadyCommitted(done_hash) => {
                link.send(Message::Committed {
                    attempt: f.attempt,
                    ordinal: f.ordinal,
                    sha256: done_hash,
                })
                .await?;
                return Ok(());
            }
            crate::broker::FlushCheck::NeedBytes { unit, recipe } => {
                ensure!(
                    f.format == 1
                        && unit.frame == f.frame
                        && recipe.dimensions() == Some([f.w, f.h])
                        && (1..=crate::wire::MAX_RESULT_BYTES).contains(&f.len),
                    "invalid flush receipt"
                );
                let (relay_counter, run_cancel) = {
                    let s = self.lock();
                    let r = s.runs.get(&f.run).context("run closed")?;
                    (r.relay.clone(), r.cancel.clone())
                };
                let mut traffic = Traffic {
                    relay_bytes: relay_counter,
                    #[cfg(feature = "test-hooks")]
                    uplink: self.0.uplink.lock().unwrap().clone(),
                    ..Default::default()
                };
                let scope = Scope {
                    run: f.run,
                    offer: f.offer,
                    attempt: Some(f.attempt),
                    ordinal: Some(f.ordinal),
                };
                let before = traffic.output;
                let flush_progress = traffic.progress.clone();
                let transfer = async {
                    let table = traffic
                        .receive_result(
                            link,
                            scope,
                            0,
                            Expected::Descriptor(f.chunk_table_root, None),
                        )
                        .await?;
                    let manifest = Manifest::decode(&table)?;
                    ensure!(
                        manifest.bsg1_ocio().is_none()
                            && manifest.sha256 == f.sha256
                            && manifest.len == f.len
                            && manifest.recipe == recipe,
                        "wrong flush table"
                    );
                    let mut download = self.track(owner, "frame_download", f.len);
                    let mut image = Vec::with_capacity(f.len.min(1 << 20) as usize);
                    for (i, chunk) in manifest.chunks.iter().enumerate() {
                        let data = traffic
                            .receive_result(link, scope, i as u32, Expected::Chunk(*chunk))
                            .await?;
                        download.advance(data.len() as u64);
                        image.extend_from_slice(&data);
                    }
                    tokio::task::spawn_blocking(move || {
                        manifest.verify(&image)?;
                        Ok::<_, anyhow::Error>(image)
                    })
                    .await?
                };
                let image = tokio::select! {
                    biased;
                    _ = run_cancel.cancelled() => {
                        link.send(Message::FlushDiscard {
                            attempt: f.attempt,
                            ordinal: f.ordinal,
                            reason: Reason::Cancelled,
                        })
                        .await?;
                        return Ok(());
                    }
                    res = transfer_with_progress(
                        transfer,
                        &flush_progress,
                        |progressed| {
                            let mut s = self.lock();
                            if let Some(r) = s.runs.get_mut(&f.run) {
                                let now = self.now();
                                if progressed {
                                    let _ = r.scheduler.note_progress(owner, f.attempt, now);
                                }
                                r.scheduler.renew_owner(owner, now);
                            }
                            Ok(())
                        },
                        STAGING_IDLE,
                    ) => res?,
                };
                let outcome = self
                    .commit_flush(f.run, owner, f.attempt, unit, f.sha256, image, f.timing_ms)
                    .await?;
                let digest = match outcome {
                    crate::broker::FlushCommit::Committed(h)
                    | crate::broker::FlushCommit::Duplicate(h) => h,
                    crate::broker::FlushCommit::StaleRejected => {
                        link.send(Message::FlushDiscard {
                            attempt: f.attempt,
                            ordinal: f.ordinal,
                            reason: Reason::StaleLease,
                        })
                        .await?;
                        return Ok(());
                    }
                };
                if let Some(r) = self.lock().runs.get_mut(&f.run) {
                    r.output += traffic.output - before;
                }
                {
                    let mut s = self.lock();
                    if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                        p.outbox_frames = clamped_outbox.saturating_sub(1);
                    }
                    self.0.changed.notify_waiters();
                }
                link.send(Message::Committed {
                    attempt: f.attempt,
                    ordinal: f.ordinal,
                    sha256: digest,
                })
                .await?;
            }
        }
        Ok(())
    }

    async fn handle_mesh_stream(
        &self,
        relay_conn: Connection,
        rx: iroh::endpoint::RecvStream,
        tx: iroh::endpoint::SendStream,
        relay_peer: EndpointId,
        header: crate::mesh::MeshUpstreamHeader,
    ) -> Result<()> {
        let source = header.source;
        ensure!(source != relay_peer, "self relay refused");

        {
            let mut active = self.0.active_mesh_sources.lock().unwrap();
            ensure!(active.insert(source), "duplicate mesh source tunnel");
        }
        struct SourceGuard(Home, EndpointId);
        impl Drop for SourceGuard {
            fn drop(&mut self) {
                self.0.0.active_mesh_sources.lock().unwrap().remove(&self.1);
            }
        }
        let _source_guard = SourceGuard(self.clone(), source);

        {
            let mut s = self.lock();
            ensure!(s.handshakes.insert(source), "concurrent handshake");
        }
        struct HandshakeGuard(Home, EndpointId);
        impl Drop for HandshakeGuard {
            fn drop(&mut self) {
                self.0.lock().handshakes.remove(&self.1);
            }
        }
        let hs_guard = HandshakeGuard(self.clone(), source);

        let (home_key, cohort, cloud) = {
            let s = self.lock();
            self.verify_mesh_auth_locked(&s, relay_peer, source, header.run, &header.grant_sig)?
        };

        let epoch = u64::from_be_bytes(random()).max(1);
        let owner = Owner::new(*source.as_bytes(), epoch);
        let mut channel = crate::mesh::MeshChannel::accept_home(
            rx, tx, home_key, header.run, source, relay_peer, epoch,
        )
        .await?;
        drop(hs_guard);
        ensure!(
            channel.remote_profile == cohort.profile,
            "mesh profile mismatch"
        );

        let close = CancellationToken::new();
        let (cancel, grant_cancel, relay_budget) = {
            let mut s = self.lock();
            let (_, verified_cohort, verified_cloud) = self.verify_mesh_auth_locked(
                &s,
                relay_peer,
                source,
                header.run,
                &header.grant_sig,
            )?;
            ensure!(
                verified_cohort == cohort && verified_cloud == cloud,
                "mesh identity changed during handshake"
            );
            ensure!(
                !s.peers
                    .get(&source)
                    .is_some_and(|old| old.conn.open() && old.conn.relay_peer().is_none()),
                "direct connection already active"
            );
            let (cancel, grant_cancel, relay_budget) = {
                let r = s.runs.get(&header.run).context("mesh run closed")?;
                (r.cancel.clone(), r.swarm.cancel_token(), r.relay.clone())
            };
            ensure!(
                self.register_locked(
                    &mut s,
                    source,
                    owner,
                    cohort,
                    PeerLink::Mesh {
                        close: close.clone(),
                        relay: relay_peer,
                    },
                    Default::default(),
                    cloud,
                    None,
                    None,
                    Default::default(),
                )?,
                "mesh register refused"
            );
            (cancel, grant_cancel, relay_budget)
        };

        let result = self
            .mesh_conversation(
                &mut channel,
                relay_conn,
                source,
                owner,
                relay_peer,
                header.run,
                close,
                cancel,
                grant_cancel,
                relay_budget,
            )
            .await;
        if result.is_ok() {
            self.disconnect(source, owner);
        } else if self.disconnect_unclean(source, owner) {
            self.spawn_grace_monitor(source, owner);
        }
        result
    }

    fn verify_mesh_auth_locked(
        &self,
        s: &State,
        relay_peer: EndpointId,
        source: EndpointId,
        run_id: Id,
        grant_sig: &[u8; 64],
    ) -> Result<(iroh::SecretKey, Cohort, Option<Id>)> {
        let r = s.runs.get(&run_id).context("mesh run closed")?;
        ensure!(
            !r.cancel.is_cancelled()
                && !r.scheduler.complete()
                && r.swarm.verify_mesh(relay_peer, source, grant_sig),
            "unauthorized mesh grant"
        );
        let relay = s.peers.get(&relay_peer).context("relay peer offline")?;
        ensure!(
            relay.conn.open()
                && relay.conn.relay_peer().is_none()
                && self.allowed(s, relay_peer, relay.owner, r),
            "relay peer unauthorized"
        );
        let cloud = self.resume(s, source)?;
        ensure!(r.includes_peer(source, cloud), "mesh peer not in run");
        ensure!(
            r.access_current(self)
                && match cloud {
                    Some(grant) => self.cloud_bound(s, source, grant),
                    None => r.lan_grant().is_some_and(|g| s.trust.allowed(source, g)),
                },
            "mesh peer grant expired or revoked"
        );
        let peer = s.peers.get(&source).context("mesh peer unknown")?;
        Ok((s.trust.key(), peer.cohort, cloud))
    }

    #[allow(clippy::too_many_arguments)]
    async fn mesh_conversation<R, W>(
        &self,
        ch: &mut crate::mesh::MeshChannel<R, W>,
        relay_conn: Connection,
        peer: EndpointId,
        owner: Owner,
        relay_peer: EndpointId,
        run_id: Id,
        close: CancellationToken,
        cancel: CancellationToken,
        grant_cancel: CancellationToken,
        relay_budget: Arc<std::sync::atomic::AtomicU64>,
    ) -> Result<()>
    where
        R: tokio::io::AsyncRead + Unpin,
        W: tokio::io::AsyncWrite + Unpin,
    {
        let mut active_attempts: BTreeSet<Id> = BTreeSet::new();
        let mut render_deadline: Option<tokio::time::Instant> = {
            let s = self.lock();
            s.runs
                .get(&run_id)
                .is_some_and(|r| !r.scheduler.held_by(owner).is_empty())
                .then(|| tokio::time::Instant::now() + Duration::from_secs(600))
        };
        let mut beat = tokio::time::interval(BEAT);
        beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            let msg = tokio::select! {
                biased;
                _ = close.cancelled() => return Ok(()),
                _ = grant_cancel.cancelled() => {
                    let _ = ch.send_msg(&crate::mesh::MeshMsg::Cancel { run: run_id, attempt: None }).await;
                    return Ok(());
                }
                _ = cancel.cancelled() => {
                    let _ = ch.send_msg(&crate::mesh::MeshMsg::Cancel { run: run_id, attempt: None }).await;
                    return Ok(());
                }
                _ = async {
                    match render_deadline {
                        Some(d) => tokio::time::sleep_until(d).await,
                        None => std::future::pending().await,
                    }
                } => {
                    bail!("mesh render deadline exceeded");
                }
                _ = beat.tick() => {
                    let (still_live, renewed) = {
                        let mut s = self.lock();
                        let Some(r) = s.runs.get_mut(&run_id) else {
                            return Ok(());
                        };
                        if r.cancel.is_cancelled() || r.scheduler.complete() {
                            (false, Vec::new())
                        } else if render_deadline.is_some() {
                            let renewed = r.scheduler.renew_owner(owner, self.now());
                            (true, renewed)
                        } else {
                            (true, Vec::new())
                        }
                    };
                    if !still_live {
                        return Ok(());
                    }
                    for attempt in renewed {
                        ch.send_msg(&crate::mesh::MeshMsg::Renew {
                            attempt,
                            ttl_ms: LEASE_MS,
                        })
                        .await?;
                    }
                    continue;
                }
                msg = ch.recv_msg() => msg?,
            };
            match msg {
                crate::mesh::MeshMsg::Ping { nonce } => {
                    ch.send_msg(&crate::mesh::MeshMsg::Pong { nonce }).await?;
                }
                crate::mesh::MeshMsg::Pong { .. } => {}
                crate::mesh::MeshMsg::UpgradeDirect => {
                    return Ok(());
                }
                crate::mesh::MeshMsg::FlushFrame {
                    run,
                    attempt,
                    ordinal,
                    frame,
                    profile,
                    w,
                    h,
                    len,
                    sha256,
                    timing_ms,
                    outbox_remaining,
                    ..
                } => {
                    ensure!(run == run_id, "wrong mesh run");
                    let clamped_outbox =
                        outbox_remaining.min(crate::outbox::MAX_OUTBOX_ENTRIES as u32);
                    {
                        let mut s = self.lock();
                        if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                            p.outbox_frames = clamped_outbox;
                        }
                        self.0.changed.notify_waiters();
                    }
                    match self.classify_flush(peer, owner, run, attempt, ordinal, profile) {
                        crate::broker::FlushCheck::Discard(reason) => {
                            ch.send_msg(&crate::mesh::MeshMsg::FlushDiscard {
                                attempt,
                                ordinal,
                                reason_code: reason.code(),
                            })
                            .await?;
                        }
                        crate::broker::FlushCheck::AlreadyCommitted(done_hash) => {
                            ch.send_msg(&crate::mesh::MeshMsg::Committed {
                                attempt,
                                ordinal,
                                sha256: done_hash,
                            })
                            .await?;
                        }
                        crate::broker::FlushCheck::NeedBytes { unit, recipe } => {
                            ensure!(
                                unit.frame == frame
                                    && recipe.dimensions() == Some([w, h])
                                    && (1..=crate::wire::MAX_RESULT_BYTES).contains(&len),
                                "invalid mesh flush metadata"
                            );
                            if crate::endpoint::path(&relay_conn).0 != "direct" {
                                let traffic = Traffic {
                                    relay_bytes: relay_budget.clone(),
                                    ..Default::default()
                                };
                                traffic.charge_mesh_relay(len)?;
                            }
                            ch.send_msg(&crate::mesh::MeshMsg::NeedChunks { attempt, ordinal })
                                .await?;
                            let mut image = Vec::with_capacity(len.min(1 << 20) as usize);
                            let max_chunks = len.div_ceil(crate::mesh::MESH_CHUNK_BYTES as u64) + 1;
                            let mut chunks_seen = 0u64;
                            let mut transfer_deadline =
                                tokio::time::Instant::now() + STAGING_IDLE;
                            while (image.len() as u64) < len {
                                let chunk_msg = tokio::select! {
                                    biased;
                                    _ = close.cancelled() => return Ok(()),
                                    _ = grant_cancel.cancelled() => {
                                        let _ = ch.send_msg(&crate::mesh::MeshMsg::Cancel { run: run_id, attempt: None }).await;
                                        return Ok(());
                                    }
                                    _ = cancel.cancelled() => {
                                        let _ = ch.send_msg(&crate::mesh::MeshMsg::Cancel { run: run_id, attempt: None }).await;
                                        return Ok(());
                                    }
                                    _ = tokio::time::sleep_until(transfer_deadline) => {
                                        bail!("mesh flush transfer timeout");
                                    }
                                    _ = beat.tick() => {
                                        let mut s = self.lock();
                                        if let Some(r) = s.runs.get_mut(&run_id) {
                                            r.scheduler.renew_owner(owner, self.now());
                                        }
                                        continue;
                                    }
                                    msg = ch.recv_msg() => msg?,
                                };
                                match chunk_msg {
                                    crate::mesh::MeshMsg::Ping { nonce } => {
                                        ch.send_msg(&crate::mesh::MeshMsg::Pong { nonce }).await?;
                                        continue;
                                    }
                                    crate::mesh::MeshMsg::Pong { .. } => continue,
                                    crate::mesh::MeshMsg::Chunk {
                                        attempt: a,
                                        ordinal: o,
                                        offset,
                                        data,
                                    } => {
                                        chunks_seen += 1;
                                        ensure!(
                                            chunks_seen <= max_chunks,
                                            "excessive mesh chunk count"
                                        );
                                        ensure!(
                                            a == attempt
                                                && o == ordinal
                                                && offset == image.len() as u64
                                                && (image.len() as u64)
                                                    .checked_add(data.len() as u64)
                                                    .is_some_and(|n| n <= len),
                                            "invalid mesh chunk offset/length"
                                        );
                                        image.extend_from_slice(&data);
                                        transfer_deadline =
                                            tokio::time::Instant::now() + STAGING_IDLE;
                                    }
                                    other => bail!("expected mesh chunk, got {other:?}"),
                                }
                            }
                            let outcome = tokio::select! {
                                biased;
                                _ = grant_cancel.cancelled() => return Ok(()),
                                _ = close.cancelled() => return Ok(()),
                                res = self.commit_flush(run, owner, attempt, unit, sha256, image, timing_ms) => res?,
                            };
                            let digest = match outcome {
                                crate::broker::FlushCommit::Committed(h)
                                | crate::broker::FlushCommit::Duplicate(h) => h,
                                crate::broker::FlushCommit::StaleRejected => {
                                    active_attempts.remove(&attempt);
                                    render_deadline = if active_attempts.is_empty() {
                                        None
                                    } else {
                                        Some(tokio::time::Instant::now() + Duration::from_secs(600))
                                    };
                                    ch.send_msg(&crate::mesh::MeshMsg::FlushDiscard {
                                        attempt,
                                        ordinal,
                                        reason_code: Reason::StaleLease.code(),
                                    })
                                    .await?;
                                    continue;
                                }
                            };
                            let still_holding = {
                                let mut s = self.lock();
                                s.live.mesh_hop(owner.peer, *relay_peer.as_bytes(), len);
                                let holding = if let Some(r) = s.runs.get_mut(&run) {
                                    r.output += len;
                                    !r.scheduler.held_by(owner).is_empty()
                                } else {
                                    false
                                };
                                if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner)
                                {
                                    p.outbox_frames = clamped_outbox.saturating_sub(1);
                                }
                                self.0.changed.notify_waiters();
                                holding
                            };
                            render_deadline = if still_holding {
                                Some(tokio::time::Instant::now() + Duration::from_secs(600))
                            } else {
                                active_attempts.remove(&attempt);
                                None
                            };
                            ch.send_msg(&crate::mesh::MeshMsg::Committed {
                                attempt,
                                ordinal,
                                sha256: digest,
                            })
                            .await?;
                        }
                    }
                }
                crate::mesh::MeshMsg::RequestWork {
                    offer,
                    outbox_frames,
                } => {
                    let clamped_outbox =
                        outbox_frames.min(crate::outbox::MAX_OUTBOX_ENTRIES as u32);
                    let lease = {
                        let mut s = self.lock();
                        let now = self.now();
                        if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                            p.outbox_frames = clamped_outbox;
                        }
                        let lease = if grant_cancel.is_cancelled()
                            || s.runs.get(&run_id).is_none_or(|r| {
                                r.cancel.is_cancelled()
                                    || r.scheduler.complete()
                                    || r.slices.is_some()
                                    || !r.scheduler.held_by(owner).is_empty()
                                    || !self.allowed(&s, peer, owner, r)
                            }) {
                            None
                        } else {
                            let r = &s.runs[&run_id];
                            let lanes = r.lanes(&s);
                            let cohort = s.peers[&peer].cohort;
                            let needs_calibration = r.direct.is_none()
                                && !self.exact(cohort, r.spec.recipe.device)
                                && r.spec.calibration != ba_protocol::farm::Calibration::Off;
                            if needs_calibration {
                                None
                            } else {
                                let lease = {
                                    let r = s.runs.get_mut(&run_id).context("run closed")?;
                                    r.pull(owner, cohort.device, false, lanes, now)?
                                };
                                if lease.is_some()
                                    && let Some(p) =
                                        s.peers.get_mut(&peer).filter(|p| p.owner == owner)
                                {
                                    p.state = "reserved";
                                }
                                lease
                            }
                        };
                        self.0.changed.notify_waiters();
                        lease
                    };
                    if let Some(lease) = lease {
                        let units: Vec<crate::mesh::MeshUnit> =
                            lease.units.iter().copied().map(Into::into).collect();
                        active_attempts.insert(lease.attempt);
                        render_deadline =
                            Some(tokio::time::Instant::now() + Duration::from_secs(600));
                        ch.send_msg(&crate::mesh::MeshMsg::Lease {
                            run: run_id,
                            offer,
                            attempt: lease.attempt,
                            units,
                            ttl_ms: LEASE_MS,
                        })
                        .await?;
                    } else {
                        ch.send_msg(&crate::mesh::MeshMsg::Release { offer })
                            .await?;
                        return Ok(());
                    }
                }
                crate::mesh::MeshMsg::Started { attempt, profile } => {
                    let valid = self
                        .lock()
                        .peers
                        .get(&peer)
                        .is_some_and(|p| p.owner == owner && p.cohort.profile == profile);
                    ensure!(
                        valid && active_attempts.contains(&attempt),
                        "unexpected mesh started"
                    );
                }
                crate::mesh::MeshMsg::Yield { attempt, .. }
                | crate::mesh::MeshMsg::Failed { attempt, .. } => {
                    active_attempts.remove(&attempt);
                    let mut s = self.lock();
                    if let Some(r) = s.runs.get_mut(&run_id) {
                        r.release(owner);
                    }
                    if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                        p.state = "yielded";
                    }
                    self.0.changed.notify_waiters();
                    return Ok(());
                }
                other => bail!("unexpected mesh message: {other:?}"),
            }
        }
    }

    // Warming and Ready both follow outbox reconciliation. Reclaim any
    // unflushed lease in the same critical section that updates availability.
    fn credit(&self, peer: EndpointId, owner: Owner, ready: Option<bool>) -> Result<()> {
        let mut s = self.lock();
        if s.peers.get(&peer).is_none_or(|p| p.owner != owner) {
            bail!("fenced");
        }
        for run in s.runs.values_mut() {
            if !run.authority(owner).held_by(owner).is_empty() {
                run.release(owner);
            }
        }
        let p = s
            .peers
            .get_mut(&peer)
            .filter(|p| p.owner == owner)
            .context("fenced")?;
        p.outbox_frames = 0;
        p.meter.run = None;
        p.state = match ready {
            None => "warming",
            Some(true) => "idle",
            Some(false) => "yielded",
        };
        p.reason = (ready == Some(false)).then_some("local_priority");
        self.0.changed.notify_waiters();
        Ok(())
    }

    fn authorize(&self, s: &State, o: &Offer) -> Result<()> {
        let r = s.runs.get(&o.scope.run).context("run closed")?;
        let same_scene = match (&r.bundle.scene, &o.bundle.scene) {
            (SceneBacking::Local(a), SceneBacking::Local(b)) => Arc::ptr_eq(a, b),
            (SceneBacking::Remote { .. }, SceneBacking::Remote { .. }) => true,
            _ => false,
        };
        ensure!(
            self.allowed(s, o.peer, o.owner, r)
                && r.bundle.digest == o.source
                && same_scene
                && s.peers[&o.peer].cohort.device == o.bundle.manifest.recipe.device,
            "unauthorized"
        );
        Ok(())
    }

    async fn offer(&self, link: &mut Link, o: &mut Offer) -> Result<()> {
        let Some(index) = o.slices.clone() else {
            if !o.ext_bundles.is_empty() {
                let base = o.bundle.clone();
                let exts = o.ext_bundles.clone();
                o.bundle = tokio::task::spawn_blocking(move || base.with_extensions(&exts)).await??;
            }
            return self.stage_and_lease(link, o, None).await;
        };
        let lease = o.reserved.take().context("unreserved slice")?;
        let attempt = lease.attempt;
        let units = lease.units.clone();
        let source = o.bundle.clone();
        let budget = Duration::from_millis(crate::transfer::staging_ms(source.manifest.len).into());
        let exts = o.ext_bundles.clone();
        // On METERED_ALPN, stage the base .blend + shared chunks + extensions
        // ONCE per job on each worker, then send only lightweight BASIM001 /
        // BAFLUID1 delta slices per lease (zero per-chunk base re-staging or
        // cold .blend reopen!). Legacy non-metered links fall back to per-slice
        // full projection.
        if link.conn.alpn() == crate::wire::METERED_ALPN {
            o.slice_source = Some(source.clone());
            let projection = tokio::task::spawn_blocking(move || {
                let projected = index.project_base(&source)?;
                projected.with_extensions(&exts)
            });
            o.bundle = transfer_with_renewal(
                async {
                    tokio::select! {
                        result=projection=>result?,
                        _=link.conn.closed()=>bail!("disconnected"),
                    }
                },
                || self.renew(o, attempt),
                budget,
            )
            .await?;
            return self.stage_and_lease(link, o, Some(lease)).await;
        }
        let projection = tokio::task::spawn_blocking(move || {
            let projected = index.project(&source, &units)?;
            projected.with_extensions(&exts)
        });
        o.bundle = transfer_with_renewal(
            async {
                tokio::select! {
                    result=projection=>result?,
                    _=link.conn.closed()=>bail!("disconnected"),
                }
            },
            || self.renew(o, attempt),
            budget,
        )
        .await?;
        self.stage_and_lease(link, o, Some(lease)).await
    }

    async fn grant(&self, link: &Link, o: &Offer) -> Result<bool> {
        if !crate::wire::metered(link.conn.alpn()) {
            return Ok(false);
        }
        // Sign the first wave once every runnable sibling has had an
        // opportunity to join. Register before inspecting the roster to
        // avoid missing the final select() notification. A declined or
        // suspended lane cannot hold staging indefinitely.
        let until = tokio::time::Instant::now() + Duration::from_millis(500);
        loop {
            let changed = self.0.changed.notified();
            let waiting = {
                let s = self.lock();
                let run = s.runs.get(&o.scope.run).context("run closed")?;
                let siblings = s.peers.iter().any(|(id, p)| {
                    p.route.is_some()
                        && matches!(p.state, "idle" | "warming")
                        && !run.declined.contains(&p.owner.peer)
                        && self.allowed(&s, *id, p.owner, run)
                });
                let seeder_wait = run.bundle.is_remote()
                    && !run.bundle.remote_shared_volume()
                    && !run.bundle.remote_seeders().contains(&o.peer)
                    && !run
                        .swarm
                        .participants
                        .values()
                        .any(|a| run.bundle.remote_seeders().contains(&a.id))
                    && run.bundle.remote_seeders().iter().any(|seeder| {
                        s.peers.get(seeder).is_some_and(|p| {
                            p.conn.open()
                                && self.allowed(&s, *seeder, p.owner, run)
                                && !run.declined.contains(seeder.as_bytes())
                        })
                    });
                siblings || (seeder_wait && tokio::time::Instant::now() < until)
            };
            if !waiting || tokio::time::timeout_at(until, changed).await.is_err() {
                break;
            }
        }
        // For a remote-seeded scene without a shared volume, give a bounded
        // wait for the pinned seeder to appear in the swarm (never hang
        // indefinitely in state="staging" if the seeder's route is unavailable).
        if o.bundle.is_remote()
            && !o.bundle.remote_shared_volume()
            && !o.bundle.remote_seeders().contains(&o.peer)
        {
            let seeder_deadline = tokio::time::Instant::now() + Duration::from_secs(10);
            loop {
                let changed = self.0.changed.notified();
                let (seeder_in_swarm, seeder_alive) = {
                    let s = self.lock();
                    let run = s.runs.get(&o.scope.run).context("run closed")?;
                    let in_swarm = run
                        .swarm
                        .participants
                        .values()
                        .any(|a| run.bundle.remote_seeders().contains(&a.id));
                    let alive = run.bundle.remote_seeders().iter().any(|seeder| {
                        s.peers.get(seeder).is_some_and(|p| {
                            p.conn.open()
                                && self.allowed(&s, *seeder, p.owner, run)
                                && !run.declined.contains(seeder.as_bytes())
                        })
                    });
                    (in_swarm, alive)
                };
                if seeder_in_swarm || !seeder_alive {
                    break;
                }
                tokio::select! {
                    _ = changed => {}
                    _ = tokio::time::sleep_until(seeder_deadline) => break,
                    _ = link.conn.closed() => bail!("disconnected"),
                }
            }
        }
        let mut s = self.lock();
        self.authorize(&s, o)?;
        // Refresh every swarm participant's live route (observed NAT IP +
        // relay URL) from its active QUIC connection right before signing the
        // SwarmGrant so late relay discovery or NAT rebinding is never stale.
        let refreshed: Vec<(Owner, EndpointAddr)> = s
            .runs
            .get(&o.scope.run)
            .map(|run| {
                run.swarm
                    .participants
                    .iter()
                    .filter_map(|(&owner, addr)| {
                        let p = s.peers.get(&addr.id)?;
                        effective_peer_route(addr.id, &p.route, &p.conn).map(|r| (owner, r))
                    })
                    .collect()
            })
            .unwrap_or_default();
        for (_, addr) in &refreshed {
            if let Some(p) = s.peers.get_mut(&addr.id) {
                p.route = Some(addr.clone());
            }
        }
        if let Some(run_mut) = s.runs.get_mut(&o.scope.run) {
            for (owner, addr) in refreshed {
                run_mut.swarm.refresh_route(owner, addr);
            }
        }
        let run = &s.runs[&o.scope.run];
        let skip = if !run.swarm.participants.contains_key(&o.owner) {
            Some("no_route")
        } else if run.swarm.participants.len() < 2 {
            Some("no_sibling")
        } else if !run
            .swarm
            .participants
            .iter()
            .all(|(owner, addr)| self.allowed(&s, addr.id, *owner, run))
        {
            Some("ineligible_sibling")
        } else {
            None
        };
        if let Some(reason) = skip {
            let plan = &mut s.runs.get_mut(&o.scope.run).unwrap().swarm;
            if reason == "no_sibling" {
                plan.note_solo_stager(o.owner);
            }
            plan.skipped(reason);
            return Ok(false);
        }
        // Never pin a relay-disabled LAN worker as the sole producer when
        // remote cloud peers share the cohort; they cannot dial its private
        // LAN address and would fall back to Home for every leaf.
        let has_remote_cloud = run.swarm.participants.values().any(|a| {
            is_remote_cloud_addr(s.peers.get(&a.id).is_some_and(|p| p.cloud.is_some()), a)
        });
        let reachable = |a: &EndpointAddr| {
            producer_reachable_for_cohort(
                has_remote_cloud,
                s.peers.get(&a.id).is_some_and(|p| p.cloud.is_some()),
                a,
            )
        };
        let home_seeded_mixed = !run.bundle.is_remote()
            && run
                .swarm
                .participants
                .values()
                .any(|a| s.peers.get(&a.id).is_some_and(|p| p.locality.is_remote()));
        let producer_reachable = |a: &EndpointAddr| {
            reachable(a)
                && (!home_seeded_mixed
                    || s.peers.get(&a.id).is_some_and(|p| p.locality.is_remote()))
        };
        let remote_producer = run
            .bundle
            .remote_seeders()
            .iter()
            .find_map(|seeder| {
                run.swarm
                    .participants
                    .values()
                    .find(|a| a.id == *seeder && reachable(a))
                    .map(|a| a.id)
            });
        let producer = remote_producer.or_else(|| {
            run.swarm
                .participants
                .values()
                .find(|a| {
                    producer_reachable(a)
                        && s.peers
                            .get(&a.id)
                            .is_some_and(|p| p.last_scene == Some(o.source))
                })
                .map(|a| a.id)
        })
            .or_else(|| {
                run.swarm
                    .solo_stagers
                    .iter()
                    .filter(|stager| **stager != o.owner)
                    .filter_map(|stager| run.swarm.participants.get(stager))
                    .find(|a| producer_reachable(a))
                    .map(|a| a.id)
            });
        let key = s.trust.key();
        sync_swarm_localities(&mut s, o.scope.run);
        let run = s.runs.get_mut(&o.scope.run).unwrap();
        let granted = run.swarm.send(
            link,
            run.id,
            o.owner,
            &o.bundle.manifest.chunks,
            producer,
            &key,
            o.relay.clone(),
        )?;
        if !granted {
            run.swarm.skipped("grant_unavailable");
        }
        Ok(granted)
    }

    async fn stage_and_lease(
        &self,
        link: &mut Link,
        o: &mut Offer,
        mut reserved: Option<Lease>,
    ) -> Result<()> {
        let Scope { run, offer, .. } = o.scope;
        let (digest, descriptor_len, recipe_sha256, logical_bytes) = (
            o.bundle.digest,
            o.bundle.descriptor.len() as u64,
            o.bundle.manifest.recipe_hash(),
            o.bundle.manifest.len,
        );
        self.authorize(&self.lock(), o)?;
        let swarm = self.grant(link, o).await?;
        let offer_msg = if o.bundle.is_remote() {
            Message::OfferRemote {
                run,
                offer,
                manifest_sha256: digest,
                manifest_len: descriptor_len,
                recipe_sha256,
                logical_bytes,
                expires_ms: crate::transfer::staging_ms(logical_bytes),
            }
        } else {
            Message::Offer {
                run,
                offer,
                manifest_sha256: digest,
                manifest_len: descriptor_len,
                recipe_sha256,
                logical_bytes,
                expires_ms: crate::transfer::staging_ms(logical_bytes),
            }
        };
        link.send(offer_msg).await?;
        {
            let mut s = self.lock();
            if let Some(r) = s.runs.get_mut(&run) {
                r.swarm
                    .register_sender(run, o.owner, link.grant_sender(), o.relay.clone());
            }
        }
        let mut traffic = Traffic {
            relay_bytes: o.relay.clone(),
            #[cfg(feature = "test-hooks")]
            uplink: self.0.uplink.lock().unwrap().clone(),
            ..Default::default()
        };
        // Progress-based staging watchdog: never cap an active multi-GB upload
        // by a fixed wall-clock ceiling. Every 64 KiB block, DataAck, or
        // staging control message (Need/Seeded/SeedFallback/Cache) resets the
        // idle window (generous enough to survive 10–30 s network hiccups).
        let progress = traffic.progress.clone();
        #[cfg(test)]
        let staging_idle = self.0.staging_idle.unwrap_or(STAGING_IDLE);
        #[cfg(not(test))]
        let staging_idle = STAGING_IDLE;
        let prepare = self.prepare(link, o, &mut traffic, swarm);
        let prepared = if let Some(lease) = &reserved {
            transfer_with_progress(
                prepare,
                &progress,
                |progressed| {
                    if progressed {
                        self.note_progress(o, lease.attempt)
                    } else {
                        self.renew(o, lease.attempt)
                    }
                },
                staging_idle,
            )
            .await?
        } else {
            transfer_with_progress(prepare, &progress, |_| Ok(()), staging_idle).await?
        };
        if !prepared {
            return Ok(());
        }
        if o.calibrate {
            // In normal mode Home renders ordinal zero. In cloud-only mode with >= 2
            // cloud workers, the first cloud worker to finish staging becomes the
            // reference leader and renders ordinal zero while siblings cross-check it.
            let mut beat = tokio::time::interval(BEAT);
            loop {
                let changed = self.0.changed.notified();
                {
                    let mut state = self.lock();
                    if !state.runs.contains_key(&run) {
                        return Ok(());
                    }
                    self.authorize(&state, o)?;
                    let skips_home = state.runs[&run].skips_home();
                    if skips_home {
                        let leader_alive =
                            state.runs[&run].calibration_leader.is_some_and(|leader| {
                                !state.runs[&run].declined.contains(&leader)
                                    && state.peers.values().any(|p| {
                                        let peer_key = p.reconnecting_owner.unwrap_or(p.owner).peer;
                                        peer_key == leader
                                            && !matches!(p.state, "yielded" | "unavailable" | "idle")
                                            && (p.conn.open()
                                                || (p.state == "reconnecting"
                                                    && !p.health_status.is_dead()))
                                    })
                            });
                        let r = state.runs.get_mut(&run).unwrap();
                        if let Some(calibrate) = resolve_skip_home_calibration(
                            &mut r.calibration_leader,
                            o.owner.peer,
                            leader_alive,
                            r.scheduler.is_done(0),
                        ) {
                            o.calibrate = calibrate;
                            break;
                        }
                    } else if state.runs[&run].local_count > 0 {
                        break;
                    }
                }
                tokio::select! {
                    _ = changed => (),
                    _ = beat.tick(), if reserved.is_some()=> {
                        if let Some(lease)=&reserved { self.renew(o,lease.attempt)?; }
                    }
                    _ = link.conn.closed() => bail!("peer disconnected before calibration"),
                }
            }
        }
        let delta_slices = o.slice_source.is_some() && o.slices.is_some();
        let remote_delta = o.remote_slices.is_some() && link.conn.alpn() == crate::wire::METERED_ALPN;
        let can_pipeline = crate::wire::metered(link.conn.alpn())
            && o.slices.is_none()
            && !remote_delta;
        let mut prefetched: Option<Lease> = None;
        loop {
            let (lease, already_sent) = match reserved.take() {
                Some(lease) => {
                    if let Some(p) = self.lock().peers.get_mut(&o.peer) {
                        p.state = "reserved";
                    }
                    self.0.changed.notify_waiters();
                    (lease, false)
                }
                None => match prefetched.take() {
                    Some(lease) => (lease, true),
                    None => match self.take(o)? {
                        Some(lease) => (lease, false),
                        None => return Ok(()),
                    },
                },
            };
            if delta_slices {
                let ok = self
                    .send_sim_slice(link, o, &lease, &mut traffic, staging_idle)
                    .await?;
                if !ok {
                    return Ok(());
                }
            } else if remote_delta {
                let ok = self
                    .send_remote_sim_slices(link, o, &lease, &mut traffic, staging_idle)
                    .await?;
                if !ok {
                    return Ok(());
                }
            }
            if !already_sent {
                link.send(Message::Lease {
                    run,
                    offer,
                    lane: 0,
                    attempt: lease.attempt,
                    units: lease.units.clone(),
                    ttl_ms: LEASE_MS,
                })
                .await?;
            }
            let started = timeout(Duration::from_secs(15), link.recv()).await??.1;
            match started {
                Message::Started { attempt, profile }
                    if attempt == lease.attempt && profile == o.profile => {}
                Message::Yield { attempt, reason } if attempt == lease.attempt => {
                    self.release(o, reason, None);
                    return Ok(());
                }
                Message::Failed { attempt, reason } if attempt == lease.attempt => {
                    self.release(o, reason, None);
                    return Ok(());
                }
                Message::FailedDiagnostic {
                    attempt,
                    reason,
                    diagnostic,
                } if attempt == lease.attempt => {
                    self.release(o, reason, Some(&diagnostic));
                    return Ok(());
                }
                _ => bail!("expected start"),
            }
            for (idx, unit) in lease.units.iter().enumerate() {
                // Bounded 1-deep lease lookahead: when the worker is on the
                // final unit of its active lease, issue the next lease while
                // the GPU is still rendering so chunk transitions have < 1 ms bubble.
                if can_pipeline
                    && prefetched.is_none()
                    && idx + 1 == lease.units.len()
                    && let Some(next_lease) = self.take_prefetch(o)?
                {
                    link.send(Message::Lease {
                        run,
                        offer,
                        lane: 0,
                        attempt: next_lease.attempt,
                        units: next_lease.units.clone(),
                        ttl_ms: LEASE_MS,
                    })
                    .await?;
                    prefetched = Some(next_lease);
                }
                let ok = self
                    .receive_frame(
                        link,
                        o,
                        lease.attempt,
                        *unit,
                        &mut traffic,
                        prefetched.as_ref().map(|l| l.attempt),
                    )
                    .await?;
                if !ok {
                    return Ok(());
                }
            }
            if prefetched.is_none() {
                let s = self.lock();
                // Only yield this warm offer if ANOTHER active run in `s.order`
                // can actually delegate to THIS peer (disjoint cloud permits
                // never force a pod to drop its warm child and re-stage!).
                // Legacy non-delta sliced runs still re-offer per chunk;
                // METERED_ALPN delta-sliced runs keep the base scene open
                // across consecutive chunks of the same run.
                if self.has_other_eligible_run(&s, run, o.peer, o.owner)
                    || (o.slices.is_some() && !delta_slices)
                {
                    return Ok(());
                }
            }
        }
    }

    fn has_other_eligible_run(
        &self,
        s: &State,
        current_run: Id,
        peer: EndpointId,
        owner: Owner,
    ) -> bool {
        s.order.iter().any(|&other_id| {
            other_id != current_run
                && s.runs.get(&other_id).is_some_and(|r| {
                    r.can_delegate()
                        && !r.declined.contains(&owner.peer)
                        && self.allowed(s, peer, owner, r)
                })
        })
    }

    /// Stream lightweight per-frame `BASIM001`/`BAFLUID1` delta slice metadata
    /// for a `SceneBacking::Remote` lease. Home sends ONLY the tiny manifest
    /// descriptor and a P2P `SwarmGrant` (0 sim bytes from Home); the worker
    /// pulls delta chunks from local CAS, shared volume CAS, or P2P from Pod 0.
    async fn send_remote_sim_slices(
        &self,
        link: &mut Link,
        o: &Offer,
        lease: &Lease,
        traffic: &mut Traffic,
        staging_idle: Duration,
    ) -> Result<bool> {
        let rs = o
            .remote_slices
            .clone()
            .context("missing remote sim slices")?;
        let attempt = lease.attempt;
        let Scope { offer, .. } = o.scope;
        let device = o.bundle.manifest.recipe.device;
        for unit in &lease.units {
            let slice = rs.frame(unit.frame, device)?;
            // The run's signed self-contained RunToken already authorizes
            // every participating worker; register the delta slice's leaves in
            // the shared relay scope without re-signing or pushing another
            // Message::Swarm. Only sign once if this worker never got a token.
            {
                let mut s = self.lock();
                self.authorize(&s, o)?;
                let needs_send = {
                    let run = &s.runs[&o.scope.run];
                    run.swarm.participants.len() >= 2 && !run.swarm.has_active(o.owner)
                };
                if !needs_send {
                    if let Some(run_mut) = s.runs.get_mut(&o.scope.run) {
                        run_mut.swarm.register_leaves(&slice.manifest.chunks);
                    }
                } else {
                    let has_remote_cloud = {
                        let run = &s.runs[&o.scope.run];
                        run.swarm.participants.values().any(|a| {
                            is_remote_cloud_addr(
                                s.peers.get(&a.id).is_some_and(|p| p.cloud.is_some()),
                                a,
                            )
                        })
                    };
                    let producer = {
                        let run = &s.runs[&o.scope.run];
                        run.bundle.remote_seeders().iter().find_map(|seeder| {
                            run.swarm
                                .participants
                                .values()
                                .find(|a| {
                                    a.id == *seeder
                                        && producer_reachable_for_cohort(
                                            has_remote_cloud,
                                            s.peers.get(&a.id).is_some_and(|p| p.cloud.is_some()),
                                            a,
                                        )
                                })
                                .map(|a| a.id)
                        })
                    };
                    let key = s.trust.key();
                    sync_swarm_localities(&mut s, o.scope.run);
                    if let Some(run_mut) = s.runs.get_mut(&o.scope.run) {
                        let _ = run_mut.swarm.send(
                            link,
                            o.scope.run,
                            o.owner,
                            &slice.manifest.chunks,
                            producer,
                            &key,
                            o.relay.clone(),
                        );
                    }
                }
            }
            link.send(Message::SimSlice {
                offer,
                attempt,
                manifest_sha256: slice.digest,
                manifest_len: slice.descriptor.len() as u64,
                logical_bytes: slice.manifest.len,
            })
            .await?;

            let progress = traffic.progress.clone();
            let serve = async {
                let mut descriptor = false;
                let mut seeded = 0u64;
                let mut seeded_indices = BTreeSet::new();
                let mut fallbacks = BTreeSet::new();
                let slice_scope = Scope {
                    run: o.scope.run,
                    offer,
                    attempt: None,
                    ordinal: None,
                };
                loop {
                    let (seq, msg) = link.recv().await?;
                    traffic
                        .progress
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    match msg {
                        Message::Need {
                            offer: need_offer,
                            kind: Kind::Manifest,
                            indices,
                        } if need_offer == offer && !descriptor && indices == [0] => {
                            descriptor = true;
                            traffic
                                .send_window(
                                    link,
                                    slice_scope,
                                    Kind::Manifest,
                                    seq,
                                    &indices,
                                    |_| {
                                        let mut state = self.lock();
                                        self.authorize(&state, o)?;
                                        let run = state
                                            .runs
                                            .get_mut(&o.scope.run)
                                            .context("closed")?;
                                        run.input += slice.descriptor.len() as u64;
                                        Ok((slice.descriptor.as_slice(), None))
                                    },
                                )
                                .await?;
                        }
                        Message::Seeded {
                            offer: seed_offer,
                            source,
                            index,
                            rtt_us,
                        } if descriptor && seed_offer == offer => {
                            let chunk = slice
                                .manifest
                                .chunks
                                .get(index as usize)
                                .context("invalid remote delta leaf")?;
                            ensure!(
                                seeded_indices.insert(index) && source != o.owner.peer,
                                "duplicate or self seed on remote delta slice"
                            );
                            let len = u64::from(chunk.len);
                            seeded += len;
                            let mut s = self.lock();
                            self.authorize(&s, o)?;
                            self.record_p2p_edge(&mut s, source, o.owner.peer, len);
                            let plan = &mut s.runs.get_mut(&o.scope.run).unwrap().swarm;
                            let relayed = plan
                                .scope
                                .receipt(source, o.owner.peer, chunk.blake3)
                                .unwrap_or(false);
                            plan.succeeded += 1;
                            if s.runs[&o.scope.run]
                                .swarm
                                .participants
                                .keys()
                                .any(|p| p.peer == source)
                            {
                                s.live.seed(source, o.owner.peer, len, rtt_us, relayed);
                            }
                        }
                        Message::SeedFallback {
                            offer: fb_offer,
                            index,
                            reason,
                        } if descriptor && fb_offer == offer => {
                            ensure!(
                                (index as usize) < slice.manifest.chunks.len()
                                    && !seeded_indices.contains(&index)
                                    && fallbacks.insert(index),
                                "invalid fallback on remote delta slice"
                            );
                            let mut s = self.lock();
                            self.authorize(&s, o)?;
                            let plan = &mut s.runs.get_mut(&o.scope.run).unwrap().swarm;
                            plan.skipped(reason.name());
                            if reason != crate::wire::SeedFailure::Grant {
                                plan.failed += 1;
                            }
                        }
                        Message::SimSlicePrepared {
                            offer: prep_offer,
                            attempt: prep_attempt,
                            manifest_sha256,
                        } if descriptor
                            && prep_offer == offer
                            && prep_attempt == attempt
                            && manifest_sha256 == slice.digest =>
                        {
                            let hits = slice
                                .manifest
                                .len
                                .checked_sub(seeded)
                                .context("invalid remote delta slice inventory")?;
                            let mut s = self.lock();
                            self.authorize(&s, o)?;
                            let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
                            r.sample_bytes += slice.sample_bytes;
                            r.max_sample_bytes = r.max_sample_bytes.max(slice.sample_bytes);
                            r.peer_bytes += seeded;
                            self.0
                                .pod_to_pod_bytes
                                .fetch_add(seeded, std::sync::atomic::Ordering::Relaxed);
                            r.hits += hits;
                            let p = s.peers.get_mut(&o.peer).context("peer gone")?;
                            p.peer_bytes += seeded;
                            p.hits += hits;
                            return Ok(true);
                        }
                        Message::Progress { attempt: a, .. } if a == attempt || a == offer => {}
                        Message::Capacity {
                            offer: cap_offer,
                            quota,
                            required,
                            available,
                        } if cap_offer == offer => {
                            let mut refusal =
                                crate::worker::capacity_detail(quota, required, available);
                            refusal["worker"] = o.peer.to_string().into();
                            if let Some(r) = self.lock().runs.get_mut(&o.scope.run) {
                                r.refusal = Some(refusal);
                            }
                            self.release(o, Reason::CacheFull, None);
                            return Ok(false);
                        }
                        Message::Decline {
                            offer: dec_offer,
                            reason,
                        } if dec_offer == offer => {
                            self.release(o, reason, None);
                            return Ok(false);
                        }
                        Message::Yield {
                            attempt: y_attempt,
                            reason,
                        } if y_attempt == attempt => {
                            self.release(o, reason, None);
                            return Ok(false);
                        }
                        Message::Failed {
                            attempt: f_attempt,
                            reason,
                        } if f_attempt == attempt => {
                            self.release(o, reason, None);
                            return Ok(false);
                        }
                        Message::FailedDiagnostic {
                            attempt: f_attempt,
                            reason,
                            diagnostic,
                        } if f_attempt == attempt || f_attempt == offer => {
                            self.release(o, reason, Some(&diagnostic));
                            return Ok(false);
                        }
                        _ => bail!("expected remote delta slice preparation"),
                    }
                }
            };

            let ok = transfer_with_progress(
                serve,
                &progress,
                |progressed| {
                    if progressed {
                        self.note_progress(o, attempt)
                    } else {
                        self.renew(o, attempt)
                    }
                },
                staging_idle,
            )
            .await?;
            if !ok {
                return Ok(false);
            }
        }
        Ok(true)
    }

    async fn send_sim_slice(
        &self,
        link: &mut Link,
        o: &Offer,
        lease: &Lease,
        traffic: &mut Traffic,
        staging_idle: Duration,
    ) -> Result<bool> {
        let index = o.slices.clone().context("missing slice index")?;
        let source = o.slice_source.clone().context("missing slice source")?;
        let units = lease.units.clone();
        let attempt = lease.attempt;
        let budget = Duration::from_millis(crate::transfer::staging_ms(source.manifest.len).into());
        let projection = tokio::task::spawn_blocking(move || index.project_delta(&source, &units));
        let delta = transfer_with_renewal(
            async {
                tokio::select! {
                    result = projection => result?,
                    _ = link.conn.closed() => bail!("disconnected"),
                }
            },
            || self.renew(o, attempt),
            budget,
        )
        .await?;

        let Scope { offer, .. } = o.scope;
        link.send(Message::SimSlice {
            offer,
            attempt,
            manifest_sha256: delta.digest,
            manifest_len: delta.descriptor.len() as u64,
            logical_bytes: delta.manifest.len,
        })
        .await?;

        let progress = traffic.progress.clone();
        let serve = async {
            let mut descriptor = false;
            let mut sent = BTreeSet::new();
            let mut misses = 0u64;
            let slice_scope = Scope {
                run: o.scope.run,
                offer,
                attempt: None,
                ordinal: None,
            };
            loop {
                let (seq, msg) = link.recv().await?;
                traffic
                    .progress
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                match msg {
                    Message::Need {
                        offer: need_offer,
                        kind,
                        indices,
                    } if need_offer == offer => {
                        match kind {
                            Kind::Manifest if !descriptor && indices == [0] => descriptor = true,
                            Kind::Input if descriptor => {
                                ensure!(
                                    indices.len() <= crate::transfer::INPUT_WINDOW
                                        && indices.iter().all(|&i| {
                                            (i as usize) < delta.manifest.chunks.len()
                                                && sent.insert(i)
                                        }),
                                    "invalid delta slice input window"
                                );
                            }
                            _ => bail!("unrequested delta slice input"),
                        }
                        traffic
                            .send_window(link, slice_scope, kind, seq, &indices, |idx| {
                                let data = {
                                    let mut state = self.lock();
                                    self.authorize(&state, o)?;
                                    let data = delta.leaf(kind, idx)?;
                                    let run =
                                        state.runs.get_mut(&o.scope.run).context("closed")?;
                                    run.input += data.len() as u64;
                                    if kind == Kind::Input {
                                        run.home_scene_bytes_sent += data.len() as u64;
                                        self.0.home_bake_bytes_sent.fetch_add(
                                            data.len() as u64,
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                    }
                                    data
                                };
                                if kind == Kind::Input {
                                    misses += data.len() as u64;
                                }
                                let meter = (kind == Kind::Input).then(|| {
                                    self.track(o.owner, "fluid_slice", data.len() as u64)
                                });
                                Ok((data, meter))
                            })
                            .await?;
                    }
                    Message::SimSlicePrepared {
                        offer: prep_offer,
                        attempt: prep_attempt,
                        manifest_sha256,
                    } if descriptor
                        && prep_offer == offer
                        && prep_attempt == attempt
                        && manifest_sha256 == delta.digest =>
                    {
                        let hits = delta
                            .manifest
                            .len
                            .checked_sub(misses)
                            .context("invalid delta slice inventory")?;
                        let mut s = self.lock();
                        self.authorize(&s, o)?;
                        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
                        if let Some(view) = &delta.view {
                            r.sample_bytes += view.sample_bytes;
                            r.max_sample_bytes = r.max_sample_bytes.max(view.sample_bytes);
                        }
                        r.hits += hits;
                        let p = s.peers.get_mut(&o.peer).context("peer gone")?;
                        p.input += misses;
                        p.hits += hits;
                        return Ok(true);
                    }
                    Message::Progress { attempt: a, .. } if a == attempt || a == offer => {}
                    Message::Capacity {
                        offer: cap_offer,
                        quota,
                        required,
                        available,
                    } if cap_offer == offer => {
                        let mut refusal =
                            crate::worker::capacity_detail(quota, required, available);
                        refusal["worker"] = o.peer.to_string().into();
                        if let Some(r) = self.lock().runs.get_mut(&o.scope.run) {
                            r.refusal = Some(refusal);
                        }
                        self.release(o, Reason::CacheFull, None);
                        return Ok(false);
                    }
                    Message::Decline {
                        offer: dec_offer,
                        reason,
                    } if dec_offer == offer => {
                        self.release(o, reason, None);
                        return Ok(false);
                    }
                    Message::Yield {
                        attempt: y_attempt,
                        reason,
                    } if y_attempt == attempt => {
                        self.release(o, reason, None);
                        return Ok(false);
                    }
                    Message::Failed {
                        attempt: f_attempt,
                        reason,
                    } if f_attempt == attempt => {
                        self.release(o, reason, None);
                        return Ok(false);
                    }
                    Message::FailedDiagnostic {
                        attempt: f_attempt,
                        reason,
                        diagnostic,
                    } if f_attempt == attempt || f_attempt == offer => {
                        self.release(o, reason, Some(&diagnostic));
                        return Ok(false);
                    }
                    _ => bail!("expected delta slice preparation"),
                }
            }
        };

        transfer_with_progress(
            serve,
            &progress,
            |progressed| {
                if progressed {
                    self.note_progress(o, attempt)
                } else {
                    self.renew(o, attempt)
                }
            },
            staging_idle,
        )
        .await
    }

    fn take(&self, o: &Offer) -> Result<Option<Lease>> {
        let mut s = self.lock();
        if !s.runs.contains_key(&o.scope.run) {
            return Ok(None);
        }
        self.authorize(&s, o)?;
        let lanes = s.runs[&o.scope.run].lanes(&s);
        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
        let lease = r.pull(
            o.owner,
            o.bundle.manifest.recipe.device,
            o.calibrate,
            lanes,
            self.now(),
        )?;
        if lease.is_some() {
            let p = s.peers.get_mut(&o.peer).context("peer gone")?;
            p.state = "reserved";
        }
        self.0.changed.notify_waiters();
        Ok(lease)
    }

    fn take_prefetch(&self, o: &Offer) -> Result<Option<Lease>> {
        if self.is_upgrading() || o.slices.is_some() {
            return Ok(None);
        }
        let mut s = self.lock();
        if !s.runs.contains_key(&o.scope.run)
            || self.has_other_eligible_run(&s, o.scope.run, o.peer, o.owner)
        {
            return Ok(None);
        }
        self.authorize(&s, o)?;
        let run_ref = &s.runs[&o.scope.run];
        if run_ref.probing(o.owner) {
            return Ok(None);
        }
        let other_idle = s
            .peers
            .iter()
            .filter(|(id, p)| {
                **id != o.peer && p.state == "idle" && self.allowed(&s, **id, p.owner, run_ref)
            })
            .count();
        if !run_ref.scheduler.can_prefetch(o.owner, other_idle) {
            return Ok(None);
        }
        let lanes = run_ref.lanes(&s);
        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
        let lease = r.pull(
            o.owner,
            o.bundle.manifest.recipe.device,
            o.calibrate,
            lanes,
            self.now(),
        )?;
        if lease.is_some() {
            let p = s.peers.get_mut(&o.peer).context("peer gone")?;
            p.state = "reserved";
        }
        self.0.changed.notify_waiters();
        Ok(lease)
    }

    fn release(
        &self,
        o: &Offer,
        reason: Reason,
        diagnostic: Option<&crate::wire::RenderChildDiagnostic>,
    ) {
        let mut s = self.lock();
        if s.peers.get(&o.peer).is_none_or(|p| p.owner != o.owner) {
            return;
        }
        let code = match reason {
            Reason::LocalPriority => "local_priority",
            Reason::NoSandbox => "no_sandbox",
            Reason::CacheFull => "cache_full",
            Reason::RelayBudget => "relay_budget",
            Reason::Timeout => "worker_timeout",
            Reason::Invalid => "invalid_result",
            Reason::Cancelled => "cancelled",
            Reason::Revoked => "revoked",
            Reason::AbiMismatch => "abi_mismatch",
            Reason::Warming => "warming",
            Reason::AssetOutsideRoot => "asset_outside_root",
            Reason::LocalOnly => "local_only",
            Reason::StaleLease => "stale_lease_rejected",
            _ => "worker_render_failed",
        };
        let failure = crate::worker::render_refusal(reason, diagnostic);
        if let Some(r) = s.runs.get_mut(&o.scope.run) {
            if let Some(mut refusal) = failure.clone() {
                refusal["worker"] = o.peer.to_string().into();
                r.refusal = Some(refusal);
            } else {
                r.refusal.get_or_insert_with(
                    || serde_json::json!({"reason":code,"worker":o.peer.to_string()}),
                );
            }
            if r.calibration_leader == Some(o.owner.peer) && !r.scheduler.is_done(0) {
                r.calibration_leader = None;
            }
            r.release(o.owner);
            // A single external child kill need not quarantine the broker.
            // Require normal warmup/admission again; a second crash, a pinned
            // render or a failed calibration still fails closed.
            let restart = reason == Reason::RenderCrash
                && diagnostic.is_some_and(|d| d.signal() == Some(9))
                && r.direct.is_none()
                && !r.probing(o.owner)
                && r.restarted.insert(o.owner.peer);
            if !restart && !matches!(reason, Reason::LocalPriority) {
                r.declined.insert(o.owner.peer);
            }
        }
        if let Some(p) = s.peers.get_mut(&o.peer) {
            p.state = "yielded";
            p.reason = Some(code);
            p.refusal = failure;
        }
        self.0.changed.notify_waiters();
    }

    /// Recheck authorization at each handoff, including a fetch queued
    /// before a revoke or epoch change.
    fn input<'a>(&self, o: &'a Offer, kind: Kind, index: u32) -> Result<&'a [u8]> {
        let mut state = self.lock();
        self.authorize(&state, o)?;
        if kind == Kind::Input && o.bundle.is_remote() {
            bail!("remote-seeded bundle has no local bytes on home");
        }
        let data = o.bundle.leaf(kind, index)?;
        let is_remote_peer = state
            .peers
            .get(&o.peer)
            .is_some_and(|p| p.locality.is_remote());
        // Charge at the authorized handoff even if the worker disappears
        // before Prepared. All transports use this same accounting boundary.
        let run = state.runs.get_mut(&o.scope.run).context("closed")?;
        run.input += data.len() as u64;
        if kind == Kind::Input && !o.bundle.is_remote() {
            run.home_scene_bytes_sent += data.len() as u64;
            self.0
                .home_bake_bytes_sent
                .fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
            if is_remote_peer {
                self.0
                    .home_cloud_bytes_sent
                    .fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.0
                    .home_lan_bytes_sent
                    .fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if kind == Kind::Input && o.bundle.is_ext_payload_leaf(index) {
            self.0
                .home_ext_bytes_sent
                .fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(data)
    }

    #[cfg(feature = "test-hooks")]
    fn prepared(&self, o: &Offer, input: u64, misses: u64, peers: u64) -> Result<()> {
        self.prepared_with_credited(o, input, misses, peers, 0)
    }

    fn prepared_with_credited(
        &self,
        o: &Offer,
        input: u64,
        misses: u64,
        peers: u64,
        already_credited: u64,
    ) -> Result<()> {
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let hits = o
            .bundle
            .manifest
            .len
            .checked_sub(misses)
            .and_then(|n| n.checked_sub(peers))
            .context("invalid inventory")?;
        let add_peers = peers.saturating_sub(already_credited);
        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
        r.peer_bytes += add_peers;
        self.0
            .pod_to_pod_bytes
            .fetch_add(add_peers, std::sync::atomic::Ordering::Relaxed);
        if let Some(view) = &o.bundle.view {
            r.sample_bytes += view.sample_bytes;
            r.max_sample_bytes = r.max_sample_bytes.max(view.sample_bytes);
        }
        r.hits += hits;
        let p = s.peers.get_mut(&o.peer).context("peer gone")?;
        p.input += input;
        p.peer_bytes += add_peers;
        p.hits += hits;
        // All projections of one source share the blend, indexes and
        // linked masters. Private samples are still priced per lease.
        p.last_scene = Some(o.source);
        for chunk in &o.bundle.manifest.chunks {
            p.cached_chunks.insert(chunk.blake3);
        }
        Ok(())
    }

    fn has_active_swarm(&self, o: &Offer) -> bool {
        self.lock()
            .runs
            .get(&o.scope.run)
            .is_some_and(|r| r.swarm.has_active(o.owner))
    }

    async fn prepare(
        &self,
        link: &mut Link,
        o: &Offer,
        traffic: &mut Traffic,
        swarm: bool,
    ) -> Result<bool> {
        let mut peer_bytes = None;
        let metered = crate::wire::metered(link.conn.alpn());
        let mut cache = false;
        let mut seeded = 0u64;
        let mut fallbacks = BTreeSet::new();
        let mut descriptor = false;
        let mut sent = BTreeSet::new();
        let mut misses = 0;
        loop {
            let (seq, msg) = link.recv().await?;
            traffic
                .progress
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            match msg {
                Message::Need {
                    offer,
                    kind,
                    indices,
                } if offer == o.scope.offer => {
                    // Validate the entire window before disclosing its first
                    // leaf. A single index remains a valid v1 request.
                    match kind {
                        Kind::Manifest if !descriptor && indices == [0] => descriptor = true,
                        Kind::Input if descriptor => {
                            ensure!(
                                indices.len() <= crate::transfer::INPUT_WINDOW
                                    && indices.iter().all(|&i| {
                                        (i as usize) < o.bundle.manifest.chunks.len()
                                            && sent.insert(i)
                                    }),
                                "invalid input window"
                            );
                        }
                        _ => bail!("unrequested input"),
                    }
                    traffic
                        .send_window(link, o.scope, kind, seq, &indices, |index| {
                            let data = self.input(o, kind, index)?;
                            if kind == Kind::Input {
                                misses += data.len() as u64;
                            }
                            let meter = (kind == Kind::Input).then(|| {
                                let slice = o
                                    .bundle
                                    .view
                                    .as_ref()
                                    .is_some_and(|v| index >= v.shared.0 && index < v.shared.1);
                                self.track(
                                    o.owner,
                                    if slice { "fluid_slice" } else { "scene_upload" },
                                    data.len() as u64,
                                )
                            });
                            Ok((data, meter))
                        })
                        .await?;
                }
                Message::Cache {
                    offer,
                    used,
                    budget,
                } if metered
                    && descriptor
                    && !cache
                    && offer == o.scope.offer
                    && used <= budget =>
                {
                    let mut s = self.lock();
                    self.authorize(&s, o)?;
                    let meter = &mut s.peers.get_mut(&o.peer).context("peer gone")?.meter;
                    meter.used = used;
                    meter.budget = budget;
                    cache = true;
                }
                Message::SeedFallback {
                    offer,
                    index,
                    reason,
                } if link.conn.alpn() == crate::wire::METERED_ALPN
                    && (swarm || self.has_active_swarm(o))
                    && descriptor
                    && offer == o.scope.offer
                    && peer_bytes.is_none() =>
                {
                    ensure!(
                        (index as usize) < o.bundle.manifest.chunks.len()
                            && !sent.contains(&index)
                            && fallbacks.insert(index),
                        "invalid fallback"
                    );
                    let mut s = self.lock();
                    self.authorize(&s, o)?;
                    let plan = &mut s.runs.get_mut(&o.scope.run).unwrap().swarm;
                    plan.skipped(reason.name());
                    if reason != crate::wire::SeedFailure::Grant {
                        plan.failed += 1;
                    }
                }
                Message::Seeded {
                    offer,
                    source,
                    index,
                    rtt_us,
                } if metered
                    && (swarm || self.has_active_swarm(o))
                    && descriptor
                    && offer == o.scope.offer
                    && peer_bytes.is_none() =>
                {
                    let chunk = o
                        .bundle
                        .manifest
                        .chunks
                        .get(index as usize)
                        .context("invalid leaf")?;
                    ensure!(
                        sent.insert(index) && !fallbacks.contains(&index) && source != o.owner.peer,
                        "duplicate or self seed"
                    );
                    let len = u64::from(chunk.len);
                    seeded += len;
                    let mut s = self.lock();
                    self.authorize(&s, o)?;
                    let r = s.runs.get_mut(&o.scope.run).unwrap();
                    let relayed = r
                        .swarm
                        .scope
                        .receipt(source, o.owner.peer, chunk.blake3)
                        .context("ungranted seed")?;
                    r.swarm.succeeded += 1;
                    // Credit verified P2P bytes as each receipt arrives so live
                    // status and runs completing while a sibling is still
                    // staging report accurate peer_bytes_transferred.
                    r.peer_bytes += len;
                    self.0
                        .pod_to_pod_bytes
                        .fetch_add(len, std::sync::atomic::Ordering::Relaxed);
                    if let Some(p) = s.peers.get_mut(&o.peer) {
                        p.peer_bytes += len;
                    }
                    self.record_p2p_edge(&mut s, source, o.owner.peer, len);
                    // A seeder may already have left. Never add a new identity
                    // on the strength of a worker-supplied observation.
                    if s.runs[&o.scope.run]
                        .swarm
                        .participants
                        .keys()
                        .any(|p| p.peer == source)
                    {
                        s.live.seed(source, o.owner.peer, len, rtt_us, relayed);
                    }
                }
                Message::PeerBytes { offer, bytes }
                    if (swarm || self.has_active_swarm(o))
                        && descriptor
                        && offer == o.scope.offer
                        && peer_bytes.is_none() =>
                {
                    ensure!(!metered || bytes == seeded, "invalid seed count");
                    peer_bytes = Some(bytes);
                }
                Message::Prepared {
                    offer,
                    manifest_sha256,
                    observed_profile,
                } if descriptor
                    && offer == o.scope.offer
                    && manifest_sha256 == o.bundle.digest
                    && observed_profile == o.profile =>
                {
                    ensure!(
                        !metered || seeded == peer_bytes.unwrap_or_default(),
                        "missing seed count"
                    );
                    self.prepared_with_credited(o, traffic.input, misses, peer_bytes.unwrap_or_default(), if metered { seeded } else { 0 })?;
                    return Ok(true);
                }
                Message::Capacity {
                    offer,
                    quota,
                    required,
                    available,
                } if offer == o.scope.offer => {
                    let mut refusal = crate::worker::capacity_detail(quota, required, available);
                    refusal["worker"] = o.peer.to_string().into();
                    if let Some(r) = self.lock().runs.get_mut(&o.scope.run) {
                        r.refusal = Some(refusal);
                    }
                    self.release(o, Reason::CacheFull, None);
                    return Ok(false);
                }
                // Post-receive staging heartbeat (CAS sync, whole-file SHA-256,
                // BAEXTB01 unpack / native Blood compile). `traffic.progress`
                // was already bumped above, resetting `STAGING_IDLE`.
                Message::Progress { attempt, .. }
                    if descriptor && attempt == o.scope.offer => {}
                // Clean, unredacted staging/extension-install failure reported
                // by the worker instead of dropping the QUIC link as offline.
                Message::FailedDiagnostic {
                    attempt,
                    reason,
                    diagnostic,
                } if descriptor && attempt == o.scope.offer => {
                    self.release(o, reason, Some(&diagnostic));
                    return Ok(false);
                }
                Message::Decline { offer, reason } if offer == o.scope.offer => {
                    self.release(o, reason, None);
                    return Ok(false);
                }
                _ => bail!("expected preparation"),
            }
        }
    }

    fn note_progress(&self, o: &Offer, attempt: Id) -> Result<()> {
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let now = self.now();
        let r = s.runs.get_mut(&o.scope.run).context("closed")?;
        if r.authority_mut(o.owner).note_progress(o.owner, attempt, now) {
            return Ok(());
        }
        drop(s);
        self.renew(o, attempt)
    }

    fn renew(&self, o: &Offer, attempt: Id) -> Result<()> {
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let now = self.now();
        let r = s.runs.get_mut(&o.scope.run).context("closed")?;
        if r.authority_mut(o.owner).renew(o.owner, attempt, now) {
            return Ok(());
        }
        // Carbon [P1-RENEW]: if this sibling's 1-unit/final-unit lease was
        // emptied because a racing outbox flush superseded it via done_by_other,
        // keep the renewal alive until the sibling finishes & receives Committed.
        let mut has_units = false;
        let mut any_other = false;
        let mut all_done = !r.probing(o.owner);
        if all_done {
            for (&(_, ord), &(peer, _)) in
                r.issued_attempts.range((attempt, 0)..=(attempt, u32::MAX))
            {
                has_units = true;
                if peer != o.owner.peer || !r.scheduler.is_done(ord) {
                    all_done = false;
                    break;
                }
                if r.scheduler.done_by_other(ord, peer).is_some() {
                    any_other = true;
                }
            }
        }
        ensure!(has_units && all_done && any_other, "stale lease");
        Ok(())
    }

    async fn receive_frame(
        &self,
        link: &mut Link,
        o: &Offer,
        attempt: Id,
        unit: Unit,
        traffic: &mut Traffic,
        prefetched_attempt: Option<Id>,
    ) -> Result<bool> {
        // Idle watchdog (reset whenever the worker reports `Message::Progress`),
        // not a fixed wall-clock cap on long-running Cycles frames.
        let mut until = tokio::time::Instant::now() + RENDER_IDLE;
        let mut beat = tokio::time::interval(BEAT);
        let message = loop {
            tokio::select! {
                _=tokio::time::sleep_until(until)=>bail!("render timeout"),
                _=beat.tick()=>{
                    self.renew(o, attempt)?;
                    link.send(Message::Renew{attempt,ttl_ms:LEASE_MS}).await?;
                    if let Some(pa) = prefetched_attempt {
                        self.renew(o, pa)?;
                        link.send(Message::Renew{attempt: pa, ttl_ms: LEASE_MS}).await?;
                    }
                }
                msg=link.recv()=>match msg?.1 {
                    Message::Yield{attempt:a,reason} if a==attempt=>{
                        self.release(o,reason,None);
                        return Ok(false);
                    }
                    Message::Failed{attempt:a,reason} if a==attempt=>{
                        self.release(o,reason,None);
                        return Ok(false);
                    }
                    Message::FailedDiagnostic{attempt:a,reason,diagnostic} if a==attempt=>{
                        self.release(o,reason,Some(&diagnostic));
                        return Ok(false);
                    }
                    Message::Progress{attempt:a,ordinal,..} if a==attempt && ordinal==unit.ordinal=>{
                        until = tokio::time::Instant::now() + RENDER_IDLE;
                        let _ = self.note_progress(o, attempt);
                        if let Some(pa) = prefetched_attempt {
                            let _ = self.note_progress(o, pa);
                        }
                        continue;
                    }
                    other=>break other,
                },
            }
        };
        let Message::Result {
            run,
            attempt: a,
            ordinal,
            profile,
            w,
            h,
            format: 1,
            len,
            sha256,
            chunk_table_root,
            timing_ms,
            warning_codes,
        } = message
        else {
            bail!("expected result")
        };
        let recipe = o.bundle.manifest.recipe;
        ensure!(
            run == o.scope.run
                && a == attempt
                && ordinal == unit.ordinal
                && profile == o.profile
                && recipe.dimensions() == Some([w, h])
                && (1..=crate::wire::MAX_RESULT_BYTES).contains(&len)
                && warning_codes.is_empty(),
            "invalid frame receipt"
        );
        let (early_ack, stale_result) = {
            let s = self.lock();
            self.authorize(&s, o)?;
            let r = &s.runs[&run];
            let raced_other = o.owner.is_home()
                && !r.probing(o.owner)
                && r.issued_attempts
                    .get(&(attempt, ordinal))
                    .is_some_and(|&(p, u)| p == o.owner.peer && u == unit)
                && r.scheduler.done_by_other(ordinal, o.owner.peer).is_some();
            if raced_other {
                (crate::wire::metered(link.conn.alpn()), false)
            } else if r
                .authority(o.owner)
                .current(o.owner, attempt, ordinal, self.now())
            {
                (false, false)
            } else {
                let genuine = r
                    .issued_attempts
                    .get(&(attempt, ordinal))
                    .is_some_and(|&(p, u)| p == o.owner.peer && u == unit)
                    && r.scheduler
                        .stale_upload(o.owner, attempt, ordinal, self.now());
                ensure!(genuine, "stale result");
                (false, true)
            }
        };
        if stale_result {
            self.note_stale_upload(
                run,
                o.owner,
                attempt,
                ordinal,
                Some(unit.frame),
                "result_precheck",
            );
            bail!("stale_lease_rejected");
        }
        if early_ack {
            link.send(Message::Committed {
                attempt,
                ordinal,
                sha256,
            })
            .await?;
            return Ok(true);
        }
        let scope = o.scope.result(attempt, ordinal);
        let before = traffic.output;
        let recv_progress = traffic.progress.clone();
        // Progress-based idle watchdog for the descriptor and all output chunks.
        // Renew during reads too: a single valid stream may outlast one lease TTL.
        let transfer = async {
            let table = traffic
                .receive_result(link, scope, 0, Expected::Descriptor(chunk_table_root, None))
                .await?;
            let manifest = Manifest::decode(&table)?;
            ensure!(
                manifest.bsg1_ocio().is_none()
                    && manifest.sha256 == sha256
                    && manifest.len == len
                    && manifest.recipe == recipe,
                "wrong result table"
            );
            let mut download = self.track(o.owner, "frame_download", len);
            let mut image = Vec::new();
            let out_window = if crate::wire::metered(link.conn.alpn()) {
                crate::transfer::INPUT_WINDOW
            } else {
                1
            };
            let mut start = 0usize;
            while start < manifest.chunks.len() {
                self.renew(o, attempt)?;
                if let Some(pa) = prefetched_attempt {
                    let _ = self.renew(o, pa);
                }
                let end = (start + out_window).min(manifest.chunks.len());
                if end - start == 1 {
                    let data = traffic
                        .receive_result(
                            link,
                            scope,
                            start as u32,
                            Expected::Chunk(manifest.chunks[start]),
                        )
                        .await?;
                    download.advance(data.len() as u64);
                    image.extend_from_slice(&data);
                } else {
                    let parts = traffic
                        .receive_result_chunks(
                            link,
                            scope,
                            start as u32,
                            &manifest.chunks[start..end],
                        )
                        .await?;
                    for data in parts {
                        download.advance(data.len() as u64);
                        image.extend_from_slice(&data);
                    }
                }
                start = end;
            }
            tokio::task::spawn_blocking(move || {
                manifest.verify(&image)?;
                Ok::<_, anyhow::Error>(image)
            })
            .await?
        };
        let send_wire_renew = crate::wire::metered(link.conn.alpn());
        let image = transfer_with_progress(
            transfer,
            &recv_progress,
            |progressed| {
                if progressed {
                    self.note_progress(o, attempt)?;
                } else {
                    self.renew(o, attempt)?;
                }
                if send_wire_renew {
                    link.try_renew(attempt);
                }
                if let Some(pa) = prefetched_attempt {
                    let _ = if progressed {
                        self.note_progress(o, pa)
                    } else {
                        self.renew(o, pa)
                    };
                    if send_wire_renew {
                        link.try_renew(pa);
                    }
                }
                Ok(())
            },
            STAGING_IDLE,
        )
        .await?;
        let digest = transfer_with_renewal(
            self.commit(run, o.owner, attempt, unit, image, timing_ms),
            || {
                let _ = self.renew(o, attempt);
                if send_wire_renew {
                    link.try_renew(attempt);
                }
                if let Some(pa) = prefetched_attempt {
                    let _ = self.renew(o, pa);
                    if send_wire_renew {
                        link.try_renew(pa);
                    }
                }
                Ok(())
            },
            Duration::from_secs(600),
        )
        .await?;
        if let Some(r) = self.lock().runs.get_mut(&run) {
            r.output += traffic.output - before;
        }
        link.send(Message::Committed {
            attempt,
            ordinal,
            sha256: digest,
        })
        .await?;
        Ok(true)
    }

    async fn wait_remote_ready(
        &self,
        link: &mut Link,
        peer: EndpointId,
        owner: Owner,
    ) -> Result<bool> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        loop {
            let Some(remaining) =
                deadline.checked_duration_since(tokio::time::Instant::now())
            else {
                bail!("timed out waiting for worker ready");
            };
            match tokio::time::timeout(remaining, link.recv()).await??.1 {
                Message::Ready {
                    lane: 0,
                    caps_rev: 1,
                    credit,
                } => {
                    self.credit(peer, owner, Some(credit == 1))?;
                    return Ok(credit == 1);
                }
                Message::Progress { .. } => continue,
                other => bail!("expected ready, got {other:?}"),
            }
        }
    }

    async fn wait_remote_stopped(&self, link: &mut Link, offer: Id) -> Result<()> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        loop {
            let Some(remaining) =
                deadline.checked_duration_since(tokio::time::Instant::now())
            else {
                bail!("timed out waiting for worker stop");
            };
            match tokio::time::timeout(remaining, link.recv()).await??.1 {
                Message::Stopped { attempt, .. } if attempt == offer => return Ok(()),
                Message::Progress { .. } => continue,
                other => bail!("expected stopped, got {other:?}"),
            }
        }
    }

    async fn drive_remote_run(
        &self,
        link: &mut Link,
        peer: EndpointId,
        owner: Owner,
        sel: SelectedRemoteRun,
    ) -> Result<bool> {
        let SelectedRemoteRun {
            id: run,
            offer,
            bundle,
            spec: _spec,
            remote_exts,
            tx,
            cancel,
        } = sel;
        if cancel.is_cancelled() {
            let _ = self.credit(peer, owner, Some(true));
            self.finish_remote_op(run);
            let _ = tx.send(RemoteRunEvent::Failed("cancelled".to_owned()));
            return Ok(true);
        }
        if !remote_exts.is_empty() {
            match self
                .ensure_remote_exts_for_peer(
                    link,
                    peer,
                    owner,
                    offer,
                    None,
                    &remote_exts,
                    &cancel,
                )
                .await?
            {
                ExtEnsureOutcome::Ok => {}
                ExtEnsureOutcome::Rejected(msg) => {
                    let _ = self.credit(peer, owner, Some(true));
                    self.finish_remote_op(run);
                    let _ = tx.send(RemoteRunEvent::Failed(msg));
                    return Ok(true);
                }
                ExtEnsureOutcome::Cancelled => {
                    self.finish_remote_op(run);
                    let _ = tx.send(RemoteRunEvent::Failed("cancelled".to_owned()));
                    bail!("cancelled during remote extension staging");
                }
            }
        }
        let peer_is_remote = self
            .lock()
            .peers
            .get(&peer)
            .map(|p| p.locality.is_remote())
            .unwrap_or_default();
        let mut traffic = Traffic {
            #[cfg(feature = "test-hooks")]
            uplink: self.0.uplink.lock().unwrap().clone(),
            ..Default::default()
        };
        let progress = traffic.progress.clone();
        let manifest_len = bundle.descriptor.len() as u64;
        let logical_bytes = bundle.manifest.len;
        let work_cancel = cancel.clone();
        let mut uploaded_bytes = 0u64;
        let mut unique_chunks: BTreeMap<Hash, Chunk> = BTreeMap::new();
        for chunk in &bundle.manifest.chunks {
            unique_chunks.entry(chunk.blake3).or_insert(*chunk);
        }
        let (seeder_plan, peer_addr, secret, mut inflight_guard) = loop {
            let prepare = {
                let mut s = self.lock();
                let mut waiting: BTreeMap<Id, Arc<tokio::sync::Notify>> = BTreeMap::new();
                let peer_loc = s
                    .peers
                    .get(&peer)
                    .map(|p| p.locality.clone())
                    .unwrap_or_default();
                for hash in unique_chunks.keys() {
                    let peer_has = s
                        .peers
                        .get(&peer)
                        .is_some_and(|p| p.owner == owner && p.cached_chunks.contains(hash));
                    if peer_has {
                        continue;
                    }
                    let has_same_cluster = s.peers.iter().any(|(sid, p)| {
                        *sid != peer
                            && p.conn.open()
                            && p.grant_sender.is_some()
                            && p.locality.same_cluster(&peer_loc)
                            && p.cached_chunks.contains(hash)
                    });
                    if has_same_cluster {
                        continue;
                    }
                    let Some(entries) = s.inflight_input_chunks.get(hash) else {
                        continue;
                    };
                    if let Some((uploader_run, _, _, notify)) = entries.iter().find(|entry| {
                        entry.1 != peer
                            && entry.2.same_cluster(&peer_loc)
                            && s.peers
                                .get(&entry.1)
                                .is_some_and(|p| p.conn.open())
                    }) {
                        waiting
                            .entry(*uploader_run)
                            .or_insert_with(|| notify.clone());
                        continue;
                    }
                    if !peer_loc.is_remote() {
                        continue;
                    }
                    let has_any_remote = s.peers.iter().any(|(sid, p)| {
                        *sid != peer
                            && p.conn.open()
                            && p.grant_sender.is_some()
                            && p.locality.is_remote()
                            && p.cached_chunks.contains(hash)
                    });
                    if has_any_remote {
                        continue;
                    }
                    if let Some((uploader_run, _, _, notify)) =
                        entries.iter().find(|entry| {
                            entry.1 != peer
                                && entry.2.is_remote()
                                && s.peers
                                    .get(&entry.1)
                                    .is_some_and(|p| p.conn.open())
                        })
                    {
                        waiting
                            .entry(*uploader_run)
                            .or_insert_with(|| notify.clone());
                    }
                }
                if let Some(notify) = waiting.into_values().next() {
                    let mut fut = Box::pin(notify.notified_owned());
                    fut.as_mut().enable();
                    DrivePrepare::Wait(fut)
                } else {
                    let peer_addr = s
                        .peers
                        .get(&peer)
                        .filter(|p| p.owner == owner && p.conn.open())
                        .and_then(|p| effective_peer_route(peer, &p.route, &p.conn));
                    let mut remaining: BTreeMap<Hash, Chunk> = BTreeMap::new();
                    for (hash, chunk) in &unique_chunks {
                        let peer_has = s
                            .peers
                            .get(&peer)
                            .is_some_and(|p| p.owner == owner && p.cached_chunks.contains(hash));
                        if !peer_has {
                            remaining.insert(*hash, *chunk);
                        }
                    }
                    let mut seeder_plan = Vec::new();
                    let mut cross_dc_hashes: Vec<Hash> = Vec::new();
                    if let Some(peer_addr_ref) = peer_addr.as_ref() {
                        let mut siblings: Vec<RemoteExtSeeder> = Vec::new();
                        for (&sid, p) in &s.peers {
                            if sid == peer
                                || !p.conn.open()
                                || !crate::broker::peer_metered(&p.conn)
                            {
                                continue;
                            }
                            let Some(sender) = p.grant_sender.clone() else {
                                continue;
                            };
                            let Some(route) =
                                effective_peer_route(sid, &p.route, &p.conn)
                            else {
                                continue;
                            };
                            siblings.push((sid, p.owner, route, sender));
                        }
                        for (sid, _, route, _) in &siblings {
                            if let Some(p) = s.peers.get_mut(sid) {
                                p.route = Some(route.clone());
                            }
                        }
                        for pass in 0..2 {
                            if pass == 1 && !peer_loc.is_remote() {
                                break;
                            }
                            while !remaining.is_empty() {
                                let mut best: Option<(EndpointId, Owner, usize)> = None;
                                for (sid, sowner, _, _) in &siblings {
                                    let Some(p) = s.peers.get(sid) else {
                                        continue;
                                    };
                                    if p.owner != *sowner || !p.conn.open() {
                                        continue;
                                    }
                                    let eligible = if pass == 0 {
                                        p.locality.same_cluster(&peer_loc)
                                    } else {
                                        p.locality.is_remote()
                                            && !p.locality.same_cluster(&peer_loc)
                                    };
                                    if !eligible {
                                        continue;
                                    }
                                    let count = remaining
                                        .keys()
                                        .filter(|hash| p.cached_chunks.contains(*hash))
                                        .count();
                                    if count == 0 {
                                        continue;
                                    }
                                    let better = match &best {
                                        None => true,
                                        Some((best_id, _, best_count)) => {
                                            count > *best_count
                                                || (count == *best_count && *sid < *best_id)
                                        }
                                    };
                                    if better {
                                        best = Some((*sid, *sowner, count));
                                    }
                                }
                                let Some((best_id, best_owner, _)) = best else {
                                    break;
                                };
                                let Some(sibling) =
                                    siblings.iter().find(|entry| entry.0 == best_id)
                                else {
                                    break;
                                };
                                let matched_hashes: Vec<Hash> = remaining
                                    .keys()
                                    .filter(|hash| {
                                        s.peers
                                            .get(&best_id)
                                            .is_some_and(|p| p.cached_chunks.contains(*hash))
                                    })
                                    .copied()
                                    .collect();
                                if pass == 1 {
                                    cross_dc_hashes.extend(matched_hashes.iter().copied());
                                }
                                let matched_chunks: Vec<Chunk> = matched_hashes
                                    .iter()
                                    .filter_map(|hash| remaining.remove(hash))
                                    .collect();
                                seeder_plan.push((
                                    best_id,
                                    best_owner,
                                    sibling.2.clone(),
                                    sibling.3.clone(),
                                    matched_chunks,
                                ));
                            }
                        }
                        if let Some(p) = s.peers.get_mut(&peer) {
                            p.route = Some(peer_addr_ref.clone());
                        }
                    }
                    let mut inflight = Vec::new();
                    if !remaining.is_empty() || !cross_dc_hashes.is_empty() {
                        let staging_done = Arc::new(tokio::sync::Notify::new());
                        let entry = (run, peer, peer_loc.clone(), staging_done.clone());
                        for hash in remaining
                            .keys()
                            .copied()
                            .chain(cross_dc_hashes.iter().copied())
                        {
                            s.inflight_input_chunks
                                .entry(hash)
                                .or_default()
                                .push(entry.clone());
                            inflight.push((hash, staging_done.clone()));
                        }
                    }
                    let secret = s.trust.key();
                    DrivePrepare::Ready {
                        seeder_plan,
                        peer_addr,
                        secret,
                        inflight,
                    }
                }
            };
            match prepare {
                DrivePrepare::Wait(mut fut) => {
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            self.finish_remote_op(run);
                            let _ = tx.send(RemoteRunEvent::Failed("cancelled".to_owned()));
                            bail!("cancelled during remote input staging");
                        }
                        _ = link.conn.closed() => bail!("disconnected"),
                        _ = &mut fut => {}
                    }
                }
                DrivePrepare::Ready {
                    seeder_plan,
                    peer_addr,
                    secret,
                    inflight,
                } => {
                    break (
                        seeder_plan,
                        peer_addr,
                        secret,
                        InflightInputGuard {
                            home: self.clone(),
                            run,
                            entries: inflight,
                            active: true,
                        },
                    );
                }
            }
        };
        let mut seed_revokers = Vec::new();
        if let Some(peer_addr) = peer_addr.as_ref() {
            for (sid, sowner, saddr, ssender, matched_chunks) in &seeder_plan {
                let Some((grant, chunks_bytes, scope)) = crate::swarm::sign_seed_chunks_grant(
                    run,
                    &[
                        (saddr.clone(), sowner.epoch),
                        (peer_addr.clone(), owner.epoch),
                    ],
                    matched_chunks,
                    *sid,
                    &secret,
                )?
                else {
                    continue;
                };
                let relay = Arc::new(std::sync::atomic::AtomicU64::new(0));
                if let Ok(r_seeder) = ssender.grant_seed_chunks(
                    run,
                    grant.clone(),
                    chunks_bytes.clone(),
                    relay.clone(),
                    scope.clone(),
                ) && let Ok(r_peer) =
                    link.grant_seed_chunks(run, grant, chunks_bytes, relay, scope)
                {
                    seed_revokers.push(r_seeder);
                    seed_revokers.push(r_peer);
                }
            }
        }
        let mut staged_to_peer: Vec<Hash> = Vec::new();
        let mut seeded_indices: BTreeSet<u32> = BTreeSet::new();
        let mut peer_bytes_reported = false;
        let mut input_synced = false;
        enum DriveEnd {
            Result(ba_protocol::farm::remote_run::RemoteRunResult),
            FailedDiagnostic(String),
            Declined(crate::wire::Reason),
            Cancelled,
        }
        let work = async {
            link.send(Message::RemoteRun {
                run,
                offer,
                manifest_sha256: bundle.digest,
                manifest_len,
                logical_bytes,
            })
            .await?;
            let scope = Scope {
                run,
                offer,
                attempt: None,
                ordinal: None,
            };
            let mut descriptor_sent = false;
            let mut sent_indices = BTreeSet::new();
            loop {
                if work_cancel.is_cancelled() {
                    return Ok(DriveEnd::Cancelled);
                }
                tokio::select! {
                    biased;
                    _ = work_cancel.cancelled() => return Ok(DriveEnd::Cancelled),
                    msg = link.recv() => {
                        let (seq, message) = msg?;
                        traffic
                            .progress
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        match message {
                            Message::Need {
                                offer: o,
                                kind,
                                indices,
                            } if o == offer => {
                                match kind {
                                    Kind::Manifest if !descriptor_sent && indices == [0] => {
                                        descriptor_sent = true;
                                    }
                                    Kind::Input if descriptor_sent => {
                                        ensure!(
                                            !indices.is_empty()
                                                && indices.len()
                                                    <= crate::transfer::INPUT_WINDOW
                                                && indices.iter().all(|&i| {
                                                    (i as usize) < bundle.manifest.chunks.len()
                                                        && sent_indices.insert(i)
                                                }),
                                            "invalid remote run input window"
                                        );
                                    }
                                    _ => bail!("unrequested remote run input"),
                                }
                                let mut window_bytes = 0u64;
                                traffic
                                    .send_window(
                                        link,
                                        scope,
                                        kind,
                                        seq,
                                        &indices,
                                        |index| {
                                            let data = bundle.leaf(kind, index)?;
                                            let meter = if kind == Kind::Input {
                                                let sent = data.len() as u64;
                                                uploaded_bytes += sent;
                                                window_bytes += sent;
                                                self.0
                                                    .remote_run_input_bytes_sent
                                                    .fetch_add(
                                                        sent,
                                                        std::sync::atomic::Ordering::Relaxed,
                                                    );
                                                if peer_is_remote {
                                                    self.0.home_cloud_bytes_sent.fetch_add(
                                                        sent,
                                                        std::sync::atomic::Ordering::Relaxed,
                                                    );
                                                } else {
                                                    self.0.home_lan_bytes_sent.fetch_add(
                                                        sent,
                                                        std::sync::atomic::Ordering::Relaxed,
                                                    );
                                                }
                                                Some(self.track(owner, "scene_upload", sent))
                                            } else {
                                                None
                                            };
                                            Ok((data, meter))
                                        },
                                    )
                                    .await?;
                                if kind == Kind::Input {
                                    if window_bytes > 0 {
                                        {
                                            let mut s = self.lock();
                                            if let Some(p) = s
                                                .peers
                                                .get_mut(&peer)
                                                .filter(|p| p.owner == owner)
                                            {
                                                p.input += window_bytes;
                                            }
                                        }
                                        self.0.changed.notify_waiters();
                                    }
                                    for &index in &indices {
                                        let chunk = &bundle.manifest.chunks[index as usize];
                                        staged_to_peer.push(chunk.blake3);
                                        if bundle.is_ext_payload_leaf(index) {
                                            self.0.home_ext_bytes_sent.fetch_add(
                                                chunk.len as u64,
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                        }
                                    }
                                }
                            }
                            Message::Seeded {
                                offer: o,
                                source,
                                index,
                                rtt_us: _,
                            } if o == offer => {
                                ensure!(
                                    (index as usize) < bundle.manifest.chunks.len()
                                        && seeded_indices.insert(index),
                                    "invalid remote run seed receipt"
                                );
                                let chunk = &bundle.manifest.chunks[index as usize];
                                {
                                    let mut s = self.lock();
                                    self.record_p2p_edge(
                                        &mut s,
                                        source,
                                        *peer.as_bytes(),
                                        u64::from(chunk.len),
                                    );
                                }
                                staged_to_peer.push(chunk.blake3);
                            }
                            Message::SeedFallback {
                                offer: o,
                                index,
                                reason: _,
                            } if o == offer => {
                                ensure!(
                                    (index as usize) < bundle.manifest.chunks.len(),
                                    "invalid remote run seed fallback"
                                );
                                let blake3 = bundle.manifest.chunks[index as usize].blake3;
                                let mut s = self.lock();
                                for (sid, sowner, _, _, matched_chunks) in &seeder_plan {
                                    if matched_chunks.iter().any(|c| c.blake3 == blake3)
                                        && let Some(p) = s
                                            .peers
                                            .get_mut(sid)
                                            .filter(|p| p.owner == *sowner)
                                    {
                                        p.cached_chunks.remove(&blake3);
                                    }
                                }
                            }
                            Message::PeerBytes { offer: o, bytes } if o == offer => {
                                ensure!(
                                    !peer_bytes_reported,
                                    "duplicate remote run peer byte receipt"
                                );
                                peer_bytes_reported = true;
                                self.0
                                    .pod_to_pod_bytes
                                    .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                                let mut s = self.lock();
                                if let Some(p) = s
                                    .peers
                                    .get_mut(&peer)
                                    .filter(|p| p.owner == owner)
                                {
                                    p.peer_bytes += bytes;
                                }
                            }
                            Message::Cache {
                                offer: o,
                                used,
                                budget,
                            } if o == offer => {
                                {
                                    let mut s = self.lock();
                                    if let Some(p) = s
                                        .peers
                                        .get_mut(&peer)
                                        .filter(|p| p.owner == owner)
                                    {
                                        p.meter.used = used;
                                        p.meter.budget = budget;
                                    }
                                }
                                self.0.changed.notify_waiters();
                            }
                            Message::Progress {
                                attempt,
                                stage,
                                elapsed_ms,
                                ..
                            } if attempt == offer => {
                                let next_state =
                                    ba_protocol::farm::remote_run::RemoteRunStage::from_code(stage)
                                        .map(ba_protocol::farm::remote_run::RemoteRunStage::worker_state);
                                let sync_now = stage >= 1 && !input_synced;
                                if sync_now {
                                    input_synced = true;
                                }
                                let mut state_changed = false;
                                if sync_now || next_state.is_some() {
                                    let mut s = self.lock();
                                    if let Some(p) = s
                                        .peers
                                        .get_mut(&peer)
                                        .filter(|p| p.owner == owner)
                                    {
                                        if sync_now {
                                            for hash in staged_to_peer.drain(..) {
                                                p.cached_chunks.insert(hash);
                                            }
                                            for chunk in &bundle.manifest.chunks {
                                                p.cached_chunks.insert(chunk.blake3);
                                            }
                                        }
                                        if let Some(st) = next_state
                                            && p.state != st
                                        {
                                            p.state = st;
                                            state_changed = true;
                                        }
                                    } else if sync_now {
                                        staged_to_peer.clear();
                                    }
                                }
                                if sync_now {
                                    inflight_guard.release();
                                    seed_revokers.clear();
                                }
                                if state_changed {
                                    self.0.changed.notify_waiters();
                                }
                                let _ = tx.send(RemoteRunEvent::Progress {
                                    stage,
                                    uploaded_bytes,
                                    elapsed_ms,
                                });
                            }
                            Message::Decline { offer: o, reason } if o == offer => {
                                return Ok(DriveEnd::Declined(reason));
                            }
                            Message::Failed { attempt, reason } if attempt == offer => {
                                return Ok(DriveEnd::FailedDiagnostic(format!(
                                    "remote worker failed: {reason:?}"
                                )));
                            }
                            Message::FailedDiagnostic {
                                attempt,
                                reason,
                                diagnostic,
                            } if attempt == offer => {
                                let detail = diagnostic.detail();
                                let message = if detail.is_empty() {
                                    format!("remote worker failed: {reason:?}")
                                } else {
                                    detail
                                };
                                return Ok(DriveEnd::FailedDiagnostic(message));
                            }
                            Message::RemoteRunDone {
                                offer: o,
                                len,
                                sha256: result_sha256,
                                chunk_table_root,
                            } if o == offer => {
                                let result_scope = Scope {
                                    run,
                                    offer,
                                    attempt: Some(offer),
                                    ordinal: Some(0),
                                };
                                let table = traffic
                                    .receive_result(
                                        link,
                                        result_scope,
                                        0,
                                        Expected::Descriptor(chunk_table_root, None),
                                    )
                                    .await?;
                                ensure!(
                                    crate::sha256(&table) == chunk_table_root,
                                    "wrong remote result table root"
                                );
                                let result_manifest = Manifest::decode(&table)?;
                                ensure!(
                                    result_manifest.bsg1_ocio().is_none()
                                        && result_manifest.len == len
                                        && result_manifest.sha256 == result_sha256,
                                    "wrong remote result table"
                                );
                                let mut result_bytes =
                                    Vec::with_capacity(len.min(1 << 20) as usize);
                                let out_window = crate::transfer::INPUT_WINDOW;
                                let mut start = 0usize;
                                while start < result_manifest.chunks.len() {
                                    let end = (start + out_window)
                                        .min(result_manifest.chunks.len());
                                    let parts = traffic
                                        .receive_result_chunks(
                                            link,
                                            result_scope,
                                            start as u32,
                                            &result_manifest.chunks[start..end],
                                        )
                                        .await?;
                                    for data in parts {
                                        result_bytes.extend_from_slice(&data);
                                    }
                                    start = end;
                                }
                                ensure!(
                                    result_bytes.len() as u64 == len
                                        && crate::sha256(&result_bytes) == result_sha256,
                                    "remote result payload mismatch"
                                );
                                result_manifest.verify(&result_bytes)?;
                                let result =
                                    ba_protocol::farm::remote_run::RemoteRunResult::decode_le(
                                        &result_bytes,
                                    )
                                    .map_err(anyhow::Error::msg)?;
                                {
                                    let mut s = self.lock();
                                    if let Some(p) = s
                                        .peers
                                        .get_mut(&peer)
                                        .filter(|p| p.owner == owner)
                                    {
                                        for hash in staged_to_peer.drain(..) {
                                            p.cached_chunks.insert(hash);
                                        }
                                        for chunk in &bundle.manifest.chunks {
                                            p.cached_chunks.insert(chunk.blake3);
                                        }
                                    } else {
                                        staged_to_peer.clear();
                                    }
                                }
                                inflight_guard.release();
                                seed_revokers.clear();
                                return Ok(DriveEnd::Result(result));
                            }
                            other => bail!("expected remote run message, got {other:?}"),
                        }
                    }
                }
            }
        };
        let end = transfer_with_progress(work, &progress, |_| Ok(()), STAGING_IDLE).await?;
        inflight_guard.release();
        seed_revokers.clear();
        match end {
            DriveEnd::Result(result) => {
                if let ba_protocol::farm::remote_run::RemoteRunResult::Ok(ref ok) = result {
                    ensure!(
                        ok.pin.seeder_id == *peer.as_bytes(),
                        "remote result seeder mismatch"
                    );
                    ensure!(
                        crate::sha256(&ok.pin.manifest_descriptor) == ok.pin.manifest_sha256,
                        "remote result manifest hash mismatch"
                    );
                    let manifest = Manifest::decode(&ok.pin.manifest_descriptor)?;
                    ensure!(
                        manifest.len == ok.pin.logical_bytes,
                        "remote result logical length mismatch"
                    );
                }
                link.send(Message::Release { offer }).await?;
                let new_ready = self.wait_remote_ready(link, peer, owner).await?;
                if let ba_protocol::farm::remote_run::RemoteRunResult::Ok(ref ok) = result {
                    let mut s = self.lock();
                    if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                        p.last_scene = Some(ok.pin.manifest_sha256);
                    }
                    drop(s);
                    self.0.changed.notify_waiters();
                }
                self.finish_remote_op(run);
                let _ = tx.send(RemoteRunEvent::Done(result));
                Ok(new_ready)
            }
            DriveEnd::FailedDiagnostic(message) => {
                let new_ready = self.wait_remote_ready(link, peer, owner).await?;
                self.finish_remote_op(run);
                let _ = tx.send(RemoteRunEvent::Failed(message));
                Ok(new_ready)
            }
            DriveEnd::Declined(reason) => {
                link.send(Message::Release { offer }).await?;
                let new_ready = self.wait_remote_ready(link, peer, owner).await?;
                self.finish_remote_op(run);
                let _ = tx.send(RemoteRunEvent::Failed(format!(
                    "remote worker declined remote run: {reason:?}"
                )));
                Ok(new_ready)
            }
            DriveEnd::Cancelled => {
                link.send(Message::Cancel {
                    run,
                    attempt: None,
                })
                .await?;
                self.wait_remote_stopped(link, offer).await?;
                let new_ready = self.wait_remote_ready(link, peer, owner).await?;
                self.finish_remote_op(run);
                let _ = tx.send(RemoteRunEvent::Failed("cancelled".to_owned()));
                Ok(new_ready)
            }
        }
    }

    async fn drive_pull_scene(
        &self,
        link: &mut Link,
        peer: EndpointId,
        owner: Owner,
        sel: SelectedRemotePull,
    ) -> Result<bool> {
        let SelectedRemotePull {
            id: run,
            offer,
            pin,
            manifest,
            dest_path,
            tx,
            cancel,
        } = sel;
        if cancel.is_cancelled() {
            let _ = self.credit(peer, owner, Some(true));
            self.finish_remote_op(run);
            let _ = tx.send(PullSceneEvent::Failed("cancelled".to_owned()));
            return Ok(true);
        }
        let raw_len = pin.meta.raw_scene_len;
        ensure!(
            raw_len > 0 && raw_len <= manifest.len,
            "pinned scene raw length out of range"
        );
        let parent_dir = dest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."))
            .to_path_buf();
        std::fs::create_dir_all(&parent_dir)
            .with_context(|| format!("creating {}", parent_dir.display()))?;
        let tempfile = tempfile::Builder::new()
            .prefix(".ba-pull-scene-")
            .tempfile_in(&parent_dir)?;
        let reopened = tempfile.reopen()?;
        let manifest_descriptor = pin.manifest_descriptor.clone();
        let manifest_sha256 = pin.manifest_sha256;
        let manifest_len = manifest_descriptor.len() as u64;
        let expected_sha = pin.meta.raw_scene_sha256;
        let mut traffic = Traffic {
            #[cfg(feature = "test-hooks")]
            uplink: self.0.uplink.lock().unwrap().clone(),
            ..Default::default()
        };
        let progress = traffic.progress.clone();
        let work_cancel = cancel.clone();
        let started = tokio::time::Instant::now();
        enum PullEnd {
            Done { bytes: u64, sha256: Hash },
            Cancelled,
            FailedDiagnostic(String),
            Failed(String),
        }
        let work = async {
            let mut file = tokio::fs::File::from_std(reopened);
            link.send(Message::PullScene {
                run,
                offer,
                manifest_sha256,
                manifest_len,
            })
            .await?;
            let scope = Scope {
                run,
                offer,
                attempt: None,
                ordinal: None,
            };
            let mut manifest_sent = false;
            loop {
                if work_cancel.is_cancelled() {
                    return Ok(PullEnd::Cancelled);
                }
                let (seq, msg) = link.recv().await?;
                traffic
                    .progress
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                match msg {
                    Message::Need {
                        offer: o,
                        kind: Kind::Manifest,
                        indices,
                    } if o == offer && !manifest_sent && indices == [0] => {
                        manifest_sent = true;
                        traffic
                            .send_window(
                                link,
                                scope,
                                Kind::Manifest,
                                seq,
                                &[0],
                                |_| Ok((manifest_descriptor.as_slice(), None)),
                            )
                            .await?;
                    }
                    Message::Prepared {
                        offer: o,
                        manifest_sha256: h,
                        ..
                    } if o == offer && h == manifest_sha256 => break,
                    Message::Failed { attempt, reason } if attempt == offer => {
                        return Ok(PullEnd::FailedDiagnostic(format!(
                            "remote worker failed: {reason:?}"
                        )));
                    }
                    Message::FailedDiagnostic {
                        attempt,
                        reason,
                        diagnostic,
                    } if attempt == offer => {
                        let detail = diagnostic.detail();
                        let message = if detail.is_empty() {
                            format!("remote worker failed: {reason:?}")
                        } else {
                            detail
                        };
                        return Ok(PullEnd::FailedDiagnostic(message));
                    }
                    other => bail!("expected pull scene preparation, got {other:?}"),
                }
            }
            let mut need_chunks = 0usize;
            let mut acc = 0u64;
            for chunk in &manifest.chunks {
                acc += u64::from(chunk.len);
                need_chunks += 1;
                if acc >= raw_len {
                    break;
                }
            }
            ensure!(acc >= raw_len, "pinned scene manifest shorter than raw scene");
            let result_scope = Scope {
                run,
                offer,
                attempt: Some(offer),
                ordinal: Some(0),
            };
            let mut remaining = raw_len;
            let mut written = 0u64;
            let mut hasher = sha2::Sha256::new();
            let mut start = 0usize;
            while start < need_chunks {
                if work_cancel.is_cancelled() {
                    return Ok(PullEnd::Cancelled);
                }
                let end =
                    (start + crate::transfer::INPUT_WINDOW).min(need_chunks);
                let parts = traffic
                    .receive_result_chunks(
                        link,
                        result_scope,
                        start as u32,
                        &manifest.chunks[start..end],
                    )
                    .await?;
                for data in parts {
                    self.0
                        .home_bake_bytes_recv
                        .fetch_add(data.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    let take = usize::try_from(remaining.min(data.len() as u64))
                        .unwrap_or(data.len());
                    if take > 0 {
                        use sha2::Digest;
                        hasher.update(&data[..take]);
                        file.write_all(&data[..take]).await?;
                        remaining -= take as u64;
                        written += take as u64;
                    }
                    let _ = tx.send(PullSceneEvent::Progress {
                        received_bytes: written,
                        total_bytes: raw_len,
                        elapsed_ms: u64::try_from(started.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                    });
                }
                start = end;
            }
            ensure!(remaining == 0, "pull scene incomplete");
            if work_cancel.is_cancelled() {
                return Ok(PullEnd::Cancelled);
            }
            file.flush().await?;
            file.sync_all().await?;
            drop(file);
            use sha2::Digest;
            let digest: Hash = hasher.finalize().into();
            if digest != expected_sha {
                return Ok(PullEnd::Failed(format!(
                    "pulled scene SHA-256 mismatch: expected {}, got {}",
                    hex::encode(expected_sha),
                    hex::encode(digest)
                )));
            }
            Ok(PullEnd::Done {
                bytes: written,
                sha256: digest,
            })
        };
        let end = transfer_with_progress(work, &progress, |_| Ok(()), STAGING_IDLE).await?;
        match end {
            PullEnd::Done { bytes, sha256 } => {
                link.send(Message::Release { offer }).await?;
                let new_ready = self.wait_remote_ready(link, peer, owner).await?;
                tempfile
                    .persist(&dest_path)
                    .map_err(|e| e.error)
                    .with_context(|| format!("persisting pulled scene {}", dest_path.display()))?;
                self.finish_remote_op(run);
                let _ = tx.send(PullSceneEvent::Done { bytes, sha256 });
                Ok(new_ready)
            }
            PullEnd::FailedDiagnostic(message) => {
                let new_ready = self.wait_remote_ready(link, peer, owner).await?;
                self.finish_remote_op(run);
                let _ = tx.send(PullSceneEvent::Failed(message));
                Ok(new_ready)
            }
            PullEnd::Failed(message) => {
                link.send(Message::Release { offer }).await?;
                let new_ready = self.wait_remote_ready(link, peer, owner).await?;
                self.finish_remote_op(run);
                let _ = tx.send(PullSceneEvent::Failed(message));
                Ok(new_ready)
            }
            PullEnd::Cancelled => {
                link.send(Message::Cancel {
                    run,
                    attempt: None,
                })
                .await?;
                self.wait_remote_stopped(link, offer).await?;
                let new_ready = self.wait_remote_ready(link, peer, owner).await?;
                self.finish_remote_op(run);
                let _ = tx.send(PullSceneEvent::Failed("cancelled".to_owned()));
                Ok(new_ready)
            }
        }
    }
}

/// Idle silence watchdog for active staging and bulk result transfers.
/// Reset on every 64 KiB block, `DataAck`, or staging control message.
const STAGING_IDLE: Duration = Duration::from_secs(180);
/// Idle silence watchdog for a remote worker rendering a frame with zero
/// `Message::Progress` heartbeats.
const RENDER_IDLE: Duration = Duration::from_secs(600);

async fn await_ext_stage(
    link: &mut Link,
    req_id: Id,
    cancel: &CancellationToken,
) -> Result<ExtStageEnd> {
    let progress = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let stage_progress = progress.clone();
    let work = async {
        loop {
            let message = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return Ok::<_, anyhow::Error>(ExtStageEnd::Cancelled);
                }
                msg = link.recv() => msg?.1,
            };
            stage_progress.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            match message {
                Message::Progress { attempt, .. } if attempt == req_id => {}
                Message::ExtStaged {
                    req_id: r,
                    blake3,
                    peer_bytes,
                } if r == req_id => {
                    return Ok(ExtStageEnd::Staged { blake3, peer_bytes });
                }
                Message::FailedDiagnostic {
                    attempt,
                    reason,
                    diagnostic,
                } if attempt == req_id => {
                    let detail = diagnostic.detail();
                    let text = if detail.is_empty() {
                        format!("remote extension staging failed: {reason:?}")
                    } else {
                        detail
                    };
                    return Ok(ExtStageEnd::Failed(text));
                }
                Message::Failed { attempt, reason } if attempt == req_id => {
                    return Ok(ExtStageEnd::Failed(format!(
                        "remote extension staging failed: {reason:?}"
                    )));
                }
                other => bail!("unexpected message during ExtStage: {other:?}"),
            }
        }
    };
    transfer_with_progress(work, &progress, |_| Ok(()), STAGING_IDLE).await
}

/// Run `work` while renewing leases on `BEAT`, failing only when `progress`
/// stops advancing for a full `idle` window (zero wall-clock cap on active
/// transfers; a genuinely stalled transfer still times out at `idle`).
async fn transfer_with_progress<T>(
    work: impl Future<Output = Result<T>>,
    progress: &std::sync::atomic::AtomicU64,
    mut renew: impl FnMut(bool) -> Result<()>,
    idle: Duration,
) -> Result<T> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut beat = tokio::time::interval(BEAT);
    let mut seen = progress.load(Relaxed);
    let mut deadline = tokio::time::Instant::now() + idle;
    tokio::pin!(work);
    loop {
        tokio::select! {
            biased;
            result = &mut work => return result,
            _ = tokio::time::sleep_until(deadline) => {
                let now_seen = progress.load(Relaxed);
                if now_seen != seen {
                    seen = now_seen;
                    deadline = tokio::time::Instant::now() + idle;
                    continue;
                }
                bail!("transfer timeout");
            }
            _ = beat.tick() => {
                let now_seen = progress.load(Relaxed);
                let progressed = now_seen != seen;
                if progressed {
                    seen = now_seen;
                    deadline = tokio::time::Instant::now() + idle;
                }
                renew(progressed)?;
            }
        }
    }
}

/// Fixed-idle renewal helper for non-streamed steps (e.g. local commit/projection).
async fn transfer_with_renewal<T>(
    work: impl Future<Output = Result<T>>,
    mut renew: impl FnMut() -> Result<()>,
    budget: Duration,
) -> Result<T> {
    let mut beat = tokio::time::interval(BEAT);
    let deadline = tokio::time::Instant::now() + budget;
    tokio::pin!(work);
    loop {
        tokio::select! {
            biased;
            _=tokio::time::sleep_until(deadline)=>bail!("transfer timeout"),
            _=beat.tick()=>renew()?,
            result=&mut work=>return result,
        }
    }
}

#[tokio::test]
async fn active_progress_extends_transfer_past_idle_window_while_stall_times_out() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let idle = Duration::from_millis(80);
    let progress = std::sync::Arc::new(AtomicU64::new(0));
    let p = progress.clone();
    let work = async move {
        for _ in 0..8 {
            tokio::time::sleep(Duration::from_millis(30)).await;
            p.fetch_add(1, Relaxed);
        }
        Ok::<_, anyhow::Error>(42u32)
    };
    let val = transfer_with_progress(work, &progress, |_| Ok(()), idle)
        .await
        .expect("actively progressing transfer must not hit idle timeout");
    assert_eq!(val, 42);

    let silent = AtomicU64::new(0);
    let err = transfer_with_progress(
        std::future::pending::<Result<()>>(),
        &silent,
        |_| Ok(()),
        idle,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("transfer timeout"), "{err}");
}

#[tokio::test]
async fn slow_chunks_renew_without_extending_the_transfer_budget() {
    let mut beats = 0;
    let stalled = std::future::pending::<Result<()>>();
    let err = transfer_with_renewal(
        stalled,
        || {
            beats += 1;
            Ok(())
        },
        BEAT * 2 + Duration::from_millis(200),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("transfer timeout"));
    assert!(beats >= 3);
}

/// Build a peer's effective advertised route by combining its reported
/// Message::Routes (when present) with the live IP and relay paths observed
/// on Home's authenticated QUIC connection. Synthesizes an EndpointAddr even
/// when the worker's initial Message::Routes was empty so NAT'd cloud pods
/// still join the swarm with their observed relay/IP addresses.
fn effective_peer_route(
    peer: EndpointId,
    lane_route: &Option<EndpointAddr>,
    conn: &PeerLink,
) -> Option<EndpointAddr> {
    match conn {
        PeerLink::Quic(c) => {
            let mut addr = lane_route.clone().unwrap_or_else(|| EndpointAddr::new(peer));
            crate::endpoint::merge_observed_paths(&mut addr, c);
            (!addr.is_empty()).then_some(addr)
        }
        PeerLink::Mesh { .. } | PeerLink::Disconnected => {
            lane_route.clone().filter(|a| !a.is_empty())
        }
        #[cfg(feature = "test-hooks")]
        PeerLink::Controlled => lane_route.clone().filter(|a| !a.is_empty()),
    }
}

fn is_remote_cloud_addr(is_cloud: bool, addr: &EndpointAddr) -> bool {
    is_cloud
        && addr.addrs.iter().any(|t| match t {
            iroh::TransportAddr::Ip(s) => !s.ip().to_canonical().is_loopback(),
            iroh::TransportAddr::Relay(_) => true,
            _ => false,
        })
}

fn producer_reachable_for_cohort(
    has_remote_cloud: bool,
    candidate_is_cloud: bool,
    addr: &EndpointAddr,
) -> bool {
    !has_remote_cloud
        || candidate_is_cloud
        || addr
            .addrs
            .iter()
            .any(|t| matches!(t, iroh::TransportAddr::Relay(_)))
}

#[test]
fn remote_cloud_cohort_skips_lan_only_producer() -> Result<()> {
    let lan_only = EndpointAddr::new(iroh::SecretKey::generate().public())
        .with_ip_addr("192.168.1.11:3750".parse()?);
    let lan_relayed = EndpointAddr::new(iroh::SecretKey::generate().public())
        .with_ip_addr("192.168.1.12:3750".parse()?)
        .with_relay_url("https://relay.example.invalid/".parse()?);
    let cloud_remote = EndpointAddr::new(iroh::SecretKey::generate().public())
        .with_relay_url("https://relay.example.invalid/".parse()?);
    let cloud_loopback = EndpointAddr::new(iroh::SecretKey::generate().public())
        .with_ip_addr("127.0.0.1:3751".parse()?);

    assert!(is_remote_cloud_addr(true, &cloud_remote));
    assert!(!is_remote_cloud_addr(true, &cloud_loopback));
    assert!(!is_remote_cloud_addr(false, &lan_relayed));

    assert!(!producer_reachable_for_cohort(true, false, &lan_only));
    assert!(producer_reachable_for_cohort(true, false, &lan_relayed));
    assert!(producer_reachable_for_cohort(true, true, &cloud_remote));
    assert!(producer_reachable_for_cohort(false, false, &lan_only));
    Ok(())
}

#[test]
fn native_handshake_never_redeems_an_ephemeral_invite() -> Result<()> {
    use crate::trust::{Role, Trust};
    let root = tempfile::tempdir()?;
    let home = Home::new(
        Trust::open(&root.path().join("home"), Role::Home)?,
        root.path().join("jobs"),
        vec![Cohort {
            abi: [1; 32],
            profile: [2; 32],
            device: crate::Device::Cpu,
        }],
    )?
    .with_document_check(|_, _| true);
    let peer = iroh::SecretKey::generate().public();
    let addr = EndpointAddr::new(home.id()).with_ip_addr("127.0.0.1:3750".parse()?);
    let (_, ticket) = home.invite("film", [3; 16], addr, 600)?;
    let pair = crate::invite::pairing(&ticket, peer)?.message;
    assert!(!home.accepts_render(&home.lock(), peer, crate::wire::BSG1_ALPN));
    assert!(home.authenticate(peer, pair.clone(), vec![], true).is_err());
    assert!(home.authenticate(peer, pair, vec![], false)?.1.is_some());
    Ok(())
}

/// Decide whether a `skip_home` worker should proceed past the calibration gate
/// (`Some(calibrate)`) or keep waiting for ordinal 0 (`None`).
fn resolve_skip_home_calibration(
    leader: &mut Option<Hash>,
    peer: Hash,
    leader_alive: bool,
    frame0_done: bool,
) -> Option<bool> {
    // Check the leader before `frame0_done` so a re-offered calibration leader
    // never re-renders frame 0 to compare against itself.
    if *leader == Some(peer) {
        return Some(false);
    }
    if frame0_done {
        return Some(true);
    }
    if leader.is_none() || !leader_alive {
        *leader = Some(peer);
        return Some(false);
    }
    None
}

#[test]
fn calibration_leader_does_not_recalibrate_against_itself_on_reoffer() {
    let leader_peer = [1u8; 32];
    let sibling_peer = [2u8; 32];
    let mut leader = None;
    // First worker claims leadership and skips self-calibration.
    assert_eq!(
        resolve_skip_home_calibration(&mut leader, leader_peer, false, false),
        Some(false)
    );
    assert_eq!(leader, Some(leader_peer));
    // Sibling waits while frame 0 is still in flight on the live leader.
    assert_eq!(
        resolve_skip_home_calibration(&mut leader, sibling_peer, true, false),
        None
    );
    // Once frame 0 is done, a re-offered leader skips calibration; a sibling calibrates.
    assert_eq!(
        resolve_skip_home_calibration(&mut leader, leader_peer, true, true),
        Some(false)
    );
    assert_eq!(
        resolve_skip_home_calibration(&mut leader, sibling_peer, true, true),
        Some(true)
    );
}
