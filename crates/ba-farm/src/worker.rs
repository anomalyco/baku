//! A worker dials one pinned home. The launcher sees a private verified
//! spool and a closed numeric recipe, never control frames or peer paths.
use crate::{
    CancellationToken, Hash, Id, Recipe, Unit,
    broker::Cohort,
    endpoint::Network,
    invite,
    link::{HEARTBEAT_MS, HELLO, Hello, LEASE_MS, Link},
    manifest::Manifest,
    random, sha256,
    store::Store,
    transfer::{Expected, MAX_IMAGE, MAX_SCENE, Scope, Traffic},
    trust::Trust,
    wire::{Kind, Message, Reason},
};
use anyhow::{Context, Result, bail, ensure};
use iroh::{Endpoint, EndpointAddr, EndpointId, endpoint::Connection};
use iroh_tickets::{Ticket, endpoint::EndpointTicket};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::time::{sleep_until, timeout};

pub(crate) fn render_refusal(reason: Reason) -> Option<Value> {
    let (code, detail) = reason.render_failure()?;
    Some(json!({"reason":"worker_render_failed", "error_code":code, "detail":detail}))
}

/// Implemented by the local trusted launcher. It must kill and reap the
/// disposable child on cancellation, including when its future is dropped.
pub trait Renderer: Send + Sync + 'static {
    fn retire(&self) -> impl Future<Output = ()> + Send {
        std::future::ready(())
    }
    /// A capability is not a credit until the installed backend renders a
    /// local reference under the exact same containment and admission.
    /// Only Failed means an admitted reference rejected this backend.
    /// LocalPriority is temporary; NoSandbox is not evidence against a GPU.
    fn warmup(&self) -> impl Future<Output = Result<(), Reason>> + Send {
        std::future::ready(Ok(()))
    }
    fn contained(&self) -> bool {
        true
    }
    fn busy(&self) -> bool;
    fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> impl Future<Output = Result<Vec<u8>, Reason>> + Send;
}

pub(crate) fn capacity(
    logical: u64,
    quota: Option<u64>,
    free: u64,
    runtime: u64,
    budget: u64,
) -> Option<(bool, u64, u64)> {
    if let Some(limit) = quota
        && logical > limit
    {
        return Some((true, logical, limit));
    }
    // Reserve for the spool and a cold cache, plus the private copy on
    // Windows and Metal. This is a conservative preflight, not a disk lock.
    let copies = if cfg!(any(windows, target_os = "macos")) {
        2
    } else {
        1
    };
    let required = (logical * copies + logical.min(budget)).saturating_add(runtime);
    (required > free).then_some((false, required, free))
}

pub(crate) fn capacity_detail(quota: bool, required: u64, available: u64) -> Value {
    json!({"reason": if quota {"worker_quota"} else {"insufficient_disk"},
        "required_bytes":required, "available_bytes":available})
}

struct Status {
    conn: Option<Connection>,
    state: &'static str,
    reason: Option<&'static str>,
    leased: Vec<i32>,
    input: u64,
    peer_bytes: u64,
    hits: u64,
    refusal: Option<Value>,
    path_override: Option<&'static str>,
    relay_peer_id: Option<Hash>,
    outbox_frames: u32,
}

pub struct Worker<R> {
    #[cfg(feature = "test-hooks")]
    hold_input: std::sync::atomic::AtomicBool,
    hostname: String,
    net: Network,
    endpoint: Endpoint,
    trust: Arc<Mutex<Trust>>,
    // Never publish this pin to Trust, its session peers or its disk store.
    // Take the trust lock first, just as for registration and revocation.
    cloud_home: Mutex<Option<EndpointAddr>>,
    cohort: Cohort,
    cache: Arc<Store>,
    outbox: Arc<crate::outbox::Outbox>,
    swarm: crate::swarm::Service,
    spool: PathBuf,
    quota: Option<u64>,
    renderer: R,
    runtime_bytes: u64,
    probe_retry: bool,
    upgrading: Box<dyn Fn() -> bool + Send + Sync>,
    status: Mutex<Status>,
}

pub struct Session(Link);

struct Work {
    scope: Scope,
    scene: Arc<tempfile::TempPath>,
    recipe: Recipe,
    traffic: Traffic,
    _seed: Option<crate::swarm::Session>,
}

impl<R: Renderer> Worker<R> {
    pub async fn bind(
        trust: Trust,
        net: Network,
        cache: PathBuf,
        cohort: Cohort,
        renderer: R,
    ) -> Result<Self> {
        Self::bind_with_cache(trust, net, cache, cohort, renderer, Default::default()).await
    }

    pub async fn bind_with_cache(
        trust: Trust,
        net: Network,
        cache: PathBuf,
        cohort: Cohort,
        renderer: R,
        config: crate::store::Config,
    ) -> Result<Self> {
        ensure!(cohort.valid(), "unknown build");
        let endpoint = net.bind(trust.key()).await?;
        let spool = cache.clone();
        let cache = Store::open_with(&cache, config).await?;
        let outbox = Arc::new(crate::outbox::Outbox::open(&spool)?);
        let initial_outbox = outbox.len() as u32;
        Ok(Self {
            #[cfg(feature = "test-hooks")]
            hold_input: Default::default(),
            hostname: String::new(),
            net,
            endpoint,
            trust: Arc::new(Mutex::new(trust)),
            cloud_home: Mutex::new(None),
            cohort,
            renderer,
            runtime_bytes: 0,
            probe_retry: false,
            upgrading: Box::new(|| false),
            cache: Arc::new(cache),
            outbox,
            swarm: Default::default(),
            spool,
            quota: None,
            status: Mutex::new(Status {
                conn: None,
                state: "warming",
                reason: None,
                leased: vec![],
                input: 0,
                peer_bytes: 0,
                hits: 0,
                refusal: None,
                path_override: None,
                relay_peer_id: None,
                outbox_frames: initial_outbox,
            }),
        })
    }

    /// Pause an issued credit before its first receipt (loopback only).
    #[cfg(feature = "test-hooks")]
    pub fn hold_next_input(&self) {
        assert!(self.net.loopback);
        self.hold_input
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Test-only unclean link drop (simulates abrupt network/pod disconnect,
    /// NOT graceful `b"end"` and NOT `b"revoked"`).
    #[cfg(feature = "test-hooks")]
    pub fn drop_link_unclean(&self) -> bool {
        if let Some(conn) = self.status.lock().unwrap().conn.clone() {
            conn.close(1u32.into(), b"fault_drop");
            true
        } else {
            false
        }
    }

    /// Number of verified frames currently queued in the local outbox.
    pub fn outbox_len(&self) -> usize {
        self.outbox.len()
    }

    pub fn with_hostname(mut self, name: String) -> Self {
        if crate::wire::valid_hostname(&name) {
            self.hostname = name;
        }
        self
    }

    /// Optional per-offer logical byte limit, independent of CAS retention.
    pub fn with_scene_quota(mut self, bytes: Option<u64>) -> Self {
        self.quota = bytes;
        self
    }

    /// End the connection after a failed reference render if the local policy
    /// has another backend to probe. Never change the device of a live lease.
    pub fn with_probe_retry(mut self, enabled: bool) -> Self {
        self.probe_retry = enabled;
        self
    }

    /// A latched upgrade is checked under the lease fence, never as
    /// renderer pressure (which would cancel an in-flight frame).
    pub fn with_upgrade_check(mut self, check: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        self.upgrading = Box::new(check);
        self
    }

    pub fn upgrade_ready(&self) -> bool {
        let status = self.status.lock().unwrap();
        (self.upgrading)() && status.leased.is_empty()
    }

    pub fn with_runtime_bytes(mut self, bytes: u64) -> Self {
        self.runtime_bytes = bytes;
        self
    }

    pub fn probe_failed(&self) -> bool {
        self.status.lock().unwrap().reason == Some("backend_failed")
    }

    pub fn retry_probe(
        &mut self,
        cohort: Cohort,
        more: bool,
        select: impl FnOnce(&mut R),
    ) -> Result<()> {
        let status = self.status.get_mut().unwrap();
        ensure!(
            self.probe_retry
                && status.conn.is_none()
                && status.reason == Some("backend_failed")
                && cohort.valid(),
            "no failed probe to retry"
        );
        select(&mut self.renderer);
        self.cohort = cohort;
        self.probe_retry = more;
        status.state = "warming";
        status.reason = None;
        Ok(())
    }

    pub fn id(&self) -> EndpointId {
        self.endpoint.id()
    }

    pub fn snapshot(&self) -> Value {
        let trust = self.trust.lock().unwrap();
        let s = self.status.lock().unwrap();
        let (path, rtt) = match s.path_override {
            Some(p) => (p, None),
            None => s
                .conn
                .as_ref()
                .map(crate::endpoint::path)
                .unwrap_or(("unknown", None)),
        };
        json!({"role":"worker","epoch":trust.epoch(),"workers":[{
            "id":self.id().to_string(),"cycles":self.cohort.device.backend(),
            "state":s.state,"reason":s.reason,"ineligibility":s.refusal,"leased":s.leased,"path":path,
            "relay_peer_id":s.relay_peer_id.map(hex::encode),
            "outbox_frames":s.outbox_frames,
            "rtt_ms":rtt.map(|d|d.as_millis()),"rtt_us":rtt.map(|d|d.as_micros()),
            "home_bytes_sent":s.input,"peer_bytes_transferred":s.peer_bytes,"cache_budget_bytes":self.cache.budget(),
            "cache_hit_bytes":s.hits,"input_bytes_sent":s.input
        }],"jobs":[]})
    }

    pub fn session_peers(&self) -> crate::watch::Peers {
        crate::watch::Peers::worker(self.trust.clone(), self.net)
    }
    /// Compose the private seed protocol into the existing endpoint router.
    pub fn seed_router(&self) -> iroh::protocol::RouterBuilder {
        self.swarm.register(
            iroh::protocol::Router::builder(self.endpoint.clone()),
            self.endpoint.clone(),
            self.net,
            self.cache.clone(),
        )
    }
    pub fn endpoint(&self) -> Endpoint {
        self.endpoint.clone()
    }

    pub fn is_paired(&self) -> bool {
        self.trust.lock().unwrap().is_paired()
    }

    pub fn home(&self) -> Option<EndpointId> {
        self.trust.lock().unwrap().home().map(|addr| addr.id)
    }

    /// Currently pinned Home endpoint ID, including ephemeral in-memory cloud
    /// bindings (acquires `trust` before `cloud_home` to preserve lock order).
    pub fn pinned_home(&self) -> Option<EndpointId> {
        let trust = self.trust.lock().unwrap();
        let cloud = self.cloud_home.lock().unwrap();
        cloud
            .as_ref()
            .map(|addr| addr.id)
            .or_else(|| trust.home().map(|addr| addr.id))
    }

    fn pinned_home_addr(&self) -> Option<EndpointAddr> {
        let trust = self.trust.lock().unwrap();
        let cloud = self.cloud_home.lock().unwrap();
        cloud.clone().or_else(|| trust.home())
    }

    pub fn revoke(&self, id: &str) -> Result<bool> {
        let removed = {
            let mut trust = self.trust.lock().unwrap();
            let mut cloud = self.cloud_home.lock().unwrap();
            if let Some(addr) = cloud.as_ref() {
                if addr.id.to_string() != id {
                    return Ok(false);
                }
                trust.channels.revoke(addr.id);
                *cloud = None;
                true
            } else {
                trust.revoke(id)?
            }
        };
        if removed {
            self.outbox.clear_all();
            self.swarm.clear_mesh_grant(None);
            let mut status = self.status.lock().unwrap();
            status.outbox_frames = 0;
            if let Some(conn) = &status.conn {
                conn.close(2u32.into(), b"revoked");
            }
        }
        Ok(removed)
    }

    pub async fn shutdown(&self) -> Result<()> {
        self.renderer.retire().await;
        self.outbox.clear_all();
        self.swarm.clear_mesh_grant(None);
        self.endpoint.close().await;
        self.cache.close().await
    }

    /// Store the pinned ID before Pair. A lost acknowledgement can only
    /// resume the same authenticated home, never fall back to first use.
    pub async fn connect(&self, ticket: Option<&str>) -> Result<Session> {
        self.connect_with_timeout(ticket, Duration::from_secs(15))
            .await
    }

    async fn connect_with_timeout(&self, ticket: Option<&str>, wait: Duration) -> Result<Session> {
        let (addr, message, ephemeral, channels) = {
            let mut t = self.trust.lock().unwrap();
            let mut cloud = self.cloud_home.lock().unwrap();
            let (addr, message, is_ephemeral) = if let Some(text) = ticket {
                ensure!(cloud.is_none(), "already pinned");
                let join = invite::pairing(text, self.id())?;
                if join.ephemeral {
                    ensure!(
                        t.unused_worker() && !self.net.mdns,
                        "disposable worker required"
                    );
                    *cloud = Some(join.addr.clone());
                } else {
                    t.pin(join.addr.clone())?;
                }
                (join.addr, join.message, join.ephemeral)
            } else {
                let addr = cloud.clone().or_else(|| t.home()).context("not paired")?;
                let is_ephemeral = cloud.is_some();
                (
                    addr,
                    Message::Resume {
                        client_nonce: random(),
                    },
                    is_ephemeral,
                )
            };
            let channels = t.channels.peer(addr.id);
            (addr, message, is_ephemeral, channels)
        };
        let pairing = ticket.is_some();
        let peer = addr.id;
        let conn = match self
            .net
            .connect_timeout(&self.endpoint, addr, self.swarm.enabled(), wait)
            .await
        {
            Ok(conn) => conn,
            Err(err) => {
                if pairing && ephemeral {
                    let _ = self.revoke(&peer.to_string());
                }
                return Err(err);
            }
        };
        let control = {
            let trust = self.trust.lock().unwrap();
            let pinned = if ephemeral {
                self.cloud_home.lock().unwrap().as_ref().map(|a| a.id)
            } else {
                trust.home().map(|a| a.id)
            };
            if pinned != Some(peer) || !Arc::ptr_eq(&channels, &trust.channels.peer(peer)) {
                conn.close(2u32.into(), b"revoked");
                bail!("revoked");
            }
            channels.render(&conn)?
        };
        let mut hello = match Hello::new(conn.clone(), true, control).await {
            Ok(h) => h,
            Err(err) => {
                let denied = matches!(
                    conn.close_reason(),
                    Some(iroh::endpoint::ConnectionError::ApplicationClosed(c))
                        if c.error_code == 2u32.into()
                );
                if ephemeral && (pairing || denied) {
                    let _ = self.revoke(&peer.to_string());
                }
                return Err(err);
            }
        };
        let handshake_res = timeout(HELLO, async {
            hello.writer.send(&mut hello.send, &message).await?;
            match hello.reader.recv(&mut hello.recv).await?.1 {
                Message::Paired {
                    heartbeat_ms: HEARTBEAT_MS,
                    lease_ms: LEASE_MS,
                    route_hints,
                } if pairing => Ok((hello.reader.epoch(), route_hints)),
                Message::Welcome {
                    heartbeat_ms: HEARTBEAT_MS,
                    lease_ms: LEASE_MS,
                    route_hints,
                } if !pairing => Ok((hello.reader.epoch(), route_hints)),
                _ => bail!("pairing refused"),
            }
        })
        .await;
        let (epoch, hints) = match handshake_res {
            Ok(Ok(pair)) => pair,
            other => {
                // If Home explicitly denied or revoked an ephemeral worker (code 2),
                // clear `cloud_home` and outbox so the ephemeral daemon exits cleanly.
                let denied = matches!(
                    conn.close_reason(),
                    Some(iroh::endpoint::ConnectionError::ApplicationClosed(c))
                        if c.error_code == 2u32.into()
                );
                if ephemeral && (pairing || denied) {
                    let _ = self.revoke(&peer.to_string());
                }
                return match other {
                    Ok(Err(e)) => Err(e),
                    Err(e) => Err(e.into()),
                    Ok(Ok(_)) => unreachable!(),
                };
            }
        };
        if ephemeral {
            ensure!(!channels.revoked(), "revoked");
        } else {
            let mut trust = self.trust.lock().unwrap();
            ensure!(!channels.revoked(), "revoked");
            trust.paired(peer)?;
            if !hints.is_empty() {
                let ticket = EndpointTicket::decode_bytes(&hints)?;
                let mut addr = ticket.endpoint_addr().clone();
                ensure!(
                    addr.id == peer && addr.addrs.len() <= 16,
                    "invalid home hints"
                );
                addr.addrs.retain(|a| self.net.permitted(a));
                if !addr.is_empty() && trust.home().as_ref() != Some(&addr) {
                    trust.pin(addr)?;
                }
            }
        }
        let mut link = hello.finish(epoch);
        let Cohort {
            abi,
            profile,
            device,
        } = self.cohort;
        link.send(Message::Caps {
            names: (!ephemeral).then(|| (self.hostname.clone(), std::env::consts::OS.into())),
            abi,
            profile,
            device,
            caps_rev: 1,
            credit: 0,
        })
        .await?;
        if matches!(
            conn.alpn(),
            crate::wire::SWARM_ALPN | crate::wire::METERED_ALPN
        ) {
            let route_hints = self
                .net
                .address(&self.endpoint)
                .ok()
                .map(|addr| EndpointTicket::new(addr).encode_bytes())
                .filter(|h| h.len() <= crate::wire::MAX_ROUTE_HINTS)
                .unwrap_or_default();
            link.send(Message::Routes { route_hints }).await?;
        }
        if !ephemeral {
            link.multiplex(&self.trust.lock().unwrap(), false);
        }
        {
            let mut s = self.status.lock().unwrap();
            s.conn = Some(conn);
            s.path_override = None;
            s.relay_peer_id = None;
        }
        Ok(Session(link))
    }

    pub async fn serve(&self, mut session: Session) -> Result<()> {
        let result = self.pull(&mut session.0).await;
        self.renderer.retire().await;
        // Only the pinned, authenticated home can send this application
        // close. Transport failure alone must never erase persistent trust.
        if is_revoked(&session.0.conn) {
            self.revoke(&session.0.conn.remote_id().to_string())?;
        }
        let mut status = self.status.lock().unwrap();
        status.conn = None;
        status.path_override = None;
        status.relay_peer_id = None;
        status.leased.clear();
        status.outbox_frames = self.outbox.len() as u32;
        status.state = if self.renderer.contained()
            && !matches!(status.reason, Some("no_sandbox" | "cache_full"))
        {
            "warming"
        } else {
            "unavailable"
        };
        result
    }

    async fn pull(&self, link: &mut Link) -> Result<()> {
        if !self.renderer.contained() {
            {
                let mut status = self.status.lock().unwrap();
                status.state = "unavailable";
                status.reason = Some("no_sandbox");
            }
            link.send(Message::Error {
                reason: Reason::NoSandbox,
            })
            .await?;
            // A previous home may keep heartbeating after NoSandbox.
            // Only wait briefly for delivery before returning to backoff.
            let _ = timeout(crate::link::BEAT, link.conn.closed()).await;
            return Ok(());
        }
        if !self.outbox.is_empty() {
            self.flush_outbox_direct(link).await?;
        }
        let mut previous = None;
        let mut warmed = false;
        let mut pressure = tokio::time::interval(Duration::from_millis(250));
        loop {
            if (self.upgrading)() {
                return Ok(());
            }
            let mut busy = self.renderer.busy();
            if busy && warmed {
                self.renderer.retire().await;
                warmed = false;
            }
            if !busy && !warmed {
                {
                    let mut status = self.status.lock().unwrap();
                    if previous != Some(true) {
                        status.state = "warming";
                        status.reason = None;
                    }
                    status.leased.clear();
                }
                let probe = tokio::select! {
                    _=link.conn.closed()=>bail!("connection lost during warmup"),
                    probe=self.renderer.warmup()=>probe,
                };
                match probe {
                    Ok(()) => warmed = true,
                    Err(Reason::LocalPriority) => busy = true,
                    Err(reason) => {
                        let failed = reason == Reason::Failed;
                        {
                            let mut status = self.status.lock().unwrap();
                            status.state = "unavailable";
                            status.reason = Some(match reason {
                                Reason::Failed => "backend_failed",
                                Reason::CacheFull => "cache_full",
                                _ => "no_sandbox",
                            });
                        }
                        if failed && self.probe_retry {
                            return Ok(());
                        }
                        link.send(Message::Error {
                            reason: if reason == Reason::CacheFull {
                                reason
                            } else {
                                Reason::NoSandbox
                            },
                        })
                        .await?;
                        let _ = timeout(crate::link::BEAT, link.conn.closed()).await;
                        return Ok(());
                    }
                }
            }
            if previous != Some(busy) {
                previous = Some(busy);
                {
                    let mut status = self.status.lock().unwrap();
                    status.leased.clear();
                    status.state = if busy { "yielded" } else { "idle" };
                    status.reason = busy.then_some("local_priority");
                }
                link.send(Message::Ready {
                    lane: 0,
                    caps_rev: 1,
                    credit: u8::from(!busy),
                })
                .await?;
            }
            let msg = tokio::select! {
                _=pressure.tick()=>continue,
                msg=link.recv()=>msg?.1,
            };
            if let Message::Error {
                reason: Reason::AbiMismatch,
            } = msg
            {
                self.status.lock().unwrap().reason = Some("abi_mismatch");
                bail!("abi_mismatch");
            }
            let (grant, msg) = match msg {
                Message::Swarm { run, grant }
                    if matches!(
                        link.conn.alpn(),
                        crate::wire::SWARM_ALPN | crate::wire::METERED_ALPN
                    ) =>
                {
                    (Some((run, grant)), link.recv().await?.1)
                }
                msg => (None, msg),
            };
            let Message::Offer {
                run,
                offer,
                manifest_sha256,
                manifest_len,
                recipe_sha256,
                logical_bytes,
                expires_ms,
            } = msg
            else {
                bail!("expected offer")
            };
            let grant = match grant {
                Some((outer, data)) => {
                    ensure!(outer == run, "mismatched swarm run");
                    Some(data)
                }
                None => None,
            };
            ensure!(
                (1..=crate::manifest::MAX_DESCRIPTOR as u64).contains(&manifest_len)
                    && (1..=MAX_SCENE as u64).contains(&logical_bytes)
                    && (1..=crate::transfer::staging_ms(logical_bytes)).contains(&expires_ms),
                "oversize offer"
            );
            let scope = Scope {
                run,
                offer,
                attempt: None,
                ordinal: None,
            };
            if (self.upgrading)() {
                return Ok(());
            }
            if self.renderer.busy() {
                link.send(Message::Decline {
                    offer,
                    reason: Reason::LocalPriority,
                })
                .await?;
                expect_release(link, offer).await?;
            } else {
                self.status.lock().unwrap().state = "staging";
                let work = timeout(
                    Duration::from_millis(expires_ms.into()),
                    self.stage(
                        link,
                        scope,
                        manifest_sha256,
                        (manifest_len, grant),
                        recipe_sha256,
                        logical_bytes,
                    ),
                )
                .await??;
                if let Some(mut work) = work {
                    let result = async {
                        link.send(Message::Prepared {
                            offer,
                            manifest_sha256,
                            observed_profile: self.cohort.profile,
                        })
                        .await?;
                        self.leases(link, &mut work).await
                    }
                    .await;
                    self.renderer.retire().await;
                    warmed = false;
                    let outcome = result?;
                    self.cache.maintain().await?;
                    if matches!(outcome, LeasesOutcome::MeshCompleted) {
                        // Direct link is still closed after mesh completion; exit cleanly
                        // so the outer daemon reconnects direct without a spurious warmup.
                        bail!("direct link closed after mesh completion");
                    }
                } else {
                    expect_release(link, offer).await?;
                }
            }
            previous = None;
        }
    }

    async fn stage(
        &self,
        link: &mut Link,
        scope: Scope,
        digest: Hash,
        (len, grant): (u64, Option<Vec<u8>>),
        recipe: Hash,
        logical: u64,
    ) -> Result<Option<Work>> {
        let offer = scope.offer;
        self.status.lock().unwrap().refusal = None;
        let Ok(free) = fs2::available_space(&self.spool) else {
            self.status.lock().unwrap().refusal = Some(json!({"reason":"cache_unavailable"}));
            link.send(Message::Decline {
                offer,
                reason: Reason::CacheFull,
            })
            .await?;
            return Ok(None);
        };
        if let Some((quota, required, available)) = capacity(
            logical,
            self.quota,
            free,
            self.runtime_bytes.saturating_add(crate::store::HEADROOM),
            self.cache.budget(),
        ) {
            self.status.lock().unwrap().refusal = Some(capacity_detail(quota, required, available));
            link.send(Message::Capacity {
                offer,
                quota,
                required,
                available,
            })
            .await?;
            return Ok(None);
        }
        let mut traffic = Traffic::default();
        let seq = link
            .send(Message::Need {
                offer,
                kind: Kind::Manifest,
                indices: vec![0],
            })
            .await?;
        let table = traffic
            .receive(
                link,
                scope.at(Kind::Manifest, 0, seq),
                Expected::Descriptor(digest, Some(len)),
            )
            .await?;
        let manifest = Manifest::decode(&table)?;
        // The verified spool remains immutable while a private linked tree
        // is materialized. Charge that extra copy before accepting any leaves.
        if manifest.file_leaves()
            && let Some((quota, required, available)) = capacity(
                logical,
                self.quota,
                free,
                self.runtime_bytes
                    .saturating_add(logical)
                    .saturating_add(crate::store::HEADROOM),
                self.cache.budget(),
            )
        {
            self.status.lock().unwrap().refusal = Some(capacity_detail(quota, required, available));
            link.send(Message::Capacity {
                offer,
                quota,
                required,
                available,
            })
            .await?;
            return Ok(None);
        }
        ensure!(
            manifest.len == logical
                && manifest.recipe_hash() == recipe
                && manifest.recipe.device == self.cohort.device
                && manifest.recipe.dimensions().is_some(),
            "incompatible manifest"
        );
        // The spool owns the complete scene. CAS retention can evict old leaves
        // while staging a bundle larger than the store, even during this offer.
        use sha2::{Digest, Sha256};
        use tokio::io::AsyncWriteExt;
        let (file, path) = tempfile::Builder::new()
            .prefix("scene-")
            .suffix(".blend")
            .tempfile_in(&self.spool)?
            .into_parts();
        let mut scene = tokio::fs::File::from_std(file);
        let mut hash = Sha256::new();
        // Expiry, skew or rejected grants mean home-only staging.
        let home_addr = self
            .pinned_home_addr()
            .unwrap_or_else(|| EndpointAddr::new(link.conn.remote_id()));
        let mut swarm = grant.as_ref().and_then(|g| {
            self.swarm
                .install(
                    link,
                    self.id(),
                    home_addr.clone(),
                    scope.run,
                    g,
                    &manifest.chunks,
                )
                .ok()
        });
        let mut peer_bytes = 0;
        // The ephemeral handshake requires a window-capable home. Persistent
        // LAN pairings may resume against an older single-credit v1 broker.
        let window = if swarm.is_some() || self.cloud_home.lock().unwrap().is_some() {
            crate::transfer::INPUT_WINDOW
        } else {
            1
        };
        let mut hits = logical;
        for (batch, chunks) in manifest.chunks.chunks(window).enumerate() {
            ensure!(
                link.conn.close_reason().is_none(),
                "home closed during staging"
            );
            if self.renderer.busy() {
                link.send(Message::Decline {
                    offer,
                    reason: Reason::LocalPriority,
                })
                .await?;
                return Ok(None);
            }
            // Hold verified hits until this window is spooled: inserting a
            // miss may evict them. Repeated leaves need only one copy.
            let base = batch * window;
            let mut leaves = Vec::with_capacity(chunks.len());
            let mut missing = Vec::new();
            for (offset, chunk) in chunks.iter().enumerate() {
                if chunks[..offset].contains(chunk) {
                    continue;
                }
                if let Some(bytes) = self.cache.get(chunk).await? {
                    leaves.push((*chunk, bytes));
                } else {
                    missing.push((base + offset) as u32);
                }
            }
            // In each bounded window every lane publishes *all* its
            // primaries before waiting for any peer. There is no barrier
            // and no holding a credit while waiting for another seeder.
            let mut remote = Vec::new();
            if let Some(session) = &swarm {
                for (chunk, _) in &leaves {
                    session.publish(*chunk);
                }
                missing.retain(|&index| {
                    if session.primary(&manifest.chunks[index as usize]) {
                        true
                    } else {
                        remote.push(index);
                        false
                    }
                });
            }
            for pass in 0..=1 {
                let cached = leaves.len();
                if pass == 1 {
                    if remote.is_empty() {
                        break;
                    }
                    let session = swarm.as_mut().context("missing grant")?;
                    for index in remote.drain(..) {
                        let chunk = manifest.chunks[index as usize];
                        if let Some((bytes, source, rtt_us)) =
                            session.fetch(&self.endpoint, self.net, chunk).await
                        {
                            if link.conn.alpn() == crate::wire::METERED_ALPN {
                                link.send(Message::Seeded {
                                    offer,
                                    source,
                                    index,
                                    rtt_us,
                                })
                                .await?;
                            }
                            hits -= u64::from(chunk.len);
                            peer_bytes += u64::from(chunk.len);
                            leaves.push((chunk, bytes));
                        } else {
                            missing.push(index);
                        }
                    }
                }
                if !missing.is_empty() {
                    let seq = link
                        .send(Message::Need {
                            offer,
                            kind: Kind::Input,
                            indices: missing.clone(),
                        })
                        .await?;
                    #[cfg(feature = "test-hooks")]
                    if self
                        .hold_input
                        .swap(false, std::sync::atomic::Ordering::Relaxed)
                    {
                        tokio::time::sleep(Duration::from_millis(2400)).await;
                    }
                    for index in missing.drain(..) {
                        let chunk = manifest.chunks[index as usize];
                        let bytes = traffic
                            .receive(
                                link,
                                scope.at(Kind::Input, index, seq),
                                Expected::Chunk(chunk),
                            )
                            .await?;
                        hits -= u64::from(chunk.len);
                        leaves.push((chunk, bytes));
                    }
                }
                // Drain every credited stream before a cache error can decline
                // the offer. No later offer may inherit an outstanding DataAck.
                for (chunk, bytes) in &leaves[cached..] {
                    if self.cache.put(chunk, bytes).await.is_err() {
                        self.status.lock().unwrap().reason = Some("cache_full");
                        link.send(Message::Decline {
                            offer,
                            reason: Reason::CacheFull,
                        })
                        .await?;
                        return Ok(None);
                    }
                    if let Some(session) = &swarm {
                        session.publish(*chunk);
                    }
                }
            }
            // Both Store::get and Traffic::receive verify the leaf's dual hashes.
            for chunk in chunks {
                let (_, bytes) = leaves
                    .iter()
                    .find(|(leaf, _)| leaf == chunk)
                    .context("missing staged leaf")?;
                hash.update(bytes);
                scene.write_all(bytes).await?;
            }
        }
        scene.flush().await?;
        ensure!(
            scene.metadata().await?.len() == logical
                && Hash::from(hash.finalize()) == manifest.sha256,
            "assembled scene mismatch"
        );
        let mut tail = [0u8; ba_protocol::farm::linked::MAGIC.len()];
        if logical >= tail.len() as u64 {
            use tokio::io::{AsyncReadExt, AsyncSeekExt};
            scene
                .seek(std::io::SeekFrom::End(-(tail.len() as i64)))
                .await?;
            scene.read_exact(&mut tail).await?;
        }
        manifest.verify_framing(&tail)?;
        drop(scene);
        if link.conn.alpn() == crate::wire::METERED_ALPN {
            let stats = self.cache.stats().await;
            link.send(Message::Cache {
                offer,
                used: stats.bytes,
                budget: stats.budget,
            })
            .await?;
        }
        if grant.is_some() {
            link.send(Message::PeerBytes {
                offer,
                bytes: peer_bytes,
            })
            .await?;
        }
        let mut status = self.status.lock().unwrap();
        status.input += traffic.input;
        status.peer_bytes += peer_bytes;
        status.hits += hits;
        Ok(Some(Work {
            scope,
            scene: Arc::new(path),
            recipe: manifest.recipe,
            traffic,
            _seed: swarm,
        }))
    }

    async fn leases(&self, link: &mut Link, work: &mut Work) -> Result<LeasesOutcome> {
        loop {
            let msg = link.recv().await?.1;
            let Message::Lease {
                run,
                offer,
                lane: 0,
                attempt,
                units,
                ttl_ms: LEASE_MS,
            } = msg
            else {
                match msg {
                    Message::Release { offer } if offer == work.scope.offer => {
                        return Ok(LeasesOutcome::Released);
                    }
                    Message::Cancel { run, attempt } if run == work.scope.run => {
                        self.outbox.clear_run(run);
                        self.swarm.clear_mesh_grant(Some(run));
                        self.sync_outbox_count();
                        stopped(link, attempt.unwrap_or(work.scope.offer)).await?;
                        bail!("cancelled")
                    }
                    _ => bail!("expected lease"),
                }
            };
            ensure!(
                run == work.scope.run
                    && offer == work.scope.offer
                    && (1..=64).contains(&units.len())
                    && units
                        .iter()
                        .all(|u| u.recipe_index == 0 && u.frame.unsigned_abs() <= 1_048_574)
                    && units
                        .windows(2)
                        .all(|pair| pair[0].ordinal.checked_add(1) == Some(pair[1].ordinal)),
                "invalid lease"
            );
            {
                let mut s = self.status.lock().unwrap();
                if (self.upgrading)() {
                    return Ok(LeasesOutcome::Released);
                }
                s.state = "rendering";
                s.leased = units.iter().map(|u| u.frame).collect();
            }
            link.send(Message::Started {
                attempt,
                profile: self.cohort.profile,
            })
            .await?;
            for (idx, &unit) in units.iter().enumerate() {
                let start = Instant::now();
                match self.compute_resilient(link, work, attempt, unit).await? {
                    ComputeOutcome::RenderedOnline(png) => {
                        let ms = start.elapsed().as_millis() as u64;
                        if let Err(err) = self
                            .return_image(link, work, attempt, unit, png.clone(), ms)
                            .await
                        {
                            if is_revoked(&link.conn) {
                                self.outbox.clear_all();
                                self.swarm.clear_mesh_grant(None);
                                self.sync_outbox_count();
                                return Err(err);
                            }
                            if err.to_string().contains("cancelled") {
                                self.outbox.clear_run(work.scope.run);
                                self.swarm.clear_mesh_grant(Some(work.scope.run));
                                self.sync_outbox_count();
                                return Err(err);
                            }
                            // Only recover via outbox on transport interruption, not permanent
                            // payload validation failures.
                            if link.conn.close_reason().is_none() {
                                return Err(err);
                            }
                            if self.enqueue_outbox(work, attempt, unit, &png, ms).is_err() {
                                return Err(err);
                            }
                            match self
                                .heal_offline(link, work, attempt, &units[idx + 1..])
                                .await?
                            {
                                HealOutcome::DirectRestored => return Ok(LeasesOutcome::Released),
                                HealOutcome::MeshCompleted => {
                                    self.swarm.clear_mesh_grant(Some(work.scope.run));
                                    return Ok(LeasesOutcome::MeshCompleted);
                                }
                            }
                        }
                    }
                    ComputeOutcome::RenderedOffline(png) => {
                        let ms = start.elapsed().as_millis() as u64;
                        self.enqueue_outbox(work, attempt, unit, &png, ms)?;
                        match self
                            .heal_offline(link, work, attempt, &units[idx + 1..])
                            .await?
                        {
                            HealOutcome::DirectRestored => return Ok(LeasesOutcome::Released),
                            HealOutcome::MeshCompleted => {
                                self.swarm.clear_mesh_grant(Some(work.scope.run));
                                return Ok(LeasesOutcome::MeshCompleted);
                            }
                        }
                    }
                    ComputeOutcome::YieldedOrFailed => {
                        expect_release(link, offer).await?;
                        return Ok(LeasesOutcome::Released);
                    }
                }
            }
            self.status.lock().unwrap().leased.clear();
            if (self.upgrading)() {
                return Ok(LeasesOutcome::Released);
            }
        }
    }

    fn sync_outbox_count(&self) {
        self.status.lock().unwrap().outbox_frames = self.outbox.len() as u32;
    }

    fn enqueue_outbox(
        &self,
        work: &Work,
        attempt: Id,
        unit: Unit,
        png: &[u8],
        ms: u64,
    ) -> Result<()> {
        ensure!(!self.is_revoked_local(), "worker revoked");
        let key = crate::outbox::OutboxKey {
            run: work.scope.run,
            offer: work.scope.offer,
            attempt,
            ordinal: unit.ordinal,
        };
        self.outbox
            .push(key, unit.frame, work.recipe, self.cohort.profile, ms, png)?;
        self.sync_outbox_count();
        Ok(())
    }

    /// Unified cancellation-aware offline render helper (honors local priority,
    /// revocation, upgrade, and hard timeout).
    async fn render_offline_cancellable(&self, work: &Work, unit: Unit) -> Result<Vec<u8>> {
        let stop = CancellationToken::new();
        let _abort = stop.clone().drop_guard();
        let mut render = std::pin::pin!(self.renderer.render(
            work.scene.clone(),
            work.recipe,
            unit,
            stop.clone()
        ));
        let mut pressure = tokio::time::interval(Duration::from_millis(250));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(600);
        loop {
            tokio::select! {
                biased;
                _ = sleep_until(deadline) => {
                    stop.cancel();
                    let _ = timeout(Duration::from_secs(5), &mut render).await;
                    bail!("offline render timeout");
                }
                _ = pressure.tick() => {
                    if self.renderer.busy() || self.is_revoked_local() || (self.upgrading)() {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        bail!("offline render preempted");
                    }
                }
                res = &mut render => {
                    return res.map_err(|r| anyhow::anyhow!("offline render failed: {r:?}"));
                }
            }
        }
    }

    /// Cancellation-aware direct-reconnected render helper: sends `ResumeLease`,
    /// awaits Home's `Renew`/`Cancel`, keeps sending heartbeats every `BEAT`, and
    /// cancels promptly on `Cancel`, `LocalPriority`, or `Revoked`.
    async fn render_direct_resumed(
        &self,
        link: &mut Link,
        work: &Work,
        attempt: Id,
        unit: Unit,
    ) -> Result<Vec<u8>> {
        link.send(Message::ResumeLease {
            run: work.scope.run,
            offer: work.scope.offer,
            attempt,
            ordinal: unit.ordinal,
            outbox_frames: self.outbox.len() as u32,
        })
        .await?;
        match timeout(crate::link::BEAT * 3, link.recv()).await??.1 {
            Message::Renew { attempt: a, .. } if a == attempt => {}
            Message::Cancel { run, .. } if run == work.scope.run => {
                self.outbox.clear_run(run);
                self.swarm.clear_mesh_grant(Some(run));
                self.sync_outbox_count();
                bail!("cancelled");
            }
            _ => bail!("resume lease rejected"),
        }
        let stop = CancellationToken::new();
        let _abort = stop.clone().drop_guard();
        let mut render = std::pin::pin!(self.renderer.render(
            work.scene.clone(),
            work.recipe,
            unit,
            stop.clone()
        ));
        let mut pressure = tokio::time::interval(Duration::from_millis(250));
        let mut beat = tokio::time::interval(crate::link::BEAT);
        beat.tick().await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(600);
        loop {
            tokio::select! {
                biased;
                _ = sleep_until(deadline) => {
                    stop.cancel();
                    let _ = timeout(Duration::from_secs(5), &mut render).await;
                    bail!("resumed render timeout");
                }
                _ = beat.tick() => {
                    let _ = link.send(Message::ResumeLease {
                        run: work.scope.run,
                        offer: work.scope.offer,
                        attempt,
                        ordinal: unit.ordinal,
                        outbox_frames: self.outbox.len() as u32,
                    }).await;
                }
                msg = link.recv() => match msg {
                    Ok((_, Message::Renew { .. })) => continue,
                    Ok((_, Message::Cancel { run, .. })) if run == work.scope.run => {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        self.outbox.clear_run(run);
                        self.swarm.clear_mesh_grant(Some(run));
                        self.sync_outbox_count();
                        bail!("cancelled");
                    }
                    _ => {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        bail!("link dropped during resumed render");
                    }
                },
                _ = pressure.tick() => {
                    if self.renderer.busy() || self.is_revoked_local() {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        bail!("resumed render preempted");
                    }
                }
                res = &mut render => {
                    return res.map_err(|r| anyhow::anyhow!("resumed render failed: {r:?}"));
                }
            }
        }
    }

    /// Cancellation-aware 1-hop mesh render helper: sends `MeshMsg::Ping` every
    /// `BEAT` (3 s) so renders `> 30 s` never trip `MESH_IDLE_TIMEOUT`, services
    /// `MeshMsg::Cancel` / `Renew` / `Pong` immediately (using cancellation-safe
    /// `MeshChannel::recv_msg`), and honors `LocalPriority` & `Revoked`.
    async fn render_mesh_cancellable<R2, W2>(
        &self,
        ch: &mut crate::mesh::MeshChannel<R2, W2>,
        work: &Work,
        attempt: Id,
        unit: Unit,
    ) -> Result<MeshRenderResult>
    where
        R2: tokio::io::AsyncRead + Unpin,
        W2: tokio::io::AsyncWrite + Unpin,
    {
        let stop = CancellationToken::new();
        let _abort = stop.clone().drop_guard();
        let mut render = std::pin::pin!(self.renderer.render(
            work.scene.clone(),
            work.recipe,
            unit,
            stop.clone()
        ));
        let mut pressure = tokio::time::interval(Duration::from_millis(250));
        let mut beat = tokio::time::interval(crate::link::BEAT);
        beat.tick().await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(600);
        loop {
            tokio::select! {
                biased;
                _ = sleep_until(deadline) => {
                    stop.cancel();
                    let _ = timeout(Duration::from_secs(5), &mut render).await;
                    bail!("mesh render timeout");
                }
                _ = beat.tick() => {
                    ch.send_msg(&crate::mesh::MeshMsg::Ping {
                        nonce: u64::from_be_bytes(random()),
                    }).await?;
                }
                msg = ch.recv_msg() => match msg? {
                    crate::mesh::MeshMsg::Renew { .. } | crate::mesh::MeshMsg::Pong { .. } => continue,
                    crate::mesh::MeshMsg::Ping { nonce } => {
                        ch.send_msg(&crate::mesh::MeshMsg::Pong { nonce }).await?;
                    }
                    crate::mesh::MeshMsg::Cancel { run, .. } if run == work.scope.run => {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        self.outbox.clear_run(run);
                        self.swarm.clear_mesh_grant(Some(run));
                        self.sync_outbox_count();
                        bail!("cancelled over mesh");
                    }
                    other => {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        bail!("unexpected mesh msg during render: {other:?}");
                    }
                },
                _ = pressure.tick() => {
                    if self.renderer.busy() {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        let _ = ch.send_msg(&crate::mesh::MeshMsg::Yield {
                            attempt,
                            reason_code: Reason::LocalPriority.code(),
                        }).await;
                        return Ok(MeshRenderResult::Yielded);
                    }
                    if self.is_revoked_local() {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        self.outbox.clear_all();
                        self.swarm.clear_mesh_grant(None);
                        self.sync_outbox_count();
                        bail!("revoked during mesh render");
                    }
                }
                res = &mut render => match res {
                    Ok(png) => return Ok(MeshRenderResult::Rendered(png)),
                    Err(Reason::LocalPriority) => {
                        let _ = ch.send_msg(&crate::mesh::MeshMsg::Yield {
                            attempt,
                            reason_code: Reason::LocalPriority.code(),
                        }).await;
                        return Ok(MeshRenderResult::Yielded);
                    }
                    Err(reason) => {
                        let _ = ch.send_msg(&crate::mesh::MeshMsg::Failed {
                            attempt,
                            reason_code: reason.code(),
                        }).await;
                        bail!("mesh render failed: {reason:?}");
                    }
                }
            }
        }
    }

    async fn compute_resilient(
        &self,
        link: &mut Link,
        work: &Work,
        attempt: Id,
        unit: Unit,
    ) -> Result<ComputeOutcome> {
        if self.renderer.busy() {
            link.send(Message::Yield {
                attempt,
                reason: Reason::LocalPriority,
            })
            .await?;
            return Ok(ComputeOutcome::YieldedOrFailed);
        }
        let stop = CancellationToken::new();
        let _abort = stop.clone().drop_guard();
        let mut render = std::pin::pin!(self.renderer.render(
            work.scene.clone(),
            work.recipe,
            unit,
            stop.clone()
        ));
        let mut pressure = tokio::time::interval(Duration::from_millis(250));
        let ttl = Duration::from_millis(u64::from(LEASE_MS) - 1000);
        let mut deadline = tokio::time::Instant::now() + ttl;
        let hard_offline_deadline = tokio::time::Instant::now() + Duration::from_secs(600);
        let mut link_dropped = false;
        let reason = loop {
            if link_dropped {
                // Link to Home dropped mid-frame. DO NOT kill the active render!
                // Finish rendering cleanly unless local priority, hard cap, or revoke hits.
                tokio::select! {
                    biased;
                    _ = sleep_until(hard_offline_deadline) => break Reason::Timeout,
                    _ = pressure.tick() => {
                        if self.renderer.busy() { break Reason::LocalPriority; }
                        if self.is_revoked_local() { break Reason::Revoked; }
                    }
                    result = &mut render => match result {
                        Ok(png) => return Ok(ComputeOutcome::RenderedOffline(png)),
                        Err(_) => bail!("offline render failed"),
                    }
                }
                continue;
            }
            tokio::select! {
                biased;
                _ = sleep_until(deadline) => {
                    if link.conn.close_reason().is_some() && !is_revoked(&link.conn) {
                        link_dropped = true;
                        let mut s = self.status.lock().unwrap();
                        s.state = "reconnecting";
                        s.conn = None;
                        s.path_override = Some("disconnected");
                        continue;
                    }
                    break Reason::Timeout;
                }
                msg = link.recv() => match msg {
                    Ok((_, Message::Renew { attempt: a, ttl_ms: LEASE_MS })) if a == attempt => {
                        deadline = tokio::time::Instant::now() + ttl;
                    }
                    Ok((_, Message::Cancel { run, attempt: a })) if run == work.scope.run && a.is_none_or(|id| id == attempt) => {
                        break Reason::Cancelled;
                    }
                    Ok(_) => break Reason::Invalid,
                    Err(_) => {
                        if is_revoked(&link.conn) {
                            break Reason::Revoked;
                        }
                        // Unclean transport drop: keep Cycles finishing this frame!
                        link_dropped = true;
                        let mut s = self.status.lock().unwrap();
                        s.state = "reconnecting";
                        s.conn = None;
                        s.path_override = Some("disconnected");
                    }
                },
                _ = pressure.tick() => {
                    if self.renderer.busy() { break Reason::LocalPriority; }
                }
                result = &mut render => match result {
                    Ok(png) => return Ok(ComputeOutcome::RenderedOnline(png)),
                    Err(Reason::LocalPriority) => {
                        let _ = link.send(Message::Yield { attempt, reason: Reason::LocalPriority }).await;
                        return Ok(ComputeOutcome::YieldedOrFailed);
                    }
                    Err(reason) => {
                        self.status.lock().unwrap().refusal = render_refusal(reason);
                        let _ = link.send(Message::Failed { attempt, reason }).await;
                        return Ok(ComputeOutcome::YieldedOrFailed);
                    }
                }
            }
        };
        stop.cancel();
        let _ = timeout(Duration::from_secs(5), &mut render).await?;
        if matches!(reason, Reason::LocalPriority) && !link_dropped {
            link.send(Message::Yield { attempt, reason }).await?;
            return Ok(ComputeOutcome::YieldedOrFailed);
        }
        if matches!(reason, Reason::Cancelled) {
            self.outbox.clear_run(work.scope.run);
            self.swarm.clear_mesh_grant(Some(work.scope.run));
            self.sync_outbox_count();
            if !link_dropped {
                let _ = stopped(link, attempt).await;
            }
        }
        if matches!(reason, Reason::Revoked) {
            self.outbox.clear_all();
            self.swarm.clear_mesh_grant(None);
            self.sync_outbox_count();
        }
        bail!("lease stopped")
    }

    fn is_revoked_local(&self) -> bool {
        self.pinned_home().is_none()
    }

    /// Self-healing offline loop: while finishing any remaining units of the
    /// leased chunk into the local verified outbox, concurrently attempt:
    /// 1. Fast direct/relay QUIC reconnect to Home, AND
    /// 2. Authenticated 1-hop mesh relay through a live `SwarmGrant` sibling!
    async fn heal_offline(
        &self,
        link: &mut Link,
        work: &mut Work,
        attempt: Id,
        remaining_units: &[Unit],
    ) -> Result<HealOutcome> {
        link.release_control();
        {
            let mut s = self.status.lock().unwrap();
            s.state = "reconnecting";
            s.conn = None;
            s.path_override = Some("disconnected");
        }
        let heal_deadline = tokio::time::Instant::now() + Duration::from_secs(90);
        let mut backoff_ms = 150u64;
        let mut next_unit_idx = 0usize;

        loop {
            if self.is_revoked_local() || (self.upgrading)() {
                bail!("worker revoked or upgrading during offline heal");
            }
            if tokio::time::Instant::now() >= heal_deadline {
                bail!("offline self-healing deadline exceeded");
            }

            // 1. Try fast direct / iroh-relay reconnect to Home.
            let has_siblings = self
                .swarm
                .mesh_grant(work.scope.run)
                .is_some_and(|g| !g.peers.is_empty());
            let dial_wait = if has_siblings {
                Duration::from_secs(3)
            } else {
                Duration::from_secs(6)
            };
            if let Ok(new_session) = self.connect_with_timeout(None, dial_wait).await {
                *link = new_session.0;
                self.flush_outbox_direct(link).await?;
                for &unit in &remaining_units[next_unit_idx..] {
                    if self.renderer.busy() {
                        break;
                    }
                    let start = Instant::now();
                    let png = self
                        .render_direct_resumed(link, work, attempt, unit)
                        .await?;
                    let ms = start.elapsed().as_millis() as u64;
                    self.enqueue_outbox(work, attempt, unit, &png, ms)?;
                    self.flush_outbox_direct(link).await?;
                }
                self.status.lock().unwrap().leased.clear();
                return Ok(HealOutcome::DirectRestored);
            }

            // 2. Direct/relay failed: try authenticated 1-hop mesh relay through
            // a live SwarmGrant sibling!
            if let Some(grant) = self.swarm.mesh_grant(work.scope.run) {
                let mut denied_all = !grant.peers.is_empty();
                for sibling in &grant.peers {
                    match self.dial_mesh_sibling(&grant, sibling.clone()).await {
                        Ok((mesh_conn, mut ch)) => {
                            denied_all = false;
                            {
                                let mut s = self.status.lock().unwrap();
                                s.state = "rendering";
                                s.path_override = Some("mesh_hop");
                                s.relay_peer_id = Some(*sibling.id.as_bytes());
                            }
                            let outcome = self
                                .serve_via_mesh(
                                    link,
                                    &mut ch,
                                    work,
                                    attempt,
                                    &remaining_units[next_unit_idx..],
                                )
                                .await;
                            mesh_conn.close(0u32.into(), b"end");
                            match outcome {
                                Ok(res) => return Ok(res),
                                Err(err) if err.to_string().contains("cancelled") || err.to_string().contains("revoked") => {
                                    return Err(err);
                                }
                                Err(_) => {
                                    let mut s = self.status.lock().unwrap();
                                    s.state = "reconnecting";
                                    s.path_override = Some("disconnected");
                                    s.relay_peer_id = None;
                                }
                            }
                        }
                        Err(err) => {
                            if !err.to_string().contains("mesh_denied") {
                                denied_all = false;
                            }
                        }
                    }
                }
                if denied_all {
                    // Siblings explicitly denied our SwarmGrant (code 2: revoked/cancelled).
                    // Stop offline GPU work for this run immediately!
                    self.swarm.clear_mesh_grant(Some(work.scope.run));
                    self.outbox.clear_run(work.scope.run);
                    self.sync_outbox_count();
                    bail!("swarm grant revoked or cancelled during offline heal");
                }
            }

            // 3. While still offline, keep Cycles productive on remaining leased
            // units (up to outbox capacity) with full cancellation/preemption awareness.
            if next_unit_idx < remaining_units.len()
                && !self.renderer.busy()
                && self.outbox.len() < crate::outbox::MAX_OUTBOX_ENTRIES
            {
                let unit = remaining_units[next_unit_idx];
                let start = Instant::now();
                if let Ok(png) = self.render_offline_cancellable(work, unit).await {
                    let ms = start.elapsed().as_millis() as u64;
                    let _ = self.enqueue_outbox(work, attempt, unit, &png, ms);
                    next_unit_idx += 1;
                    continue;
                }
            }

            let wait = Duration::from_millis(backoff_ms);
            backoff_ms = (backoff_ms * 2).min(2000);
            tokio::time::sleep(wait).await;
        }
    }

    async fn dial_mesh_sibling(
        &self,
        grant: &crate::swarm::MeshGrantInfo,
        mut sibling: EndpointAddr,
    ) -> Result<(
        Connection,
        crate::mesh::MeshChannel<iroh::endpoint::RecvStream, iroh::endpoint::SendStream>,
    )> {
        sibling.addrs.retain(|a| self.net.permitted(a));
        ensure!(!sibling.is_empty(), "no permitted sibling route");
        let relay_id = sibling.id;
        let conn = timeout(
            HELLO,
            self.endpoint.connect(sibling, crate::mesh::MESH_ALPN),
        )
        .await??;
        ensure!(
            conn.remote_id() == relay_id && conn.alpn() == crate::mesh::MESH_ALPN,
            "wrong mesh relay peer"
        );
        let (mut tx, rx) = timeout(HELLO, conn.open_bi()).await??;
        let hello = crate::mesh::MeshHello {
            version: crate::mesh::MESH_VERSION,
            hop_count: crate::mesh::MESH_HOP_COUNT,
            run: grant.run,
            grant_sig: grant.signature,
        };
        timeout(HELLO, tx.write_all(&hello.encode())).await??;
        let worker_key = self.trust.lock().unwrap().key();
        match crate::mesh::MeshChannel::connect_worker(
            rx,
            tx,
            worker_key,
            grant.home,
            relay_id,
            grant.run,
            self.cohort.profile,
        )
        .await
        {
            Ok(ch) => Ok((conn, ch)),
            Err(err) => {
                if matches!(
                    conn.close_reason(),
                    Some(iroh::endpoint::ConnectionError::ApplicationClosed(c))
                        if c.error_code == 2u32.into()
                ) {
                    bail!("mesh_denied");
                }
                Err(err)
            }
        }
    }

    /// Drive outbox flush + remaining leased frames + additional leases for the
    /// staged run over the authenticated 1-hop mesh channel, while probing for
    /// direct path recovery in the background!
    async fn serve_via_mesh<R2, W2>(
        &self,
        link: &mut Link,
        ch: &mut crate::mesh::MeshChannel<R2, W2>,
        work: &mut Work,
        initial_attempt: Id,
        remaining_units: &[Unit],
    ) -> Result<HealOutcome>
    where
        R2: tokio::io::AsyncRead + Unpin,
        W2: tokio::io::AsyncWrite + Unpin,
    {
        self.flush_outbox_mesh(ch, work.scope.run).await?;

        for &unit in remaining_units {
            let start = Instant::now();
            match self
                .render_mesh_cancellable(ch, work, initial_attempt, unit)
                .await?
            {
                MeshRenderResult::Rendered(png) => {
                    let ms = start.elapsed().as_millis() as u64;
                    self.enqueue_outbox(work, initial_attempt, unit, &png, ms)?;
                    self.flush_outbox_mesh(ch, work.scope.run).await?;
                }
                MeshRenderResult::Yielded => return Ok(HealOutcome::MeshCompleted),
            }
        }

        let mut last_direct_probe = Instant::now();
        loop {
            if self.renderer.busy() || (self.upgrading)() {
                return Ok(HealOutcome::MeshCompleted);
            }
            if last_direct_probe.elapsed() >= Duration::from_secs(3) {
                last_direct_probe = Instant::now();
                if let Ok(new_session) = self
                    .connect_with_timeout(None, Duration::from_millis(800))
                    .await
                {
                    let _ = ch.send_msg(&crate::mesh::MeshMsg::UpgradeDirect).await;
                    *link = new_session.0;
                    self.flush_outbox_direct(link).await?;
                    return Ok(HealOutcome::DirectRestored);
                }
            }
            ch.send_msg(&crate::mesh::MeshMsg::RequestWork {
                offer: work.scope.offer,
                outbox_frames: self.outbox.len() as u32,
            })
            .await?;
            match ch.recv_msg().await? {
                crate::mesh::MeshMsg::Release { .. } => {
                    self.status.lock().unwrap().leased.clear();
                    return Ok(HealOutcome::MeshCompleted);
                }
                crate::mesh::MeshMsg::Cancel { run, .. } if run == work.scope.run => {
                    self.outbox.clear_run(run);
                    self.swarm.clear_mesh_grant(Some(run));
                    self.sync_outbox_count();
                    bail!("cancelled over mesh");
                }
                crate::mesh::MeshMsg::Lease {
                    run,
                    offer,
                    attempt,
                    units,
                    ..
                } if run == work.scope.run && offer == work.scope.offer => {
                    let units: Vec<Unit> = units.into_iter().map(Into::into).collect();
                    self.status.lock().unwrap().leased = units.iter().map(|u| u.frame).collect();
                    ch.send_msg(&crate::mesh::MeshMsg::Started {
                        attempt,
                        profile: self.cohort.profile,
                    })
                    .await?;
                    for unit in units {
                        let start = Instant::now();
                        match self.render_mesh_cancellable(ch, work, attempt, unit).await? {
                            MeshRenderResult::Rendered(png) => {
                                let ms = start.elapsed().as_millis() as u64;
                                self.enqueue_outbox(work, attempt, unit, &png, ms)?;
                                self.flush_outbox_mesh(ch, work.scope.run).await?;
                            }
                            MeshRenderResult::Yielded => return Ok(HealOutcome::MeshCompleted),
                        }
                    }
                    self.status.lock().unwrap().leased.clear();
                }
                crate::mesh::MeshMsg::Ping { nonce } => {
                    ch.send_msg(&crate::mesh::MeshMsg::Pong { nonce }).await?;
                }
                crate::mesh::MeshMsg::Renew { .. } | crate::mesh::MeshMsg::Pong { .. } => {}
                other => bail!("unexpected mesh control: {other:?}"),
            }
        }
    }

    async fn flush_outbox_mesh<R2, W2>(
        &self,
        ch: &mut crate::mesh::MeshChannel<R2, W2>,
        run_filter: Id,
    ) -> Result<()>
    where
        R2: tokio::io::AsyncRead + Unpin,
        W2: tokio::io::AsyncWrite + Unpin,
    {
        let entries: Vec<_> = self
            .outbox
            .entries()
            .into_iter()
            .filter(|m| m.key.run == run_filter)
            .collect();
        let mut remaining = entries.len() as u32;
        for meta in entries {
            let Ok((meta, png)) = self.outbox.read_verified(meta.key) else {
                self.sync_outbox_count();
                remaining = remaining.saturating_sub(1);
                continue;
            };
            let [w, h] = meta.recipe.dimensions().context("outbox dimensions")?;
            ch.send_msg(&crate::mesh::MeshMsg::FlushFrame {
                run: meta.key.run,
                offer: meta.key.offer,
                attempt: meta.key.attempt,
                ordinal: meta.key.ordinal,
                frame: meta.frame,
                profile: meta.profile,
                w,
                h,
                len: meta.len,
                sha256: meta.sha256,
                timing_ms: meta.timing_ms,
                outbox_remaining: remaining,
            })
            .await?;
            loop {
                match ch.recv_msg().await? {
                    crate::mesh::MeshMsg::Renew { .. } | crate::mesh::MeshMsg::Pong { .. } => {
                        continue;
                    }
                    crate::mesh::MeshMsg::Ping { nonce } => {
                        ch.send_msg(&crate::mesh::MeshMsg::Pong { nonce }).await?;
                    }
                    crate::mesh::MeshMsg::Committed {
                        attempt, ordinal, ..
                    } if attempt == meta.key.attempt && ordinal == meta.key.ordinal => {
                        self.outbox.remove(meta.key);
                        self.sync_outbox_count();
                        break;
                    }
                    crate::mesh::MeshMsg::FlushDiscard {
                        attempt, ordinal, ..
                    } if attempt == meta.key.attempt && ordinal == meta.key.ordinal => {
                        self.outbox.remove(meta.key);
                        self.sync_outbox_count();
                        break;
                    }
                    crate::mesh::MeshMsg::NeedChunks { attempt, ordinal }
                        if attempt == meta.key.attempt && ordinal == meta.key.ordinal =>
                    {
                        let mut offset = 0u64;
                        for part in png.chunks(crate::mesh::MESH_CHUNK_BYTES) {
                            ch.send_msg(&crate::mesh::MeshMsg::Chunk {
                                attempt,
                                ordinal,
                                offset,
                                data: part.to_vec(),
                            })
                            .await?;
                            offset += part.len() as u64;
                        }
                        loop {
                            match ch.recv_msg().await? {
                                crate::mesh::MeshMsg::Renew { .. }
                                | crate::mesh::MeshMsg::Pong { .. } => continue,
                                crate::mesh::MeshMsg::Ping { nonce } => {
                                    ch.send_msg(&crate::mesh::MeshMsg::Pong { nonce }).await?;
                                }
                                crate::mesh::MeshMsg::Committed {
                                    attempt: a,
                                    ordinal: o,
                                    ..
                                } if a == meta.key.attempt && o == meta.key.ordinal => {
                                    self.outbox.remove(meta.key);
                                    self.sync_outbox_count();
                                    break;
                                }
                                crate::mesh::MeshMsg::FlushDiscard {
                                    attempt: a,
                                    ordinal: o,
                                    ..
                                } if a == meta.key.attempt && o == meta.key.ordinal => {
                                    self.outbox.remove(meta.key);
                                    self.sync_outbox_count();
                                    break;
                                }
                                crate::mesh::MeshMsg::Cancel { run, .. }
                                    if run == meta.key.run =>
                                {
                                    self.outbox.clear_run(run);
                                    self.swarm.clear_mesh_grant(Some(run));
                                    self.sync_outbox_count();
                                    bail!("cancelled during mesh flush");
                                }
                                other => bail!("unexpected mesh flush ack: {other:?}"),
                            }
                        }
                        break;
                    }
                    crate::mesh::MeshMsg::Cancel { run, .. } if run == meta.key.run => {
                        self.outbox.clear_run(run);
                        self.swarm.clear_mesh_grant(Some(run));
                        self.sync_outbox_count();
                        bail!("cancelled during mesh flush");
                    }
                    other => bail!("unexpected mesh flush reply: {other:?}"),
                }
            }
            remaining = remaining.saturating_sub(1);
        }
        Ok(())
    }

    async fn flush_outbox_direct(&self, link: &mut Link) -> Result<()> {
        let entries = self.outbox.entries();
        let mut remaining = entries.len() as u32;
        let mut traffic = Traffic::default();
        for meta in entries {
            let Ok((meta, png)) = self.outbox.read_verified(meta.key) else {
                self.sync_outbox_count();
                remaining = remaining.saturating_sub(1);
                continue;
            };
            let [w, h] = meta.recipe.dimensions().context("outbox dimensions")?;
            let manifest = Manifest::from_bytes(&png, meta.recipe)?;
            let table = manifest.encode()?;
            let scope = Scope {
                run: meta.key.run,
                offer: meta.key.offer,
                attempt: Some(meta.key.attempt),
                ordinal: Some(meta.key.ordinal),
            };
            link.send(Message::FlushResult {
                run: meta.key.run,
                offer: meta.key.offer,
                attempt: meta.key.attempt,
                ordinal: meta.key.ordinal,
                frame: meta.frame,
                profile: meta.profile,
                w,
                h,
                format: 1,
                len: manifest.len,
                sha256: manifest.sha256,
                chunk_table_root: sha256(&table),
                timing_ms: meta.timing_ms,
                outbox_remaining: remaining,
            })
            .await?;
            let (first_seq, first_msg) = match feedback(link, meta.key.attempt).await {
                Ok(pair) => pair,
                Err(err) => {
                    if err.to_string().contains("cancelled") {
                        self.outbox.clear_run(meta.key.run);
                        self.swarm.clear_mesh_grant(Some(meta.key.run));
                        self.sync_outbox_count();
                    }
                    return Err(err);
                }
            };
            match first_msg {
                Message::Committed {
                    attempt, ordinal, ..
                } if attempt == meta.key.attempt && ordinal == meta.key.ordinal => {
                    self.outbox.remove(meta.key);
                    self.sync_outbox_count();
                }
                Message::FlushDiscard {
                    attempt, ordinal, ..
                } if attempt == meta.key.attempt && ordinal == meta.key.ordinal => {
                    self.outbox.remove(meta.key);
                    self.sync_outbox_count();
                }
                Message::Receive {
                    attempt,
                    ordinal,
                    kind: Kind::Table,
                    indices,
                } if attempt == meta.key.attempt
                    && ordinal == meta.key.ordinal
                    && indices == [0] =>
                {
                    traffic
                        .send(link, scope.at(Kind::Table, 0, first_seq), table.as_slice())
                        .await?;
                    for n in 0..manifest.chunks.len() {
                        let (seq, msg) = feedback(link, meta.key.attempt).await?;
                        let Message::Receive {
                            attempt: a,
                            ordinal: o,
                            kind: Kind::Output,
                            indices,
                        } = msg
                        else {
                            bail!("expected flush chunk credit");
                        };
                        ensure!(
                            a == meta.key.attempt
                                && o == meta.key.ordinal
                                && indices == [n as u32],
                            "wrong flush chunk credit"
                        );
                        let data = manifest.chunk(n as u32, &png)?;
                        traffic
                            .send(link, scope.at(Kind::Output, n as u32, seq), data)
                            .await?;
                    }
                    match feedback(link, meta.key.attempt).await?.1 {
                        Message::Committed {
                            attempt: a,
                            ordinal: o,
                            ..
                        } if a == meta.key.attempt && o == meta.key.ordinal => {
                            self.outbox.remove(meta.key);
                            self.sync_outbox_count();
                        }
                        Message::FlushDiscard {
                            attempt: a,
                            ordinal: o,
                            ..
                        } if a == meta.key.attempt && o == meta.key.ordinal => {
                            self.outbox.remove(meta.key);
                            self.sync_outbox_count();
                        }
                        _ => bail!("missing flush receipt"),
                    }
                }
                _ => bail!("unexpected flush response"),
            }
            remaining = remaining.saturating_sub(1);
        }
        Ok(())
    }

    async fn return_image(
        &self,
        link: &mut Link,
        work: &mut Work,
        attempt: Id,
        unit: Unit,
        png: Vec<u8>,
        ms: u64,
    ) -> Result<()> {
        ensure!((1..=MAX_IMAGE).contains(&png.len()), "invalid return size");
        let [w, h] = work.recipe.dimensions().context("dimensions")?;
        let manifest = Manifest::from_bytes(&png, work.recipe)?;
        let table = manifest.encode()?;
        let ordinal = unit.ordinal;
        let scope = work.scope.result(attempt, ordinal);
        link.send(Message::Result {
            run: scope.run,
            attempt,
            ordinal,
            profile: self.cohort.profile,
            w,
            h,
            format: 1,
            len: manifest.len,
            sha256: manifest.sha256,
            chunk_table_root: sha256(&table),
            timing_ms: ms,
            warning_codes: vec![],
        })
        .await?;
        for n in 0..=manifest.chunks.len() {
            let (seq, msg) = feedback(link, attempt).await?;
            if n == 0
                && matches!(
                    msg,
                    Message::Committed {
                        attempt: a,
                        ordinal: i,
                        sha256,
                    } if a == attempt && i == ordinal && sha256 == manifest.sha256
                )
            {
                return Ok(());
            }
            let Message::Receive {
                attempt: a,
                ordinal: i,
                kind,
                indices,
            } = msg
            else {
                bail!("expected credit")
            };
            ensure!(
                a == attempt && i == ordinal && indices.len() == 1,
                "wrong credit"
            );
            let index = indices[0];
            let data = match kind {
                Kind::Table if n == 0 && index == 0 => table.as_slice(),
                Kind::Output if n == index as usize + 1 => manifest.chunk(index, &png)?,
                _ => bail!("unsolicited request"),
            };
            work.traffic
                .send(link, scope.at(kind, index, seq), data)
                .await?;
        }
        ensure!(
            matches!(feedback(link,attempt).await?.1,
            Message::Committed{attempt:a,ordinal:i,sha256} if a==attempt && i==ordinal && sha256==manifest.sha256),
            "missing receipt"
        );
        Ok(())
    }
}

enum ComputeOutcome {
    RenderedOnline(Vec<u8>),
    RenderedOffline(Vec<u8>),
    YieldedOrFailed,
}

enum HealOutcome {
    DirectRestored,
    MeshCompleted,
}

enum LeasesOutcome {
    Released,
    MeshCompleted,
}

enum MeshRenderResult {
    Rendered(Vec<u8>),
    Yielded,
}

fn is_revoked(conn: &Connection) -> bool {
    matches!(
        conn.close_reason(),
        Some(iroh::endpoint::ConnectionError::ApplicationClosed(c))
            if c.error_code == 2u32.into() && &c.reason[..] == b"revoked"
    )
}

async fn feedback(link: &mut Link, attempt: Id) -> Result<(u64, Message)> {
    loop {
        match link.recv().await? {
            (
                _,
                Message::Renew {
                    attempt: a,
                    ttl_ms: LEASE_MS,
                },
            ) if a == attempt => continue,
            (_, Message::Cancel { .. }) => {
                stopped(link, attempt).await?;
                bail!("cancelled");
            }
            msg => return Ok(msg),
        }
    }
}

async fn stopped(link: &Link, attempt: Id) -> Result<()> {
    link.send(Message::Stopped {
        attempt,
        reason: Reason::Cancelled,
    })
    .await?;
    Ok(())
}

async fn expect_release(link: &mut Link, offer: Id) -> Result<()> {
    loop {
        match link.recv().await?.1 {
            Message::Release { offer: id } if id == offer => return Ok(()),
            Message::Renew { .. } => continue,
            _ => bail!("expected release"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_runtime_can_exhaust_disk_even_when_scene_fits() {
        let (scene, free, runtime) = (200 << 20, 1024 << 20, 900 << 20);
        assert!(capacity(scene, None, free, 0, crate::store::DEFAULT_BUDGET).is_none());
        let (quota, required, available) =
            capacity(scene, None, free, runtime, crate::store::DEFAULT_BUDGET).unwrap();
        assert!(!quota && required >= 1300 << 20 && available == free);
    }

    #[test]
    fn quota_and_filesystem_are_distinct_byte_limits() {
        let size = 2_801_826_229;
        let (quota, required, available) =
            capacity(size, None, 500, 0, crate::store::DEFAULT_BUDGET).unwrap();
        assert!(!quota);
        let copies = if cfg!(any(windows, target_os = "macos")) {
            3
        } else {
            2
        };
        assert_eq!(
            capacity_detail(quota, required, available),
            json!({
                "reason":"insufficient_disk", "required_bytes":size*copies, "available_bytes":500,
            })
        );
        assert_eq!(
            capacity(
                size,
                Some(size - 1),
                u64::MAX,
                0,
                crate::store::DEFAULT_BUDGET
            ),
            Some((true, size, size - 1))
        );
        assert!(capacity(size, Some(size), required, 0, crate::store::DEFAULT_BUDGET).is_none());
    }
}
