//! A worker dials one pinned home. The launcher sees a private verified
//! spool and a closed numeric recipe, never control frames or peer paths.
use crate::{
    CancellationToken, Hash, Id, Product, Recipe, Unit,
    broker::Cohort,
    endpoint::Network,
    invite,
    link::{HEARTBEAT_MS, HELLO, Hello, LEASE_MS, Link},
    manifest::Manifest,
    random, sha256,
    store::Store,
    transfer::{Expected, MAX_SCENE, Scope, Traffic},
    trust::Trust,
    wire::{Kind, Message, Reason, RenderChildDiagnostic},
};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::farm::remote_run::{
    RemoteRunOk, RemoteRunResult, RemoteRunSpec, RemoteScenePin,
};
use iroh::{Endpoint, EndpointAddr, EndpointId, endpoint::Connection};
use iroh_tickets::{Ticket, endpoint::EndpointTicket};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::time::{sleep_until, timeout};

const MAX_P2P_IN_FLIGHT: usize = 8;

pub(crate) fn render_refusal(
    reason: Reason,
    diagnostic: Option<&RenderChildDiagnostic>,
) -> Option<Value> {
    let (code, detail) = reason.render_failure()?;
    let detail = diagnostic
        .filter(|diagnostic| !diagnostic.is_empty())
        .map_or_else(|| detail.to_string(), |diagnostic| diagnostic.detail());
    Some(json!({"reason":"worker_render_failed", "error_code":code, "detail":detail}))
}

/// Output of one remote `ba run` child execution on a farm worker.
#[derive(Debug)]
pub struct RemoteRunChildOutput {
    pub sealed_scene_path: PathBuf,
    pub meta: ba_protocol::farm::remote_run::RemoteSceneMeta,
    pub stdout: String,
    pub artifact_hash: String,
    pub cache_hit: bool,
    pub compile_ms: u64,
    pub exec_ms: u64,
    pub pack_ms: u64,
    pub qa_summary: String,
}

/// Implemented by the local trusted launcher. It must kill and reap the
/// disposable child on cancellation, including when its future is dropped.
pub trait Renderer: Send + Sync + 'static {
    /// Opt in to the native-only transport. Legacy renderers never receive
    /// an evaluated snapshot, even from a misconfigured home.
    fn bsg1(&self) -> Option<crate::bsg::Capabilities> {
        None
    }
    /// Whether the admitted renderer is still resident and can safely load
    /// another sealed scene. Only the launcher owns that lifecycle.
    fn warm_after_offer(&self) -> bool {
        false
    }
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
    /// Structured sanitized diagnostic for the most recent failed warmup or
    /// render call. Implementations replace it per call and return it once;
    /// the default preserves renderers that do not capture child stderr.
    fn take_failure_diagnostic(&self) -> Option<RenderChildDiagnostic> {
        None
    }
    /// Provide the farm-cached native v2 extension directories unpacked for the
    /// current offer. Called before leasing units and cleared when the offer ends.
    fn set_offer_extensions(&self, _dirs: Vec<PathBuf>) {}
    /// Provide the active per-lease delta sim-slice sidecar (`BASIM001` /
    /// `BAFLUID1` with `blend == 0`) for the current offer so a warm render
    /// child binds per-frame sim payloads without reopening the base `.blend`.
    /// Cleared to `None` when the offer ends.
    fn set_offer_sim_slice(&self, _slice: Option<Arc<tempfile::TempPath>>) {}
    fn busy(&self) -> bool;
    fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> impl Future<Output = Result<Vec<u8>, Reason>> + Send;

    fn run_remote(
        &self,
        _bundle_path: PathBuf,
        _ext_dirs: Vec<PathBuf>,
        _progress: tokio::sync::mpsc::UnboundedSender<(u8, u64)>,
        _stop: CancellationToken,
    ) -> impl Future<
        Output = Result<
            RemoteRunChildOutput,
            ba_protocol::farm::remote_run::RemoteRunErr,
        >,
    > + Send {
        std::future::ready(Err(ba_protocol::farm::remote_run::RemoteRunErr {
            error_code: "UNSUPPORTED".to_owned(),
            message: "This farm worker does not support remote Blood execution.".to_owned(),
            hint: "Use a worker running ba-daemon with the Blood toolchain installed.".to_owned(),
            stdout: String::new(),
        }))
    }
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
    stale_rejections: u64,
}

/// Raw binary worker status projection with zero JSON serialization.
#[derive(Clone, Debug)]
pub struct RawWorkerState {
    pub id: [u8; 32],
    pub hostname: String,
    pub device: crate::Device,
    pub abi: Hash,
    pub state: &'static str,
    pub reason: Option<&'static str>,
    pub refused: bool,
    pub active_leases: u32,
    pub rtt_us: Option<u64>,
    pub cache_hit_bytes: u64,
}

pub struct Worker<R> {
    #[cfg(feature = "test-hooks")]
    hold_input: std::sync::atomic::AtomicBool,
    #[cfg(feature = "test-hooks")]
    advertised_routes: Option<EndpointAddr>,
    #[cfg(test)]
    staging_beat: Option<Duration>,
    #[cfg(test)]
    ext_install_delay: Duration,
    hostname: String,
    locality: Option<crate::locality::Locality>,
    ext_caps_override: Option<crate::ext::ExtCaps>,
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
    allow_loopback_ext_fetch: bool,
    pinned_exts: tokio::sync::Mutex<BTreeMap<Hash, Vec<crate::manifest::Chunk>>>,
    pending_offer_exts: tokio::sync::Mutex<BTreeMap<Id, Vec<StagedExt>>>,
    pinned_remote: tokio::sync::Mutex<BTreeMap<String, Vec<crate::manifest::Chunk>>>,
}

pub struct Session(Link);

struct Work {
    scope: Scope,
    scene: Arc<tempfile::TempPath>,
    sim_slices: Vec<Arc<tempfile::TempPath>>,
    home_has_input: bool,
    ext_dirs: Vec<PathBuf>,
    recipe: Recipe,
    traffic: Traffic,
    _seed: Option<Arc<crate::swarm::Session>>,
}

struct StagedRemoteInput {
    path: tempfile::TempPath,
    ext_dirs: Vec<PathBuf>,
    ext_bundles: Vec<Arc<crate::ext::PackedBundle>>,
    input_bytes_uploaded: u64,
    input_cache_hit_bytes: u64,
}

struct StagedExt {
    id: String,
    blake3: Hash,
    dir: PathBuf,
    manifest: Manifest,
    bundle: Option<Arc<crate::ext::PackedBundle>>,
}

struct SceneWriter {
    #[cfg(unix)]
    file: std::fs::File,
    #[cfg(not(unix))]
    file: Mutex<std::fs::File>,
}

impl SceneWriter {
    fn new(file: std::fs::File) -> Self {
        Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
        }
    }

    fn write_offsets(&self, offsets: &[u64], bytes: &[u8]) -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            for &offset in offsets {
                self.file.write_all_at(bytes, offset)?;
            }
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut file = self.file.lock().unwrap();
            for &offset in offsets {
                file.seek(SeekFrom::Start(offset))?;
                file.write_all(bytes)?;
            }
        }
        Ok(())
    }

    fn verify_and_tail(
        &self,
        expected_len: u64,
        expected_sha256: Hash,
    ) -> Result<[u8; ba_protocol::farm::linked::MAGIC.len()]> {
        use sha2::{Digest, Sha256};
        use std::io::{Read, Seek, SeekFrom};
        let mut reader = {
            #[cfg(unix)]
            {
                self.file.try_clone()?
            }
            #[cfg(not(unix))]
            {
                self.file.lock().unwrap().try_clone()?
            }
        };
        let actual_len = reader.metadata()?.len();
        ensure!(actual_len == expected_len, "assembled scene mismatch");
        reader.seek(SeekFrom::Start(0))?;
        let mut hash = Sha256::new();
        let mut buf = vec![0u8; 256 << 10];
        let mut total = 0u64;
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            total += n as u64;
        }
        ensure!(
            total == expected_len && Hash::from(hash.finalize()) == expected_sha256,
            "assembled scene mismatch"
        );
        let mut tail = [0u8; ba_protocol::farm::linked::MAGIC.len()];
        if expected_len >= tail.len() as u64 {
            reader.seek(SeekFrom::End(-(tail.len() as i64)))?;
            reader.read_exact(&mut tail)?;
        }
        Ok(tail)
    }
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
        if let Some(caps) = renderer.bsg1() {
            caps.validate()?;
            ensure!(caps.gpu == cohort.device.backend(), "backend mismatch");
        }
        let endpoint = net.bind(trust.key()).await?;
        let spool = cache.clone();
        let cache = Store::open_with(&cache, config).await?;
        let outbox = Arc::new(crate::outbox::Outbox::open(&spool)?);
        let initial_outbox = outbox.len() as u32;
        Ok(Self {
            #[cfg(feature = "test-hooks")]
            hold_input: Default::default(),
            #[cfg(feature = "test-hooks")]
            advertised_routes: None,
            #[cfg(test)]
            staging_beat: None,
            #[cfg(test)]
            ext_install_delay: Duration::ZERO,
            hostname: String::new(),
            locality: None,
            ext_caps_override: None,
            net,
            endpoint,
            trust: Arc::new(Mutex::new(trust)),
            cloud_home: Mutex::new(None),
            cohort,
            renderer,
            runtime_bytes: 0,
            probe_retry: false,
            upgrading: Box::new(|| false),
            allow_loopback_ext_fetch: crate::ext::env_allow_loopback(),
            pinned_exts: tokio::sync::Mutex::new(BTreeMap::new()),
            pending_offer_exts: tokio::sync::Mutex::new(BTreeMap::new()),
            pinned_remote: tokio::sync::Mutex::new(BTreeMap::new()),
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
                stale_rejections: 0,
            }),
        })
    }

    /// Exercise a private interface behind NAT. No change to the actual
    /// bind, authenticated Home path or receiver-side address policy.
    #[cfg(feature = "test-hooks")]
    pub fn advertise_routes(&mut self, routes: EndpointAddr) {
        assert_eq!(routes.id, self.id());
        self.advertised_routes = Some(routes);
    }

    #[cfg(feature = "test-hooks")]
    pub async fn cache_pins(&self) -> usize {
        self.cache.stats().await.pinned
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

    /// Exact worker-side count of stale lease uploads rejected by Home or
    /// dropped locally as superseded on reconnect.
    pub fn stale_rejections(&self) -> u64 {
        self.status.lock().unwrap().stale_rejections
    }

    fn note_stale_rejection(
        &self,
        source: &'static str,
        run: Id,
        attempt: Id,
        ordinal: u32,
        frame: Option<i32>,
    ) {
        let event = {
            let mut s = self.status.lock().unwrap();
            s.stale_rejections = s.stale_rejections.saturating_add(1);
            crate::broker::telemetry::stale_event(
                "worker",
                source,
                run,
                self.id().as_bytes(),
                attempt,
                ordinal,
                frame,
            )
        };
        crate::broker::telemetry::emit_stale_event(&event);
    }

    fn prune_superseded_outbox(&self) {
        let removed = self.outbox.drop_superseded();
        if removed.is_empty() {
            return;
        }
        for meta in removed {
            self.note_stale_rejection(
                "outbox_superseded",
                meta.key.run,
                meta.key.attempt,
                meta.key.ordinal,
                Some(meta.frame),
            );
        }
        self.sync_outbox_count();
    }

    pub fn with_locality(mut self, locality: crate::locality::Locality) -> Self {
        self.locality = Some(locality);
        self
    }

    /// Override the extension & target-triple capabilities advertised on connect.
    pub fn with_ext_caps(mut self, caps: crate::ext::ExtCaps) -> Self {
        self.ext_caps_override = Some(caps);
        self
    }

    /// Allow worker-side deferred URL extension fetches to reach loopback hosts.
    pub fn with_allow_loopback_ext_fetch(mut self, allow: bool) -> Self {
        self.allow_loopback_ext_fetch = allow;
        self
    }

    /// Extension cache root (`<worker_cache>/ext/<id>/<blake3>/`).
    pub fn ext_cache_root(&self) -> &std::path::Path {
        &self.spool
    }

    fn staging_heartbeat_interval(&self) -> Duration {
        #[cfg(test)]
        if let Some(beat) = self.staging_beat {
            return beat;
        }
        crate::link::BEAT
    }

    #[cfg(test)]
    pub(crate) fn with_staging_test_timing(mut self, beat: Duration, install_delay: Duration) -> Self {
        self.staging_beat = Some(beat);
        self.ext_install_delay = install_delay;
        self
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
            "stale_rejections":s.stale_rejections,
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
    pub fn store(&self) -> &Arc<Store> {
        &self.cache
    }

    pub fn raw_state(&self) -> RawWorkerState {
        let s = self.status.lock().unwrap();
        let rtt_us = match s.path_override {
            Some(_) => None,
            None => s
                .conn
                .as_ref()
                .and_then(|c| crate::endpoint::path(c).1)
                .map(|d| d.as_micros() as u64),
        };
        RawWorkerState {
            id: *self.id().as_bytes(),
            hostname: self.hostname.clone(),
            device: self.cohort.device,
            abi: self.cohort.abi,
            state: s.state,
            reason: s.reason,
            refused: s.refusal.is_some(),
            active_leases: s.leased.len() as u32,
            rtt_us,
            cache_hit_bytes: s.hits,
        }
    }

    pub fn pinned_home_endpoint(&self) -> Option<EndpointAddr> {
        self.pinned_home_addr()
    }

    pub fn endpoint(&self) -> Endpoint {
        self.endpoint.clone()
    }

    pub fn network(&self) -> Network {
        self.net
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
        let native = self.renderer.bsg1();
        let (addr, message, ephemeral, channels) = {
            let mut t = self.trust.lock().unwrap();
            let mut cloud = self.cloud_home.lock().unwrap();
            let (addr, message, is_ephemeral) = if let Some(text) = ticket {
                ensure!(cloud.is_none(), "already pinned");
                let join = invite::pairing(text, self.id())?;
                if join.ephemeral {
                    ensure!(native.is_none(), "native lanes require a paired home");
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
        // Wait for a freshly-booted disposable WAN worker's relay rendezvous
        // BEFORE dialing Home (outside Home's 5 s handshake deadline) so
        // `Message::Routes` carries a relay URL for NAT'd P2P siblings.
        if ephemeral
            && self.net.relay
            && !self.net.loopback
            && !self
                .endpoint
                .addr()
                .addrs
                .iter()
                .any(|a| matches!(a, iroh::TransportAddr::Relay(_)))
        {
            let _ = timeout(Duration::from_secs(10), self.endpoint.online()).await;
        }
        let conn = match self
            .net
            .connect_timeout(
                &self.endpoint,
                addr,
                self.swarm.enabled(),
                native.is_some(),
                wait,
            )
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
        if native.is_some() != (conn.alpn() == crate::wire::BSG1_ALPN) {
            conn.close(1u32.into(), b"incompatible renderer");
            bail!("home does not support native rendering");
        }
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
        let ext_caps = self
            .ext_caps_override
            .clone()
            .unwrap_or_else(|| crate::ext::discover_host_caps(&[]));
        link.send(Message::Caps {
            names: (!ephemeral).then(|| (self.hostname.clone(), std::env::consts::OS.into())),
            ext_caps: Some(ext_caps),
            abi,
            profile,
            device,
            caps_rev: 1,
            credit: 0,
        })
        .await?;
        if let Some(caps) = native {
            link.send(Message::Bsg1Caps(caps)).await?;
        }
        if crate::wire::metered(conn.alpn()) {
            // If relay discovery had not settled before dialing Home, give it
            // a brief bounded window now (after handshake) so Message::Routes
            // carries a reachable relay URL for NAT'd P2P siblings.
            if self.net.relay
                && !self.net.loopback
                && !self
                    .endpoint
                    .addr()
                    .addrs
                    .iter()
                    .any(|a| matches!(a, iroh::TransportAddr::Relay(_)))
            {
                let _ = timeout(Duration::from_secs(3), self.endpoint.online()).await;
            }
            let routes = self.net.address(&self.endpoint).ok();
            #[cfg(feature = "test-hooks")]
            let routes = self.advertised_routes.clone().or(routes);
            let route_hints = routes
                .map(|addr| EndpointTicket::new(addr).encode_bytes())
                .filter(|h| h.len() <= crate::wire::MAX_ROUTE_HINTS)
                .unwrap_or_default();
            link.send(Message::Routes { route_hints }).await?;
            let locality = self
                .locality
                .clone()
                .unwrap_or_else(|| crate::locality::Locality::from_env_or_default(ephemeral));
            link.send(Message::Locality {
                cluster_id: locality.cluster_id,
            })
            .await?;
            let stats = self.cache.stats().await;
            link.send(Message::Cache {
                offer: [0; 16],
                used: stats.bytes,
                budget: stats.budget,
            })
            .await?;
        }
        {
            let home_addr = self
                .pinned_home_addr()
                .unwrap_or_else(|| EndpointAddr::new(link.conn.remote_id()));
            self.swarm
                .set_home_link(self.id(), link.home_handle(), home_addr);
        }
        {
            let upgrade_svc = self.swarm.clone();
            let revoke_svc = self.swarm.clone();
            link.set_swarm_hooks(
                Arc::new(move |ctx, run, grant| {
                    let _ = upgrade_svc.upgrade_from_link(ctx, run, &grant);
                }),
                Arc::new(move |run| {
                    revoke_svc.clear_mesh_grant(run);
                }),
            );
        }
        self.swarm.set_local_id(self.endpoint.id());
        {
            let swarm_seed = self.swarm.clone();
            link.set_seed_chunks_hook(Arc::new(move |ctx, run, grant, chunks| {
                let _ = swarm_seed.install_seed_chunks(ctx, run, &grant, &chunks);
            }));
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
        // Report the empty outbox once per connection. Home can reclaim a
        // dead epoch before the cold probe; retries must not clear Yielded.
        link.send(Message::Warming).await?;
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
                        let _ = self.take_render_diagnostic();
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
            let (
                run,
                offer,
                manifest_sha256,
                manifest_len,
                recipe_sha256,
                logical_bytes,
                expires_ms,
                home_has_input,
            ) = match msg {
                Message::Offer {
                    run,
                    offer,
                    manifest_sha256,
                    manifest_len,
                    recipe_sha256,
                    logical_bytes,
                    expires_ms,
                } => (
                    run,
                    offer,
                    manifest_sha256,
                    manifest_len,
                    recipe_sha256,
                    logical_bytes,
                    expires_ms,
                    true,
                ),
                Message::OfferRemote {
                    run,
                    offer,
                    manifest_sha256,
                    manifest_len,
                    recipe_sha256,
                    logical_bytes,
                    expires_ms,
                } => {
                    ensure!(
                        link.conn.alpn() == crate::wire::METERED_ALPN,
                        "OfferRemote requires METERED_ALPN"
                    );
                    (
                        run,
                        offer,
                        manifest_sha256,
                        manifest_len,
                        recipe_sha256,
                        logical_bytes,
                        expires_ms,
                        false,
                    )
                }
                Message::RemoteRun {
                    run,
                    offer,
                    manifest_sha256,
                    manifest_len,
                    logical_bytes,
                } => {
                    ensure!(
                        link.conn.alpn() == crate::wire::METERED_ALPN,
                        "RemoteRun requires METERED_ALPN"
                    );
                    ensure!(
                        (1..=crate::manifest::MAX_DESCRIPTOR as u64).contains(&manifest_len)
                            && (1..=MAX_SCENE as u64).contains(&logical_bytes),
                        "invalid remote run request"
                    );
                    self.handle_remote_run(
                        link,
                        run,
                        offer,
                        manifest_sha256,
                        manifest_len,
                        logical_bytes,
                    )
                    .await?;
                    link.prepare_for_offer();
                    previous = None;
                    continue;
                }
                Message::PullScene {
                    run,
                    offer,
                    manifest_sha256,
                    manifest_len,
                } => {
                    ensure!(
                        link.conn.alpn() == crate::wire::METERED_ALPN,
                        "PullScene requires METERED_ALPN"
                    );
                    ensure!(
                        (1..=crate::manifest::MAX_DESCRIPTOR as u64).contains(&manifest_len),
                        "invalid pull scene request"
                    );
                    self.handle_pull_scene(link, run, offer, manifest_sha256, manifest_len)
                        .await?;
                    link.prepare_for_offer();
                    previous = None;
                    continue;
                }
                Message::ExtFetch {
                    req_id,
                    offer,
                    spec,
                } => {
                    ensure!(
                        link.conn.alpn() == crate::wire::METERED_ALPN,
                        "ExtFetch requires METERED_ALPN"
                    );
                    self.handle_ext_fetch(link, req_id, offer, spec).await?;
                    continue;
                }
                Message::ExtStage {
                    run,
                    req_id,
                    offer,
                    id,
                    blake3,
                    len,
                    manifest_descriptor,
                } => {
                    ensure!(
                        link.conn.alpn() == crate::wire::METERED_ALPN,
                        "ExtStage requires METERED_ALPN"
                    );
                    self.handle_ext_stage(
                        link,
                        run,
                        req_id,
                        offer,
                        id,
                        blake3,
                        len,
                        manifest_descriptor,
                    )
                    .await?;
                    continue;
                }
                _ => bail!("expected offer"),
            };
            let grant = link.take_offer_swarm(run)?;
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
                self.pending_offer_exts.lock().await.remove(&offer);
                link.send(Message::Decline {
                    offer,
                    reason: Reason::LocalPriority,
                })
                .await?;
                expect_release(link, offer).await?;
            } else {
                self.status.lock().unwrap().state = "staging";
                // No fixed wall-clock cap on staging: every bulk block, ACK,
                // and P2P stream inside `stage` carries its own progress-based
                // idle watchdog, so multi-GB uploads over slow uplinks finish.
                let work = self
                    .stage(
                        link,
                        scope,
                        manifest_sha256,
                        (manifest_len, grant),
                        recipe_sha256,
                        logical_bytes,
                        home_has_input,
                    )
                    .await?;
                if let Some(mut work) = work {
                    self.renderer.set_offer_extensions(work.ext_dirs.clone());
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
                    // Retain a healthy scene-switching child only after a clean
                    // release. Pressure can retire it even during a successful
                    // upload; never infer readiness from the receipt alone.
                    self.renderer.set_offer_sim_slice(None);
                    self.renderer.set_offer_extensions(Vec::new());
                    let committed = matches!(result, Ok(LeasesOutcome::Committed));
                    warmed = committed && self.renderer.warm_after_offer();
                    if !committed || (!warmed && self.renderer.bsg1().is_none()) {
                        self.renderer.retire().await;
                    }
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
            link.prepare_for_offer();
            previous = None;
        }
    }

    async fn send_ext_failed(
        &self,
        link: &Link,
        req_id: Id,
        offer: Id,
        err: &anyhow::Error,
    ) -> Result<()> {
        self.pending_offer_exts.lock().await.remove(&offer);
        let detail = format!("extension staging failed: {err:#}");
        let max_bytes = crate::wire::MAX_CONTROL_FRAME.saturating_sub(1024);
        let bounded = if detail.len() > max_bytes {
            let mut end = max_bytes;
            while end > 0 && !detail.is_char_boundary(end) {
                end -= 1;
            }
            &detail[..end]
        } else {
            detail.as_str()
        };
        let diagnostic = RenderChildDiagnostic::new(None, None, bounded.as_bytes());
        link.send(Message::FailedDiagnostic {
            attempt: req_id,
            reason: Reason::Failed,
            diagnostic,
        })
        .await?;
        Ok(())
    }

    async fn handle_ext_fetch(
        &self,
        link: &Link,
        req_id: Id,
        offer: Id,
        spec_bytes: Vec<u8>,
    ) -> Result<()> {
        let staging_beat = self.staging_heartbeat_interval();
        let result: Result<()> = async {
            let spec = crate::ext::decode_remote_ext_spec(&spec_bytes)?;
            let cache_root = self.spool.clone();
            let allow_loopback = self.allow_loopback_ext_fetch;
            let (dir, packed) = await_staging_step(
                link,
                req_id,
                0,
                staging_beat,
                tokio::task::spawn_blocking(move || {
                    crate::ext::fetch_and_build_remote_ext(&spec, &cache_root, allow_loopback)
                }),
            )
            .await???;
            let dummy = Recipe {
                product: Product::Sequence,
                device: self.cohort.device,
                width: 64,
                height: 64,
                percentage: 100,
                samples: 1,
            };
            let manifest = Manifest::from_output_bytes(packed.bytes.as_slice(), dummy)?;
            let manifest_descriptor = manifest.encode()?;
            let mut seen = HashSet::new();
            let mut offset = 0usize;
            for chunk in &manifest.chunks {
                let end = offset
                    .checked_add(chunk.len as usize)
                    .context("extension chunk offset overflow")?;
                let slice = packed
                    .bytes
                    .get(offset..end)
                    .context("extension chunk offset out of bounds")?;
                if seen.insert(*chunk) {
                    self.cache.put_staged(chunk, slice).await?;
                }
                offset = end;
            }
            ensure!(
                offset == packed.bytes.len(),
                "extension manifest length mismatch"
            );
            if !self.pinned_exts.lock().await.contains_key(&packed.blake3) {
                let chunks = unique_chunks(&manifest.chunks);
                for chunk in &chunks {
                    self.cache.pin(chunk).await?;
                }
                self.pinned_exts.lock().await.insert(packed.blake3, chunks);
            }
            await_staging_step(link, req_id, 1, staging_beat, self.cache.sync()).await??;
            self.swarm.set_pinned_ext(packed.blake3, &manifest.chunks);
            self.pending_offer_exts
                .lock()
                .await
                .entry(offer)
                .or_default()
                .push(StagedExt {
                    id: packed.id.clone(),
                    blake3: packed.blake3,
                    dir,
                    manifest,
                    bundle: Some(packed.clone()),
                });
            link.send(Message::ExtReady {
                req_id,
                id: packed.id.clone(),
                version: packed.version.clone(),
                target: packed.target.clone(),
                blake3: packed.blake3,
                len: packed.bytes.len() as u64,
                manifest_descriptor,
            })
            .await?;
            Ok(())
        }
        .await;
        match result {
            Ok(()) => Ok(()),
            Err(err) => {
                if link.conn.close_reason().is_some() {
                    Err(err)
                } else {
                    self.send_ext_failed(link, req_id, offer, &err).await?;
                    Ok(())
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_ext_stage(
        &self,
        link: &Link,
        run: Id,
        req_id: Id,
        offer: Id,
        id: String,
        blake3: Hash,
        len: u64,
        manifest_descriptor: Vec<u8>,
    ) -> Result<()> {
        let staging_beat = self.staging_heartbeat_interval();
        let started = tokio::time::Instant::now();
        let result: Result<u64> = async {
            let manifest = Manifest::decode(&manifest_descriptor)?;
            ensure!(
                manifest.bsg1_ocio().is_none() && manifest.len == len,
                "invalid extension manifest"
            );
            if let Some(dir) = crate::ext::find_cached_ext_dir(&self.spool, &id, &blake3) {
                self.pending_offer_exts
                    .lock()
                    .await
                    .entry(offer)
                    .or_default()
                    .push(StagedExt {
                        id,
                        blake3,
                        dir,
                        manifest,
                        bundle: None,
                    });
                return Ok(0);
            }
            let mut unique_index =
                std::collections::HashMap::<crate::manifest::Chunk, usize>::new();
            let mut unique_chunks: Vec<crate::manifest::Chunk> = Vec::new();
            let mut unique: Vec<(u32, crate::manifest::Chunk, Vec<usize>)> = Vec::new();
            let mut offset_cursor = 0u64;
            for (i, &chunk) in manifest.chunks.iter().enumerate() {
                let offset = usize::try_from(offset_cursor)
                    .context("extension offset exceeds address space")?;
                if let Some(&slot) = unique_index.get(&chunk) {
                    unique[slot].2.push(offset);
                } else {
                    let slot = unique.len();
                    unique_index.insert(chunk, slot);
                    unique_chunks.push(chunk);
                    unique.push((i as u32, chunk, vec![offset]));
                }
                offset_cursor = offset_cursor
                    .checked_add(u64::from(chunk.len))
                    .context("manifest offset overflow")?;
            }
            ensure!(offset_cursor == len, "manifest length mismatch");
            let mut buf = vec![
                0u8;
                usize::try_from(len).context("extension length exceeds address space")?
            ];
            let mut misses = Vec::new();
            for (index, chunk, offsets) in unique {
                if let Some((bytes, _)) = self.cache.get_staged(&chunk).await? {
                    scatter_chunk(&mut buf, &offsets, &bytes)?;
                } else {
                    misses.push((index, chunk, offsets));
                }
            }
            let mut peer_bytes = 0u64;
            if !misses.is_empty() {
                let sessions: Vec<Arc<crate::swarm::Session>> = self
                    .swarm
                    .seed_sessions_for_run(run)
                    .into_iter()
                    .map(Arc::new)
                    .collect();
                ensure!(
                    !sessions.is_empty(),
                    "extension '{id}': SeedFailure (no P2P seed session installed)"
                );
                let mut pending = misses;
                let mut tasks = tokio::task::JoinSet::new();
                let ep = self.endpoint.clone();
                let net = self.net;
                let mut beat = tokio::time::interval(staging_beat);
                beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                beat.tick().await;
                loop {
                    while tasks.len() < MAX_P2P_IN_FLIGHT
                        && let Some((index, chunk, offsets)) = pending.pop()
                    {
                        let session = sessions
                            .iter()
                            .find(|s| s.has_leaf(&chunk.blake3) && !s.primary(&chunk))
                            .or_else(|| sessions.iter().find(|s| s.has_leaf(&chunk.blake3)))
                            .cloned()
                            .with_context(|| {
                                format!(
                                    "extension '{id}': SeedFailure (no P2P seed session has a leaf)"
                                )
                            })?;
                        let ep = ep.clone();
                        tasks.spawn(async move {
                            let fetched = session.fetch(&ep, net, chunk).await;
                            (index, chunk, offsets, fetched)
                        });
                    }
                    if tasks.is_empty() {
                        break;
                    }
                    tokio::select! {
                        biased;
                        _ = link.conn.closed() => bail!("home closed during extension staging"),
                        _ = beat.tick() => {
                            link.send(Message::Progress {
                                attempt: req_id,
                                stage: 0,
                                ordinal: 0,
                                elapsed_ms: u64::try_from(started.elapsed().as_millis())
                                    .unwrap_or(u64::MAX),
                            })
                            .await?;
                        }
                        done = tasks.join_next() => {
                            let Some(joined) = done else { break };
                            let (index, chunk, offsets, fetched) =
                                joined.context("extension seed task panicked")?;
                            let bytes = match fetched {
                                Ok((bytes, _source, _rtt_us)) => bytes,
                                Err(reason) => bail!(
                                    "extension '{id}': SeedFailure fetching chunk {index}: {}",
                                    reason.name()
                                ),
                            };
                            ensure!(
                                bytes.len() == chunk.len as usize,
                                "extension '{id}': fetched chunk length mismatch"
                            );
                            self.cache.put_staged(&chunk, &bytes).await?;
                            scatter_chunk(&mut buf, &offsets, &bytes)?;
                            peer_bytes += u64::from(chunk.len);
                        }
                    }
                }
            }
            manifest.verify(&buf)?;
            ensure!(
                *blake3::hash(&buf).as_bytes() == blake3,
                "extension '{id}' bundle BLAKE3 mismatch"
            );
            if !self.pinned_exts.lock().await.contains_key(&blake3) {
                for chunk in &unique_chunks {
                    self.cache.pin(chunk).await?;
                }
                self.pinned_exts
                    .lock()
                    .await
                    .insert(blake3, unique_chunks);
            }
            await_staging_step(link, req_id, 1, staging_beat, self.cache.sync()).await??;
            self.swarm.set_pinned_ext(blake3, &manifest.chunks);
            let cache_root = self.spool.clone();
            let parse_id = id.clone();
            let (dir, parsed) = await_staging_step(
                link,
                req_id,
                1,
                staging_beat,
                tokio::task::spawn_blocking(
                    move || -> Result<(PathBuf, Arc<crate::ext::PackedBundle>)> {
                        let parsed = crate::ext::parse_bundle(buf)?;
                        ensure!(
                            parsed.id == parse_id && parsed.blake3 == blake3,
                            "extension '{parse_id}' bundle identity mismatch"
                        );
                        let dir = crate::ext::unpack_and_cache(
                            &cache_root,
                            &parse_id,
                            blake3,
                            parsed.bytes.as_slice(),
                        )?;
                        Ok((dir, Arc::new(parsed)))
                    },
                ),
            )
            .await???;
            self.status.lock().unwrap().peer_bytes += peer_bytes;
            self.pending_offer_exts
                .lock()
                .await
                .entry(offer)
                .or_default()
                .push(StagedExt {
                    id,
                    blake3,
                    dir,
                    manifest,
                    bundle: Some(parsed),
                });
            Ok(peer_bytes)
        }
        .await;
        match result {
            Ok(peer_bytes) => {
                link.send(Message::ExtStaged {
                    req_id,
                    blake3,
                    peer_bytes,
                })
                .await?;
                Ok(())
            }
            Err(err) => {
                if link.conn.close_reason().is_some() {
                    Err(err)
                } else {
                    self.send_ext_failed(link, req_id, offer, &err).await?;
                    Ok(())
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn stage(
        &self,
        link: &mut Link,
        scope: Scope,
        digest: Hash,
        (len, grant): (u64, Option<Vec<u8>>),
        recipe: Hash,
        logical: u64,
        home_has_input: bool,
    ) -> Result<Option<Work>> {
        let offer = scope.offer;
        let pre_staged_exts = {
            let mut pending = self.pending_offer_exts.lock().await;
            let staged = pending.remove(&offer).unwrap_or_default();
            pending.clear();
            staged
        };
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
        let native = manifest.bsg1_ocio();
        ensure!(
            native == self.renderer.bsg1().map(|caps| caps.ocio_hash)
                && native.is_some() == (link.conn.alpn() == crate::wire::BSG1_ALPN),
            "unnegotiated scene kind or OCIO mismatch"
        );
        // The verified spool remains immutable while a private linked tree
        // is materialized. Charge that extra copy before accepting any leaves.
        if (manifest.file_leaves() || native.is_some())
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
        let (file, path) = tempfile::Builder::new()
            .prefix("scene-")
            .suffix(if native.is_some() { ".bsg" } else { ".blend" })
            .tempfile_in(&self.spool)?
            .into_parts();
        file.set_len(logical)?;
        let writer = Arc::new(SceneWriter::new(file));

        // Expiry, skew or rejected grants mean home-only staging.
        let home_addr = self
            .pinned_home_addr()
            .unwrap_or_else(|| EndpointAddr::new(link.conn.remote_id()));
        let metered = crate::wire::metered(link.conn.alpn());
        if metered {
            self.swarm
                .begin_run_stage(self.id(), home_addr.clone(), scope.run, &manifest.chunks);
        }
        struct StageFinishGuard(crate::swarm::Service, Id);
        impl Drop for StageFinishGuard {
            fn drop(&mut self) {
                self.0.finish_run_stage(self.1);
            }
        }
        let _stage_finish = if metered {
            Some(StageFinishGuard(self.swarm.clone(), scope.run))
        } else {
            None
        };
        let installed_from_offer = grant.as_ref().and_then(|g| {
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
        let diagnostics = link.conn.alpn() == crate::wire::METERED_ALPN;
        let mut reported_fallbacks = std::collections::BTreeSet::<u32>::new();
        if diagnostics && grant.is_some() && installed_from_offer.is_none() {
            reported_fallbacks.insert(0);
            link.send(Message::SeedFallback {
                offer,
                index: 0,
                reason: crate::wire::SeedFailure::Grant,
            })
            .await?;
        }
        // Also pick up any dynamic Message::Swarm upgrade that arrived while
        // Need(Manifest) was in flight and was installed by begin_run_stage.
        let mut swarm = installed_from_offer
            .or_else(|| self.swarm.session_for_run(scope.run))
            .map(Arc::new);

        // Deduplicate unique leaves and record every exact file offset so
        // concurrent Home and P2P streams write directly in bounded memory.
        let mut unique_index = std::collections::HashMap::<crate::manifest::Chunk, usize>::new();
        let mut unique: Vec<(u32, crate::manifest::Chunk, Vec<u64>)> = Vec::new();
        let mut offset_cursor = 0u64;
        for (i, &chunk) in manifest.chunks.iter().enumerate() {
            if let Some(&slot) = unique_index.get(&chunk) {
                unique[slot].2.push(offset_cursor);
            } else {
                let slot = unique.len();
                unique_index.insert(chunk, slot);
                unique.push((i as u32, chunk, vec![offset_cursor]));
            }
            offset_cursor = offset_cursor
                .checked_add(u64::from(chunk.len))
                .context("manifest offset overflow")?;
        }
        ensure!(offset_cursor == logical, "manifest length mismatch");

        const SHARED_CAS_IDLE: Duration = Duration::from_secs(15);
        const SHARED_CAS_POLL: Duration = Duration::from_millis(50);
        const REMOTE_STAGE_IDLE: Duration = Duration::from_secs(90);
        const REMOTE_GRANT_WAIT: Duration = Duration::from_secs(15);

        let has_shared = self.cache.has_shared();
        let staging_beat = self.staging_heartbeat_interval();
        let stage_started = tokio::time::Instant::now();
        let mut last_beat = stage_started;

        let mut peer_bytes = 0u64;
        let mut hits = logical;
        let window = if crate::wire::metered(link.conn.alpn())
            || swarm.is_some()
            || self.cloud_home.lock().unwrap().is_some()
        {
            crate::transfer::INPUT_WINDOW
        } else {
            1
        };

        // Pass 0: resolve local + shared-volume CAS hits immediately and
        // publish them so siblings can start seeding right away.
        type StageItem = (u32, crate::manifest::Chunk, Arc<Vec<u64>>);
        let mut my_primaries: Vec<StageItem> = Vec::new();
        let mut peer_groups: std::collections::BTreeMap<
            EndpointId,
            std::collections::VecDeque<StageItem>,
        > = Default::default();
        for (index, chunk, offsets) in unique {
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
            if let Some((bytes, locally_seedable)) = self.cache.get_staged(&chunk).await? {
                let offsets = Arc::new(offsets);
                let w = writer.clone();
                let o = offsets.clone();
                tokio::task::spawn_blocking(move || w.write_offsets(&o, &bytes)).await??;
                if locally_seedable {
                    self.swarm.publish_chunk(scope.run, chunk);
                    if let Some(session) = &swarm {
                        session.publish(chunk);
                    }
                }
            } else {
                let offsets = Arc::new(offsets);
                if let Some(session) = &swarm {
                    if session.primary(&chunk) {
                        my_primaries.push((index, chunk, offsets));
                    } else if let Some(primary_id) = session.primary_peer(&chunk) {
                        peer_groups
                            .entry(primary_id)
                            .or_default()
                            .push_back((index, chunk, offsets));
                    } else {
                        my_primaries.push((index, chunk, offsets));
                    }
                } else {
                    my_primaries.push((index, chunk, offsets));
                }
            }
            if last_beat.elapsed() >= staging_beat {
                link.send(Message::Progress {
                    attempt: offer,
                    stage: 0,
                    ordinal: 0,
                    elapsed_ms: u64::try_from(stage_started.elapsed().as_millis())
                        .unwrap_or(u64::MAX),
                })
                .await?;
                last_beat = tokio::time::Instant::now();
            }
        }

        // Interleave peer chunks round-robin across sibling primaries so all
        // N-1 peer links stay busy concurrently with zero head-of-line stalls.
        let mut peer_chunks: Vec<(u32, crate::manifest::Chunk, Arc<Vec<u64>>)> = Vec::new();
        loop {
            let mut progressed = false;
            for queue in peer_groups.values_mut() {
                if let Some(item) = queue.pop_front() {
                    peer_chunks.push(item);
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }

        // Pipeline B: bounded concurrent multi-stream P2P fetcher running
        // simultaneously while Pipeline A pulls our disjoint primary stripe
        // from Home and immediately publishes each chunk upon arrival.
        enum P2pEvent {
            CacheHit,
            Seeded {
                index: u32,
                source: Hash,
                rtt_us: u32,
                len: u32,
            },
            Fallback(
                u32,
                crate::manifest::Chunk,
                Arc<Vec<u64>>,
                crate::wire::SeedFailure,
            ),
            CacheFull,
            IoError(String),
        }

        let (p2p_tx, mut p2p_rx) = tokio::sync::mpsc::channel::<P2pEvent>(MAX_P2P_IN_FLIGHT);
        let p2p_cancel = CancellationToken::new();
        let p2p_task = if let Some(session) = swarm.clone()
            && !peer_chunks.is_empty()
        {
            let ep = self.endpoint.clone();
            let net = self.net;
            let cache = self.cache.clone();
            let swarm_service = self.swarm.clone();
            let stage_run = scope.run;
            let writer = writer.clone();
            let cancel = p2p_cancel.clone();
            Some(tokio::spawn(async move {
                let mut tasks = tokio::task::JoinSet::new();
                for (index, chunk, offsets) in peer_chunks {
                    while tasks.try_join_next().is_some() {}
                    while tasks.len() >= MAX_P2P_IN_FLIGHT {
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => {
                                tasks.abort_all();
                                return;
                            }
                            _ = tasks.join_next() => {}
                        }
                    }
                    if cancel.is_cancelled() {
                        break;
                    }
                    let session = session.clone();
                    let ep = ep.clone();
                    let cache = cache.clone();
                    let swarm_service = swarm_service.clone();
                    let writer = writer.clone();
                    let tx = p2p_tx.clone();
                    let task_cancel = cancel.clone();
                    tasks.spawn(async move {
                        if task_cancel.is_cancelled() {
                            return;
                        }
                        let try_shared = || async {
                            if !cache.has_shared() {
                                return None;
                            }
                            let (bytes, seedable) = cache.get_staged(&chunk).await.ok()??;
                            if seedable {
                                swarm_service.publish_chunk(stage_run, chunk);
                                session.publish(chunk);
                            }
                            let w = writer.clone();
                            let o = offsets.clone();
                            Some(
                                match tokio::task::spawn_blocking(move || {
                                    w.write_offsets(&o, &bytes)
                                })
                                .await
                                {
                                    Ok(Ok(())) => P2pEvent::CacheHit,
                                    Ok(Err(e)) => P2pEvent::IoError(e.to_string()),
                                    Err(e) => P2pEvent::IoError(e.to_string()),
                                },
                            )
                        };
                        let event = if let Some(hit) = try_shared().await {
                            hit
                        } else {
                            match session.fetch(&ep, net, chunk).await {
                                Ok((bytes, source, rtt_us)) => {
                                    if task_cancel.is_cancelled() {
                                        return;
                                    }
                                    if cache.put_staged(&chunk, &bytes).await.is_err() {
                                        P2pEvent::CacheFull
                                    } else {
                                        swarm_service.publish_chunk(stage_run, chunk);
                                        session.publish(chunk);
                                        let w = writer.clone();
                                        let o = offsets.clone();
                                        match tokio::task::spawn_blocking(move || {
                                            w.write_offsets(&o, &bytes)
                                        })
                                        .await
                                        {
                                            Ok(Ok(())) => P2pEvent::Seeded {
                                                index,
                                                source,
                                                rtt_us,
                                                len: chunk.len,
                                            },
                                            Ok(Err(e)) => P2pEvent::IoError(e.to_string()),
                                            Err(e) => P2pEvent::IoError(e.to_string()),
                                        }
                                    }
                                }
                                Err(reason) => match try_shared().await {
                                    Some(hit) => hit,
                                    None => P2pEvent::Fallback(index, chunk, offsets, reason),
                                },
                            }
                        };
                        tokio::select! {
                            biased;
                            _ = task_cancel.cancelled() => {}
                            _ = tx.send(event) => {}
                        }
                    });
                }
                while tasks.join_next().await.is_some() {}
            }))
        } else {
            drop(p2p_tx);
            None
        };

        struct AbortOnDrop(CancellationToken, Option<tokio::task::JoinHandle<()>>);
        impl Drop for AbortOnDrop {
            fn drop(&mut self) {
                self.0.cancel();
                if let Some(handle) = self.1.take() {
                    handle.abort();
                }
            }
        }
        let mut p2p_guard = AbortOnDrop(p2p_cancel, p2p_task);

        // Silence window while waiting for sibling primaries to commit their
        // disjoint stripes into a shared-volume CAS before falling back to a
        // duplicate Home upload. Reset on every chunk of progress; once it
        // expires with no hits, it stays disarmed until a shared-CAS hit occurs
        // so a dead sibling or mismatched volume pauses at most once.
        let mut shared_idle_since = stage_started;
        let mut remote_idle_since = stage_started;
        let mut saw_shared_hit = false;
        // Deferred P2P fallbacks: `Message::SeedFallback` is sent ONLY when a
        // chunk is actually requested from Home, so chunks later satisfied by
        // shared CAS or a recovered P2P peer remain protocol-valid and never
        // duplicate Home's uplink.
        let mut fallback_queue: std::collections::VecDeque<(
            u32,
            crate::manifest::Chunk,
            Arc<Vec<u64>>,
            crate::wire::SeedFailure,
        )> = Default::default();
        let mut attempted_p2p = std::collections::BTreeSet::<u32>::new();
        let mut p2p_failure_counts = std::collections::BTreeMap::<&'static str, usize>::new();
        // A remote-seeded worker never asks Home for input. Move any missing
        // primary chunks into fallback_queue so shared-CAS polling and late
        // dynamic Message::Swarm upgrades (for example when the pinned seeder
        // joins or rebinds mid-stage) can satisfy them before failing loud.
        if !home_has_input && !my_primaries.is_empty() {
            for (index, chunk, offsets) in my_primaries.drain(..) {
                fallback_queue.push_back((
                    index,
                    chunk,
                    offsets,
                    crate::wire::SeedFailure::Timeout,
                ));
            }
        }
        let mut primary_queue: std::collections::VecDeque<StageItem> = my_primaries.into();
        let mut cache_full = false;
        let mut p2p_done = p2p_guard.1.is_none();

        loop {
            // Drain any completed P2P events between Home Need windows so
            // Message::Seeded never interleaves with an active Need/DataAck exchange.
            while !p2p_done {
                match p2p_rx.try_recv() {
                    Ok(P2pEvent::CacheHit) => {
                        remote_idle_since = tokio::time::Instant::now();
                        shared_idle_since = remote_idle_since;
                        saw_shared_hit = true;
                    }
                    Ok(P2pEvent::Seeded {
                        index,
                        source,
                        rtt_us,
                        len,
                    }) => {
                        if metered {
                            link.send(Message::Seeded {
                                offer,
                                source,
                                index,
                                rtt_us,
                            })
                            .await?;
                        }
                        hits -= u64::from(len);
                        peer_bytes += u64::from(len);
                        remote_idle_since = tokio::time::Instant::now();
                        shared_idle_since = remote_idle_since;
                    }
                    Ok(P2pEvent::Fallback(index, chunk, offsets, reason)) => {
                        attempted_p2p.insert(index);
                        *p2p_failure_counts.entry(reason.name()).or_insert(0) += 1;
                        fallback_queue.push_back((index, chunk, offsets, reason));
                    }
                    Ok(P2pEvent::CacheFull) => {
                        cache_full = true;
                        break;
                    }
                    Ok(P2pEvent::IoError(msg)) => {
                        bail!("staging write failed: {msg}");
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        p2p_done = true;
                        break;
                    }
                }
            }

            if cache_full {
                p2p_guard.0.cancel();
                self.status.lock().unwrap().reason = Some("cache_full");
                link.send(Message::Decline {
                    offer,
                    reason: Reason::CacheFull,
                })
                .await?;
                return Ok(None);
            }

            ensure!(
                link.conn.close_reason().is_none(),
                "home closed during staging"
            );
            if self.renderer.busy() {
                p2p_guard.0.cancel();
                link.send(Message::Decline {
                    offer,
                    reason: Reason::LocalPriority,
                })
                .await?;
                return Ok(None);
            }

            // Dynamically adopt any newer Message::Swarm upgrade pushed by
            // Home mid-stage (for example when the pinned seeder joins or
            // refreshes its route/epoch after this offer began).
            if let Some(latest_sig) = self.swarm.latest_signature(scope.run)
                && swarm.as_ref().map(|s| s.signature()) != Some(latest_sig)
                && let Some(upgraded) = self.swarm.session_for_run(scope.run)
            {
                swarm = Some(Arc::new(upgraded));
                for (_, _, _, reason) in fallback_queue.iter_mut() {
                    if matches!(
                        *reason,
                        crate::wire::SeedFailure::Unauthorized
                            | crate::wire::SeedFailure::NotFound
                    ) {
                        *reason = crate::wire::SeedFailure::Timeout;
                    }
                }
                remote_idle_since = tokio::time::Instant::now();
            }

            // Priority 1: drain our own disjoint primary stripe first so
            // siblings can immediately consume it from shared CAS or P2P.
            let mut home_batch: Vec<StageItem> = Vec::new();
            let mut home_fallbacks: Vec<(u32, crate::wire::SeedFailure)> = Vec::new();
            if !primary_queue.is_empty() {
                let mut hit_any = false;
                while home_batch.len() < window {
                    let Some((index, chunk, offsets)) = primary_queue.pop_front() else {
                        break;
                    };
                    if has_shared
                        && let Some((bytes, seedable)) = self.cache.get_staged(&chunk).await?
                    {
                        let w = writer.clone();
                        tokio::task::spawn_blocking(move || w.write_offsets(&offsets, &bytes))
                            .await??;
                        if seedable {
                            self.swarm.publish_chunk(scope.run, chunk);
                            if let Some(session) = &swarm {
                                session.publish(chunk);
                            }
                        }
                        remote_idle_since = tokio::time::Instant::now();
                        shared_idle_since = remote_idle_since;
                        saw_shared_hit = true;
                        hit_any = true;
                    } else {
                        home_batch.push((index, chunk, offsets));
                    }
                }
                if home_batch.is_empty() && hit_any {
                    continue;
                }
            } else if !fallback_queue.is_empty() {
                // Step 2a: O(1) shared-volume CAS sweep before touching P2P
                // retries or Home. Any chunk a sibling already committed is an
                // instant zero-network cache hit.
                if has_shared {
                    let probe: Vec<_> = fallback_queue.iter().map(|(_, c, _, _)| *c).collect();
                    let ready = self.cache.find_shared_ready(probe).await;
                    if !ready.is_empty() {
                        let ready_set: std::collections::BTreeSet<usize> =
                            ready.into_iter().collect();
                        let mut kept = std::collections::VecDeque::with_capacity(
                            fallback_queue.len().saturating_sub(ready_set.len()),
                        );
                        let mut hit_any = false;
                        for (pos, (index, chunk, offsets, reason)) in
                            fallback_queue.into_iter().enumerate()
                        {
                            if ready_set.contains(&pos)
                                && let Some((bytes, seedable)) =
                                    self.cache.get_staged(&chunk).await?
                            {
                                let w = writer.clone();
                                tokio::task::spawn_blocking(move || {
                                    w.write_offsets(&offsets, &bytes)
                                })
                                .await??;
                                if seedable {
                                    self.swarm.publish_chunk(scope.run, chunk);
                                    if let Some(session) = &swarm {
                                        session.publish(chunk);
                                    }
                                }
                                hit_any = true;
                                if last_beat.elapsed() >= staging_beat {
                                    link.send(Message::Progress {
                                        attempt: offer,
                                        stage: 0,
                                        ordinal: 0,
                                        elapsed_ms: u64::try_from(
                                            stage_started.elapsed().as_millis(),
                                        )
                                        .unwrap_or(u64::MAX),
                                    })
                                    .await?;
                                    last_beat = tokio::time::Instant::now();
                                }
                            } else {
                                kept.push_back((index, chunk, offsets, reason));
                            }
                        }
                        fallback_queue = kept;
                        if hit_any {
                            remote_idle_since = tokio::time::Instant::now();
                            shared_idle_since = remote_idle_since;
                            saw_shared_hit = true;
                            continue;
                        }
                    }
                }

                // Step 2b: re-probe P2P for peers whose transient quarantine
                // cooldown has expired (1 probe per recovering peer; up to
                // MAX_P2P_IN_FLIGHT once a peer is healthy again).
                if let Some(session) = &swarm {
                    let mut retry_batch = Vec::new();
                    let mut probed_peers = std::collections::BTreeSet::new();
                    let mut kept = std::collections::VecDeque::with_capacity(fallback_queue.len());
                    for item in fallback_queue.drain(..) {
                        let retryable = !matches!(
                            item.3,
                            crate::wire::SeedFailure::Verification
                                | crate::wire::SeedFailure::Revoked
                                | crate::wire::SeedFailure::Grant
                                | crate::wire::SeedFailure::Unauthorized
                        ) && !(item.3 == crate::wire::SeedFailure::NotFound
                            && session.has_producer()
                            && !has_shared);
                        let take = if retryable && retry_batch.len() < MAX_P2P_IN_FLIGHT {
                            if session.is_peer_healthy(&item.1) {
                                true
                            } else if session.can_retry_peer(&item.1) == Some(Duration::ZERO) {
                                session
                                    .primary_peer(&item.1)
                                    .is_some_and(|p| probed_peers.insert(p))
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if take {
                            retry_batch.push(item);
                        } else {
                            kept.push_back(item);
                        }
                    }
                    fallback_queue = kept;
                    if !retry_batch.is_empty() {
                        let mut retries = tokio::task::JoinSet::new();
                        for (index, chunk, offsets, _) in retry_batch {
                            let session = session.clone();
                            let ep = self.endpoint.clone();
                            let net = self.net;
                            let cache = self.cache.clone();
                            let swarm_service = self.swarm.clone();
                            let stage_run = scope.run;
                            let w = writer.clone();
                            retries.spawn(async move {
                                if cache.has_shared()
                                    && let Ok(Some((bytes, seedable))) =
                                        cache.get_staged(&chunk).await
                                {
                                    if seedable {
                                        swarm_service.publish_chunk(stage_run, chunk);
                                        session.publish(chunk);
                                    }
                                    return match tokio::task::spawn_blocking(move || {
                                        w.write_offsets(&offsets, &bytes)
                                    })
                                    .await
                                    {
                                        Ok(Ok(())) => P2pEvent::CacheHit,
                                        Ok(Err(e)) => P2pEvent::IoError(e.to_string()),
                                        Err(e) => P2pEvent::IoError(e.to_string()),
                                    };
                                }
                                match session.fetch(&ep, net, chunk).await {
                                    Ok((bytes, source, rtt_us)) => {
                                        if cache.put_staged(&chunk, &bytes).await.is_err() {
                                            return P2pEvent::CacheFull;
                                        }
                                        swarm_service.publish_chunk(stage_run, chunk);
                                        session.publish(chunk);
                                        match tokio::task::spawn_blocking(move || {
                                            w.write_offsets(&offsets, &bytes)
                                        })
                                        .await
                                        {
                                            Ok(Ok(())) => P2pEvent::Seeded {
                                                index,
                                                source,
                                                rtt_us,
                                                len: chunk.len,
                                            },
                                            Ok(Err(e)) => P2pEvent::IoError(e.to_string()),
                                            Err(e) => P2pEvent::IoError(e.to_string()),
                                        }
                                    }
                                    Err(reason) => {
                                        P2pEvent::Fallback(index, chunk, offsets, reason)
                                    }
                                }
                            });
                        }
                        let mut progressed = false;
                        while let Some(res) = retries.join_next().await {
                            match res? {
                                P2pEvent::CacheHit => {
                                    remote_idle_since = tokio::time::Instant::now();
                                    shared_idle_since = remote_idle_since;
                                    saw_shared_hit = true;
                                    progressed = true;
                                }
                                P2pEvent::Seeded {
                                    index,
                                    source,
                                    rtt_us,
                                    len,
                                } => {
                                    if metered {
                                        link.send(Message::Seeded {
                                            offer,
                                            source,
                                            index,
                                            rtt_us,
                                        })
                                        .await?;
                                    }
                                    hits -= u64::from(len);
                                    peer_bytes += u64::from(len);
                                    remote_idle_since = tokio::time::Instant::now();
                                    shared_idle_since = remote_idle_since;
                                    progressed = true;
                                }
                                P2pEvent::Fallback(index, chunk, offsets, reason) => {
                                    attempted_p2p.insert(index);
                                    *p2p_failure_counts.entry(reason.name()).or_insert(0) += 1;
                                    fallback_queue.push_back((index, chunk, offsets, reason));
                                }
                                P2pEvent::CacheFull => {
                                    cache_full = true;
                                    progressed = true;
                                }
                                P2pEvent::IoError(msg) => {
                                    bail!("staging write failed: {msg}");
                                }
                            }
                        }
                        if progressed {
                            continue;
                        }
                    }
                }

                // Step 2c: on a shared network volume, wait politely (with a
                // progress-reset idle watchdog and Home liveness heartbeats)
                // for sibling primaries to commit their in-flight stripes
                // instead of duplicating Home's uplink N×.
                let wait_shared = has_shared
                    && swarm.is_some()
                    && shared_idle_since.elapsed() < SHARED_CAS_IDLE
                    && fallback_queue
                        .iter()
                        .any(|(_, _, _, r)| *r != crate::wire::SeedFailure::Revoked);
                if wait_shared {
                    if last_beat.elapsed() >= staging_beat {
                        link.send(Message::Progress {
                            attempt: offer,
                            stage: 0,
                            ordinal: 0,
                            elapsed_ms: u64::try_from(stage_started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                        })
                        .await?;
                        last_beat = tokio::time::Instant::now();
                    }
                    tokio::select! {
                        biased;
                        _ = link.conn.closed() => bail!("home closed during staging"),
                        _ = tokio::time::sleep(SHARED_CAS_POLL) => {}
                        event = p2p_rx.recv(), if !p2p_done => match event {
                            Some(P2pEvent::CacheHit) => {
                                remote_idle_since = tokio::time::Instant::now();
                        shared_idle_since = remote_idle_since;
                                saw_shared_hit = true;
                            }
                            Some(P2pEvent::Seeded { index, source, rtt_us, len }) => {
                                if metered {
                                    link.send(Message::Seeded { offer, source, index, rtt_us }).await?;
                                }
                                hits -= u64::from(len);
                                peer_bytes += u64::from(len);
                                remote_idle_since = tokio::time::Instant::now();
                        shared_idle_since = remote_idle_since;
                            }
                            Some(P2pEvent::Fallback(index, chunk, offsets, reason)) => {
                                attempted_p2p.insert(index);
                                *p2p_failure_counts.entry(reason.name()).or_insert(0) += 1;
                                fallback_queue.push_back((index, chunk, offsets, reason));
                            }
                            Some(P2pEvent::CacheFull) => cache_full = true,
                            Some(P2pEvent::IoError(msg)) => bail!("staging write failed: {msg}"),
                            None => p2p_done = true,
                        }
                    }
                    continue;
                }

                if !home_has_input {
                    let is_terminal = |r: crate::wire::SeedFailure,
                                       s: &crate::swarm::Session| {
                        matches!(
                            r,
                            crate::wire::SeedFailure::Verification
                                | crate::wire::SeedFailure::Revoked
                                | crate::wire::SeedFailure::Grant
                                | crate::wire::SeedFailure::Unauthorized
                        ) || (r == crate::wire::SeedFailure::NotFound
                            && s.has_producer()
                            && !has_shared)
                    };
                    let has_retryable_peer = swarm.as_ref().is_some_and(|s| {
                        fallback_queue.iter().any(|(_, c, _, r)| {
                            !is_terminal(*r, s) && s.can_retry_peer(c).is_some()
                        })
                    });
                    let all_terminal = swarm.as_ref().is_some_and(|s| {
                        !fallback_queue.is_empty()
                            && fallback_queue.iter().all(|(idx, _, _, r)| {
                                attempted_p2p.contains(idx) && is_terminal(*r, s)
                            })
                    });
                    let waiting_for_upgrade = !has_retryable_peer
                        && !has_shared
                        && p2p_done
                        && !all_terminal
                        && remote_idle_since.elapsed() < REMOTE_GRANT_WAIT;
                    let recoverable =
                        has_shared || !p2p_done || has_retryable_peer || waiting_for_upgrade;
                    if !recoverable || remote_idle_since.elapsed() >= REMOTE_STAGE_IDLE {
                        p2p_guard.0.cancel();
                        if diagnostics && (grant.is_some() || swarm.is_some()) {
                            let to_report: Vec<(u32, crate::wire::SeedFailure)> = fallback_queue
                                .iter()
                                .filter(|item| {
                                    attempted_p2p.contains(&item.0)
                                        && !reported_fallbacks.contains(&item.0)
                                })
                                .map(|(index, _, _, reason)| (*index, *reason))
                                .collect();
                            for (index, reason) in to_report {
                                if reported_fallbacks.insert(index) {
                                    link.send(Message::SeedFallback {
                                        offer,
                                        index,
                                        reason,
                                    })
                                    .await?;
                                }
                            }
                        }
                        let reasons = if p2p_failure_counts.is_empty() {
                            "none".to_string()
                        } else {
                            p2p_failure_counts
                                .iter()
                                .map(|(name, count)| format!("{name}={count}"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        };
                        let peers = swarm.as_ref().map_or_else(
                            || "none".to_string(),
                            |s| s.describe_peers(self.net),
                        );
                        let detail = format!(
                            "remote_seeder_unreachable: remote-seeded scene chunks are not available from the pinned seeder or shared CAS on worker {} (swarm_grant={}, shared_cas={}, remaining_chunks={}, reasons=[{}], peers=[{}])",
                            self.id(),
                            swarm.is_some(),
                            has_shared,
                            fallback_queue.len(),
                            reasons,
                            peers
                        );
                        send_failed_diagnostic(link, offer, &detail).await?;
                        return Ok(None);
                    }
                    if last_beat.elapsed() >= staging_beat {
                        link.send(Message::Progress {
                            attempt: offer,
                            stage: 0,
                            ordinal: 0,
                            elapsed_ms: u64::try_from(stage_started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                        })
                        .await?;
                        last_beat = tokio::time::Instant::now();
                    }
                    let swarm_upgraded = self.swarm.installed_notified();
                    tokio::select! {
                        biased;
                        _ = link.conn.closed() => bail!("home closed during staging"),
                        _ = swarm_upgraded => {}
                        _ = tokio::time::sleep(SHARED_CAS_POLL) => {}
                        event = p2p_rx.recv(), if !p2p_done => match event {
                            Some(P2pEvent::CacheHit) => {
                                remote_idle_since = tokio::time::Instant::now();
                                shared_idle_since = remote_idle_since;
                                saw_shared_hit = true;
                            }
                            Some(P2pEvent::Seeded { index, source, rtt_us, len }) => {
                                if metered {
                                    link.send(Message::Seeded { offer, source, index, rtt_us }).await?;
                                }
                                hits -= u64::from(len);
                                peer_bytes += u64::from(len);
                                remote_idle_since = tokio::time::Instant::now();
                                shared_idle_since = remote_idle_since;
                            }
                            Some(P2pEvent::Fallback(index, chunk, offsets, reason)) => {
                                attempted_p2p.insert(index);
                                *p2p_failure_counts.entry(reason.name()).or_insert(0) += 1;
                                fallback_queue.push_back((index, chunk, offsets, reason));
                            }
                            Some(P2pEvent::CacheFull) => cache_full = true,
                            Some(P2pEvent::IoError(msg)) => bail!("staging write failed: {msg}"),
                            None => p2p_done = true,
                        }
                    }
                    continue;
                }

                // Step 2d: fall back to Home. Pull one chunk at a time while a
                // shared volume is active or a peer is still in early transient
                // cooldown so we re-check shared CAS / P2P recovery after each
                // leaf; otherwise use the full BDP window.
                let cautious = (has_shared && saw_shared_hit)
                    || fallback_queue.front().is_some_and(|(_, c, _, _)| {
                        swarm.as_ref().is_some_and(|s| {
                            s.can_retry_peer(c).is_some() && s.peer_failure_count(c) <= 2
                        })
                    });
                let take = fallback_queue.len().min(if cautious { 1 } else { window });
                for _ in 0..take {
                    let (index, chunk, offsets, reason) = fallback_queue.pop_front().unwrap();
                    home_fallbacks.push((index, reason));
                    home_batch.push((index, chunk, offsets));
                }
            }

            if !home_batch.is_empty() {
                ensure!(
                    home_has_input,
                    "remote-seeded scene must never request input bytes from Home"
                );
                let was_primary = home_fallbacks.is_empty();
                if diagnostics {
                    for (index, reason) in home_fallbacks {
                        if reported_fallbacks.insert(index) {
                            link.send(Message::SeedFallback {
                                offer,
                                index,
                                reason,
                            })
                            .await?;
                        }
                    }
                }
                let indices: Vec<u32> = home_batch.iter().map(|item| item.0).collect();
                let seq = link
                    .send(Message::Need {
                        offer,
                        kind: Kind::Input,
                        indices,
                    })
                    .await?;
                #[cfg(feature = "test-hooks")]
                if self
                    .hold_input
                    .swap(false, std::sync::atomic::Ordering::Relaxed)
                {
                    tokio::time::sleep(Duration::from_millis(2400)).await;
                }
                // Keep receiving ordered QUIC credits while previous leaves
                // enter the durable CAS and become seedable. Bound the writers
                // to this one window and join before requesting more credits.
                let mut imports = tokio::task::JoinSet::new();
                for (index, chunk, offsets) in home_batch {
                    let bytes = traffic
                        .receive(
                            link,
                            scope.at(Kind::Input, index, seq),
                            Expected::Chunk(chunk),
                        )
                        .await?;
                    hits -= u64::from(chunk.len);
                    let cache = self.cache.clone();
                    let swarm_service = self.swarm.clone();
                    let stage_run = scope.run;
                    let session = swarm.clone();
                    let w = writer.clone();
                    imports.spawn(async move {
                        if cache.put_staged(&chunk, &bytes).await.is_err() {
                            return Ok::<_, anyhow::Error>(false);
                        }
                        swarm_service.publish_chunk(stage_run, chunk);
                        if let Some(session) = session {
                            session.publish(chunk);
                        }
                        tokio::task::spawn_blocking(move || w.write_offsets(&offsets, &bytes))
                            .await??;
                        Ok(true)
                    });
                }
                while let Some(import) = imports.join_next().await {
                    cache_full |= !import??;
                }
                let now = tokio::time::Instant::now();
                last_beat = now;
                if was_primary {
                    remote_idle_since = now;
                    shared_idle_since = now;
                }
                continue;
            }

            if p2p_done && fallback_queue.is_empty() {
                break;
            }

            // Wait for the next P2P event (or check local pressure / link loss).
            tokio::select! {
                biased;
                _ = link.conn.closed() => bail!("home closed during staging"),
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
                event = p2p_rx.recv() => match event {
                    Some(P2pEvent::CacheHit) => {
                        remote_idle_since = tokio::time::Instant::now();
                        shared_idle_since = remote_idle_since;
                        saw_shared_hit = true;
                    }
                    Some(P2pEvent::Seeded { index, source, rtt_us, len }) => {
                        if metered {
                            link.send(Message::Seeded {
                                offer,
                                source,
                                index,
                                rtt_us,
                            })
                            .await?;
                        }
                        hits -= u64::from(len);
                        peer_bytes += u64::from(len);
                        remote_idle_since = tokio::time::Instant::now();
                        shared_idle_since = remote_idle_since;
                    }
                    Some(P2pEvent::Fallback(index, chunk, offsets, reason)) => {
                        attempted_p2p.insert(index);
                        *p2p_failure_counts.entry(reason.name()).or_insert(0) += 1;
                        fallback_queue.push_back((index, chunk, offsets, reason));
                    }
                    Some(P2pEvent::CacheFull) => {
                        cache_full = true;
                    }
                    Some(P2pEvent::IoError(msg)) => {
                        bail!("staging write failed: {msg}");
                    }
                    None => {
                        p2p_done = true;
                    }
                }
            }
        }

        if let Some(handle) = p2p_guard.1.take() {
            let _ = handle.await;
        }
        let staging_beat = self.staging_heartbeat_interval();
        // Single durable end-of-stage CAS sync (journal + blob DB).
        await_staging_step(link, offer, 0, staging_beat, self.cache.sync()).await??;

        // Verify the assembled scene end-to-end (length, whole-file SHA-256,
        // and linked-scene framing magic) before advertising Prepared.
        let verify_writer = writer;
        let expected_sha256 = manifest.sha256;
        let tail = await_staging_step(
            link,
            offer,
            0,
            staging_beat,
            tokio::task::spawn_blocking(
                move || -> Result<[u8; ba_protocol::farm::linked::MAGIC.len()]> {
                    verify_writer.verify_and_tail(logical, expected_sha256)
                },
            ),
        )
        .await???;
        manifest.verify_framing(&tail)?;
        if native.is_some() {
            let staged = std::fs::File::open(&path)?;
            let leaves = manifest.chunks;
            await_staging_step(
                link,
                offer,
                0,
                staging_beat,
                tokio::task::spawn_blocking(move || -> Result<()> {
                    // SAFETY: the private spool has no remaining writers after the
                    // verified stage above and stays open throughout validation.
                    let bytes = unsafe { memmap2::Mmap::map(&staged)? };
                    ensure!(
                        crate::bsg::chunks(&bytes)? == leaves,
                        "invalid BSG1 framing"
                    );
                    Ok(())
                }),
            )
            .await???;
        }
        if crate::wire::metered(link.conn.alpn()) {
            let stats = self.cache.stats().await;
            link.send(Message::Cache {
                offer,
                used: stats.bytes,
                budget: stats.budget,
            })
            .await?;
        }
        if grant.is_some() || peer_bytes > 0 {
            link.send(Message::PeerBytes {
                offer,
                bytes: peer_bytes,
            })
            .await?;
        }
        let mut ext_dirs = if native.is_none() {
            let staged_path = path.to_path_buf();
            let cache_root = self.spool.clone();
            #[cfg(test)]
            let delay = self.ext_install_delay;
            let install = tokio::task::spawn_blocking(move || {
                #[cfg(test)]
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
                crate::ext::strip_and_install_envelope(&staged_path, &cache_root)
            });
            match await_staging_step(link, offer, 0, staging_beat, install).await?? {
                Ok(dirs) => dirs,
                Err(err) => {
                    let detail = format!("worker failed to install offer extensions: {err:#}");
                    tracing::error!("{detail}");
                    eprintln!("[ba-worker] {detail}");
                    let max_bytes = crate::wire::MAX_CONTROL_FRAME.saturating_sub(1024);
                    let bounded = if detail.len() > max_bytes {
                        let mut end = max_bytes;
                        while end > 0 && !detail.is_char_boundary(end) {
                            end -= 1;
                        }
                        &detail[..end]
                    } else {
                        detail.as_str()
                    };
                    let diagnostic =
                        RenderChildDiagnostic::new(None, None, bounded.as_bytes());
                    link.send(Message::FailedDiagnostic {
                        attempt: offer,
                        reason: Reason::Failed,
                        diagnostic,
                    })
                    .await?;
                    return Ok(None);
                }
            }
        } else {
            Vec::new()
        };
        for ext in pre_staged_exts {
            if !ext_dirs.contains(&ext.dir) {
                ext_dirs.push(ext.dir);
            }
        }
        let mut status = self.status.lock().unwrap();
        status.input += traffic.input;
        status.peer_bytes += peer_bytes;
        status.hits += hits;
        Ok(Some(Work {
            scope,
            scene: Arc::new(path),
            sim_slices: Vec::new(),
            home_has_input,
            ext_dirs,
            recipe: manifest.recipe,
            traffic,
            _seed: swarm,
        }))
    }

    /// Stage a lightweight per-lease delta sim-slice (`BASIM001`/`BAFLUID1`
    /// with `blend == 0`) into a fresh private spool file without touching or
    /// re-staging the already-staged base `.blend`.
    async fn stage_sim_slice(
        &self,
        link: &mut Link,
        work: &mut Work,
        attempt: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
        logical_bytes: u64,
    ) -> Result<Option<Arc<tempfile::TempPath>>> {
        let offer = work.scope.offer;
        ensure!(
            (1..=crate::manifest::MAX_DESCRIPTOR as u64).contains(&manifest_len)
                && (1..=MAX_SCENE as u64).contains(&logical_bytes),
            "invalid delta sim slice offer"
        );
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
            logical_bytes,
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

        let scope = Scope {
            run: work.scope.run,
            offer,
            attempt: None,
            ordinal: None,
        };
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
                Expected::Descriptor(manifest_sha256, Some(manifest_len)),
            )
            .await?;
        let manifest = Manifest::decode(&table)?;
        ensure!(
            manifest.len == logical_bytes
                && manifest.recipe == work.recipe
                && manifest.bsg1_ocio().is_none()
                && !manifest.file_leaves(),
            "incompatible delta sim slice manifest"
        );

        let (file, path) = tempfile::Builder::new()
            .prefix("sim-slice-")
            .suffix(".basim")
            .tempfile_in(&self.spool)?
            .into_parts();
        file.set_len(logical_bytes)?;
        let writer = Arc::new(SceneWriter::new(file));

        let mut unique_index = std::collections::HashMap::<crate::manifest::Chunk, usize>::new();
        let mut unique: Vec<(u32, crate::manifest::Chunk, Vec<u64>)> = Vec::new();
        let mut offset_cursor = 0u64;
        for (i, &chunk) in manifest.chunks.iter().enumerate() {
            if let Some(&slot) = unique_index.get(&chunk) {
                unique[slot].2.push(offset_cursor);
            } else {
                let slot = unique.len();
                unique_index.insert(chunk, slot);
                unique.push((i as u32, chunk, vec![offset_cursor]));
            }
            offset_cursor = offset_cursor
                .checked_add(u64::from(chunk.len))
                .context("delta slice offset overflow")?;
        }
        ensure!(offset_cursor == logical_bytes, "delta slice length mismatch");

        let staging_beat = self.staging_heartbeat_interval();
        let stage_started = tokio::time::Instant::now();
        let mut last_beat = stage_started;
        let mut hits = logical_bytes;
        let mut misses: Vec<(u32, crate::manifest::Chunk, Arc<Vec<u64>>)> = Vec::new();
        for (index, chunk, offsets) in unique {
            ensure!(
                link.conn.close_reason().is_none(),
                "home closed during delta slice staging"
            );
            if self.renderer.busy() {
                link.send(Message::Decline {
                    offer,
                    reason: Reason::LocalPriority,
                })
                .await?;
                return Ok(None);
            }
            if let Some((bytes, _)) = self.cache.get_staged(&chunk).await? {
                let offsets = Arc::new(offsets);
                let w = writer.clone();
                tokio::task::spawn_blocking(move || w.write_offsets(&offsets, &bytes)).await??;
            } else {
                misses.push((index, chunk, Arc::new(offsets)));
            }
            if last_beat.elapsed() >= staging_beat {
                link.send(Message::Progress {
                    attempt,
                    stage: 0,
                    ordinal: 0,
                    elapsed_ms: u64::try_from(stage_started.elapsed().as_millis())
                        .unwrap_or(u64::MAX),
                })
                .await?;
                last_beat = tokio::time::Instant::now();
            }
        }

        let mut peer_bytes = 0u64;
        if !work.home_has_input {
            // Remote-seeded delta slice: NEVER request input bytes from Home.
            // Pull misses from shared-volume CAS and/or P2P via the run-scoped
            // self-contained RunToken (no per-slice grants).
            let has_shared = self.cache.has_shared();
            let is_terminal = |r: crate::wire::SeedFailure, s: &crate::swarm::Session| {
                matches!(
                    r,
                    crate::wire::SeedFailure::Verification
                        | crate::wire::SeedFailure::Revoked
                        | crate::wire::SeedFailure::Grant
                        | crate::wire::SeedFailure::Unauthorized
                ) || (r == crate::wire::SeedFailure::NotFound && s.has_producer() && !has_shared)
            };
            let mut slice_swarm = self.swarm.session_for_run(work.scope.run).map(Arc::new);
            let mut remaining: std::collections::VecDeque<_> = misses.into();
            let mut last_reasons =
                std::collections::HashMap::<u32, crate::wire::SeedFailure>::new();
            let mut failure_counts = std::collections::BTreeMap::<&'static str, usize>::new();
            let mut idle_since = tokio::time::Instant::now();
            const REMOTE_SLICE_IDLE: Duration = Duration::from_secs(90);
            const REMOTE_SLICE_POLL: Duration = Duration::from_millis(50);
            while !remaining.is_empty() {
                ensure!(
                    link.conn.close_reason().is_none(),
                    "home closed during remote delta slice staging"
                );
                if self.renderer.busy() {
                    link.send(Message::Decline {
                        offer,
                        reason: Reason::LocalPriority,
                    })
                    .await?;
                    return Ok(None);
                }
                let latest_sig = self.swarm.latest_signature(work.scope.run);
                let stale = match (&slice_swarm, latest_sig) {
                    (None, Some(_)) => true,
                    (Some(s), Some(sig)) => s.signature() != sig,
                    _ => false,
                };
                if stale && let Some(session) = self.swarm.session_for_run(work.scope.run) {
                    slice_swarm = Some(Arc::new(session));
                    last_reasons.clear();
                }
                let mut progressed = false;
                let mut kept = std::collections::VecDeque::with_capacity(remaining.len());
                let mut ready = std::collections::VecDeque::new();
                for (index, chunk, offsets) in remaining.drain(..) {
                    if let Some((bytes, _)) = self.cache.get_staged(&chunk).await? {
                        let w = writer.clone();
                        tokio::task::spawn_blocking(move || w.write_offsets(&offsets, &bytes))
                            .await??;
                        progressed = true;
                        continue;
                    }
                    if let Some(session) = &slice_swarm
                        && !last_reasons
                            .get(&index)
                            .is_some_and(|r| is_terminal(*r, session))
                        && session.can_retry_peer(&chunk) == Some(Duration::ZERO)
                    {
                        ready.push_back((index, chunk, offsets));
                    } else {
                        kept.push_back((index, chunk, offsets));
                    }
                }
                if let Some(session) = &slice_swarm
                    && !ready.is_empty()
                {
                    let mut tasks = tokio::task::JoinSet::new();
                    let ep = self.endpoint.clone();
                    let net = self.net;
                    let mut beat = tokio::time::interval(staging_beat);
                    beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                    beat.tick().await;
                    loop {
                        while tasks.len() < MAX_P2P_IN_FLIGHT
                            && let Some((index, chunk, offsets)) = ready.pop_front()
                        {
                            if session.can_retry_peer(&chunk) != Some(Duration::ZERO) {
                                kept.push_back((index, chunk, offsets));
                                continue;
                            }
                            let session = Arc::clone(session);
                            let ep = ep.clone();
                            tasks.spawn(async move {
                                let fetched = session.fetch(&ep, net, chunk).await;
                                (index, chunk, offsets, fetched)
                            });
                        }
                        if tasks.is_empty() {
                            break;
                        }
                        tokio::select! {
                            biased;
                            _ = link.conn.closed() => bail!("home closed during remote delta slice staging"),
                            _ = beat.tick() => {
                                if last_beat.elapsed() >= staging_beat {
                                    link.send(Message::Progress {
                                        attempt,
                                        stage: 0,
                                        ordinal: 0,
                                        elapsed_ms: u64::try_from(stage_started.elapsed().as_millis())
                                            .unwrap_or(u64::MAX),
                                    })
                                    .await?;
                                    last_beat = tokio::time::Instant::now();
                                }
                            }
                            done = tasks.join_next() => {
                                let Some(joined) = done else { break };
                                let (index, chunk, offsets, fetched) =
                                    joined.context("remote delta slice seed task panicked")?;
                                match fetched {
                                    Ok((bytes, source, rtt_us)) => {
                                        if self.cache.put_staged(&chunk, &bytes).await.is_err() {
                                            self.status.lock().unwrap().reason = Some("cache_full");
                                            link.send(Message::Decline {
                                                offer,
                                                reason: Reason::CacheFull,
                                            })
                                            .await?;
                                            return Ok(None);
                                        }
                                        self.swarm.publish_chunk(work.scope.run, chunk);
                                        let w = writer.clone();
                                        tokio::task::spawn_blocking(move || {
                                            w.write_offsets(&offsets, &bytes)
                                        })
                                        .await??;
                                        link.send(Message::Seeded {
                                            offer,
                                            source,
                                            index,
                                            rtt_us,
                                        })
                                        .await?;
                                        hits -= u64::from(chunk.len);
                                        peer_bytes += u64::from(chunk.len);
                                        last_reasons.remove(&index);
                                        progressed = true;
                                    }
                                    Err(reason) => {
                                        last_reasons.insert(index, reason);
                                        *failure_counts.entry(reason.name()).or_insert(0) += 1;
                                        kept.push_back((index, chunk, offsets));
                                    }
                                }
                            }
                        }
                    }
                }
                remaining = kept;
                if progressed {
                    idle_since = tokio::time::Instant::now();
                } else {
                    let all_terminal = slice_swarm.as_ref().is_some_and(|s| {
                        remote_slice_exhausted(
                            has_shared,
                            remaining.iter().map(|(idx, chunk, _)| {
                                (
                                    last_reasons.get(idx).is_some_and(|r| is_terminal(*r, s)),
                                    s.can_retry_peer(chunk).is_some(),
                                )
                            }),
                        )
                    });
                    if all_terminal || idle_since.elapsed() >= REMOTE_SLICE_IDLE {
                        if slice_swarm.is_some() {
                            for (index, _, _) in &remaining {
                                if let Some(reason) = last_reasons.get(index) {
                                    link.send(Message::SeedFallback {
                                        offer,
                                        index: *index,
                                        reason: *reason,
                                    })
                                    .await?;
                                }
                            }
                        }
                        let reasons = if failure_counts.is_empty() {
                            "none".to_string()
                        } else {
                            failure_counts
                                .iter()
                                .map(|(name, count)| format!("{name}={count}"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        };
                        let peers = slice_swarm.as_ref().map_or_else(
                            || "none".to_string(),
                            |s| s.describe_peers(self.net),
                        );
                        let detail = format!(
                            "remote_seeder_unreachable: remote delta sim-slice chunks unavailable from pinned seeder or shared CAS on worker {} (swarm_grant={}, shared_cas={}, remaining_chunks={}, reasons=[{}], peers=[{}])",
                            self.id(),
                            slice_swarm.is_some(),
                            has_shared,
                            remaining.len(),
                            reasons,
                            peers
                        );
                        send_failed_diagnostic(link, offer, &detail).await?;
                        return Ok(None);
                    }
                    tokio::time::sleep(REMOTE_SLICE_POLL).await;
                }
                if last_beat.elapsed() >= staging_beat {
                    link.send(Message::Progress {
                        attempt,
                        stage: 0,
                        ordinal: 0,
                        elapsed_ms: u64::try_from(stage_started.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                    })
                    .await?;
                    last_beat = tokio::time::Instant::now();
                }
            }
        } else {
            let mut pos = 0usize;
            let mut cache_full = false;
            while pos < misses.len() {
                ensure!(
                    link.conn.close_reason().is_none(),
                    "home closed during delta slice staging"
                );
                if self.renderer.busy() {
                    link.send(Message::Decline {
                        offer,
                        reason: Reason::LocalPriority,
                    })
                    .await?;
                    return Ok(None);
                }
                let end = (pos + crate::transfer::INPUT_WINDOW).min(misses.len());
                let indices: Vec<u32> = misses[pos..end].iter().map(|item| item.0).collect();
                let seq = link
                    .send(Message::Need {
                        offer,
                        kind: Kind::Input,
                        indices,
                    })
                    .await?;
                let mut imports = tokio::task::JoinSet::new();
                for (index, chunk, offsets) in &misses[pos..end] {
                    let bytes = traffic
                        .receive(
                            link,
                            scope.at(Kind::Input, *index, seq),
                            Expected::Chunk(*chunk),
                        )
                        .await?;
                    hits -= u64::from(chunk.len);
                    let cache = self.cache.clone();
                    let c = *chunk;
                    let w = writer.clone();
                    let o = offsets.clone();
                    imports.spawn(async move {
                        if cache.put_staged(&c, &bytes).await.is_err() {
                            return Ok::<_, anyhow::Error>(false);
                        }
                        tokio::task::spawn_blocking(move || w.write_offsets(&o, &bytes)).await??;
                        Ok(true)
                    });
                }
                while let Some(import) = imports.join_next().await {
                    cache_full |= !import??;
                }
                if cache_full {
                    self.status.lock().unwrap().reason = Some("cache_full");
                    link.send(Message::Decline {
                        offer,
                        reason: Reason::CacheFull,
                    })
                    .await?;
                    return Ok(None);
                }
                if last_beat.elapsed() >= staging_beat {
                    link.send(Message::Progress {
                        attempt,
                        stage: 0,
                        ordinal: 0,
                        elapsed_ms: u64::try_from(stage_started.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                    })
                    .await?;
                    last_beat = tokio::time::Instant::now();
                }
                pos = end;
            }
        }

        await_staging_step(link, attempt, 0, staging_beat, self.cache.sync()).await??;
        let expected_sha256 = manifest.sha256;
        let verify_writer = writer;
        let _tail = await_staging_step(
            link,
            attempt,
            0,
            staging_beat,
            tokio::task::spawn_blocking(move || {
                verify_writer.verify_and_tail(logical_bytes, expected_sha256)
            }),
        )
        .await???;

        let mut status = self.status.lock().unwrap();
        status.input += traffic.input;
        status.peer_bytes += peer_bytes;
        status.hits += hits;
        Ok(Some(Arc::new(path)))
    }

    #[allow(clippy::too_many_arguments)]
    async fn stage_remote_input(
        &self,
        link: &mut Link,
        run: Id,
        offer: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
        logical_bytes: u64,
        staging_beat: Duration,
        started: tokio::time::Instant,
    ) -> Result<StagedRemoteInput> {
        let pre_staged_exts = {
            let mut pending = self.pending_offer_exts.lock().await;
            let staged = pending.remove(&offer).unwrap_or_default();
            pending.clear();
            staged
        };
        let mut traffic = Traffic::default();
        let scope = Scope {
            run,
            offer,
            attempt: None,
            ordinal: None,
        };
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
                Expected::Descriptor(manifest_sha256, Some(manifest_len)),
            )
            .await?;
        ensure!(
            crate::sha256(&table) == manifest_sha256,
            "remote run input manifest hash mismatch"
        );
        let manifest = Manifest::decode(&table)?;
        ensure!(
            manifest.len == logical_bytes,
            "remote run input manifest length mismatch"
        );

        let mut unique_index = std::collections::HashMap::<crate::manifest::Chunk, usize>::new();
        let mut unique: Vec<(u32, crate::manifest::Chunk, Vec<u64>)> = Vec::new();
        let mut offset_cursor = 0u64;
        for (i, &chunk) in manifest.chunks.iter().enumerate() {
            if let Some(&slot) = unique_index.get(&chunk) {
                unique[slot].2.push(offset_cursor);
            } else {
                let slot = unique.len();
                unique_index.insert(chunk, slot);
                unique.push((i as u32, chunk, vec![offset_cursor]));
            }
            offset_cursor = offset_cursor
                .checked_add(u64::from(chunk.len))
                .context("manifest offset overflow")?;
        }
        ensure!(offset_cursor == logical_bytes, "manifest length mismatch");

        let (file, path) = tempfile::Builder::new()
            .prefix("remote-run-")
            .suffix(".brrb")
            .tempfile_in(&self.spool)?
            .into_parts();
        file.set_len(logical_bytes)?;
        let writer = Arc::new(SceneWriter::new(file));

        let mut input_bytes_uploaded = 0u64;
        let mut input_cache_hit_bytes = 0u64;
        let mut misses: Vec<(u32, crate::manifest::Chunk, Arc<Vec<u64>>)> = Vec::new();
        let mut last_beat = tokio::time::Instant::now();
        for (index, chunk, offsets) in unique {
            if let Some((bytes, _)) = self.cache.get_staged(&chunk).await? {
                input_cache_hit_bytes += u64::from(chunk.len);
                let w = writer.clone();
                let o = Arc::new(offsets);
                tokio::task::spawn_blocking(move || w.write_offsets(&o, &bytes)).await??;
                if last_beat.elapsed() >= staging_beat {
                    link.send(Message::Progress {
                        attempt: offer,
                        stage: 0,
                        ordinal: 0,
                        elapsed_ms: u64::try_from(started.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                    })
                    .await?;
                    last_beat = tokio::time::Instant::now();
                }
            } else {
                misses.push((index, chunk, Arc::new(offsets)));
            }
        }
        let mut peer_bytes = 0u64;
        let seed_sessions: Vec<Arc<crate::swarm::Session>> = self
            .swarm
            .seed_sessions_for_run(run)
            .into_iter()
            .map(Arc::new)
            .collect();
        if !misses.is_empty() && !seed_sessions.is_empty() {
            let mut pending = Vec::new();
            let mut home_misses = Vec::new();
            for item in misses {
                let chunk = item.1;
                if seed_sessions.iter().any(|s| s.has_leaf(&chunk.blake3)) {
                    pending.push(item);
                } else {
                    home_misses.push(item);
                }
            }
            let mut tasks = tokio::task::JoinSet::new();
            let ep = self.endpoint.clone();
            let net = self.net;
            let mut beat = tokio::time::interval(staging_beat);
            beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            beat.tick().await;
            loop {
                while tasks.len() < MAX_P2P_IN_FLIGHT
                    && let Some((index, chunk, offsets)) = pending.pop()
                {
                    let session = seed_sessions
                        .iter()
                        .find(|s| s.has_leaf(&chunk.blake3) && !s.primary(&chunk))
                        .or_else(|| seed_sessions.iter().find(|s| s.has_leaf(&chunk.blake3)))
                        .cloned()
                        .context("remote run P2P seed session missing chunk leaf")?;
                    let ep = ep.clone();
                    tasks.spawn(async move {
                        let fetched = session.fetch(&ep, net, chunk).await;
                        (index, chunk, offsets, session, fetched)
                    });
                }
                if tasks.is_empty() {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = link.conn.closed() => bail!("home closed during remote run staging"),
                    _ = beat.tick() => {
                        if last_beat.elapsed() >= staging_beat {
                            link.send(Message::Progress {
                                attempt: offer,
                                stage: 0,
                                ordinal: 0,
                                elapsed_ms: u64::try_from(started.elapsed().as_millis())
                                    .unwrap_or(u64::MAX),
                            })
                            .await?;
                            last_beat = tokio::time::Instant::now();
                        }
                    }
                    done = tasks.join_next() => {
                        let Some(joined) = done else { break };
                        let (index, chunk, offsets, session, fetched) =
                            joined.context("remote run seed task panicked")?;
                        match fetched {
                            Ok((bytes, source, rtt_us)) => {
                                self.cache.put_staged(&chunk, &bytes).await?;
                                let w = writer.clone();
                                let o = offsets;
                                tokio::task::spawn_blocking(move || w.write_offsets(&o, &bytes))
                                    .await??;
                                self.swarm.publish_chunk(run, chunk);
                                session.publish(chunk);
                                peer_bytes += u64::from(chunk.len);
                                link.send(Message::Seeded {
                                    offer,
                                    source,
                                    index,
                                    rtt_us,
                                })
                                .await?;
                            }
                            Err(reason) => {
                                link.send(Message::SeedFallback {
                                    offer,
                                    index,
                                    reason,
                                })
                                .await?;
                                home_misses.push((index, chunk, offsets));
                            }
                        }
                    }
                }
            }
            misses = home_misses;
        }
        let mut pos = 0usize;
        while pos < misses.len() {
            ensure!(
                link.conn.close_reason().is_none(),
                "home closed during remote run staging"
            );
            let end = (pos + crate::transfer::INPUT_WINDOW).min(misses.len());
            let indices: Vec<u32> = misses[pos..end].iter().map(|item| item.0).collect();
            let seq = link
                .send(Message::Need {
                    offer,
                    kind: Kind::Input,
                    indices,
                })
                .await?;
            // Keep receiving ordered QUIC credits while previous leaves enter
            // CAS and the spool file. Never emit Message::Progress mid-window
            // so it cannot interleave with Home's Need/DataAck exchange.
            let mut imports = tokio::task::JoinSet::new();
            for (index, chunk, offsets) in &misses[pos..end] {
                let bytes = traffic
                    .receive(
                        link,
                        scope.at(Kind::Input, *index, seq),
                        Expected::Chunk(*chunk),
                    )
                    .await?;
                input_bytes_uploaded += u64::from(chunk.len);
                let cache = self.cache.clone();
                let c = *chunk;
                let w = writer.clone();
                let o = offsets.clone();
                imports.spawn(async move {
                    cache.put_staged(&c, &bytes).await?;
                    tokio::task::spawn_blocking(move || w.write_offsets(&o, &bytes)).await??;
                    Ok::<_, anyhow::Error>(())
                });
            }
            while let Some(import) = imports.join_next().await {
                import??;
            }
            if last_beat.elapsed() >= staging_beat {
                link.send(Message::Progress {
                    attempt: offer,
                    stage: 0,
                    ordinal: 0,
                    elapsed_ms: u64::try_from(started.elapsed().as_millis())
                        .unwrap_or(u64::MAX),
                })
                .await?;
                last_beat = tokio::time::Instant::now();
            }
            pos = end;
        }
        let verify_writer = writer;
        let expected_sha256 = manifest.sha256;
        let expected_len = manifest.len;
        await_staging_step(
            link,
            offer,
            0,
            staging_beat,
            tokio::task::spawn_blocking(move || -> Result<()> {
                let _ = verify_writer.verify_and_tail(expected_len, expected_sha256)?;
                Ok(())
            }),
        )
        .await???;
        await_staging_step(link, offer, 0, staging_beat, self.cache.sync()).await??;
        if peer_bytes > 0 {
            self.status.lock().unwrap().peer_bytes += peer_bytes;
            link.send(Message::PeerBytes {
                offer,
                bytes: peer_bytes,
            })
            .await?;
        }
        link.send(Message::Progress {
            attempt: offer,
            stage: 1,
            ordinal: 0,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
        .await?;
        let staged_path = path.to_path_buf();
        let cache_root = self.spool.clone();
        let (mut ext_dirs, mut ext_bundles) = await_staging_step(
            link,
            offer,
            1,
            staging_beat,
            tokio::task::spawn_blocking(move || {
                crate::ext::strip_and_install_envelope_with_bundles(&staged_path, &cache_root)
            }),
        )
        .await???;
        for staged in pre_staged_exts {
            let StagedExt {
                id,
                blake3,
                dir,
                manifest,
                bundle,
            } = staged;
            if !ext_dirs.contains(&dir) {
                ext_dirs.push(dir.clone());
            }
            let bundle = if let Some(bundle) = bundle {
                bundle
            } else {
                let reassembled = async {
                    let len = usize::try_from(manifest.len)
                        .context("extension length exceeds address space")?;
                    let mut bytes = vec![0u8; len];
                    let mut offset = 0usize;
                    for chunk in &manifest.chunks {
                        let Some((data, _)) = self.cache.get_staged(chunk).await? else {
                            bail!("extension '{id}' chunk missing from cache");
                        };
                        let end = offset
                            .checked_add(data.len())
                            .context("extension chunk offset overflow")?;
                        let slot = bytes
                            .get_mut(offset..end)
                            .context("extension chunk offset out of bounds")?;
                        slot.copy_from_slice(&data);
                        offset = end;
                    }
                    ensure!(offset == len, "extension '{id}' manifest length mismatch");
                    let parsed = crate::ext::parse_bundle(bytes)?;
                    ensure!(
                        parsed.id == id && parsed.blake3 == blake3,
                        "cached extension '{id}' bundle identity mismatch"
                    );
                    Ok::<_, anyhow::Error>(Arc::new(parsed))
                }
                .await;
                match reassembled {
                    Ok(bundle) => bundle,
                    Err(_) => {
                        let packed = await_staging_step(
                            link,
                            offer,
                            1,
                            staging_beat,
                            tokio::task::spawn_blocking(move || {
                                crate::ext::pack_binary_dir(
                                    &dir,
                                    &crate::ext::host_target_triple(),
                                    true,
                                )
                            }),
                        )
                        .await???;
                        Arc::new(packed)
                    }
                }
            };
            if !ext_bundles
                .iter()
                .any(|b| b.id == bundle.id && b.blake3 == bundle.blake3)
            {
                ext_bundles.push(bundle);
            }
        }
        Ok(StagedRemoteInput {
            path,
            ext_dirs,
            ext_bundles,
            input_bytes_uploaded,
            input_cache_hit_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn build_remote_result(
        &self,
        link: &Link,
        offer: Id,
        mut out: RemoteRunChildOutput,
        staged: &StagedRemoteInput,
        spec: &RemoteRunSpec,
        staging_beat: Duration,
        started: tokio::time::Instant,
    ) -> std::result::Result<RemoteRunResult, ba_protocol::farm::remote_run::RemoteRunErr> {
        let stdout_for_err = out.stdout.clone();
        let built: Result<RemoteRunResult> = async {
            struct RemoveOnDrop(Option<std::path::PathBuf>);
            impl Drop for RemoveOnDrop {
                fn drop(&mut self) {
                    if let Some(path) = self.0.take() {
                        let _ = std::fs::remove_file(path);
                    }
                }
            }
            let mut sealed_guard = RemoveOnDrop(Some(out.sealed_scene_path.clone()));
            let raw_scene_len = usize::try_from(out.meta.raw_scene_len)
                .context("raw sealed scene length exceeds address space")?;
            if !staged.ext_bundles.is_empty() {
                let path = out.sealed_scene_path.clone();
                let bundles = staged.ext_bundles.clone();
                await_staging_step(
                    link,
                    offer,
                    4,
                    staging_beat,
                    tokio::task::spawn_blocking(move || {
                        crate::ext::append_envelope_to_file(&path, &bundles)
                    }),
                )
                .await???;
                out.meta.has_ext_envelope = true;
            }
            let recipe = Recipe {
                product: Product::Sequence,
                device: self.cohort.device,
                width: out.meta.width.max(1),
                height: out.meta.height.max(1),
                percentage: out.meta.percentage.max(1),
                samples: out.meta.samples.max(1),
            };
            let indexing = ba_protocol::farm::remote_run::RemoteRunStage::IndexingCas;
            self.status.lock().unwrap().state = indexing.worker_state();
            link.send(Message::Progress {
                attempt: offer,
                stage: indexing.code(),
                ordinal: 0,
                elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            })
            .await?;
            let sealed_path = out.sealed_scene_path.clone();
            let mmap = await_staging_step(
                link,
                offer,
                5,
                staging_beat,
                tokio::task::spawn_blocking(move || -> Result<Arc<memmap2::Mmap>> {
                    let file = std::fs::File::open(&sealed_path)?;
                    // SAFETY: the sealed scene is immutable until after indexing.
                    Ok(Arc::new(unsafe { memmap2::Mmap::map(&file)? }))
                }),
            )
            .await???;
            let sim_index = {
                let raw_prefix = mmap
                    .get(..raw_scene_len)
                    .context("raw sealed scene prefix out of bounds")?;
                crate::slices::Index::parse(raw_prefix)?
            };
            let mut seen = HashSet::new();
            let mut new_chunks = Vec::new();
            let mut local_before = std::collections::HashMap::<crate::manifest::Chunk, bool>::new();
            let mut cas_new_bytes = 0u64;
            let mut cas_reused_bytes = 0u64;
            let mut cas_beat = tokio::time::Instant::now();
            let mut source_chunks: Vec<(std::ops::Range<usize>, crate::manifest::Chunk)> =
                Vec::new();
            let mut tail_chunks: Vec<crate::manifest::Chunk> = Vec::new();
            let mut is_linked = false;
            let mut sim_slices = None;

            if let Some(index) = sim_index.as_ref() {
                struct MmapPrefix(Arc<memmap2::Mmap>, usize);
                impl AsRef<[u8]> for MmapPrefix {
                    fn as_ref(&self) -> &[u8] {
                        &self.0[..self.1]
                    }
                }
                let raw_prefix = mmap
                    .get(..raw_scene_len)
                    .context("raw sealed scene prefix out of bounds")?;
                let raw_manifest = Manifest::from_bytes(raw_prefix, recipe)?;
                let raw_desc = raw_manifest.encode()?;
                is_linked = raw_manifest.file_leaves() && staged.ext_bundles.is_empty();
                let raw_source = Arc::new(crate::broker::Bundle {
                    view: None,
                    ext_tail: None,
                    scene: crate::broker::SceneBacking::Local(Arc::new(MmapPrefix(
                        mmap.clone(),
                        raw_scene_len,
                    ))),
                    manifest: raw_manifest,
                    digest: crate::sha256(&raw_desc),
                    descriptor: raw_desc,
                });
                if !staged.ext_bundles.is_empty() {
                    let tail =
                        crate::ext::ExtTail::build(raw_scene_len as u64, &staged.ext_bundles)?;
                    ensure!(
                        raw_scene_len.checked_add(tail.total_len as usize) == Some(mmap.len()),
                        "BAEXTE01 envelope length disagrees with sealed scene"
                    );
                    tail_chunks = tail.chunks.clone();
                }
                let base_bundle = index
                    .project_base(&raw_source)?
                    .with_extensions(&staged.ext_bundles)?;
                if let Some(view) = &base_bundle.view {
                    source_chunks.extend(view.source_chunks(&base_bundle.manifest));
                }
                for (idx, chunk) in base_bundle.manifest.chunks.iter().enumerate() {
                    ensure!(
                        link.conn.close_reason().is_none(),
                        "home closed during remote run base packing"
                    );
                    if seen.contains(chunk) {
                        continue;
                    }
                    let data = base_bundle.leaf(Kind::Input, idx as u32)?;
                    stage_remote_chunk(
                        &self.cache,
                        chunk,
                        data,
                        &mut seen,
                        &mut local_before,
                        &mut new_chunks,
                    )
                    .await?;
                }
                let base_descriptor = base_bundle.descriptor.clone();
                let base_manifest_sha256 = base_bundle.digest;
                let base_logical_bytes = base_bundle.manifest.len;
                drop(base_bundle);

                let avail_frames = index.available_frames();
                let mut frame_slices = Vec::with_capacity(avail_frames.len());
                for frame in avail_frames {
                    let delta = index.project_delta(
                        &raw_source,
                        &[Unit {
                            ordinal: 0,
                            frame,
                            recipe_index: 0,
                        }],
                    )?;
                    if let Some(view) = &delta.view {
                        source_chunks.extend(view.source_chunks(&delta.manifest));
                    }
                    for (idx, chunk) in delta.manifest.chunks.iter().enumerate() {
                        ensure!(
                            link.conn.close_reason().is_none(),
                            "home closed during remote run delta packing"
                        );
                        if seen.contains(chunk) {
                            continue;
                        }
                        let data = delta.leaf(Kind::Input, idx as u32)?;
                        stage_remote_chunk(
                            &self.cache,
                            chunk,
                            data,
                            &mut seen,
                            &mut local_before,
                            &mut new_chunks,
                        )
                        .await?;
                    }
                    frame_slices.push(ba_protocol::farm::remote_run::RemoteFrameSlice {
                        frame,
                        manifest_descriptor: delta.descriptor.clone(),
                        manifest_sha256: delta.digest,
                        logical_bytes: delta.manifest.len,
                        sample_bytes: delta.view.as_ref().map_or(0, |v| v.sample_bytes),
                    });
                    drop(delta);
                    if cas_beat.elapsed() >= staging_beat {
                        link.send(Message::Progress {
                            attempt: offer,
                            stage: 5,
                            ordinal: 0,
                            elapsed_ms: u64::try_from(started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                        })
                        .await?;
                        cas_beat = tokio::time::Instant::now();
                    }
                }
                if !frame_slices.is_empty() {
                    sim_slices = Some(ba_protocol::farm::remote_run::RemoteSimSlices {
                        base_manifest_descriptor: base_descriptor,
                        base_manifest_sha256,
                        base_logical_bytes,
                        frames: frame_slices,
                    });
                }
                drop(raw_source);
            }

            let manifest = if sim_index.is_some() {
                let mmap_for_build = mmap.clone();
                let aligned = await_staging_step(
                    link,
                    offer,
                    5,
                    staging_beat,
                    tokio::task::spawn_blocking(move || {
                        build_aligned_remote_manifest(
                            &mmap_for_build[..],
                            raw_scene_len,
                            source_chunks,
                            &tail_chunks,
                            recipe,
                            is_linked,
                        )
                    }),
                )
                .await??;
                if let Some(manifest) = aligned {
                    manifest
                } else {
                    let mmap_for_build = mmap.clone();
                    await_staging_step(
                        link,
                        offer,
                        5,
                        staging_beat,
                        tokio::task::spawn_blocking(move || {
                            Manifest::from_bytes(&mmap_for_build[..], recipe)
                        }),
                    )
                    .await???
                }
            } else {
                let mmap_for_build = mmap.clone();
                await_staging_step(
                    link,
                    offer,
                    5,
                    staging_beat,
                    tokio::task::spawn_blocking(move || {
                        Manifest::from_bytes(&mmap_for_build[..], recipe)
                    }),
                )
                .await???
            };

            let mut accounted = HashSet::new();
            for (idx, chunk) in manifest.chunks.iter().enumerate() {
                ensure!(
                    link.conn.close_reason().is_none(),
                    "home closed during remote run packing"
                );
                if !accounted.insert(*chunk) {
                    continue;
                }
                if !seen.contains(chunk) {
                    let data = manifest.validated_chunk(idx as u32, &mmap)?;
                    stage_remote_chunk(
                        &self.cache,
                        chunk,
                        data,
                        &mut seen,
                        &mut local_before,
                        &mut new_chunks,
                    )
                    .await?;
                }
                let was_local = local_before
                    .get(chunk)
                    .copied()
                    .context("missing remote chunk locality")?;
                if was_local {
                    cas_reused_bytes += u64::from(chunk.len);
                } else {
                    cas_new_bytes += u64::from(chunk.len);
                }
                if cas_beat.elapsed() >= staging_beat {
                    link.send(Message::Progress {
                        attempt: offer,
                        stage: 5,
                        ordinal: 0,
                        elapsed_ms: u64::try_from(started.elapsed().as_millis())
                            .unwrap_or(u64::MAX),
                    })
                    .await?;
                    cas_beat = tokio::time::Instant::now();
                }
            }

            drop(mmap);
            if let Some(path) = sealed_guard.0.take() {
                let _ = std::fs::remove_file(path);
            }
            await_staging_step(link, offer, 5, staging_beat, self.cache.sync()).await??;
            self.swarm.set_pinned_remote(&spec.session_id, &new_chunks);
            let old = {
                let mut guard = self.pinned_remote.lock().await;
                guard.insert(spec.session_id.clone(), new_chunks)
            };
            if let Some(old) = old {
                for chunk in old {
                    self.cache.unpin(&chunk).await?;
                }
            }
            let descriptor = manifest.encode()?;
            let manifest_sha256 = crate::sha256(&descriptor);
            let pin = RemoteScenePin {
                manifest_descriptor: descriptor,
                manifest_sha256,
                logical_bytes: manifest.len,
                seeder_id: *self.endpoint.id().as_bytes(),
                shared_volume: self.cache.has_shared(),
                volume_id: spec.volume_id.clone(),
                provider: spec.provider.clone(),
                preset: spec.preset.clone(),
                meta: out.meta,
                input_bytes_uploaded: staged.input_bytes_uploaded,
                input_cache_hit_bytes: staged.input_cache_hit_bytes,
                cas_new_bytes,
                cas_reused_bytes,
                sim_slices,
            };
            Ok(RemoteRunResult::Ok(Box::new(RemoteRunOk {
                pin,
                stdout: out.stdout,
                artifact_hash: out.artifact_hash,
                cache_hit: out.cache_hit,
                compile_ms: out.compile_ms,
                exec_ms: out.exec_ms,
                pack_ms: out.pack_ms,
                qa_summary: out.qa_summary,
            })))
        }
        .await;
        built.map_err(|err| ba_protocol::farm::remote_run::RemoteRunErr {
            error_code: "REMOTE_RUN_FAILED".to_owned(),
            message: format!("{err:#}"),
            hint: "Inspect the worker logs and retry the remote run.".to_owned(),
            stdout: stdout_for_err,
        })
    }

    async fn send_remote_result(
        &self,
        link: &mut Link,
        run: Id,
        offer: Id,
        result: RemoteRunResult,
    ) -> Result<()> {
        let result_bytes = result
            .encode_le()
            .map_err(anyhow::Error::msg)
            .context("encoding BRRR0001 result")?;
        let dummy = Recipe {
            product: Product::Sequence,
            device: self.cohort.device,
            width: 64,
            height: 64,
            percentage: 100,
            samples: 1,
        };
        let table = Manifest::from_output_bytes(&result_bytes, dummy)?;
        let table_desc = table.encode()?;
        link.send(Message::RemoteRunDone {
            offer,
            len: result_bytes.len() as u64,
            sha256: table.sha256,
            chunk_table_root: crate::sha256(&table_desc),
        })
        .await?;
        let scope = Scope {
            run,
            offer,
            attempt: Some(offer),
            ordinal: Some(0),
        };
        let mut traffic = Traffic::default();
        loop {
            let (seq, msg) = link.recv().await?;
            match msg {
                Message::Receive {
                    attempt,
                    ordinal,
                    kind,
                    indices,
                } if attempt == offer && ordinal == 0 => match kind {
                    Kind::Table => {
                        ensure!(indices == [0], "unsolicited remote result table request");
                        traffic
                            .send_window(
                                link,
                                scope,
                                Kind::Table,
                                seq,
                                &indices,
                                |_| Ok((table_desc.as_slice(), None)),
                            )
                            .await?;
                    }
                    Kind::Output => {
                        ensure!(
                            (1..=crate::transfer::INPUT_WINDOW).contains(&indices.len())
                                && indices
                                    .iter()
                                    .all(|i| (*i as usize) < table.chunks.len()),
                            "invalid remote result output request"
                        );
                        traffic
                            .send_window(
                                link,
                                scope,
                                Kind::Output,
                                seq,
                                &indices,
                                |index| {
                                    let data = table.chunk(index, &result_bytes)?;
                                    Ok((data, None))
                                },
                            )
                            .await?;
                    }
                    _ => bail!("unsolicited remote result request"),
                },
                Message::Release { offer: o } if o == offer => break,
                Message::Cancel { run: r, .. } if r == run => {
                    stopped(link, offer).await?;
                    break;
                }
                other => bail!("unexpected message after remote run: {other:?}"),
            }
        }
        Ok(())
    }

    async fn handle_remote_run(
        &self,
        link: &mut Link,
        run: Id,
        offer: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
        logical_bytes: u64,
    ) -> Result<()> {
        ensure!(
            link.conn.alpn() == crate::wire::METERED_ALPN,
            "RemoteRun requires METERED_ALPN"
        );
        self.status.lock().unwrap().refusal = None;
        if self.renderer.busy() {
            link.send(Message::Decline {
                offer,
                reason: Reason::LocalPriority,
            })
            .await?;
            expect_release(link, offer).await?;
            return Ok(());
        }
        self.status.lock().unwrap().state = "staging";
        let staging_beat = self.staging_heartbeat_interval();
        let started = tokio::time::Instant::now();
        let staged = match self
            .stage_remote_input(
                link,
                run,
                offer,
                manifest_sha256,
                manifest_len,
                logical_bytes,
                staging_beat,
                started,
            )
            .await
        {
            Ok(staged) => staged,
            Err(err) => {
                if link.conn.close_reason().is_some() {
                    return Err(err);
                }
                let detail = format!("remote run staging failed: {err:#}");
                send_failed_diagnostic(link, offer, &detail).await?;
                return Ok(());
            }
        };
        let spec = match ba_protocol::farm::remote_run::read_input_bundle_spec(&staged.path) {
            Ok(spec) => spec,
            Err(err) => {
                let detail = format!("invalid remote run bundle spec: {err}");
                send_failed_diagnostic(link, offer, &detail).await?;
                return Ok(());
            }
        };
        self.status.lock().unwrap().state = "rendering";
        let (prog_tx, mut prog_rx) =
            tokio::sync::mpsc::unbounded_channel::<(u8, u64)>();
        let stop = CancellationToken::new();
        let mut run_fut = Box::pin(self.renderer.run_remote(
            staged.path.to_path_buf(),
            staged.ext_dirs.clone(),
            prog_tx,
            stop.clone(),
        ));
        let mut current_stage =
            ba_protocol::farm::remote_run::RemoteRunStage::Unpacking.code();
        let mut last_elapsed = 0u64;
        let mut beat = tokio::time::interval(staging_beat);
        beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        beat.tick().await;
        let mut prog_closed = false;
        enum RunEv {
            Done(
                std::result::Result<
                    RemoteRunChildOutput,
                    ba_protocol::farm::remote_run::RemoteRunErr,
                >,
            ),
            Prog(Option<(u8, u64)>),
            Beat,
            Msg(Message),
        }
        let run_out = loop {
            ensure!(
                link.conn.close_reason().is_none(),
                "home closed during remote run"
            );
            let ev = tokio::select! {
                biased;
                res = &mut run_fut => RunEv::Done(res),
                p = prog_rx.recv(), if !prog_closed => RunEv::Prog(p),
                _ = beat.tick() => RunEv::Beat,
                msg = link.recv() => RunEv::Msg(msg?.1),
            };
            match ev {
                RunEv::Done(res) => break res,
                RunEv::Prog(Some((stage, elapsed))) => {
                    last_elapsed = elapsed;
                    if stage != current_stage {
                        current_stage = stage;
                        if let Some(st) =
                            ba_protocol::farm::remote_run::RemoteRunStage::from_code(stage)
                        {
                            self.status.lock().unwrap().state = st.worker_state();
                        }
                        link.send(Message::Progress {
                            attempt: offer,
                            stage: current_stage,
                            ordinal: 0,
                            elapsed_ms: last_elapsed,
                        })
                        .await?;
                    }
                }
                RunEv::Prog(None) => {
                    prog_closed = true;
                }
                RunEv::Beat => {
                    last_elapsed = last_elapsed.max(
                        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    );
                    link.send(Message::Progress {
                        attempt: offer,
                        stage: current_stage,
                        ordinal: 0,
                        elapsed_ms: last_elapsed,
                    })
                    .await?;
                }
                RunEv::Msg(Message::Cancel { run: r, .. }) if r == run => {
                    stop.cancel();
                    stopped(link, offer).await?;
                    return Ok(());
                }
                RunEv::Msg(other) => {
                    bail!("unexpected message during remote run: {other:?}");
                }
            }
        };
        let _ = std::fs::remove_file(&staged.path);
        let result = match run_out {
            Err(err) => RemoteRunResult::Err(err),
            Ok(out) => match self
                .build_remote_result(link, offer, out, &staged, &spec, staging_beat, started)
                .await
            {
                Ok(result) => result,
                Err(err) => RemoteRunResult::Err(err),
            },
        };
        if crate::wire::metered(link.conn.alpn()) {
            let stats = self.cache.stats().await;
            link.send(Message::Cache {
                offer,
                used: stats.bytes,
                budget: stats.budget,
            })
            .await?;
        }
        self.send_remote_result(link, run, offer, result).await?;
        Ok(())
    }

    async fn handle_pull_scene(
        &self,
        link: &mut Link,
        run: Id,
        offer: Id,
        manifest_sha256: Hash,
        manifest_len: u64,
    ) -> Result<()> {
        ensure!(
            link.conn.alpn() == crate::wire::METERED_ALPN,
            "PullScene requires METERED_ALPN"
        );
        self.status.lock().unwrap().state = "staging";
        let mut traffic = Traffic::default();
        let scope = Scope {
            run,
            offer,
            attempt: None,
            ordinal: None,
        };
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
                Expected::Descriptor(manifest_sha256, Some(manifest_len)),
            )
            .await?;
        ensure!(
            crate::sha256(&table) == manifest_sha256,
            "pull scene manifest hash mismatch"
        );
        let manifest = Manifest::decode(&table)?;
        link.send(Message::Prepared {
            offer,
            manifest_sha256,
            observed_profile: self.cohort.profile,
        })
        .await?;
        let result_scope = Scope {
            run,
            offer,
            attempt: Some(offer),
            ordinal: Some(0),
        };
        loop {
            let (seq, msg) = link.recv().await?;
            match msg {
                Message::Receive {
                    attempt,
                    ordinal,
                    kind: Kind::Output,
                    indices,
                } if attempt == offer && ordinal == 0 => {
                    ensure!(
                        (1..=crate::transfer::INPUT_WINDOW).contains(&indices.len())
                            && indices
                                .iter()
                                .all(|i| (*i as usize) < manifest.chunks.len()),
                        "invalid pull scene chunk request"
                    );
                    let mut payloads = std::collections::HashMap::new();
                    for &index in &indices {
                        match self.cache.get_staged(&manifest.chunks[index as usize]).await {
                            Ok(Some((bytes, _))) => {
                                payloads.insert(index, bytes);
                            }
                            _ => {
                                send_failed_diagnostic(
                                    link,
                                    offer,
                                    "pull scene chunk missing from worker CAS",
                                )
                                .await?;
                                return Ok(());
                            }
                        }
                    }
                    traffic
                        .send_window(
                            link,
                            result_scope,
                            Kind::Output,
                            seq,
                            &indices,
                            |index| {
                                let data = payloads
                                    .get(&index)
                                    .context("missing pull scene chunk")?
                                    .as_slice();
                                Ok((data, None))
                            },
                        )
                        .await?;
                }
                Message::Release { offer: o } if o == offer => break,
                Message::Cancel { run: r, .. } if r == run => {
                    stopped(link, offer).await?;
                    break;
                }
                other => bail!("unexpected message during pull scene: {other:?}"),
            }
        }
        Ok(())
    }

    async fn leases(&self, link: &mut Link, work: &mut Work) -> Result<LeasesOutcome> {
        if crate::wire::metered(link.conn.alpn()) {
            return self.leases_pipelined(link, work).await;
        }
        let mut had_lease = false;
        loop {
            let idle_wait = if had_lease {
                Duration::from_secs(30)
            } else {
                Duration::from_secs(600)
            };
            let idle_deadline = tokio::time::Instant::now() + idle_wait;
            let mut pressure = tokio::time::interval(Duration::from_millis(250));
            pressure.tick().await;
            let mut retired_for_pressure = false;
            let msg = loop {
                tokio::select! {
                    biased;
                    _ = sleep_until(idle_deadline) => {
                        self.renderer.retire().await;
                        bail!("idle offer deadline exceeded");
                    }
                    _ = pressure.tick() => {
                        if self.is_revoked_local() {
                            self.renderer.retire().await;
                            bail!("revoked during idle offer wait");
                        }
                        if self.renderer.busy() && !retired_for_pressure {
                            // Release the warm child and GPU residency immediately
                            // without dropping the QUIC link (dropping sends
                            // CONNECTION_CLOSE(0, "end"), which Home records as
                            // `worker_offline` instead of `local_priority`). Any
                            // arriving Lease yields cleanly with `LocalPriority`.
                            self.renderer.retire().await;
                            retired_for_pressure = true;
                        }
                    }
                    m = link.recv() => break m?.1,
                }
            };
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
                        return Ok(LeasesOutcome::clean_release(
                            had_lease && !retired_for_pressure,
                        ));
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
                    && (self.renderer.bsg1().is_none() || (!had_lease && units.len() == 1))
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
                            let rem: Vec<(Id, Unit)> =
                                units[idx + 1..].iter().map(|&u| (attempt, u)).collect();
                            return self.finish_heal(link, work, &rem).await;
                        }
                    }
                    ComputeOutcome::RenderedOffline(png) => {
                        let ms = start.elapsed().as_millis() as u64;
                        self.enqueue_outbox(work, attempt, unit, &png, ms)?;
                        let rem: Vec<(Id, Unit)> =
                            units[idx + 1..].iter().map(|&u| (attempt, u)).collect();
                        return self.finish_heal(link, work, &rem).await;
                    }
                    ComputeOutcome::YieldedOrFailed => {
                        self.renderer.retire().await;
                        expect_release(link, offer).await?;
                        return Ok(LeasesOutcome::Released);
                    }
                }
            }
            had_lease = true;
            self.status.lock().unwrap().leased.clear();
            if (self.upgrading)() {
                return Ok(LeasesOutcome::Released);
            }
        }
    }

    /// Overlapped async frame upload (max 1 pending upload + max 1 ready frame)
    /// + bounded 1-deep lease prefetch loop for `METERED_ALPN`.
    ///
    /// Every upload carries an absolute, non-renewable completion deadline and a
    /// non-renewable step deadline so a stalled or malicious Home can never pin
    /// channel permits, buffers, or warm render children. Unclean disconnects
    /// spill uncommitted uploads to the local verified outbox and carry any
    /// 1-deep prefetched lease into `heal_offline`.
    async fn leases_pipelined(&self, link: &mut Link, work: &mut Work) -> Result<LeasesOutcome> {
        let ttl = Duration::from_millis(u64::from(LEASE_MS) - 1000);
        let mut prefetched: Option<PrefetchedLease> = None;
        let mut pending_upload: Option<PendingUpload> = None;
        let mut ready_to_submit: Option<RenderedFrame> = None;
        let mut had_lease = false;
        let mut pending_slice_attempt: Option<Id> = None;

        let (work_run, work_offer) = (work.scope.run, work.scope.offer);
        let validate_lease = move |run: Id, offer: Id, units: &[Unit]| -> Result<()> {
            ensure!(
                run == work_run
                    && offer == work_offer
                    && (1..=64).contains(&units.len())
                    && units
                        .iter()
                        .all(|u| u.recipe_index == 0 && u.frame.unsigned_abs() <= 1_048_574)
                    && units
                        .windows(2)
                        .all(|pair| pair[0].ordinal.checked_add(1) == Some(pair[1].ordinal)),
                "invalid lease"
            );
            Ok(())
        };

        macro_rules! save_pending_to_outbox {
            () => {{
                if let Some(u) = pending_upload.take() {
                    let _ = self.enqueue_outbox(work, u.attempt, u.unit, &u.png, u.ms);
                }
                if let Some(f) = ready_to_submit.take() {
                    let _ = self.enqueue_outbox(work, f.attempt, f.unit, &f.png, f.ms);
                }
            }};
        }

        macro_rules! try_start_ready {
            () => {{
                if pending_upload.is_none()
                    && let Some(frame) = ready_to_submit.take()
                {
                    pending_upload = Some(PendingUpload::spawn_prepare(
                        work,
                        self.cohort.profile,
                        frame.attempt,
                        frame.unit,
                        frame.png,
                        frame.ms,
                    )?);
                }
            }};
        }

        loop {
            try_start_ready!();

            // Acquire the next lease (either already prefetched in memory or from link).
            let (attempt, units, mut deadline) = if let Some(p) = prefetched.take() {
                let was_busy = self.renderer.busy();
                if (self.upgrading)() || was_busy {
                    if was_busy {
                        self.renderer.retire().await;
                    }
                    let max_wait = was_busy.then_some(Duration::from_secs(5));
                    match self
                        .drain_uploads(
                            link,
                            work,
                            &mut pending_upload,
                            &mut ready_to_submit,
                            &mut prefetched,
                            max_wait,
                        )
                        .await?
                    {
                        DrainResult::Done => {
                            self.renderer.retire().await;
                            link.send(Message::Yield {
                                attempt: p.attempt,
                                reason: Reason::LocalPriority,
                            })
                            .await?;
                            expect_release(link, work_offer).await?;
                            return Ok(LeasesOutcome::Released);
                        }
                        DrainResult::LocalTimedOut => {
                            self.renderer.retire().await;
                            drop(pending_upload.take());
                            drop(ready_to_submit.take());
                            bail!("home stalled upload during local priority");
                        }
                        DrainResult::Disconnected => {
                            save_pending_to_outbox!();
                            let rem = collect_remaining(None, Some(p));
                            return self.finish_heal(link, work, &rem).await;
                        }
                    }
                }
                (p.attempt, p.units, p.deadline)
            } else {
                // Wait for next Lease / Release while servicing any trailing
                // upload. Enforce an absolute, non-renewable idle deadline AND
                // local-priority polling even when no upload is pending so a
                // malicious Home can never pin an idle warm render child.
                let mut idle_deadline: Option<tokio::time::Instant> = None;
                let mut idle_pressure = tokio::time::interval(Duration::from_millis(250));
                idle_pressure.tick().await;
                let mut retired_for_pressure = false;
                loop {
                    try_start_ready!();
                    if let Some(upload) = pending_upload.as_mut() {
                        upload.check_stream_errors()?;
                        idle_deadline = None;
                    } else if idle_deadline.is_none() {
                        let wait = if had_lease {
                            Duration::from_secs(30)
                        } else {
                            Duration::from_secs(600)
                        };
                        idle_deadline = Some(tokio::time::Instant::now() + wait);
                    }
                    let upload_preparing = pending_upload
                        .as_ref()
                        .is_some_and(PendingUpload::is_preparing);
                    let wait_deadline = pending_upload
                        .as_ref()
                        .map(PendingUpload::effective_deadline)
                        .or(idle_deadline)
                        .unwrap();
                    let wait_res = tokio::select! {
                        biased;
                        _ = sleep_until(wait_deadline) => {
                            self.renderer.retire().await;
                            bail!("deadline exceeded while awaiting next lease");
                        }
                        _ = idle_pressure.tick(), if pending_upload.is_none() => {
                            if self.is_revoked_local() {
                                self.renderer.retire().await;
                                bail!("revoked during idle offer wait");
                            }
                            if self.renderer.busy() && !retired_for_pressure {
                                // Release the warm child and GPU residency immediately
                                // without tearing down the QUIC link as `worker_offline`;
                                // an arriving Lease yields cleanly with `LocalPriority`.
                                self.renderer.retire().await;
                                retired_for_pressure = true;
                            }
                            continue;
                        }
                        prep_res = async {
                            pending_upload.as_mut().unwrap().wait_prepare().await
                        }, if upload_preparing => {
                            let res = match prep_res {
                                Ok(prepared) => pending_upload
                                    .as_mut()
                                    .unwrap()
                                    .send_prepared(link, prepared)
                                    .await,
                                Err(err) => Err(err),
                            };
                            if let Err(err) = res {
                                if is_revoked(&link.conn) {
                                    drop(pending_upload.take());
                                    drop(ready_to_submit.take());
                                    self.outbox.clear_all();
                                    self.swarm.clear_mesh_grant(None);
                                    self.sync_outbox_count();
                                    return Err(err);
                                }
                                if link.conn.close_reason().is_none() {
                                    return Err(err);
                                }
                                save_pending_to_outbox!();
                                let rem = collect_remaining(None, prefetched.take());
                                return self.finish_heal(link, work, &rem).await;
                            }
                            continue;
                        }
                        msg = link.recv() => msg,
                    };
                    match wait_res {
                        Ok((
                            seq,
                            Message::Receive {
                                attempt: a,
                                ordinal,
                                kind,
                                indices,
                            },
                        )) => {
                            let upload = pending_upload
                                .as_mut()
                                .context("unsolicited receive without pending upload")?;
                            ensure!(
                                a == upload.attempt && ordinal == upload.unit.ordinal,
                                "wrong upload credit"
                            );
                            upload.handle_receive(link, work, seq, kind, &indices)?;
                        }
                        Ok((
                            _,
                            Message::DataAck {
                                transfer,
                                hash,
                                status,
                            },
                        )) => {
                            let upload = pending_upload.as_mut().context("unsolicited data ack")?;
                            upload.handle_data_ack(transfer, hash, status)?;
                        }
                        Ok((
                            _,
                            Message::Committed {
                                attempt: a,
                                ordinal,
                                sha256,
                            },
                        )) => {
                            let upload = pending_upload.as_mut().context("unsolicited commit")?;
                            upload.handle_committed(a, ordinal, sha256)?;
                            pending_upload = None;
                        }
                        Ok((_, Message::Renew { .. })) => continue,
                        Ok((
                            _,
                            Message::SimSlice {
                                offer,
                                attempt,
                                manifest_sha256,
                                manifest_len,
                                logical_bytes,
                            },
                        )) if offer == work_offer => {
                            if pending_upload.is_some() || ready_to_submit.is_some() {
                                match self
                                    .drain_uploads(
                                        link,
                                        work,
                                        &mut pending_upload,
                                        &mut ready_to_submit,
                                        &mut prefetched,
                                        None,
                                    )
                                    .await?
                                {
                                    DrainResult::Done => {}
                                    DrainResult::LocalTimedOut => {
                                        bail!("upload timed out before delta sim slice")
                                    }
                                    DrainResult::Disconnected => {
                                        save_pending_to_outbox!();
                                        let rem = collect_remaining(None, prefetched.take());
                                        return self.finish_heal(link, work, &rem).await;
                                    }
                                }
                            }
                            let staged = self
                                .stage_sim_slice(
                                    link,
                                    work,
                                    attempt,
                                    manifest_sha256,
                                    manifest_len,
                                    logical_bytes,
                                )
                                .await?;
                            let Some(slice_path) = staged else {
                                expect_release(link, work_offer).await?;
                                return Ok(LeasesOutcome::Released);
                            };
                            if pending_slice_attempt != Some(attempt) {
                                work.sim_slices.clear();
                                pending_slice_attempt = Some(attempt);
                            }
                            work.sim_slices.push(slice_path.clone());
                            if work.sim_slices.len() == 1 {
                                self.renderer.set_offer_sim_slice(Some(slice_path));
                            }
                            link.send(Message::SimSlicePrepared {
                                offer: work_offer,
                                attempt,
                                manifest_sha256,
                            })
                            .await?;
                            continue;
                        }
                        Ok((
                            _,
                            Message::Lease {
                                run,
                                offer,
                                lane: 0,
                                attempt,
                                units,
                                ttl_ms: LEASE_MS,
                            },
                        )) => {
                            validate_lease(run, offer, &units)?;
                            if (self.upgrading)() {
                                prefetched = Some(PrefetchedLease {
                                    attempt,
                                    units,
                                    deadline: tokio::time::Instant::now() + ttl,
                                });
                                break (attempt, Vec::new(), tokio::time::Instant::now() + ttl);
                            }
                            break (attempt, units, tokio::time::Instant::now() + ttl);
                        }
                        Ok((_, Message::Release { offer })) if offer == work_offer => {
                            ensure!(
                                pending_upload.is_none() && ready_to_submit.is_none(),
                                "released with uncommitted upload"
                            );
                            return Ok(LeasesOutcome::clean_release(
                                had_lease && !retired_for_pressure,
                            ));
                        }
                        Ok((_, Message::Cancel { run, attempt: ca })) if run == work_run => {
                            drop(pending_upload.take());
                            drop(ready_to_submit.take());
                            self.outbox.clear_run(run);
                            self.swarm.clear_mesh_grant(Some(run));
                            self.sync_outbox_count();
                            stopped(link, ca.unwrap_or(work_offer)).await?;
                            bail!("cancelled");
                        }
                        Ok(_) => bail!("expected lease"),
                        Err(err) => {
                            if is_revoked(&link.conn) {
                                drop(pending_upload.take());
                                drop(ready_to_submit.take());
                                self.outbox.clear_all();
                                self.swarm.clear_mesh_grant(None);
                                self.sync_outbox_count();
                                return Err(err);
                            }
                            if pending_upload.is_some() || ready_to_submit.is_some() {
                                save_pending_to_outbox!();
                                let rem = collect_remaining(None, prefetched.take());
                                return self.finish_heal(link, work, &rem).await;
                            }
                            return Err(err);
                        }
                    }
                }
            };
            if units.is_empty() {
                continue;
            }
            had_lease = true;

            // Preserve strict wire ordering: if backpressure left the previous
            // lease's final frame in `ready_to_submit`, drain `pending_upload`
            // first so `Result(prev_last)` is queued BEFORE `Started(next)`.
            if ready_to_submit.is_some() {
                match self
                    .drain_one_upload(
                        link,
                        work,
                        &mut pending_upload,
                        &mut prefetched,
                        Some((attempt, &mut deadline, ttl)),
                    )
                    .await?
                {
                    DrainResult::Done => {}
                    DrainResult::LocalTimedOut => bail!("upload timed out before next lease start"),
                    DrainResult::Disconnected => {
                        save_pending_to_outbox!();
                        let rem = collect_remaining(Some((attempt, &units)), prefetched.take());
                        return self.finish_heal(link, work, &rem).await;
                    }
                }
                try_start_ready!();
            }
            if let Some(upload) = pending_upload.as_mut()
                && upload.is_preparing()
            {
                let res = timeout(
                    upload
                        .effective_deadline()
                        .saturating_duration_since(tokio::time::Instant::now()),
                    upload.finish_prepare(link),
                )
                .await;
                match res {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        if is_revoked(&link.conn) {
                            drop(pending_upload.take());
                            drop(ready_to_submit.take());
                            self.outbox.clear_all();
                            self.swarm.clear_mesh_grant(None);
                            self.sync_outbox_count();
                            return Err(err);
                        }
                        if link.conn.close_reason().is_none() {
                            return Err(err);
                        }
                        save_pending_to_outbox!();
                        let rem = collect_remaining(Some((attempt, &units)), prefetched.take());
                        return self.finish_heal(link, work, &rem).await;
                    }
                    Err(_) => bail!("upload prepare deadline exceeded"),
                }
            }
            {
                let mut s = self.status.lock().unwrap();
                s.state = "rendering";
                s.leased = units.iter().map(|u| u.frame).collect();
            }
            link.send(Message::Started {
                attempt,
                profile: self.cohort.profile,
            })
            .await?;

            for (idx, &unit) in units.iter().enumerate() {
                // Strict backpressure: never hold >1 pending upload + >1 ready frame.
                if pending_upload.is_some() && ready_to_submit.is_some() {
                    match self
                        .drain_one_upload(
                            link,
                            work,
                            &mut pending_upload,
                            &mut prefetched,
                            Some((attempt, &mut deadline, ttl)),
                        )
                        .await?
                    {
                        DrainResult::Done => {}
                        DrainResult::LocalTimedOut => {
                            bail!("upload backpressure deadline exceeded")
                        }
                        DrainResult::Disconnected => {
                            save_pending_to_outbox!();
                            let rem = collect_remaining(
                                Some((attempt, &units[idx..])),
                                prefetched.take(),
                            );
                            return self.finish_heal(link, work, &rem).await;
                        }
                    }
                }
                try_start_ready!();

                if self.renderer.busy() {
                    // Release warm child & GPU residency immediately before
                    // waiting on Home for upload drain or Release ack.
                    self.renderer.retire().await;
                    match self
                        .drain_uploads(
                            link,
                            work,
                            &mut pending_upload,
                            &mut ready_to_submit,
                            &mut prefetched,
                            Some(Duration::from_secs(5)),
                        )
                        .await?
                    {
                        DrainResult::Done => {
                            link.send(Message::Yield {
                                attempt,
                                reason: Reason::LocalPriority,
                            })
                            .await?;
                            expect_release(link, work_offer).await?;
                            return Ok(LeasesOutcome::Released);
                        }
                        DrainResult::LocalTimedOut => {
                            drop(pending_upload.take());
                            drop(ready_to_submit.take());
                            bail!("home stalled upload during local priority");
                        }
                        DrainResult::Disconnected => {
                            save_pending_to_outbox!();
                            let rem = collect_remaining(
                                Some((attempt, &units[idx..])),
                                prefetched.take(),
                            );
                            return self.finish_heal(link, work, &rem).await;
                        }
                    }
                }

                // For multi-frame remote delta leases, bind each unit's own
                // pre-staged delta sim-slice sidecar without reopening base .blend.
                if work.sim_slices.len() > 1
                    && let Some(slice_path) = work.sim_slices.get(idx).cloned()
                {
                    self.renderer.set_offer_sim_slice(Some(slice_path));
                }
                let render_start = Instant::now();
                let stop = CancellationToken::new();
                let _abort = stop.clone().drop_guard();
                let mut render = std::pin::pin!(self.renderer.render(
                    work.scene.clone(),
                    work.recipe,
                    unit,
                    stop.clone(),
                ));
                let mut pressure = tokio::time::interval(Duration::from_millis(250));
                let hard_offline_deadline = tokio::time::Instant::now() + Duration::from_secs(600);
                let mut link_dropped = false;

                enum StepResult {
                    Online(Vec<u8>),
                    Offline(Vec<u8>),
                    YieldOrFail(Reason, Option<RenderChildDiagnostic>),
                    Stop(Reason),
                }

                let step = loop {
                    if link_dropped {
                        tokio::select! {
                            biased;
                            _ = sleep_until(hard_offline_deadline) => break StepResult::Stop(Reason::Timeout),
                            _ = pressure.tick() => {
                                if self.renderer.busy() { break StepResult::Stop(Reason::LocalPriority); }
                                if self.is_revoked_local() { break StepResult::Stop(Reason::Revoked); }
                            }
                            result = &mut render => match result {
                                Ok(png) => break StepResult::Offline(png),
                                Err(_) => {
                                    let _ = self.take_render_diagnostic();
                                    break StepResult::Stop(Reason::Failed);
                                }
                            }
                        }
                        continue;
                    }
                    if let Some(upload) = pending_upload.as_mut()
                        && upload.check_stream_errors().is_err()
                    {
                        if is_revoked(&link.conn) {
                            break StepResult::Stop(Reason::Revoked);
                        }
                        if link.conn.close_reason().is_some() {
                            save_pending_to_outbox!();
                            link_dropped = true;
                            let mut s = self.status.lock().unwrap();
                            s.state = "reconnecting";
                            s.conn = None;
                            s.path_override = Some("disconnected");
                            continue;
                        }
                        break StepResult::Stop(Reason::Timeout);
                    }
                    let preparing = pending_upload
                        .as_ref()
                        .is_some_and(PendingUpload::is_preparing);
                    let upload_deadline = pending_upload
                        .as_ref()
                        .map(PendingUpload::effective_deadline);
                    let effective_deadline = match upload_deadline {
                        Some(ud) => deadline.min(ud),
                        None => deadline,
                    };
                    tokio::select! {
                        biased;
                        _ = sleep_until(effective_deadline) => {
                            // After system suspension the timer may fire before QUIC
                            // reports EOF. Fence this transport, preserve only work
                            // already in flight and ask Home to validate the outbox.
                            // Never extend the upload deadline or reuse the old grant.
                            if tokio::time::Instant::now() >= deadline + Duration::from_secs(1)
                                && !self.is_revoked_local() && link.conn.close_reason().is_none()
                            {
                                link.conn.close(0u32.into(), b"lease elapsed during suspension");
                            }
                            if link.conn.close_reason().is_some() && !is_revoked(&link.conn) {
                                save_pending_to_outbox!();
                                link_dropped = true;
                                let mut s = self.status.lock().unwrap();
                                s.state = "reconnecting";
                                s.conn = None;
                                s.path_override = Some("disconnected");
                                continue;
                            }
                            break StepResult::Stop(Reason::Timeout);
                        }
                        prep_res = async {
                            pending_upload.as_mut().unwrap().wait_prepare().await
                        }, if preparing => {
                            let res = match prep_res {
                                Ok(prepared) => pending_upload
                                    .as_mut()
                                    .unwrap()
                                    .send_prepared(link, prepared)
                                    .await,
                                Err(err) => Err(err),
                            };
                            if res.is_err() {
                                if is_revoked(&link.conn) {
                                    break StepResult::Stop(Reason::Revoked);
                                }
                                if link.conn.close_reason().is_none() {
                                    break StepResult::Stop(Reason::Invalid);
                                }
                                save_pending_to_outbox!();
                                link_dropped = true;
                                let mut s = self.status.lock().unwrap();
                                s.state = "reconnecting";
                                s.conn = None;
                                s.path_override = Some("disconnected");
                            }
                            continue;
                        }
                        msg = link.recv() => match msg {
                            Ok((seq, Message::Receive { attempt: a, ordinal, kind, indices })) => {
                                if let Some(upload) = pending_upload.as_mut()
                                    && a == upload.attempt
                                    && ordinal == upload.unit.ordinal
                                {
                                    if upload.handle_receive(link, work, seq, kind, &indices).is_err() {
                                        break StepResult::Stop(Reason::Invalid);
                                    }
                                } else {
                                    break StepResult::Stop(Reason::Invalid);
                                }
                            }
                            Ok((_, Message::DataAck { transfer, hash, status })) => {
                                if let Some(upload) = pending_upload.as_mut() {
                                    if upload.handle_data_ack(transfer, hash, status).is_err() {
                                        break StepResult::Stop(Reason::Invalid);
                                    }
                                } else {
                                    break StepResult::Stop(Reason::Invalid);
                                }
                            }
                            Ok((_, Message::Committed { attempt: a, ordinal, sha256 })) => {
                                if let Some(upload) = pending_upload.as_mut() {
                                    if upload.handle_committed(a, ordinal, sha256).is_err() {
                                        break StepResult::Stop(Reason::Invalid);
                                    }
                                    pending_upload = None;
                                } else {
                                    break StepResult::Stop(Reason::Invalid);
                                }
                            }
                            Ok((_, Message::Renew { attempt: a, ttl_ms: LEASE_MS })) => {
                                if a == attempt {
                                    deadline = tokio::time::Instant::now() + ttl;
                                    if pending_upload.is_none() {
                                        let _ = link
                                            .send(Message::Progress {
                                                attempt,
                                                stage: 1,
                                                ordinal: unit.ordinal,
                                                elapsed_ms: render_start.elapsed().as_millis() as u64,
                                            })
                                            .await;
                                    }
                                } else if let Some(p) = prefetched.as_mut()
                                    && p.attempt == a
                                {
                                    p.deadline = tokio::time::Instant::now() + ttl;
                                } else if pending_upload.as_ref().is_some_and(|u| u.attempt == a) {
                                    // Accepted, but NEVER extends PendingUpload's non-renewable deadline!
                                } else {
                                    break StepResult::Stop(Reason::Invalid);
                                }
                            }
                            Ok((_, Message::Lease { run, offer, lane: 0, attempt: next_a, units: next_u, ttl_ms: LEASE_MS })) => {
                                if validate_lease(run, offer, &next_u).is_err() || prefetched.is_some() {
                                    break StepResult::Stop(Reason::Invalid);
                                }
                                prefetched = Some(PrefetchedLease {
                                    attempt: next_a,
                                    units: next_u,
                                    deadline: tokio::time::Instant::now() + ttl,
                                });
                            }
                            Ok((_, Message::Cancel { run, attempt: a }))
                                if run == work_run
                                    && a.is_none_or(|id| {
                                        id == attempt
                                            || prefetched.as_ref().is_some_and(|p| p.attempt == id)
                                            || pending_upload.as_ref().is_some_and(|u| u.attempt == id)
                                    }) =>
                            {
                                break StepResult::Stop(Reason::Cancelled);
                            }
                            Ok(_) => break StepResult::Stop(Reason::Invalid),
                            Err(_) => {
                                if is_revoked(&link.conn) {
                                    break StepResult::Stop(Reason::Revoked);
                                }
                                // Unclean transport drop: spill uncommitted upload
                                // into outbox and keep Cycles finishing this frame!
                                save_pending_to_outbox!();
                                link_dropped = true;
                                let mut s = self.status.lock().unwrap();
                                s.state = "reconnecting";
                                s.conn = None;
                                s.path_override = Some("disconnected");
                            }
                        },
                        _ = pressure.tick() => {
                            if self.renderer.busy() {
                                break StepResult::Stop(Reason::LocalPriority);
                            }
                        }
                        result = &mut render => match result {
                            Ok(png) => break StepResult::Online(png),
                            Err(reason) => {
                                let diagnostic = self.take_render_diagnostic();
                                break StepResult::YieldOrFail(reason, diagnostic);
                            }
                        }
                    }
                };

                match step {
                    StepResult::Online(png) => {
                        let ms = render_start.elapsed().as_millis() as u64;
                        if pending_upload.is_none() {
                            pending_upload = Some(PendingUpload::spawn_prepare(
                                work,
                                self.cohort.profile,
                                attempt,
                                unit,
                                png,
                                ms,
                            )?);
                        } else {
                            ready_to_submit = Some(RenderedFrame {
                                attempt,
                                unit,
                                png,
                                ms,
                            });
                        }
                    }
                    StepResult::Offline(png) => {
                        let ms = render_start.elapsed().as_millis() as u64;
                        self.enqueue_outbox(work, attempt, unit, &png, ms)?;
                        let rem = collect_remaining(
                            Some((attempt, &units[idx + 1..])),
                            prefetched.take(),
                        );
                        return self.finish_heal(link, work, &rem).await;
                    }
                    StepResult::YieldOrFail(reason, diagnostic) => {
                        self.renderer.retire().await;
                        let max_wait =
                            (reason == Reason::LocalPriority).then_some(Duration::from_secs(5));
                        match self
                            .drain_uploads(
                                link,
                                work,
                                &mut pending_upload,
                                &mut ready_to_submit,
                                &mut prefetched,
                                max_wait,
                            )
                            .await?
                        {
                            DrainResult::Done => {
                                if reason == Reason::LocalPriority {
                                    let _ = link.send(Message::Yield { attempt, reason }).await;
                                } else {
                                    self.status.lock().unwrap().refusal =
                                        render_refusal(reason, diagnostic.as_ref());
                                    let message = match diagnostic {
                                        Some(diagnostic) => Message::FailedDiagnostic {
                                            attempt,
                                            reason,
                                            diagnostic,
                                        },
                                        None => Message::Failed { attempt, reason },
                                    };
                                    let _ = link.send(message).await;
                                }
                                expect_release(link, work_offer).await?;
                                return Ok(LeasesOutcome::Released);
                            }
                            DrainResult::LocalTimedOut => {
                                drop(pending_upload.take());
                                drop(ready_to_submit.take());
                                bail!("home stalled upload during yield");
                            }
                            DrainResult::Disconnected => {
                                save_pending_to_outbox!();
                                let rem = collect_remaining(
                                    Some((attempt, &units[idx + 1..])),
                                    prefetched.take(),
                                );
                                return self.finish_heal(link, work, &rem).await;
                            }
                        }
                    }
                    StepResult::Stop(reason) => {
                        stop.cancel();
                        let _ = timeout(Duration::from_secs(5), &mut render).await;
                        if matches!(reason, Reason::LocalPriority) && !link_dropped {
                            self.renderer.retire().await;
                            match self
                                .drain_uploads(
                                    link,
                                    work,
                                    &mut pending_upload,
                                    &mut ready_to_submit,
                                    &mut prefetched,
                                    Some(Duration::from_secs(5)),
                                )
                                .await?
                            {
                                DrainResult::Done => {
                                    link.send(Message::Yield { attempt, reason }).await?;
                                    expect_release(link, work_offer).await?;
                                    return Ok(LeasesOutcome::Released);
                                }
                                DrainResult::LocalTimedOut => {
                                    drop(pending_upload.take());
                                    drop(ready_to_submit.take());
                                    bail!("home stalled upload during local priority");
                                }
                                DrainResult::Disconnected => {
                                    save_pending_to_outbox!();
                                    let rem = collect_remaining(
                                        Some((attempt, &units[idx..])),
                                        prefetched.take(),
                                    );
                                    return self.finish_heal(link, work, &rem).await;
                                }
                            }
                        }
                        if matches!(reason, Reason::Cancelled) {
                            drop(pending_upload.take());
                            drop(ready_to_submit.take());
                            self.outbox.clear_run(work_run);
                            self.swarm.clear_mesh_grant(Some(work_run));
                            self.sync_outbox_count();
                            if !link_dropped {
                                let _ = stopped(link, attempt).await;
                            }
                        }
                        if matches!(reason, Reason::Revoked) {
                            drop(pending_upload.take());
                            drop(ready_to_submit.take());
                            self.outbox.clear_all();
                            self.swarm.clear_mesh_grant(None);
                            self.sync_outbox_count();
                        }
                        bail!("lease stopped");
                    }
                }
            }
            self.status.lock().unwrap().leased.clear();
        }
    }

    async fn finish_heal(
        &self,
        link: &mut Link,
        work: &mut Work,
        rem: &[(Id, Unit)],
    ) -> Result<LeasesOutcome> {
        match self.heal_offline(link, work, rem).await? {
            HealOutcome::DirectRestored { complete } => {
                // The healed connection bypassed pull's initial handshake.
                // Fence abandoned work before any potentially slow re-probe.
                link.send(Message::Warming).await?;
                Ok(LeasesOutcome::clean_release(complete))
            }
            HealOutcome::MeshCompleted => {
                self.swarm.clear_mesh_grant(Some(work.scope.run));
                Ok(LeasesOutcome::MeshCompleted)
            }
        }
    }

    /// Drain the single currently-active `pending_upload` (including finishing
    /// its background prepare phase if needed), strictly enforcing its
    /// non-renewable completion/step deadline and honoring `Cancel` and
    /// transport drops without silently losing frames.
    async fn drain_one_upload(
        &self,
        link: &mut Link,
        work: &mut Work,
        pending_upload: &mut Option<PendingUpload>,
        prefetched: &mut Option<PrefetchedLease>,
        mut active_lease: Option<(Id, &mut tokio::time::Instant, Duration)>,
    ) -> Result<DrainResult> {
        let (work_run, work_offer) = (work.scope.run, work.scope.offer);
        while let Some(upload) = pending_upload.as_mut() {
            if upload.check_stream_errors().is_err() {
                if is_revoked(&link.conn) {
                    drop(pending_upload.take());
                    self.outbox.clear_all();
                    self.swarm.clear_mesh_grant(None);
                    self.sync_outbox_count();
                    bail!("revoked during upload");
                }
                if link.conn.close_reason().is_some() {
                    return Ok(DrainResult::Disconnected);
                }
                bail!("upload stream failed");
            }
            let preparing = upload.is_preparing();
            let mut wait_until = upload.effective_deadline();
            if let Some((_, ref lease_deadline, _)) = active_lease {
                wait_until = wait_until.min(**lease_deadline);
            }
            tokio::select! {
                biased;
                _ = sleep_until(wait_until) => {
                    if link.conn.close_reason().is_some() && !is_revoked(&link.conn) {
                        return Ok(DrainResult::Disconnected);
                    }
                    return Ok(DrainResult::LocalTimedOut);
                }
                prep_res = upload.wait_prepare(), if preparing => {
                    let res = match prep_res {
                        Ok(prepared) => upload.send_prepared(link, prepared).await,
                        Err(err) => Err(err),
                    };
                    if let Err(err) = res {
                        if is_revoked(&link.conn) {
                            drop(pending_upload.take());
                            self.outbox.clear_all();
                            self.swarm.clear_mesh_grant(None);
                            self.sync_outbox_count();
                            return Err(err);
                        }
                        if link.conn.close_reason().is_some() {
                            return Ok(DrainResult::Disconnected);
                        }
                        return Err(err);
                    }
                }
                msg = link.recv() => match msg {
                    Ok((seq, Message::Receive { attempt: a, ordinal, kind, indices }))
                        if a == upload.attempt && ordinal == upload.unit.ordinal =>
                    {
                        upload.handle_receive(link, work, seq, kind, &indices)?;
                    }
                    Ok((_, Message::DataAck { transfer, hash, status })) => {
                        upload.handle_data_ack(transfer, hash, status)?;
                    }
                    Ok((_, Message::Committed { attempt: a, ordinal, sha256 })) => {
                        upload.handle_committed(a, ordinal, sha256)?;
                        *pending_upload = None;
                    }
                    Ok((_, Message::Renew { attempt: a, ttl_ms: LEASE_MS })) => {
                        if let Some((la, ref mut ld, ttl)) = active_lease
                            && a == la
                        {
                            **ld = tokio::time::Instant::now() + ttl;
                        } else if let Some(p) = prefetched.as_mut()
                            && p.attempt == a
                        {
                            p.deadline = tokio::time::Instant::now()
                                + Duration::from_millis(u64::from(LEASE_MS) - 1000);
                        }
                    }
                    Ok((_, Message::Lease { run, offer, lane: 0, attempt: next_a, units: next_u, ttl_ms: LEASE_MS })) => {
                        ensure!(
                            run == work_run
                                && offer == work_offer
                                && (1..=64).contains(&next_u.len())
                                && next_u.iter().all(|u| u.recipe_index == 0 && u.frame.unsigned_abs() <= 1_048_574)
                                && next_u.windows(2).all(|p| p[0].ordinal.checked_add(1) == Some(p[1].ordinal))
                                && prefetched.is_none(),
                            "invalid prefetched lease during drain"
                        );
                        *prefetched = Some(PrefetchedLease {
                            attempt: next_a,
                            units: next_u,
                            deadline: tokio::time::Instant::now()
                                + Duration::from_millis(u64::from(LEASE_MS) - 1000),
                        });
                    }
                    Ok((_, Message::Cancel { run, attempt: ca })) if run == work_run => {
                        drop(pending_upload.take());
                        self.outbox.clear_run(run);
                        self.swarm.clear_mesh_grant(Some(run));
                        self.sync_outbox_count();
                        stopped(link, ca.unwrap_or(work_offer)).await?;
                        bail!("cancelled");
                    }
                    Ok(_) => bail!("unexpected control frame during upload drain"),
                    Err(err) => {
                        if is_revoked(&link.conn) {
                            drop(pending_upload.take());
                            self.outbox.clear_all();
                            self.swarm.clear_mesh_grant(None);
                            self.sync_outbox_count();
                            return Err(err);
                        }
                        return Ok(DrainResult::Disconnected);
                    }
                }
            }
        }
        Ok(DrainResult::Done)
    }

    /// Drain both `pending_upload` and `ready_to_submit` before yielding/exiting,
    /// with an optional tight wall-clock cap (`max_wait`) for local priority.
    async fn drain_uploads(
        &self,
        link: &mut Link,
        work: &mut Work,
        pending_upload: &mut Option<PendingUpload>,
        ready_to_submit: &mut Option<RenderedFrame>,
        prefetched: &mut Option<PrefetchedLease>,
        max_wait: Option<Duration>,
    ) -> Result<DrainResult> {
        let hard_cap = max_wait.map(|d| tokio::time::Instant::now() + d);
        while pending_upload.is_some() || ready_to_submit.is_some() {
            if pending_upload.is_none()
                && let Some(frame) = ready_to_submit.take()
            {
                *pending_upload = Some(PendingUpload::spawn_prepare(
                    work,
                    self.cohort.profile,
                    frame.attempt,
                    frame.unit,
                    frame.png,
                    frame.ms,
                )?);
            }
            if let Some(cap) = hard_cap {
                let Some(rem) = cap.checked_duration_since(tokio::time::Instant::now()) else {
                    return Ok(DrainResult::LocalTimedOut);
                };
                match timeout(
                    rem,
                    self.drain_one_upload(link, work, pending_upload, prefetched, None),
                )
                .await
                {
                    Ok(res) => match res? {
                        DrainResult::Done => continue,
                        other => return Ok(other),
                    },
                    Err(_) => return Ok(DrainResult::LocalTimedOut),
                }
            } else {
                match self
                    .drain_one_upload(link, work, pending_upload, prefetched, None)
                    .await?
                {
                    DrainResult::Done => continue,
                    other => return Ok(other),
                }
            }
        }
        Ok(DrainResult::Done)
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
                    let _ = self.take_render_diagnostic();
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
                    let _ = self.take_render_diagnostic();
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
                        let diagnostic = self.take_render_diagnostic();
                        self.status.lock().unwrap().refusal =
                            render_refusal(reason, diagnostic.as_ref());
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
        let start = Instant::now();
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
                        Err(_) => {
                            let _ = self.take_render_diagnostic();
                            bail!("offline render failed");
                        }
                    }
                }
                continue;
            }
            tokio::select! {
                biased;
                _ = sleep_until(deadline) => {
                    if tokio::time::Instant::now() >= deadline + Duration::from_secs(1)
                        && !self.is_revoked_local() && link.conn.close_reason().is_none()
                    {
                        link.conn.close(0u32.into(), b"lease elapsed during suspension");
                    }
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
                        let _ = link
                            .send(Message::Progress {
                                attempt,
                                stage: 1,
                                ordinal: unit.ordinal,
                                elapsed_ms: start.elapsed().as_millis() as u64,
                            })
                            .await;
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
                        let diagnostic = self.take_render_diagnostic();
                        self.status.lock().unwrap().refusal =
                            render_refusal(reason, diagnostic.as_ref());
                        let message = match diagnostic {
                            Some(diagnostic) => Message::FailedDiagnostic {
                                attempt,
                                reason,
                                diagnostic,
                            },
                            None => Message::Failed { attempt, reason },
                        };
                        let _ = link.send(message).await;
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

    fn take_render_diagnostic(&self) -> Option<RenderChildDiagnostic> {
        self.renderer
            .take_failure_diagnostic()
            .filter(|diagnostic| !diagnostic.is_empty())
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
        remaining: &[(Id, Unit)],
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
                let mut complete = true;
                for &(attempt, unit) in &remaining[next_unit_idx..] {
                    if self.renderer.busy() {
                        complete = false;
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
                return Ok(HealOutcome::DirectRestored { complete });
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
                                .serve_via_mesh(link, &mut ch, work, &remaining[next_unit_idx..])
                                .await;
                            mesh_conn.close(0u32.into(), b"end");
                            match outcome {
                                Ok(res) => return Ok(res),
                                Err(err)
                                    if err.to_string().contains("cancelled")
                                        || err.to_string().contains("revoked") =>
                                {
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
            // units (including any prefetched lease) up to outbox capacity.
            if next_unit_idx < remaining.len()
                && !self.renderer.busy()
                && self.outbox.len() < crate::outbox::MAX_OUTBOX_ENTRIES
            {
                let (attempt, unit) = remaining[next_unit_idx];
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
        remaining: &[(Id, Unit)],
    ) -> Result<HealOutcome>
    where
        R2: tokio::io::AsyncRead + Unpin,
        W2: tokio::io::AsyncWrite + Unpin,
    {
        self.flush_outbox_mesh(ch, work.scope.run).await?;

        for &(attempt, unit) in remaining {
            let start = Instant::now();
            match self
                .render_mesh_cancellable(ch, work, attempt, unit)
                .await?
            {
                MeshRenderResult::Rendered(png) => {
                    let ms = start.elapsed().as_millis() as u64;
                    self.enqueue_outbox(work, attempt, unit, &png, ms)?;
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
                    return Ok(HealOutcome::DirectRestored { complete: true });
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
                        match self
                            .render_mesh_cancellable(ch, work, attempt, unit)
                            .await?
                        {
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
        self.prune_superseded_outbox();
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
                        attempt,
                        ordinal,
                        reason_code,
                    } if attempt == meta.key.attempt && ordinal == meta.key.ordinal => {
                        if Reason::from_code(reason_code) == Some(Reason::StaleLease) {
                            self.note_stale_rejection(
                                "mesh_flush_discard",
                                meta.key.run,
                                meta.key.attempt,
                                meta.key.ordinal,
                                Some(meta.frame),
                            );
                        }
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
                                    reason_code,
                                } if a == meta.key.attempt && o == meta.key.ordinal => {
                                    if Reason::from_code(reason_code) == Some(Reason::StaleLease) {
                                        self.note_stale_rejection(
                                            "mesh_flush_discard",
                                            meta.key.run,
                                            meta.key.attempt,
                                            meta.key.ordinal,
                                            Some(meta.frame),
                                        );
                                    }
                                    self.outbox.remove(meta.key);
                                    self.sync_outbox_count();
                                    break;
                                }
                                crate::mesh::MeshMsg::Cancel { run, .. } if run == meta.key.run => {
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
        self.prune_superseded_outbox();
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
            let manifest = if crate::wire::metered(link.conn.alpn()) {
                Manifest::from_output_bytes(&png, meta.recipe)?
            } else {
                Manifest::from_bytes(&png, meta.recipe)?
            };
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
            let flush_deadline = tokio::time::Instant::now() + Duration::from_secs(600);
            let (first_seq, first_msg) = match self
                .feedback_bounded(link, meta.key.attempt, flush_deadline)
                .await
            {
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
                    attempt,
                    ordinal,
                    reason,
                } if attempt == meta.key.attempt && ordinal == meta.key.ordinal => {
                    if reason == Reason::StaleLease {
                        self.note_stale_rejection(
                            "flush_discard",
                            meta.key.run,
                            meta.key.attempt,
                            meta.key.ordinal,
                            Some(meta.frame),
                        );
                    }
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
                    tokio::time::timeout_at(
                        flush_deadline,
                        traffic.send(link, scope.at(Kind::Table, 0, first_seq), table.as_slice()),
                    )
                    .await??;
                    for n in 0..manifest.chunks.len() {
                        let (seq, msg) = self
                            .feedback_bounded(link, meta.key.attempt, flush_deadline)
                            .await?;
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
                            a == meta.key.attempt && o == meta.key.ordinal && indices == [n as u32],
                            "wrong flush chunk credit"
                        );
                        let data = manifest.chunk(n as u32, &png)?;
                        tokio::time::timeout_at(
                            flush_deadline,
                            traffic.send(link, scope.at(Kind::Output, n as u32, seq), data),
                        )
                        .await??;
                    }
                    match self
                        .feedback_bounded(link, meta.key.attempt, flush_deadline)
                        .await?
                        .1
                    {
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
                            reason,
                        } if a == meta.key.attempt && o == meta.key.ordinal => {
                            if reason == Reason::StaleLease {
                                self.note_stale_rejection(
                                    "flush_discard",
                                    meta.key.run,
                                    meta.key.attempt,
                                    meta.key.ordinal,
                                    Some(meta.frame),
                                );
                            }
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
        ensure!(!png.is_empty(), "invalid return size");
        let [w, h] = work.recipe.dimensions().context("dimensions")?;
        let manifest = Manifest::from_bytes(&png, work.recipe)?;
        let table = manifest.encode()?;
        let ordinal = unit.ordinal;
        let scope = work.scope.result(attempt, ordinal);
        let upload_deadline = tokio::time::Instant::now() + Duration::from_secs(600);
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
            let (seq, msg) = self
                .feedback_bounded(link, attempt, upload_deadline)
                .await?;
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
            tokio::time::timeout_at(
                upload_deadline,
                work.traffic.send(link, scope.at(kind, index, seq), data),
            )
            .await??;
        }
        ensure!(
            matches!(self.feedback_bounded(link, attempt, upload_deadline).await?.1,
            Message::Committed{attempt:a,ordinal:i,sha256} if a==attempt && i==ordinal && sha256==manifest.sha256),
            "missing receipt"
        );
        Ok(())
    }

    /// Bounded control-feedback wait used by legacy `return_image` and
    /// `flush_outbox_direct`: enforces a single absolute, non-renewable
    /// `deadline` (never reset by `Renew`) AND polls local pressure/revocation
    /// every 250 ms, retiring any warm renderer immediately on local priority.
    async fn feedback_bounded(
        &self,
        link: &mut Link,
        attempt: Id,
        deadline: tokio::time::Instant,
    ) -> Result<(u64, Message)> {
        let mut pressure = tokio::time::interval(Duration::from_millis(250));
        pressure.tick().await;
        let mut retired_for_pressure = false;
        loop {
            tokio::select! {
                biased;
                _ = sleep_until(deadline) => {
                    self.renderer.retire().await;
                    bail!("upload feedback deadline exceeded");
                }
                _ = pressure.tick() => {
                    if self.is_revoked_local() {
                        self.renderer.retire().await;
                        bail!("revoked during upload feedback");
                    }
                    if self.renderer.busy() && !retired_for_pressure {
                        // Retire warm child & release GPU residency immediately
                        // rather than letting a stalled Home pin the GPU.
                        self.renderer.retire().await;
                        retired_for_pressure = true;
                    }
                }
                msg = link.recv() => match msg? {
                    (
                        _,
                        Message::Renew {
                            attempt: a,
                            ttl_ms: LEASE_MS,
                        },
                    ) if a == attempt => continue,
                    (_, Message::Cancel { .. }) => {
                        self.renderer.retire().await;
                        stopped(link, attempt).await?;
                        bail!("cancelled");
                    }
                    msg => return Ok(msg),
                }
            }
        }
    }
}

struct PrefetchedLease {
    attempt: Id,
    units: Vec<Unit>,
    deadline: tokio::time::Instant,
}

struct RenderedFrame {
    attempt: Id,
    unit: Unit,
    png: Vec<u8>,
    ms: u64,
}

struct PreparedUpload {
    manifest: Manifest,
    table: Arc<Vec<u8>>,
    table_root: Hash,
    w: u32,
    h: u32,
}

enum UploadState {
    Preparing(tokio::task::JoinHandle<Result<PreparedUpload>>),
    Active {
        manifest: Manifest,
        table: Arc<Vec<u8>>,
        next_stage: usize,
        awaiting_acks: std::collections::VecDeque<(Id, Hash, tokio::sync::oneshot::Sender<()>)>,
    },
}

enum DrainResult {
    Done,
    LocalTimedOut,
    Disconnected,
}

fn collect_remaining(
    current: Option<(Id, &[Unit])>,
    prefetched: Option<PrefetchedLease>,
) -> Vec<(Id, Unit)> {
    let mut out = Vec::new();
    if let Some((attempt, units)) = current {
        for &u in units {
            out.push((attempt, u));
        }
    }
    if let Some(p) = prefetched {
        for u in p.units {
            out.push((p.attempt, u));
        }
    }
    out
}

struct PendingUpload {
    attempt: Id,
    unit: Unit,
    png: Arc<Vec<u8>>,
    ms: u64,
    profile: Hash,
    scope: Scope,
    /// Absolute, non-renewable completion deadline for this upload (600 s).
    deadline: tokio::time::Instant,
    /// Non-renewable step deadline for Home's `Receive` / `DataAck` progress.
    step_deadline: tokio::time::Instant,
    state: UploadState,
    stream_tasks: Vec<tokio::task::JoinHandle<Result<()>>>,
}

impl Drop for PendingUpload {
    fn drop(&mut self) {
        match &mut self.state {
            UploadState::Preparing(handle) => handle.abort(),
            UploadState::Active { awaiting_acks, .. } => awaiting_acks.clear(),
        }
        for task in self.stream_tasks.drain(..) {
            task.abort();
        }
    }
}

impl PendingUpload {
    /// Idle silence watchdog between `Receive` / `DataAck` progress steps.
    /// Generous enough to survive 10–30 s network hiccups; never reset by
    /// bare `Renew` frames, and never clamped by a fixed wall-clock total.
    const STEP_IDLE: Duration = Duration::from_secs(120);
    /// Idle watchdog once all chunks are ACKed and Home is decoding/committing.
    const COMMIT_IDLE: Duration = Duration::from_secs(600);

    /// Start hashing and manifest preparation on a blocking thread immediately
    /// so the GPU launches Frame K+1 in < 1 ms without waiting for SHA-256/BLAKE3.
    fn spawn_prepare(
        work: &Work,
        profile: Hash,
        attempt: Id,
        unit: Unit,
        png: Vec<u8>,
        ms: u64,
    ) -> Result<Self> {
        ensure!(!png.is_empty(), "invalid return size");
        let [w, h] = work.recipe.dimensions().context("dimensions")?;
        let recipe = work.recipe;
        let png = Arc::new(png);
        let png_for_hash = png.clone();
        let prep = tokio::task::spawn_blocking(move || {
            let manifest = Manifest::from_output_bytes(&png_for_hash, recipe)?;
            let table = manifest.encode()?;
            let table_root = sha256(&table);
            Ok(PreparedUpload {
                manifest,
                table: Arc::new(table),
                table_root,
                w,
                h,
            })
        });
        let now = tokio::time::Instant::now();
        Ok(Self {
            attempt,
            unit,
            png,
            ms,
            profile,
            scope: work.scope.result(attempt, unit.ordinal),
            deadline: now + Self::COMMIT_IDLE,
            step_deadline: now + Self::STEP_IDLE,
            state: UploadState::Preparing(prep),
            stream_tasks: Vec::new(),
        })
    }

    fn is_preparing(&self) -> bool {
        matches!(self.state, UploadState::Preparing(_))
    }

    /// Absolute non-renewable deadline: enforces `STEP_IDLE` while waiting for
    /// Home's `Receive` / `DataAck`, and `MAX_TOTAL` once all chunks are sent
    /// and Home is decoding & committing the PNG.
    fn effective_deadline(&self) -> tokio::time::Instant {
        match &self.state {
            UploadState::Preparing(_) => self.step_deadline.min(self.deadline),
            UploadState::Active {
                manifest,
                next_stage,
                awaiting_acks,
                ..
            } => {
                let all_acked =
                    *next_stage == manifest.chunks.len() + 1 && awaiting_acks.is_empty();
                if all_acked {
                    self.deadline
                } else {
                    self.step_deadline.min(self.deadline)
                }
            }
        }
    }

    /// Surface any error or ACK timeout from finished async uni-stream writers.
    fn check_stream_errors(&mut self) -> Result<()> {
        let mut i = 0;
        while i < self.stream_tasks.len() {
            if self.stream_tasks[i].is_finished() {
                let handle = self.stream_tasks.swap_remove(i);
                if let Some(res) =
                    futures_lite::future::block_on(futures_lite::future::poll_once(handle))
                {
                    res??;
                }
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    async fn wait_prepare(&mut self) -> Result<PreparedUpload> {
        let UploadState::Preparing(handle) = &mut self.state else {
            bail!("upload already prepared");
        };
        handle.await?
    }

    async fn send_prepared(&mut self, link: &Link, prepared: PreparedUpload) -> Result<()> {
        link.send(Message::Result {
            run: self.scope.run,
            attempt: self.attempt,
            ordinal: self.unit.ordinal,
            profile: self.profile,
            w: prepared.w,
            h: prepared.h,
            format: 1,
            len: prepared.manifest.len,
            sha256: prepared.manifest.sha256,
            chunk_table_root: prepared.table_root,
            timing_ms: self.ms,
            warning_codes: vec![],
        })
        .await?;
        let now = tokio::time::Instant::now();
        self.step_deadline = now + Self::STEP_IDLE;
        self.deadline = now + Self::COMMIT_IDLE;
        self.state = UploadState::Active {
            manifest: prepared.manifest,
            table: prepared.table,
            next_stage: 0,
            awaiting_acks: Default::default(),
        };
        Ok(())
    }

    async fn finish_prepare(&mut self, link: &Link) -> Result<()> {
        if !self.is_preparing() {
            return Ok(());
        }
        let prepared = self.wait_prepare().await?;
        self.send_prepared(link, prepared).await
    }

    fn handle_receive(
        &mut self,
        link: &Link,
        work: &mut Work,
        seq: u64,
        kind: Kind,
        indices: &[u32],
    ) -> Result<()> {
        ensure!(
            (1..=crate::transfer::INPUT_WINDOW).contains(&indices.len()),
            "wrong credit window"
        );
        let UploadState::Active {
            manifest,
            table,
            next_stage,
            awaiting_acks,
        } = &mut self.state
        else {
            bail!("receive before result sent");
        };
        // Bound total unacked streams across Receive requests to INPUT_WINDOW.
        ensure!(
            awaiting_acks.len() + indices.len() <= crate::transfer::INPUT_WINDOW,
            "exceeded outstanding upload credit window"
        );
        match kind {
            Kind::Table => {
                ensure!(
                    *next_stage == 0 && indices == [0],
                    "unsolicited table request"
                );
                let (acks, handle) = work.traffic.send_window_async(
                    link,
                    self.scope,
                    Kind::Table,
                    seq,
                    table.clone(),
                    &[(0, 0..table.len())],
                )?;
                awaiting_acks.extend(acks);
                self.stream_tasks.push(handle);
                *next_stage = 1;
            }
            Kind::Output => {
                ensure!(*next_stage >= 1, "output before table");
                let start_idx = *next_stage - 1;
                ensure!(
                    start_idx + indices.len() <= manifest.chunks.len(),
                    "output index out of bounds"
                );
                let mut offset = manifest.chunks[..start_idx]
                    .iter()
                    .map(|c| c.len as usize)
                    .sum::<usize>();
                let mut items = Vec::with_capacity(indices.len());
                for (pos, &index) in indices.iter().enumerate() {
                    let expected = (start_idx + pos) as u32;
                    ensure!(index == expected, "out-of-order output credit");
                    let len = manifest.chunks[start_idx + pos].len as usize;
                    let end = offset + len;
                    ensure!(end <= self.png.len(), "output chunk out of range");
                    items.push((index, offset..end));
                    offset = end;
                }
                let (acks, handle) = work.traffic.send_window_async(
                    link,
                    self.scope,
                    Kind::Output,
                    seq,
                    self.png.clone(),
                    &items,
                )?;
                awaiting_acks.extend(acks);
                self.stream_tasks.push(handle);
                *next_stage += indices.len();
            }
            _ => bail!("unsolicited request"),
        }
        let now = tokio::time::Instant::now();
        self.step_deadline = now + Self::STEP_IDLE;
        self.deadline = now + Self::COMMIT_IDLE;
        Ok(())
    }

    fn handle_data_ack(&mut self, transfer: Id, hash: Hash, status: u8) -> Result<()> {
        let UploadState::Active { awaiting_acks, .. } = &mut self.state else {
            bail!("data ack before result sent");
        };
        let (expected_id, expected_hash, ack_tx) =
            awaiting_acks.pop_front().context("unexpected data ack")?;
        ensure!(
            status == 0 && transfer == expected_id && hash == expected_hash,
            "missing transfer acknowledgement"
        );
        let _ = ack_tx.send(());
        let now = tokio::time::Instant::now();
        self.step_deadline = now + Self::STEP_IDLE;
        self.deadline = now + Self::COMMIT_IDLE;
        Ok(())
    }

    fn handle_committed(&mut self, attempt: Id, ordinal: u32, sha256: Hash) -> Result<()> {
        self.check_stream_errors()?;
        let UploadState::Active {
            manifest,
            next_stage,
            awaiting_acks,
            ..
        } = &self.state
        else {
            bail!("committed before result sent");
        };
        ensure!(
            attempt == self.attempt
                && ordinal == self.unit.ordinal
                && sha256 == manifest.sha256
                && (*next_stage == 0
                    || (*next_stage == manifest.chunks.len() + 1 && awaiting_acks.is_empty())),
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
    DirectRestored { complete: bool },
    MeshCompleted,
}

enum LeasesOutcome {
    Committed,
    Released,
    MeshCompleted,
}

impl LeasesOutcome {
    /// Only after all credited uploads have committed and Home has
    /// explicitly released the offer, on either transport.
    fn clean_release(had_lease: bool) -> Self {
        if had_lease {
            Self::Committed
        } else {
            Self::Released
        }
    }
}

enum MeshRenderResult {
    Rendered(Vec<u8>),
    Yielded,
}

fn unique_chunks(chunks: &[crate::manifest::Chunk]) -> Vec<crate::manifest::Chunk> {
    let mut seen = HashSet::new();
    chunks.iter().copied().filter(|c| seen.insert(*c)).collect()
}

fn scatter_chunk(buf: &mut [u8], offsets: &[usize], bytes: &[u8]) -> Result<()> {
    for &offset in offsets {
        let end = offset
            .checked_add(bytes.len())
            .context("extension chunk offset overflow")?;
        let slot = buf
            .get_mut(offset..end)
            .context("extension chunk offset out of bounds")?;
        ensure!(
            slot.len() == bytes.len(),
            "extension chunk length mismatch"
        );
        slot.copy_from_slice(bytes);
    }
    Ok(())
}

async fn send_failed_diagnostic(link: &Link, offer: Id, detail: &str) -> Result<()> {
    let max_bytes = crate::wire::MAX_CONTROL_FRAME.saturating_sub(1024);
    let bounded = if detail.len() > max_bytes {
        let mut end = max_bytes;
        while end > 0 && !detail.is_char_boundary(end) {
            end -= 1;
        }
        &detail[..end]
    } else {
        detail
    };
    let diagnostic = RenderChildDiagnostic::new(None, None, bounded.as_bytes());
    link.send(Message::FailedDiagnostic {
        attempt: offer,
        reason: Reason::Failed,
        diagnostic,
    })
    .await?;
    Ok(())
}

/// Await a post-receive staging step while periodically sending
/// `Message::Progress` so Home's `STAGING_IDLE` watchdog stays alive during
/// large CAS syncs, whole-file SHA-256 checks, and native `BAEXTB01` unpack /
/// `blood build` compilation (with zero arbitrary wall-clock cap).
async fn stage_remote_chunk(
    cache: &Store,
    chunk: &crate::manifest::Chunk,
    data: &[u8],
    seen: &mut HashSet<crate::manifest::Chunk>,
    local_before: &mut std::collections::HashMap<crate::manifest::Chunk, bool>,
    new_chunks: &mut Vec<crate::manifest::Chunk>,
) -> Result<()> {
    if !seen.insert(*chunk) {
        return Ok(());
    }
    let was_local = cache.has_local(chunk).await;
    local_before.insert(*chunk, was_local);
    cache.put_staged(chunk, data).await?;
    cache.pin(chunk).await?;
    new_chunks.push(*chunk);
    Ok(())
}

fn build_aligned_remote_manifest(
    mmap: &[u8],
    raw_scene_len: usize,
    mut source_chunks: Vec<(std::ops::Range<usize>, crate::manifest::Chunk)>,
    tail_chunks: &[crate::manifest::Chunk],
    recipe: Recipe,
    linked: bool,
) -> Option<Manifest> {
    if raw_scene_len == 0 || raw_scene_len > mmap.len() {
        return None;
    }
    source_chunks.sort_by_key(|a| (a.0.start, a.0.end));
    let mut unique_spans: Vec<(std::ops::Range<usize>, crate::manifest::Chunk)> =
        Vec::with_capacity(source_chunks.len());
    for (span, chunk) in source_chunks {
        if span.start >= span.end || span.end > raw_scene_len {
            return None;
        }
        if let Some((last_span, last_chunk)) = unique_spans.last()
            && *last_span == span
        {
            if *last_chunk != chunk {
                return None;
            }
            continue;
        }
        unique_spans.push((span, chunk));
    }
    let prefix = &mmap[..raw_scene_len];
    let mut chunks = Vec::new();
    let mut cursor = 0usize;
    for (span, chunk) in unique_spans {
        if span.start < cursor {
            continue;
        }
        if chunk.len as usize != span.end - span.start {
            return None;
        }
        for leaf in prefix[cursor..span.start].chunks(crate::manifest::CHUNK_SIZE as usize) {
            chunks.push(crate::manifest::Chunk::new(leaf));
        }
        chunks.push(chunk);
        cursor = span.end;
    }
    for leaf in prefix[cursor..].chunks(crate::manifest::CHUNK_SIZE as usize) {
        chunks.push(crate::manifest::Chunk::new(leaf));
    }
    let mut tail_len = 0usize;
    for chunk in tail_chunks {
        tail_len = tail_len.checked_add(chunk.len as usize)?;
    }
    if raw_scene_len.checked_add(tail_len)? != mmap.len() {
        return None;
    }
    chunks.extend_from_slice(tail_chunks);
    if chunks.is_empty() {
        return None;
    }
    let digest = crate::sha256(mmap);
    let manifest = Manifest::projected(chunks, mmap.len() as u64, digest, recipe, linked).ok()?;
    let descriptor = manifest.encode().ok()?;
    Manifest::decode(&descriptor).ok()?;
    Some(manifest)
}

async fn await_staging_step<T>(
    link: &Link,
    offer: Id,
    stage: u8,
    interval: Duration,
    work: impl Future<Output = T>,
) -> Result<T> {
    let started = tokio::time::Instant::now();
    let mut beat = tokio::time::interval(interval);
    beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    beat.tick().await;
    tokio::pin!(work);
    loop {
        tokio::select! {
            biased;
            out = &mut work => return Ok(out),
            _ = link.conn.closed() => bail!("home closed during staging"),
            _ = beat.tick() => {
                link.send(Message::Progress {
                    attempt: offer,
                    stage,
                    ordinal: 0,
                    elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                })
                .await?;
            }
        }
    }
}

fn is_revoked(conn: &Connection) -> bool {
    matches!(
        conn.close_reason(),
        Some(iroh::endpoint::ConnectionError::ApplicationClosed(c))
            if c.error_code == 2u32.into() && &c.reason[..] == b"revoked"
    )
}

async fn stopped(link: &Link, attempt: Id) -> Result<()> {
    link.send(Message::Stopped {
        attempt,
        reason: Reason::Cancelled,
    })
    .await?;
    Ok(())
}

/// Wait for Home's `Release` under a single absolute, non-renewable 15 s
/// deadline established before the loop so trickled `Renew`/`Lease` frames
/// can never pin the worker indefinitely.
async fn expect_release(link: &mut Link, offer: Id) -> Result<()> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let Some(remaining) = deadline.checked_duration_since(tokio::time::Instant::now()) else {
            bail!("release deadline exceeded");
        };
        match timeout(remaining, link.recv()).await??.1 {
            Message::Release { offer: id } if id == offer => return Ok(()),
            Message::Renew { .. } => continue,
            // An in-flight 1-deep prefetched Lease for this same offer may arrive
            // ahead of Home's Release after a Yield/Failed; Home already reclaimed it.
            Message::Lease { offer: id, .. } if id == offer => continue,
            _ => bail!("expected release"),
        }
    }
}

/// True when a remote-seeded delta slice with no shared CAS can no longer make
/// progress because at least one remaining chunk is terminally failed or has no
/// eligible (non-permanently-quarantined) peer left.
fn remote_slice_exhausted(
    has_shared: bool,
    chunks: impl IntoIterator<Item = (bool, bool)>,
) -> bool {
    !has_shared && chunks.into_iter().any(|(terminal, retryable)| terminal || !retryable)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_runtime_can_exhaust_disk_even_when_scene_fits() {
        let (scene, free, runtime) = (200 << 20, 1024 << 20, 900 << 20);
        assert!(capacity(scene, None, free, 0, 32 << 30).is_none());
        let (quota, required, available) =
            capacity(scene, None, free, runtime, 32 << 30).unwrap();
        assert!(!quota && required >= 1300 << 20 && available == free);
    }

    #[test]
    fn quota_and_filesystem_are_distinct_byte_limits() {
        let size = 2_801_826_229;
        let (quota, required, available) =
            capacity(size, None, 500, 0, 32 << 30).unwrap();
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
                32 << 30
            ),
            Some((true, size, size - 1))
        );
        assert!(capacity(size, Some(size), required, 0, 32 << 30).is_none());
    }

    #[test]
    fn remote_slice_exhausted_exits_immediately_when_producer_quarantined() {
        // Chunk 0 failed terminally and quarantined the producer; chunks 1..3
        // have no `last_reasons` entry yet (terminal=false) and no retryable peer.
        assert!(remote_slice_exhausted(
            false,
            [(true, false), (false, false), (false, false)]
        ));
        // Even with zero recorded terminal entries, no retryable peer exits immediately.
        assert!(remote_slice_exhausted(false, [(false, false)]));
        // Shared CAS may still supply the chunk, so keep polling.
        assert!(!remote_slice_exhausted(true, [(true, false), (false, false)]));
        // All remaining chunks still retryable (e.g. transient backoff).
        assert!(!remote_slice_exhausted(false, [(false, true), (false, true)]));
        // Empty remaining set is not exhausted.
        assert!(!remote_slice_exhausted(false, []));
    }
}
