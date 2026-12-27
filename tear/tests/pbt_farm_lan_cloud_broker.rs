//! Tear suite for paired LAN-peer cloud-broker forwarding via Home
//! (`baku/cloud-broker/1`, `BCB1` packed LE binary).
//!
//! Uses real `iroh` loopback QUIC endpoints, real `Trust` pairing & revocation,
//! real `Home` broker + `CloudBrokerService`, real ephemeral `Worker` cloud
//! pods (with a deterministic CPU PNG renderer), and the real
//! `ba_supervisor::farm::cloud::Store` ledger on Home.

use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{Cohort, Home},
    cloud_broker::{
        self, ALPN, AcquiredLease, BoxFuture, BrokerError, BrokerErrorKind, BudgetSummary,
        ClientEvent, CloudBrokerBackend, CloudBrokerService, CloudSelection, HEADER_LEN,
        LeaseGuard, LimitsSummary, MAGIC, PresetSummary, ProgressInfo, ProgressPhase,
        ProviderCatalog, ProviderSummary, RequestFrame, ResponseFrame, SceneSource, SubmitHeader,
        SubmitRequest, VERSION, decode_header,
    },
    endpoint::Network,
    home::Server,
    iroh::{EndpointAddr, EndpointId},
    sha256,
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::{Calibration, RunSpec, ext::ExtRequirement};
use ba_supervisor::{durable::now_secs, farm::cloud as billing};
use image::{ImageFormat, Rgba, RgbaImage};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tear_pbt::prelude::*;
use tempfile::TempDir;
use tokio::{
    sync::Notify,
    task::JoinHandle,
    time::{sleep, timeout},
};

const LAN: Network = Network {
    relay: false,
    mdns: false,
    loopback: true,
};

const CPU: Cohort = Cohort {
    abi: [0x11; 32],
    profile: [0x22; 32],
    device: Device::Cpu,
};

const LAN_GEN: Id = [0x33; 16];
const WAIT: Duration = Duration::from_secs(20);

const SENTINEL_KEY_ENV: &str = "BAKU_RUNPOD_API_KEY";
const SENTINEL_SECRET: &str = "rpa_SUPER_SECRET_SENTINEL_98f7e6d5c4b3a210_DO_NOT_LEAK";
const SENTINEL_HEADER_TOKEN: &str = "Bearer_PRIVATE_ADAPTER_TOKEN_77665544332211";
const SENTINEL_ORIGIN: &str = "https://private-secret-origin.invalid";

fn make_png(frame: i32, w: u32, h: u32) -> Vec<u8> {
    let r = (frame.unsigned_abs() as u8)
        .wrapping_mul(37)
        .wrapping_add(13);
    let g = (frame.unsigned_abs() as u8)
        .wrapping_mul(73)
        .wrapping_add(29);
    let b = (frame.unsigned_abs() as u8)
        .wrapping_mul(19)
        .wrapping_add(97);
    let img = RgbaImage::from_pixel(w, h, Rgba([r, g, b, 255]));
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .expect("encode png");
    out
}

fn make_scene(len: usize, seed: u8) -> Vec<u8> {
    let mut data = vec![seed; len.max(16)];
    data[..7].copy_from_slice(b"BLENDER");
    data
}

fn make_spec(frames: Vec<i32>) -> RunSpec {
    RunSpec {
        worker: None,
        calibration: Calibration::Off,
        session: "peer-local-session".into(),
        job: None,
        recipe: Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 4,
        },
        frames,
        chunk_size: 1,
        extensions: Default::default(),
    }
}

fn make_selection(provider: &str, preset: &str, count: u32) -> CloudSelection {
    CloudSelection {
        provider: provider.into(),
        preset: preset.into(),
        count,
        image: None,
        keep_warm_s: None,
        max_usd_micro: None,
        cloud_only: true,
        region: None,
        volume_id: None,
        volume_mount: None,
    }
}

fn write_provider_config(
    config_dir: &Path,
    name: &str,
    image: &str,
    max_instances: u32,
    max_usd_per_hour: &str,
    max_total_usd: &str,
    max_lifetime_s: u64,
) -> Result<()> {
    let dir = billing::provider_dir(config_dir)?;
    let doc = serde_json::json!({
        "config": {
            "version": 1,
            "api_key_env": SENTINEL_KEY_ENV,
            "image": image,
            "namespace": "studio-ns",
            "funding_cap_usd": max_total_usd,
            "adapter": {
                "origin": SENTINEL_ORIGIN,
                "auth_header": SENTINEL_HEADER_TOKEN,
            },
            "presets": {
                "rtx4090": {
                    "gpu": "NVIDIA GeForce RTX 4090",
                    "vram_gb": 24,
                    "disk_gb": 50,
                    "region": "US-TX-3",
                    "cloud": "SECURE",
                    "max_usd_per_hour": "3.600000",
                    "volume_id": "vol_internal_1",
                    "volume_mount": "/runpod-volume"
                },
                "rtx5090": {
                    "gpu": "NVIDIA GeForce RTX 5090",
                    "vram_gb": 32,
                    "disk_gb": 80,
                    "region": "EU-RO-1",
                    "cloud": "SECURE",
                    "max_usd_per_hour": "6.000000"
                }
            },
            "limits": {
                "max_instances": max_instances,
                "max_usd_per_hour": max_usd_per_hour,
                "max_total_usd": max_total_usd,
                "idle_shutdown_s": 60,
                "max_lifetime_s": max_lifetime_s
            }
        },
        "project": "studio-prepaid"
    });
    let path = dir.join(format!("{name}.json"));
    ba_supervisor::durable::write_atomic(&path, &serde_json::to_vec_pretty(&doc)?)?;
    Ok(())
}

fn scan_dir_for_needles(root: &Path, needles: &[&str]) -> Result<Vec<PathBuf>> {
    let mut hits = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path)?;
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                let bytes = fs::read(&path)?;
                if needles.iter().any(|n| {
                    let nb = n.as_bytes();
                    !nb.is_empty() && bytes.windows(nb.len()).any(|w| w == nb)
                }) {
                    hits.push(path);
                }
            }
        }
    }
    Ok(hits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderMode {
    Fast,
    /// Block until `release` is notified or `stop` is cancelled.
    Hold,
    /// Fail every frame with `Reason::CyclesRender`.
    Fail,
}

#[derive(Clone)]
struct MockRenderer {
    mode: Arc<Mutex<RenderMode>>,
    started: Arc<Notify>,
    release: Arc<Notify>,
    started_count: Arc<AtomicUsize>,
}

impl Renderer for MockRenderer {
    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        _scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        self.started_count.fetch_add(1, Ordering::SeqCst);
        self.started.notify_waiters();
        let mode = *self.mode.lock().unwrap();
        match mode {
            RenderMode::Fast => Ok(make_png(unit.frame, recipe.width, recipe.height)),
            RenderMode::Hold => {
                tokio::select! {
                    _ = stop.cancelled() => Err(Reason::Cancelled),
                    _ = self.release.notified() => Ok(make_png(unit.frame, recipe.width, recipe.height)),
                }
            }
            RenderMode::Fail => Err(Reason::CyclesRender),
        }
    }
}

struct LivePod {
    tag: String,
    invite_id: String,
    worker: Arc<Worker<MockRenderer>>,
    task: JoinHandle<()>,
    _dir: TempDir,
}

struct MockCloudState {
    next_pod: u64,
    live_pods: BTreeMap<String, LivePod>,
    launched_images: Vec<String>,
    acquire_calls: usize,
    documents: BTreeMap<String, Id>,
    ready: bool,
    diagnostic: Option<String>,
    acquire_delay: Option<Duration>,
    finish_delay: Option<Duration>,
    home_addr: Option<EndpointAddr>,
}

/// Mock cloud adapter implementing [`CloudBrokerBackend`] on top of the REAL
/// `ba_supervisor::farm::cloud::Store` ledger and REAL ephemeral `Worker` pods.
#[derive(Clone)]
struct MockCloudBackend {
    home: Home,
    config_dir: PathBuf,
    state_dir: PathBuf,
    renderer: MockRenderer,
    state: Arc<Mutex<MockCloudState>>,
    /// Tracks whether `acquire` was ever entered (proves pre-upload rejection).
    acquired_any: Arc<AtomicBool>,
}

impl MockCloudBackend {
    fn set_home_addr(&self, addr: EndpointAddr) {
        self.state.lock().unwrap().home_addr = Some(addr);
    }

    fn set_ready(&self, ready: bool) {
        self.state.lock().unwrap().ready = ready;
    }

    fn set_diagnostic(&self, diag: Option<String>) {
        self.state.lock().unwrap().diagnostic = diag;
    }

    fn set_acquire_delay(&self, delay: Option<Duration>) {
        self.state.lock().unwrap().acquire_delay = delay;
    }

    fn set_finish_delay(&self, delay: Option<Duration>) {
        self.state.lock().unwrap().finish_delay = delay;
    }

    fn live_pod_count(&self) -> usize {
        self.state.lock().unwrap().live_pods.len()
    }

    fn launched_images(&self) -> Vec<String> {
        self.state.lock().unwrap().launched_images.clone()
    }

    fn acquire_calls(&self) -> usize {
        self.state.lock().unwrap().acquire_calls
    }

    fn document_for(&self, session: &str) -> Id {
        let mut st = self.state.lock().unwrap();
        *st.documents
            .entry(session.to_owned())
            .or_insert_with(ba_farm::random)
    }

    fn classify(msg: &str) -> BrokerErrorKind {
        let l = msg.to_ascii_lowercase();
        if l.contains("limit exceeded") || l.contains("exceeds --max-usd") {
            BrokerErrorKind::OverBudget
        } else {
            BrokerErrorKind::Unavailable
        }
    }

    fn load_catalog(&self) -> std::result::Result<Vec<ProviderSummary>, BrokerError> {
        let ready = self.state.lock().unwrap().ready;
        billing::provider_catalog(&self.state_dir, &self.config_dir, |env_name| {
            ready && env_name == SENTINEL_KEY_ENV
        })
        .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))
    }

    fn check_preflight(
        &self,
        session: &str,
        selection: &CloudSelection,
    ) -> std::result::Result<(ProviderSummary, PresetSummary), BrokerError> {
        let summary = self
            .load_catalog()?
            .into_iter()
            .find(|p| p.name == selection.provider)
            .ok_or_else(|| {
                BrokerError::new(
                    BrokerErrorKind::UnknownProvider,
                    format!("provider '{}' not installed on Home", selection.provider),
                )
            })?;
        let preset = summary
            .presets
            .iter()
            .find(|p| p.name == selection.preset)
            .cloned()
            .ok_or_else(|| {
                BrokerError::new(
                    BrokerErrorKind::UnknownPreset,
                    format!("unknown preset '{}'", selection.preset),
                )
            })?;
        if !summary.ready {
            return Err(BrokerError::new(
                BrokerErrorKind::Unavailable,
                format!(
                    "provider '{}' has no API key loaded on Home",
                    selection.provider
                ),
            ));
        }
        let store = billing::Store::open(&self.state_dir, &selection.provider)
            .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))?;
        let limits = billing::Limits {
            max_instances: summary.limits.max_instances,
            max_hourly_micro: summary.limits.max_hourly_micro,
            max_total_micro: summary.limits.max_total_micro,
            idle_shutdown_s: summary.limits.idle_shutdown_s,
            max_lifetime_s: summary.limits.max_lifetime_s,
        };
        let req = billing::Request {
            session,
            preset: &selection.preset,
            rate_micro: preset.max_usd_per_hour_micro,
            count: selection.count,
            keep_warm_s: selection.keep_warm_s.unwrap_or(0),
            now: now_secs(),
            max_usd_micro: selection.max_usd_micro,
        };
        store
            .ledger
            .plan(limits, req)
            .map_err(|e| BrokerError::new(Self::classify(&e.to_string()), e.to_string()))?;
        Ok((summary, preset))
    }

    async fn release_tags(&self, provider: &str, tags: &[String]) -> Result<()> {
        let mut removed = Vec::new();
        {
            let mut st = self.state.lock().unwrap();
            for tag in tags {
                if let Some(pod) = st.live_pods.remove(tag) {
                    removed.push(pod);
                }
            }
        }
        for pod in removed {
            let _ = self.home.revoke(&pod.invite_id);
            pod.task.abort();
            let _ = pod.task.await;
            let _ = pod.worker.shutdown().await;
            let mut store = billing::Store::open(&self.state_dir, provider)?;
            if store.ledger.instances.iter().any(|r| r.tag == pod.tag) {
                store.ledger.release(&pod.tag, now_secs())?;
                store.save()?;
            }
        }
        Ok(())
    }
}

struct MockLeaseGuard {
    backend: MockCloudBackend,
    provider: String,
    tags: Vec<String>,
    keep_warm: bool,
}

impl LeaseGuard for MockLeaseGuard {
    fn finish(self: Box<Self>, committed: bool) -> BoxFuture<'static, Result<()>> {
        Box::pin(async move {
            let finish_delay = self.backend.state.lock().unwrap().finish_delay;
            if let Some(delay) = finish_delay {
                sleep(delay).await;
            }
            if !committed || !self.keep_warm {
                self.backend
                    .release_tags(&self.provider, &self.tags)
                    .await?;
            }
            Ok(())
        })
    }
}

impl CloudBrokerBackend for MockCloudBackend {
    fn catalog(
        &self,
    ) -> BoxFuture<'static, std::result::Result<Vec<ProviderSummary>, BrokerError>> {
        let this = self.clone();
        Box::pin(async move { this.load_catalog() })
    }

    fn preflight(
        &self,
        peer: EndpointId,
        selection: CloudSelection,
    ) -> BoxFuture<'static, std::result::Result<ProviderSummary, BrokerError>> {
        let this = self.clone();
        Box::pin(async move {
            let session = format!("peer-{}", &peer.to_string()[..16]);
            Ok(this.check_preflight(&session, &selection)?.0)
        })
    }

    fn acquire(
        &self,
        peer: EndpointId,
        selection: CloudSelection,
        cancel: CancellationToken,
    ) -> BoxFuture<'static, std::result::Result<AcquiredLease, BrokerError>> {
        let this = self.clone();
        Box::pin(async move {
            this.acquired_any.store(true, Ordering::SeqCst);
            let (home_addr, diag, acquire_delay) = {
                let mut st = this.state.lock().unwrap();
                st.acquire_calls += 1;
                (
                    st.home_addr.clone().expect("home addr set"),
                    st.diagnostic.clone(),
                    st.acquire_delay,
                )
            };
            if let Some(delay) = acquire_delay {
                tokio::select! {
                    _ = cancel.cancelled() => {
                        return Err(BrokerError::new(
                            BrokerErrorKind::Cancelled,
                            "mock acquire cancelled during provisioning delay",
                        ));
                    }
                    _ = sleep(delay) => {}
                }
            }
            let session = format!("peer-{}", &peer.to_string()[..16]);
            let (summary, preset) = this.check_preflight(&session, &selection)?;
            let image = selection
                .image
                .clone()
                .unwrap_or_else(|| summary.image.clone());
            let document = this.document_for(&session);
            let limits = billing::Limits {
                max_instances: summary.limits.max_instances,
                max_hourly_micro: summary.limits.max_hourly_micro,
                max_total_micro: summary.limits.max_total_micro,
                idle_shutdown_s: summary.limits.idle_shutdown_s,
                max_lifetime_s: summary.limits.max_lifetime_s,
            };

            let mut tags = Vec::new();
            let mut invite_ids = Vec::new();
            for _ in 0..selection.count {
                if cancel.is_cancelled() {
                    let _ = this.release_tags(&selection.provider, &tags).await;
                    return Err(BrokerError::new(BrokerErrorKind::Cancelled, "cancelled"));
                }
                let (invite_id, token) = this
                    .home
                    .invite(&session, document, home_addr.clone(), limits.max_lifetime_s)
                    .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))?;
                let tag = {
                    let mut store = billing::Store::open(&this.state_dir, &selection.provider)
                        .map_err(|e| {
                            BrokerError::new(BrokerErrorKind::Unavailable, e.to_string())
                        })?;
                    let req = billing::Request {
                        session: &session,
                        preset: &selection.preset,
                        rate_micro: preset.max_usd_per_hour_micro,
                        count: 1,
                        keep_warm_s: selection.keep_warm_s.unwrap_or(0),
                        now: now_secs(),
                        max_usd_micro: selection.max_usd_micro,
                    };
                    let tag = match store.ledger.reserve(limits, req, &invite_id) {
                        Ok(t) => t,
                        Err(e) => {
                            let _ = this.home.revoke(&invite_id);
                            drop(store);
                            let _ = this.release_tags(&selection.provider, &tags).await;
                            let msg = e.to_string();
                            return Err(BrokerError::new(Self::classify(&msg), msg));
                        }
                    };
                    let pod_num = {
                        let mut st = this.state.lock().unwrap();
                        st.next_pod += 1;
                        st.launched_images.push(image.clone());
                        st.next_pod
                    };
                    let row = store.ledger.instances.last_mut().unwrap();
                    row.id = Some(format!("mock-pod-{pod_num}"));
                    row.observed_live = true;
                    store.save().map_err(|e| {
                        BrokerError::new(BrokerErrorKind::Unavailable, e.to_string())
                    })?;
                    tag
                };

                // Spawn a real ephemeral Worker connected to Home via `token`.
                let pod_dir = tempfile::tempdir()
                    .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))?;
                let trust =
                    Trust::fixture(&pod_dir.path().join("id"), Role::Worker, ba_farm::random())
                        .map_err(|e| {
                            BrokerError::new(BrokerErrorKind::Unavailable, e.to_string())
                        })?;
                let worker = Arc::new(
                    Worker::bind_with_cache(
                        trust,
                        LAN,
                        pod_dir.path().join("cache"),
                        CPU,
                        this.renderer.clone(),
                        ba_farm::store::Config::default().with_shared_cache_dir(None),
                    )
                    .await
                    .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))?,
                );
                let sess = worker
                    .connect(Some(&token))
                    .await
                    .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))?;
                let w_clone = worker.clone();
                let task = tokio::spawn(async move {
                    let _ = w_clone.serve(sess).await;
                });
                this.state.lock().unwrap().live_pods.insert(
                    tag.clone(),
                    LivePod {
                        tag: tag.clone(),
                        invite_id: invite_id.clone(),
                        worker,
                        task,
                        _dir: pod_dir,
                    },
                );
                tags.push(tag);
                invite_ids.push(invite_id);
            }

            // Wait until every spawned pod reports `idle` on Home.
            let deadline = tokio::time::Instant::now() + WAIT;
            loop {
                if cancel.is_cancelled() {
                    let _ = this.release_tags(&selection.provider, &tags).await;
                    return Err(BrokerError::new(BrokerErrorKind::Cancelled, "cancelled"));
                }
                if invite_ids
                    .iter()
                    .all(|id| this.home.invite_state(id) == "idle")
                {
                    break;
                }
                if tokio::time::Instant::now() >= deadline {
                    let _ = this.release_tags(&selection.provider, &tags).await;
                    return Err(BrokerError::new(
                        BrokerErrorKind::Unavailable,
                        "mock cloud pod did not become idle",
                    ));
                }
                sleep(Duration::from_millis(20)).await;
            }

            Ok(AcquiredLease {
                session,
                document,
                invite_ids,
                image,
                reused_pods: 0,
                diagnostics: diag.into_iter().collect(),
                guard: Box::new(MockLeaseGuard {
                    backend: this,
                    provider: selection.provider,
                    tags,
                    keep_warm: selection.keep_warm_s.is_some_and(|s| s > 0),
                }),
            })
        })
    }
}

struct Cluster {
    _root: TempDir,
    home_config: PathBuf,
    home_state: PathBuf,
    home: Home,
    server: Server,
    home_addr: EndpointAddr,
    backend: MockCloudBackend,
    renderer: MockRenderer,
    peer_dir: PathBuf,
    peer: Arc<Worker<MockRenderer>>,
    peer_task: JoinHandle<()>,
}

impl Cluster {
    async fn start(
        max_instances: u32,
        max_usd_per_hour: &str,
        max_total_usd: &str,
        max_lifetime_s: u64,
    ) -> Result<Self> {
        Self::start_with_heartbeat(
            max_instances,
            max_usd_per_hour,
            max_total_usd,
            max_lifetime_s,
            None,
        )
        .await
    }

    async fn start_with_heartbeat(
        max_instances: u32,
        max_usd_per_hour: &str,
        max_total_usd: &str,
        max_lifetime_s: u64,
        heartbeat: Option<Duration>,
    ) -> Result<Self> {
        let root = tempfile::tempdir()?;
        let home_config = root.path().join("home-cfg");
        let home_state = root.path().join("home-state");
        let peer_dir = root.path().join("peer-b");
        fs::create_dir_all(&home_config)?;
        fs::create_dir_all(home_state.join("runs"))?;
        fs::create_dir_all(&peer_dir)?;

        write_provider_config(
            &home_config,
            "studio",
            "ghcr.io/anomalyco/baku-worker:v1",
            max_instances,
            max_usd_per_hour,
            max_total_usd,
            max_lifetime_s,
        )?;
        // Initialize Home's ledger on disk.
        billing::Store::open(&home_state, "studio")?.save()?;

        let state = Arc::new(Mutex::new(MockCloudState {
            next_pod: 0,
            live_pods: BTreeMap::new(),
            launched_images: Vec::new(),
            acquire_calls: 0,
            documents: BTreeMap::new(),
            ready: true,
            diagnostic: None,
            acquire_delay: None,
            finish_delay: None,
            home_addr: None,
        }));
        let doc_state = state.clone();
        let home_trust = Trust::fixture(&home_config.join("trust"), Role::Home, [0x01; 32])?;
        let home = Home::new(home_trust, home_state.join("runs"), vec![CPU])?
            .with_generation_check(|_, g| g == LAN_GEN)
            .with_document_check(move |name, doc| {
                doc_state
                    .lock()
                    .unwrap()
                    .documents
                    .get(name)
                    .is_some_and(|&d| d == doc)
            });

        let renderer = MockRenderer {
            mode: Arc::new(Mutex::new(RenderMode::Fast)),
            started: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            started_count: Arc::new(AtomicUsize::new(0)),
        };
        let backend = MockCloudBackend {
            home: home.clone(),
            config_dir: home_config.clone(),
            state_dir: home_state.clone(),
            renderer: renderer.clone(),
            state,
            acquired_any: Arc::new(AtomicBool::new(false)),
        };
        let mut service = CloudBrokerService::new(
            home.clone(),
            Arc::new(backend.clone()),
            home_state.join("stage"),
        );
        if let Some(interval) = heartbeat {
            service = service.with_heartbeat(interval);
        }
        let server = home
            .listen_with(LAN, 0, |router| service.register(router))
            .await?;
        let home_addr = server.address()?;
        backend.set_home_addr(home_addr.clone());

        // Pair secretless Peer B (zero provider configs, zero API keys).
        let peer_trust = Trust::fixture(&peer_dir.join("trust"), Role::Worker, [0x02; 32])?;
        let peer = Arc::new(
            Worker::bind_with_cache(
                peer_trust,
                LAN,
                peer_dir.join("cache"),
                CPU,
                renderer.clone(),
                ba_farm::store::Config::default().with_shared_cache_dir(None),
            )
            .await?,
        );
        let invite = home
            .host(peer.id(), LAN_GEN, home_addr.clone())?
            .context("expected pairing invite")?;
        let sess = peer.connect(Some(&invite.encode())).await?;
        let p_clone = peer.clone();
        let peer_task = tokio::spawn(async move {
            let _ = p_clone.serve(sess).await;
        });

        Ok(Self {
            _root: root,
            home_config,
            home_state,
            home,
            server,
            home_addr,
            backend,
            renderer,
            peer_dir,
            peer,
            peer_task,
        })
    }

    async fn wait_clean(&self) -> Result<()> {
        timeout(WAIT, async {
            loop {
                let pods = self.backend.live_pod_count();
                let rows = billing::Store::open(&self.home_state, "studio")
                    .map(|s| s.ledger.instances.len())
                    .unwrap_or(usize::MAX);
                if pods == 0 && rows == 0 {
                    return;
                }
                sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .context("timed out waiting for 0 live pods and 0 ledger rows")
    }

    async fn shutdown(self) -> Result<()> {
        self.peer_task.abort();
        let _ = self.peer_task.await;
        let _ = self.peer.shutdown().await;
        let _ = self.server.shutdown().await;
        Ok(())
    }
}

#[test]
fn pbt_bcb1_codec_roundtrip_and_strict_rejection() {
    let gen_case = r#gen::tuple((
        r#gen::bytes_len(32),
        r#gen::u32_range(1..=32),
        r#gen::u64_range(1..=100_000_000),
        r#gen::u64_range(1..=100_000_000),
        r#gen::bool(),
        r#gen::u8_range(0..=3),
    ));
    property(
        gen_case,
        |cx, (home_raw, count, hourly, total, ready, fault)| {
            let home_id: [u8; 32] = home_raw.try_into().unwrap();
            let cat = ProviderCatalog {
                home_id,
                providers: vec![ProviderSummary {
                    name: "studio".into(),
                    image: format!("ghcr.io/anomalyco/baku-worker:v{count}"),
                    ready,
                    presets: vec![PresetSummary {
                        name: "rtx4090".into(),
                        gpu: "RTX 4090".into(),
                        vram_gb: 24,
                        disk_gb: 50,
                        region: "US-TX-3".into(),
                        cloud: "SECURE".into(),
                        max_usd_per_hour_micro: hourly,
                        has_volume: ready,
                    }],
                    limits: LimitsSummary {
                        max_instances: count,
                        max_hourly_micro: hourly,
                        max_total_micro: total,
                        idle_shutdown_s: 60,
                        max_lifetime_s: 600,
                    },
                    budget: BudgetSummary {
                        active_pods: 0,
                        retiring_pods: 0,
                        active_hourly_micro: 0,
                        spent_micro: 0,
                        reserved_micro: 0,
                        remaining_total_micro: total,
                        remaining_hourly_micro: hourly,
                    },
                }],
            };
            let frame = ResponseFrame::Catalog(cat.clone()).encode().unwrap();
            assert_eq!(&frame[..4], &MAGIC);
            assert_eq!(frame[4], VERSION);
            let mut hdr = [0u8; HEADER_LEN];
            hdr.copy_from_slice(&frame[..HEADER_LEN]);
            let (tag, len) = decode_header(&hdr).unwrap();
            assert_eq!(len as usize, frame.len() - HEADER_LEN);
            assert_eq!(
                ResponseFrame::decode_body(tag, &frame[HEADER_LEN..]).unwrap(),
                ResponseFrame::Catalog(cat)
            );

            // Also round-trip SubmitJob header.
            let submit = RequestFrame::SubmitJob(Box::new(SubmitHeader {
                selection: CloudSelection {
                    provider: "studio".into(),
                    preset: "rtx4090".into(),
                    count,
                    image: ready.then(|| "repo/img:tag".into()),
                    keep_warm_s: ready.then_some(120),
                    max_usd_micro: Some(total),
                    cloud_only: true,
                    region: None,
                    volume_id: None,
                    volume_mount: None,
                },
                scene_label: Some("shot.blend".into()),
                spec: make_spec(vec![1, 2, 3]),
                scene_len: 1024,
                scene_sha256: home_id,
                ext_bundles: Vec::new(),
            }));
            let sframe = submit.encode().unwrap();
            let mut shdr = [0u8; HEADER_LEN];
            shdr.copy_from_slice(&sframe[..HEADER_LEN]);
            let (stag, slen) = decode_header(&shdr).unwrap();
            assert_eq!(slen as usize, sframe.len() - HEADER_LEN);
            assert_eq!(
                RequestFrame::decode_body(stag, &sframe[HEADER_LEN..]).unwrap(),
                submit
            );

            let prog = ResponseFrame::Progress(ProgressInfo {
                phase: match fault {
                    0 => ProgressPhase::Uploading,
                    1 => ProgressPhase::Provisioning,
                    2 => ProgressPhase::Staging,
                    _ => ProgressPhase::Running,
                },
                uploaded_bytes: 554_000_000,
                peer_bytes: 42_000,
                done: 1,
                total: 4,
            });
            let pframe = prog.encode().unwrap();
            let mut phdr = [0u8; HEADER_LEN];
            phdr.copy_from_slice(&pframe[..HEADER_LEN]);
            let (ptag, plen) = decode_header(&phdr).unwrap();
            assert_eq!(plen as usize, pframe.len() - HEADER_LEN);
            assert_eq!(
                ResponseFrame::decode_body(ptag, &pframe[HEADER_LEN..]).unwrap(),
                prog
            );

            // Strict rejection of corrupted headers/bodies.
            match fault {
                0 => {
                    cx.collect("bad_magic");
                    let mut bad = hdr;
                    bad[0] ^= 0xff;
                    assert!(decode_header(&bad).is_err());
                }
                1 => {
                    cx.collect("bad_version");
                    let mut bad = hdr;
                    bad[4] = VERSION.wrapping_add(1);
                    assert!(decode_header(&bad).is_err());
                }
                2 => {
                    cx.collect("truncated");
                    assert!(
                        ResponseFrame::decode_body(tag, &frame[HEADER_LEN..frame.len() - 1])
                            .is_err()
                    );
                }
                _ => {
                    cx.collect("trailing");
                    let mut body = frame[HEADER_LEN..].to_vec();
                    body.push(0);
                    assert!(ResponseFrame::decode_body(tag, &body).is_err());
                }
            }
        },
    )
    .property_id("P-FARM-CB-1")
    .title("BCB1 binary frames round-trip and strictly reject malformed input")
    .check();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn secretless_peer_discovers_catalog_with_zero_secrets_on_wire_or_disk() -> Result<()> {
    let c = Cluster::start(4, "20.0", "50.0", 600).await?;

    // Inspect raw BCB1 bytes straight off the QUIC stream.
    let conn = cloud_broker::connect(LAN, &c.peer.endpoint(), c.home_addr.clone(), WAIT).await?;
    assert_eq!(conn.alpn(), ALPN);
    let (mut send, mut recv) = conn.open_bi().await?;
    let req_bytes = RequestFrame::ListProviders.encode().unwrap();
    send.write_all(&req_bytes).await?;
    send.finish()?;
    let raw_wire = recv.read_to_end(1024 * 1024).await?;
    conn.close(0u32.into(), b"end");

    assert_eq!(
        &raw_wire[..4],
        b"BCB1",
        "wire must be BCB1 binary, not JSON"
    );
    let forbidden = [
        SENTINEL_SECRET,
        SENTINEL_KEY_ENV,
        SENTINEL_HEADER_TOKEN,
        SENTINEL_ORIGIN,
        "api_key_env",
        "auth_header",
    ];
    for needle in forbidden {
        let nb = needle.as_bytes();
        ensure!(
            !raw_wire.windows(nb.len()).any(|w| w == nb),
            "forbidden secret/metadata '{needle}' appeared on BCB1 wire!"
        );
    }

    // Typed client call.
    let cat = cloud_broker::list_providers(LAN, &c.peer.endpoint(), c.home_addr.clone()).await?;
    assert_eq!(cat.home_id, *c.home.id().as_bytes());
    assert_eq!(cat.providers.len(), 1);
    let studio = &cat.providers[0];
    assert_eq!(studio.name, "studio");
    assert_eq!(studio.image, "ghcr.io/anomalyco/baku-worker:v1");
    assert!(studio.ready);
    assert_eq!(studio.presets.len(), 2);
    assert_eq!(studio.limits.max_instances, 4);
    assert_eq!(studio.budget.active_pods, 0);
    assert_eq!(studio.budget.remaining_total_micro, 50_000_000);

    // Zero secrets or provider configs on Peer B's disk.
    let leaks = scan_dir_for_needles(&c.peer_dir, &forbidden)?;
    ensure!(leaks.is_empty(), "secret leaked to Peer B disk: {leaks:?}");
    ensure!(!c.peer_dir.join("farm/providers").exists());

    c.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn peer_submits_multiframe_render_and_image_update_propagates() -> Result<()> {
    let c = Cluster::start(4, "20.0", "50.0", 600).await?;
    c.backend
        .set_diagnostic(Some("unredacted-provider-note: placed in US-TX-3".into()));

    let frames = vec![1, 2, 3, 4];
    let mut received: BTreeMap<i32, Vec<u8>> = BTreeMap::new();
    let mut diags = Vec::new();
    let outcome = timeout(
        WAIT,
        cloud_broker::submit_job(
            LAN,
            &c.peer.endpoint(),
            c.home_addr.clone(),
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 2),
                scene_label: Some("hero.blend".into()),
                spec: make_spec(frames.clone()),
                scene: SceneSource::Bytes(make_scene(40_000, 0x5a)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |ev| {
                match ev {
                    ClientEvent::Accepted(info) => {
                        assert_eq!(info.image, "ghcr.io/anomalyco/baku-worker:v1");
                        assert_eq!(info.pods, 2);
                    }
                    ClientEvent::Progress(_) => {}
                    ClientEvent::Diagnostic(d) => diags.push(d),
                    ClientEvent::VerifiedFrame { meta, data } => {
                        assert_eq!(sha256(&data), meta.sha256);
                        received.insert(meta.unit.frame, data);
                    }
                }
                Ok(())
            },
        ),
    )
    .await??;

    assert_eq!(outcome.complete.verified_frames, 4);
    assert_eq!(received.keys().copied().collect::<Vec<_>>(), frames);
    for &f in &frames {
        let expected = image::load_from_memory(&make_png(f, 16, 16))?.into_rgba8();
        let actual = image::load_from_memory(&received[&f])?.into_rgba8();
        assert_eq!(actual, expected, "frame {f} pixels mismatch");
    }
    assert!(
        diags
            .iter()
            .any(|d| d.contains("unredacted-provider-note: placed in US-TX-3")),
        "expected unredacted diagnostic, got {diags:?}"
    );

    // Home's single authoritative ledger is settled immediately upon return.
    let store = billing::Store::open(&c.home_state, "studio")?;
    assert!(store.ledger.instances.is_empty(), "pods must be retired");
    assert!(
        store.ledger.spent_micro > 0,
        "Home ledger must record settled spend"
    );
    let spent_after_first = store.ledger.spent_micro;
    drop(store);
    assert_eq!(c.backend.live_pod_count(), 0);

    // Update worker image ONCE on Home -> propagates immediately to Peer B!
    write_provider_config(
        &c.home_config,
        "studio",
        "ghcr.io/anomalyco/baku-worker:v2-updated",
        4,
        "20.0",
        "50.0",
        600,
    )?;
    let cat = cloud_broker::list_providers(LAN, &c.peer.endpoint(), c.home_addr.clone()).await?;
    assert_eq!(
        cat.providers[0].image,
        "ghcr.io/anomalyco/baku-worker:v2-updated"
    );
    assert_eq!(cat.providers[0].budget.spent_micro, spent_after_first);

    let outcome2 = timeout(
        WAIT,
        cloud_broker::submit_job(
            LAN,
            &c.peer.endpoint(),
            c.home_addr.clone(),
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: Some("hero-v2.blend".into()),
                spec: make_spec(vec![10, 11]),
                scene: SceneSource::Bytes(make_scene(8_192, 0x7b)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |_| Ok(()),
        ),
    )
    .await??;
    assert_eq!(
        outcome2.accepted.image,
        "ghcr.io/anomalyco/baku-worker:v2-updated"
    );
    assert_eq!(
        c.backend.launched_images().last().map(String::as_str),
        Some("ghcr.io/anomalyco/baku-worker:v2-updated")
    );
    let store2 = billing::Store::open(&c.home_state, "studio")?;
    assert!(store2.ledger.spent_micro > spent_after_first);
    assert!(store2.ledger.instances.is_empty());

    // Still zero secrets/ledgers on Peer B's disk.
    let leaks = scan_dir_for_needles(&c.peer_dir, &[SENTINEL_SECRET, SENTINEL_KEY_ENV])?;
    ensure!(leaks.is_empty(), "leaks on Peer B: {leaks:?}");

    c.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unified_ledger_enforces_caps_across_concurrent_home_and_peer_jobs() -> Result<()> {
    // max_instances = 2, max_usd_per_hour = 7.20 (2 x rtx4090 @ 3.60), max_total_usd = 5.00
    let c = Cluster::start(2, "7.20", "5.00", 600).await?;

    // Simulate a live local Home A job holding 1 of the 2 instances on the SAME ledger.
    let limits = billing::Limits {
        max_instances: 2,
        max_hourly_micro: 7_200_000,
        max_total_micro: 5_000_000,
        idle_shutdown_s: 60,
        max_lifetime_s: 600,
    };
    let home_tag = {
        let mut store = billing::Store::open(&c.home_state, "studio")?;
        let tag = store.ledger.reserve(
            limits,
            billing::Request {
                session: "home-local-shot",
                preset: "rtx4090",
                rate_micro: 3_600_000,
                count: 1,
                keep_warm_s: 0,
                now: now_secs(),
                max_usd_micro: None,
            },
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        )?;
        store.ledger.instances.last_mut().unwrap().id = Some("home-local-pod-1".into());
        store.save()?;
        tag
    };

    // Peer B sees Home A's active pod in the non-secret budget summary.
    let cat = cloud_broker::list_providers(LAN, &c.peer.endpoint(), c.home_addr.clone()).await?;
    assert_eq!(cat.providers[0].budget.active_pods, 1);
    assert_eq!(cat.providers[0].budget.active_hourly_micro, 3_600_000);

    // 1. Peer B asking for 2 pods exceeds max_instances (1 + 2 > 2) -> rejected BEFORE acquire!
    let err = cloud_broker::submit_job(
        LAN,
        &c.peer.endpoint(),
        c.home_addr.clone(),
        SubmitRequest {
            selection: make_selection("studio", "rtx4090", 2),
            scene_label: None,
            spec: make_spec(vec![1]),
            scene: SceneSource::Bytes(make_scene(1024, 1)),
            ext_bundles: Vec::new(),
        },
        CancellationToken::new(),
        |_| Ok(()),
    )
    .await
    .expect_err("must reject over max_instances");
    assert_eq!(err.kind, BrokerErrorKind::OverBudget, "{err}");
    assert_eq!(c.backend.acquire_calls(), 0, "must reject in preflight");

    // 2. Peer B asking for 1 x rtx5090 (6.00/h) exceeds max_usd_per_hour (3.60 + 6.00 > 7.20)!
    let err = cloud_broker::submit_job(
        LAN,
        &c.peer.endpoint(),
        c.home_addr.clone(),
        SubmitRequest {
            selection: make_selection("studio", "rtx5090", 1),
            scene_label: None,
            spec: make_spec(vec![1]),
            scene: SceneSource::Bytes(make_scene(1024, 2)),
            ext_bundles: Vec::new(),
        },
        CancellationToken::new(),
        |_| Ok(()),
    )
    .await
    .expect_err("must reject over max_usd_per_hour");
    assert_eq!(err.kind, BrokerErrorKind::OverBudget, "{err}");
    assert_eq!(c.backend.acquire_calls(), 0);

    // 3. Peer B asking for 1 x rtx4090 with tiny --max-usd is rejected!
    let mut tight = make_selection("studio", "rtx4090", 1);
    tight.max_usd_micro = Some(100);
    let err = cloud_broker::submit_job(
        LAN,
        &c.peer.endpoint(),
        c.home_addr.clone(),
        SubmitRequest {
            selection: tight,
            scene_label: None,
            spec: make_spec(vec![1]),
            scene: SceneSource::Bytes(make_scene(1024, 3)),
            ext_bundles: Vec::new(),
        },
        CancellationToken::new(),
        |_| Ok(()),
    )
    .await
    .expect_err("must reject over --max-usd");
    assert_eq!(err.kind, BrokerErrorKind::OverBudget, "{err}");

    // 4. Peer B asking for 1 x rtx4090 fits alongside Home A's 1 pod (1 + 1 == 2)!
    let mut seen = BTreeSet::new();
    let ok = timeout(
        WAIT,
        cloud_broker::submit_job(
            LAN,
            &c.peer.endpoint(),
            c.home_addr.clone(),
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: None,
                spec: make_spec(vec![1, 2]),
                scene: SceneSource::Bytes(make_scene(2048, 4)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |ev| {
                if let ClientEvent::VerifiedFrame { meta, .. } = ev {
                    seen.insert(meta.unit.frame);
                }
                Ok(())
            },
        ),
    )
    .await??;
    assert_eq!(ok.complete.verified_frames, 2);
    assert_eq!(seen, BTreeSet::from([1, 2]));

    // Home A's own pod is still untouched in the ledger; release it now.
    {
        let mut store = billing::Store::open(&c.home_state, "studio")?;
        assert_eq!(store.ledger.instances.len(), 1);
        assert_eq!(store.ledger.instances[0].tag, home_tag);
        store.ledger.release(&home_tag, now_secs())?;
        store.save()?;
    }

    // 5. Now Peer B can lease both pods (2/2)!
    let ok2 = timeout(
        WAIT,
        cloud_broker::submit_job(
            LAN,
            &c.peer.endpoint(),
            c.home_addr.clone(),
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 2),
                scene_label: None,
                spec: make_spec(vec![5, 6]),
                scene: SceneSource::Bytes(make_scene(2048, 5)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |_| Ok(()),
        ),
    )
    .await??;
    assert_eq!(ok2.accepted.pods, 2);
    c.wait_clean().await?;

    // 6. Exhaust max_total_usd -> Peer B rejected with OverBudget.
    write_provider_config(
        &c.home_config,
        "studio",
        "ghcr.io/anomalyco/baku-worker:v1",
        2,
        "7.20",
        "0.10",
        600,
    )?;
    let err = cloud_broker::submit_job(
        LAN,
        &c.peer.endpoint(),
        c.home_addr.clone(),
        SubmitRequest {
            selection: make_selection("studio", "rtx4090", 1),
            scene_label: None,
            spec: make_spec(vec![1]),
            scene: SceneSource::Bytes(make_scene(1024, 6)),
            ext_bundles: Vec::new(),
        },
        CancellationToken::new(),
        |_| Ok(()),
    )
    .await
    .expect_err("must reject over max_total_usd");
    assert_eq!(err.kind, BrokerErrorKind::OverBudget, "{err}");

    c.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unpaired_revoked_and_ephemeral_cloud_peers_are_rejected_loudly() -> Result<()> {
    let c = Cluster::start(2, "10.0", "20.0", 600).await?;

    // 1. Unpaired stranger endpoint -> Unauthorized.
    let stranger_key = ba_farm::iroh::SecretKey::from_bytes(&[0x99; 32]);
    let stranger_ep = LAN.bind(stranger_key).await?;
    let err = cloud_broker::list_providers(LAN, &stranger_ep, c.home_addr.clone())
        .await
        .expect_err("unpaired peer must be rejected");
    assert_eq!(err.kind, BrokerErrorKind::Unauthorized, "{err}");
    assert!(err.message.contains("not a paired LAN peer"), "{err}");
    stranger_ep.close().await;

    // 2. Ephemeral cloud worker (paired via cloud invite, NOT LAN Trust) -> Unauthorized.
    let doc = c.backend.document_for("cloud-only-check");
    let (inv_id, token) = c
        .home
        .invite("cloud-only-check", doc, c.home_addr.clone(), 300)?;
    let eph_dir = tempfile::tempdir()?;
    let eph_trust = Trust::fixture(&eph_dir.path().join("id"), Role::Worker, [0x77; 32])?;
    let eph = Worker::bind_with_cache(
        eph_trust,
        LAN,
        eph_dir.path().join("cache"),
        CPU,
        c.renderer.clone(),
        ba_farm::store::Config::default().with_shared_cache_dir(None),
    )
    .await?;
    let _eph_sess = eph.connect(Some(&token)).await?;
    let err = cloud_broker::list_providers(LAN, &eph.endpoint(), c.home_addr.clone())
        .await
        .expect_err("ephemeral cloud pod must not access cloud-broker RPC");
    assert_eq!(err.kind, BrokerErrorKind::Unauthorized, "{err}");
    let _ = c.home.revoke(&inv_id);
    let _ = eph.shutdown().await;

    // 3. Revoke paired Peer B -> Revoked on both list_providers and submit_job.
    assert!(c.home.revoke(&c.peer.id().to_string())?);
    let err = cloud_broker::list_providers(LAN, &c.peer.endpoint(), c.home_addr.clone())
        .await
        .expect_err("revoked peer must be rejected on list_providers");
    assert_eq!(err.kind, BrokerErrorKind::Revoked, "{err}");
    assert!(err.message.contains("revoked"), "{err}");

    let err = cloud_broker::submit_job(
        LAN,
        &c.peer.endpoint(),
        c.home_addr.clone(),
        SubmitRequest {
            selection: make_selection("studio", "rtx4090", 1),
            scene_label: None,
            spec: make_spec(vec![1]),
            scene: SceneSource::Bytes(make_scene(1024, 9)),
            ext_bundles: Vec::new(),
        },
        CancellationToken::new(),
        |_| Ok(()),
    )
    .await
    .expect_err("revoked peer must be rejected on submit_job");
    assert_eq!(err.kind, BrokerErrorKind::Revoked, "{err}");

    c.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_disconnect_failure_and_midjob_revoke_leave_zero_leaks() -> Result<()> {
    let c = Cluster::start(2, "20.0", "50.0", 600).await?;

    // 1. Explicit cancel mid-job.
    *c.renderer.mode.lock().unwrap() = RenderMode::Hold;
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let started = c.renderer.started.clone();
    let started_count = c.renderer.started_count.clone();
    let ep = c.peer.endpoint();
    let addr = c.home_addr.clone();
    let job = tokio::spawn(async move {
        cloud_broker::submit_job(
            LAN,
            &ep,
            addr,
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: None,
                spec: make_spec(vec![1, 2, 3]),
                scene: SceneSource::Bytes(make_scene(4096, 1)),
                ext_bundles: Vec::new(),
            },
            cancel,
            |_| Ok(()),
        )
        .await
    });
    timeout(WAIT, async {
        while started_count.load(Ordering::SeqCst) == 0 {
            started.notified().await;
        }
    })
    .await?;
    assert_eq!(c.backend.live_pod_count(), 1);
    cancel_trigger.cancel();
    let err = timeout(WAIT, job).await??.expect_err("must cancel");
    assert_eq!(err.kind, BrokerErrorKind::Cancelled);
    c.wait_clean().await?;

    // 2. Abrupt QUIC disconnect mid-job (raw connection close without Cancel frame).
    let before = started_count.load(Ordering::SeqCst);
    let scene = make_scene(2048, 2);
    let conn = cloud_broker::connect(LAN, &c.peer.endpoint(), c.home_addr.clone(), WAIT).await?;
    let (mut send, mut recv) = conn.open_bi().await?;
    let hdr = RequestFrame::SubmitJob(Box::new(SubmitHeader {
        selection: make_selection("studio", "rtx4090", 1),
        scene_label: None,
        spec: make_spec(vec![1, 2]),
        scene_len: scene.len() as u64,
        scene_sha256: sha256(&scene),
        ext_bundles: Vec::new(),
    }))
    .encode()
    .unwrap();
    send.write_all(&hdr).await?;
    let mut ready_hdr = [0u8; HEADER_LEN];
    recv.read_exact(&mut ready_hdr).await?;
    let (tag, len) = decode_header(&ready_hdr).unwrap();
    assert_eq!(tag, cloud_broker::TAG_UPLOAD_READY);
    assert_eq!(len, 0);
    send.write_all(&scene).await?;
    timeout(WAIT, async {
        while started_count.load(Ordering::SeqCst) == before {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await?;
    assert_eq!(c.backend.live_pod_count(), 1);
    conn.close(99u32.into(), b"abrupt-drop");
    drop(send);
    drop(recv);
    c.wait_clean().await?;

    // 3. Render failure mid-job -> RenderFailed + 0 leaked pods.
    *c.renderer.mode.lock().unwrap() = RenderMode::Fail;
    let err = timeout(
        WAIT,
        cloud_broker::submit_job(
            LAN,
            &c.peer.endpoint(),
            c.home_addr.clone(),
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: None,
                spec: make_spec(vec![1]),
                scene: SceneSource::Bytes(make_scene(2048, 3)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |_| Ok(()),
        ),
    )
    .await?
    .expect_err("failing render must return error");
    assert_eq!(err.kind, BrokerErrorKind::RenderFailed, "{err}");
    c.wait_clean().await?;

    // 4. Missing required extension -> MissingExtension + 0 leaked pods.
    *c.renderer.mode.lock().unwrap() = RenderMode::Fast;
    let mut ext_spec = make_spec(vec![1]);
    ext_spec.extensions.required.push(ExtRequirement {
        id: "nonexistent.ext.v99".into(),
        eval_ids: vec!["eval.missing".into()],
        provenance: None,
    });
    let err = timeout(
        WAIT,
        cloud_broker::submit_job(
            LAN,
            &c.peer.endpoint(),
            c.home_addr.clone(),
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: None,
                spec: ext_spec,
                scene: SceneSource::Bytes(make_scene(2048, 4)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |_| Ok(()),
        ),
    )
    .await?
    .expect_err("missing extension must return error");
    assert_eq!(err.kind, BrokerErrorKind::MissingExtension, "{err}");
    assert!(err.message.contains("nonexistent.ext.v99"), "{err}");
    c.wait_clean().await?;

    // 5. Unready provider (no API key loaded on Home) -> Unavailable + 0 leaked pods.
    c.backend.set_ready(false);
    let err = cloud_broker::submit_job(
        LAN,
        &c.peer.endpoint(),
        c.home_addr.clone(),
        SubmitRequest {
            selection: make_selection("studio", "rtx4090", 1),
            scene_label: None,
            spec: make_spec(vec![1]),
            scene: SceneSource::Bytes(make_scene(1024, 5)),
            ext_bundles: Vec::new(),
        },
        CancellationToken::new(),
        |_| Ok(()),
    )
    .await
    .expect_err("unready provider must fail");
    assert_eq!(err.kind, BrokerErrorKind::Unavailable, "{err}");
    c.backend.set_ready(true);

    // 6. Mid-job revocation of Peer B -> Revoked + 0 leaked pods.
    *c.renderer.mode.lock().unwrap() = RenderMode::Hold;
    let before_rev = started_count.load(Ordering::SeqCst);
    let ep = c.peer.endpoint();
    let addr = c.home_addr.clone();
    let job = tokio::spawn(async move {
        cloud_broker::submit_job(
            LAN,
            &ep,
            addr,
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: None,
                spec: make_spec(vec![1, 2]),
                scene: SceneSource::Bytes(make_scene(2048, 6)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |_| Ok(()),
        )
        .await
    });
    timeout(WAIT, async {
        while started_count.load(Ordering::SeqCst) == before_rev {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await?;
    assert!(c.home.revoke(&c.peer.id().to_string())?);
    let err = timeout(WAIT, job)
        .await??
        .expect_err("mid-job revoke must fail");
    assert_eq!(err.kind, BrokerErrorKind::Revoked, "{err}");
    c.wait_clean().await?;

    c.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forwarded_job_streams_progress_heartbeats_across_slow_provision_and_render() -> Result<()>
{
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // Shortened heartbeat & SO_RCVTIMEO window mirroring `ipc.rs`'s
    // `HEARTBEAT` / `IDLE_TIMEOUT` contract (without waiting 120 s in CI).
    let beat = Duration::from_millis(40);
    let read_timeout = Duration::from_millis(400);
    let provision_delay = Duration::from_millis(900);
    let render_hold = Duration::from_millis(900);

    let c = Cluster::start_with_heartbeat(2, "20.0", "50.0", 600, Some(beat)).await?;
    c.backend.set_acquire_delay(Some(provision_delay));
    *c.renderer.mode.lock().unwrap() = RenderMode::Hold;

    // Real blocking loopback socket with `SO_RCVTIMEO` = `read_timeout`.
    // Every `ClientEvent` forwarded from `submit_job` writes a 1-byte tag;
    // any gap longer than `read_timeout` fails immediately with EAGAIN/TimedOut.
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let sock_addr = listener.local_addr()?;
    let mut tx = TcpStream::connect(sock_addr)?;
    tx.set_nodelay(true)?;
    let (mut rx, _) = listener.accept()?;
    rx.set_read_timeout(Some(read_timeout))?;

    let reader = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
        let mut tags = Vec::new();
        let mut buf = [0u8; 1];
        loop {
            rx.read_exact(&mut buf)?;
            let tag = buf[0];
            tags.push(tag);
            if tag == 0xff {
                break;
            }
        }
        Ok(tags)
    });

    let frames = vec![1, 2];
    let ep = c.peer.endpoint();
    let addr = c.home_addr.clone();
    let received = Arc::new(Mutex::new(BTreeMap::<i32, Vec<u8>>::new()));
    let received_out = received.clone();
    let phases = Arc::new(Mutex::new(Vec::<ProgressPhase>::new()));
    let phases_out = phases.clone();
    let frames_req = frames.clone();

    let job = tokio::spawn(async move {
        let res = cloud_broker::submit_job(
            LAN,
            &ep,
            addr,
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: Some("shot3-heavy.blend".into()),
                spec: make_spec(frames_req),
                scene: SceneSource::Bytes(make_scene(64 * 1024, 0x33)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |ev| {
                let tag = match ev {
                    ClientEvent::Progress(info) => {
                        phases_out.lock().unwrap().push(info.phase);
                        info.phase.code()
                    }
                    ClientEvent::Accepted(_) => 0x10,
                    ClientEvent::Diagnostic(_) => 0x11,
                    ClientEvent::VerifiedFrame { meta, data } => {
                        assert_eq!(sha256(&data), meta.sha256);
                        received_out.lock().unwrap().insert(meta.unit.frame, data);
                        0x20
                    }
                };
                tx.write_all(&[tag]).map_err(|e| {
                    BrokerError::new(BrokerErrorKind::Cancelled, format!("ipc write failed: {e}"))
                })
            },
        )
        .await;
        let _ = tx.write_all(&[0xff]);
        res
    });

    // Wait until provisioning completes and the cloud pod begins rendering,
    // then hold the render well past `read_timeout` before releasing.
    timeout(WAIT, async {
        while c.renderer.started_count.load(Ordering::SeqCst) == 0 {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await?;
    sleep(render_hold).await;
    *c.renderer.mode.lock().unwrap() = RenderMode::Fast;
    c.renderer.release.notify_waiters();

    let outcome = timeout(WAIT, job).await???;
    let tags = reader
        .join()
        .expect("reader thread panicked")
        .context("blocking SO_RCVTIMEO reader must never hit EAGAIN during active forwarded job")?;

    assert_eq!(outcome.complete.verified_frames, 2);
    let got_frames = received.lock().unwrap().clone();
    assert_eq!(got_frames.keys().copied().collect::<Vec<_>>(), frames);
    for &f in &frames {
        let expected = image::load_from_memory(&make_png(f, 16, 16))?.into_rgba8();
        let actual = image::load_from_memory(&got_frames[&f])?.into_rgba8();
        assert_eq!(actual, expected, "frame {f} pixels mismatch");
    }

    let seen_phases = phases.lock().unwrap().clone();
    let prov_count = seen_phases
        .iter()
        .filter(|&&p| p == ProgressPhase::Provisioning)
        .count();
    let run_count = seen_phases
        .iter()
        .filter(|&&p| p == ProgressPhase::Running)
        .count();
    ensure!(
        prov_count >= 2,
        "expected >= 2 Provisioning heartbeats over BCB1, saw {prov_count} ({seen_phases:?})"
    );
    ensure!(
        run_count >= 2,
        "expected >= 2 Running heartbeats over BCB1, saw {run_count} ({seen_phases:?})"
    );
    let accepted_pos = tags
        .iter()
        .position(|&t| t == 0x10)
        .context("missing Accepted tag")?;
    let first_frame_pos = tags
        .iter()
        .position(|&t| t == 0x20)
        .context("missing VerifiedFrame tag")?;
    ensure!(
        tags[..accepted_pos].contains(&ProgressPhase::Provisioning.code()),
        "Provisioning heartbeat must precede Accepted: {tags:?}"
    );

    ensure!(
        tags[accepted_pos..first_frame_pos].contains(&ProgressPhase::Running.code()),
        "Running heartbeat must arrive between Accepted and first VerifiedFrame: {tags:?}"
    );

    c.wait_clean().await?;
    c.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bcb1_progress_heartbeats_survive_so_rcvtimeo_across_provision_render_and_finish()
-> Result<()> {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // Shortened heartbeat & SO_RCVTIMEO window mirroring the IPC watchdog.
    let beat = Duration::from_millis(40);
    let read_timeout = Duration::from_millis(400);
    let provision_delay = Duration::from_millis(900);
    let render_hold = Duration::from_millis(900);
    let finish_delay = Duration::from_millis(900);

    let c = Cluster::start_with_heartbeat(2, "20.0", "50.0", 600, Some(beat)).await?;
    c.backend.set_acquire_delay(Some(provision_delay));
    c.backend.set_finish_delay(Some(finish_delay));
    *c.renderer.mode.lock().unwrap() = RenderMode::Hold;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let sock_addr = listener.local_addr()?;
    let mut tx = TcpStream::connect(sock_addr)?;
    tx.set_nodelay(true)?;
    let (mut rx, _) = listener.accept()?;
    rx.set_read_timeout(Some(read_timeout))?;

    let reader = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
        let mut tags = Vec::new();
        let mut buf = [0u8; 1];
        loop {
            rx.read_exact(&mut buf)?;
            let tag = buf[0];
            tags.push(tag);
            if tag == 0xff {
                break;
            }
        }
        Ok(tags)
    });

    let frames = vec![1, 2];
    let ep = c.peer.endpoint();
    let addr = c.home_addr.clone();
    let phases = Arc::new(Mutex::new(Vec::<ProgressPhase>::new()));
    let phases_out = phases.clone();
    let received = Arc::new(Mutex::new(BTreeMap::<i32, Vec<u8>>::new()));
    let received_out = received.clone();
    let frames_req = frames.clone();

    let job = tokio::spawn(async move {
        let res = cloud_broker::submit_job(
            LAN,
            &ep,
            addr,
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: Some("slow-finish.blend".into()),
                spec: make_spec(frames_req),
                scene: SceneSource::Bytes(make_scene(32 * 1024, 0x44)),
                ext_bundles: Vec::new(),
            },
            CancellationToken::new(),
            |ev| {
                let tag = match ev {
                    ClientEvent::Progress(info) => {
                        phases_out.lock().unwrap().push(info.phase);
                        info.phase.code()
                    }
                    ClientEvent::Accepted(_) => 0x10,
                    ClientEvent::Diagnostic(_) => 0x11,
                    ClientEvent::VerifiedFrame { meta, data } => {
                        assert_eq!(sha256(&data), meta.sha256);
                        received_out.lock().unwrap().insert(meta.unit.frame, data);
                        0x20
                    }
                };
                tx.write_all(&[tag]).map_err(|e| {
                    BrokerError::new(BrokerErrorKind::Cancelled, format!("ipc write failed: {e}"))
                })
            },
        )
        .await;
        let _ = tx.write_all(&[0xff]);
        res
    });

    timeout(WAIT, async {
        while c.renderer.started_count.load(Ordering::SeqCst) == 0 {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await?;
    sleep(render_hold).await;
    *c.renderer.mode.lock().unwrap() = RenderMode::Fast;
    c.renderer.release.notify_waiters();

    let outcome = timeout(WAIT, job).await???;
    let tags = reader
        .join()
        .expect("reader thread panicked")
        .context("blocking SO_RCVTIMEO reader timed out because heartbeats stopped")?;

    assert_eq!(outcome.complete.verified_frames, 2);
    let got = received.lock().unwrap().clone();
    assert_eq!(got.keys().copied().collect::<Vec<_>>(), frames);
    for &f in &frames {
        let expected = image::load_from_memory(&make_png(f, 16, 16))?.into_rgba8();
        let actual = image::load_from_memory(&got[&f])?.into_rgba8();
        assert_eq!(actual, expected, "frame {f} pixels mismatch");
    }

    let seen = phases.lock().unwrap().clone();
    for (phase, label, min) in [
        (ProgressPhase::Provisioning, "Provisioning", 2usize),
        (ProgressPhase::Running, "Running", 2usize),
        (ProgressPhase::Finishing, "Finishing", 2usize),
    ] {
        let count = seen.iter().filter(|&&p| p == phase).count();
        ensure!(
            count >= min,
            "expected >= {min} {label} heartbeats past SO_RCVTIMEO, saw {count} ({seen:?})"
        );
    }
    let finishing = ProgressPhase::Finishing.code();
    let last_frame_pos = tags
        .iter()
        .rposition(|&t| t == 0x20)
        .context("missing VerifiedFrame tag")?;
    let first_finishing = tags
        .iter()
        .position(|&t| t == finishing)
        .context("missing Finishing heartbeat tag")?;
    ensure!(
        first_finishing > last_frame_pos,
        "Finishing heartbeat must follow the final verified frame: {tags:?}"
    );
    ensure!(tags.last() == Some(&0xff), "missing end sentinel: {tags:?}");

    c.wait_clean().await?;
    c.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn silent_bcb1_peer_without_heartbeats_times_out_cleanly() -> Result<()> {
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};

    let seen = Arc::new(AtomicBool::new(false));
    let (router, addr) =
        raw_bcb1::spawn(raw_bcb1::SilentPeer { seen: seen.clone() }, [0x71; 32]).await?;

    // Blocking downstream socket mirroring the daemon IPC SO_RCVTIMEO watchdog.
    let read_timeout = Duration::from_millis(150);
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let sock_addr = listener.local_addr()?;
    let _tx = TcpStream::connect(sock_addr)?;
    let (mut rx, _) = listener.accept()?;
    rx.set_read_timeout(Some(read_timeout))?;
    let reader = std::thread::spawn(move || -> std::io::Result<()> {
        let mut byte = [0u8; 1];
        rx.read_exact(&mut byte).map(|_| ())
    });

    let ep = LAN
        .bind(ba_farm::iroh::SecretKey::from_bytes(&[0x72; 32]))
        .await?;
    let cancel = CancellationToken::new();
    let cancel_job = cancel.clone();
    let ep_clone = ep.clone();
    let addr_clone = addr.clone();
    let job = tokio::spawn(async move {
        cloud_broker::submit_job(
            LAN,
            &ep_clone,
            addr_clone,
            SubmitRequest {
                selection: make_selection("studio", "rtx4090", 1),
                scene_label: None,
                spec: make_spec(vec![1]),
                scene: SceneSource::Bytes(make_scene(1024, 0x55)),
                ext_bundles: Vec::new(),
            },
            cancel_job,
            |_| Ok(()),
        )
        .await
    });

    timeout(WAIT, async {
        while !seen.load(Ordering::SeqCst) {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await?;
    let started = std::time::Instant::now();
    let timed_out = reader.join().expect("reader thread panicked");
    let err = timed_out.expect_err("silent peer must cause a clean SO_RCVTIMEO timeout");
    ensure!(
        matches!(
            err.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ),
        "unexpected blocking socket error: {err:?}"
    );
    ensure!(
        started.elapsed() < Duration::from_secs(5),
        "silent peer reader did not time out promptly: {:?}",
        started.elapsed()
    );

    cancel.cancel();
    let res = timeout(WAIT, job).await??;
    let err = res.expect_err("cancelled silent-peer job must return an error");
    assert_eq!(err.kind, BrokerErrorKind::Cancelled, "{err}");

    ep.close().await;
    router.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bcb1_malformed_truncated_and_unknown_requests_are_rejected_by_home() -> Result<()> {
    let c = Cluster::start(2, "20.0", "50.0", 600).await?;
    let ep = c.peer.endpoint();

    let header = |magic: &[u8; 4], version: u8, tag: u8, len: u32| {
        let mut raw = [0u8; HEADER_LEN];
        raw[..4].copy_from_slice(magic);
        raw[4] = version;
        raw[5] = tag;
        raw[6..10].copy_from_slice(&len.to_le_bytes());
        raw
    };

    let mut malformed_body = header(&MAGIC, VERSION, cloud_broker::TAG_SUBMIT_JOB, 16).to_vec();
    malformed_body.extend_from_slice(&[0xff; 16]);
    let mut truncated_body = header(&MAGIC, VERSION, cloud_broker::TAG_SUBMIT_JOB, 128).to_vec();
    truncated_body.extend_from_slice(&[0u8; 8]);
    let mut trailing = header(&MAGIC, VERSION, cloud_broker::TAG_LIST_PROVIDERS, 1).to_vec();
    trailing.push(0);
    let cases: Vec<(&str, Vec<u8>, BrokerErrorKind, &str)> = vec![
        (
            "corrupted magic",
            header(b"BCB0", VERSION, cloud_broker::TAG_LIST_PROVIDERS, 0).to_vec(),
            BrokerErrorKind::InvalidRequest,
            "magic",
        ),
        (
            "unsupported version",
            header(
                &MAGIC,
                VERSION.wrapping_add(1),
                cloud_broker::TAG_LIST_PROVIDERS,
                0,
            )
            .to_vec(),
            BrokerErrorKind::InvalidRequest,
            "version",
        ),
        (
            "unknown request tag",
            header(&MAGIC, VERSION, 241, 0).to_vec(),
            BrokerErrorKind::InvalidRequest,
            "unknown BCB1 request tag",
        ),
        (
            "trailing ListProviders bytes",
            trailing,
            BrokerErrorKind::InvalidRequest,
            "trailing",
        ),
        (
            "malformed SubmitJob body",
            malformed_body,
            BrokerErrorKind::InvalidRequest,
            "truncated",
        ),
        (
            "truncated SubmitJob body",
            truncated_body,
            BrokerErrorKind::Unavailable,
            "closed",
        ),
        (
            "truncated header",
            MAGIC.to_vec(),
            BrokerErrorKind::Unavailable,
            "closed",
        ),
    ];

    let mut failures = Vec::new();
    for (what, request, expected_kind, needle) in cases {
        match raw_bcb1::malformed_request_error(&ep, c.home_addr.clone(), &request, true).await {
            Ok(err) if err.kind == expected_kind && err.message.contains(needle) => {}
            Ok(err) => failures.push(format!(
                "{what}: expected {expected_kind:?} containing {needle:?}, got {err}"
            )),
            Err(err) => failures.push(format!("{what}: no BCB1 error frame: {err:#}")),
        }
    }

    assert_eq!(
        c.backend.acquire_calls(),
        0,
        "malformed requests must never acquire pods"
    );
    assert_eq!(c.backend.live_pod_count(), 0);
    let store = billing::Store::open(&c.home_state, "studio")?;
    ensure!(
        store.ledger.instances.is_empty(),
        "malformed requests leaked {} ledger rows",
        store.ledger.instances.len()
    );
    drop(store);
    c.wait_clean().await?;
    ensure!(
        failures.is_empty(),
        "malformed BCB1 request handling failed:\n{}",
        failures.join("\n")
    );
    c.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bcb1_malformed_truncated_and_unknown_responses_are_rejected_by_client() -> Result<()> {
    let header = |magic: &[u8; 4], version: u8, tag: u8, len: u32| {
        let mut raw = [0u8; HEADER_LEN];
        raw[..4].copy_from_slice(magic);
        raw[4] = version;
        raw[5] = tag;
        raw[6..10].copy_from_slice(&len.to_le_bytes());
        raw
    };
    let client_ep = LAN
        .bind(ba_farm::iroh::SecretKey::from_bytes(&[0x81; 32]))
        .await?;
    let cases: Vec<(&str, BrokerErrorKind, Vec<u8>, &str)> = {
        let mut progress_body = vec![0u8; 25];
        progress_body[0] = 99;
        let mut progress = header(&MAGIC, VERSION, cloud_broker::TAG_PROGRESS, 25).to_vec();
        progress.extend_from_slice(&progress_body);
        let mut truncated = header(&MAGIC, VERSION, cloud_broker::TAG_CATALOG, 64).to_vec();
        truncated.extend_from_slice(&[0u8; 4]);
        vec![
            (
                "unknown response tag",
                BrokerErrorKind::InvalidRequest,
                header(&MAGIC, VERSION, 250, 0).to_vec(),
                "unknown BCB1 response tag",
            ),
            (
                "unknown progress phase",
                BrokerErrorKind::InvalidRequest,
                progress,
                "progress phase",
            ),
            (
                "truncated catalog response",
                BrokerErrorKind::Unavailable,
                truncated,
                "closed",
            ),
        ]
    };
    for (index, (what, kind, reply, needle)) in cases.into_iter().enumerate() {
        let (router, addr) =
            raw_bcb1::spawn(raw_bcb1::RawResponder { reply }, [0x90 + index as u8; 32]).await?;
        let err = cloud_broker::list_providers(LAN, &client_ep, addr)
            .await
            .expect_err(what);
        assert_eq!(err.kind, kind, "{what}: {err}");
        ensure!(err.message.contains(needle), "{what}: {err}");
        router.shutdown().await?;
    }
    client_ep.close().await;
    Ok(())
}

mod raw_bcb1 {
    use super::*;
    use ba_farm::iroh::{
        SecretKey,
        endpoint::Connection,
        protocol::{AcceptError, ProtocolHandler, Router},
    };

    #[derive(Debug)]
    pub(super) struct SilentPeer {
        pub(super) seen: Arc<AtomicBool>,
    }

    impl ProtocolHandler for SilentPeer {
        async fn accept(&self, conn: Connection) -> std::result::Result<(), AcceptError> {
            let Ok((_send, mut recv)) = conn.accept_bi().await else {
                return Ok(());
            };
            let mut hdr = [0u8; HEADER_LEN];
            if recv.read_exact(&mut hdr).await.is_ok() {
                self.seen.store(true, Ordering::SeqCst);
            }
            let _ = conn.closed().await;
            Ok(())
        }
    }

    #[derive(Debug)]
    pub(super) struct RawResponder {
        pub(super) reply: Vec<u8>,
    }

    impl ProtocolHandler for RawResponder {
        async fn accept(&self, conn: Connection) -> std::result::Result<(), AcceptError> {
            let Ok((mut send, mut recv)) = conn.accept_bi().await else {
                return Ok(());
            };
            let mut req = [0u8; HEADER_LEN];
            let _ = recv.read_exact(&mut req).await;
            let _ = send.write_all(&self.reply).await;
            let _ = send.finish();
            let _ = tokio::time::timeout(Duration::from_millis(400), send.stopped()).await;
            Ok(())
        }
    }

    pub(super) async fn spawn<P: ProtocolHandler>(
        handler: P,
        seed: [u8; 32],
    ) -> Result<(Router, EndpointAddr)> {
        let ep = LAN.bind(SecretKey::from_bytes(&seed)).await?;
        let router = Router::builder(ep.clone()).accept(ALPN, handler).spawn();
        let addr = LAN.address(&ep)?;
        Ok((router, addr))
    }

    pub(super) async fn malformed_request_error(
        ep: &ba_farm::iroh::Endpoint,
        home_addr: EndpointAddr,
        request: &[u8],
        finish: bool,
    ) -> Result<BrokerError> {
        let conn = cloud_broker::connect(LAN, ep, home_addr, WAIT).await?;
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(request).await?;
        if finish {
            send.finish()?;
        }
        let mut hdr = [0u8; HEADER_LEN];
        recv.read_exact(&mut hdr).await?;
        let (tag, len) = decode_header(&hdr).map_err(|e| anyhow::anyhow!(e))?;
        let mut body = vec![0u8; len as usize];
        if !body.is_empty() {
            recv.read_exact(&mut body).await?;
        }
        let frame = ResponseFrame::decode_body(tag, &body).map_err(|e| anyhow::anyhow!(e))?;
        conn.close(0u32.into(), b"done");
        match frame {
            ResponseFrame::Error(err) => Ok(err),
            other => anyhow::bail!("expected BCB1 Error, got {other:?}"),
        }
    }
}
