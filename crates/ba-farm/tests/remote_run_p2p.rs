//! Real-QUIC loopback integration tests for in-DC remote `ba run`,
//! pinned remote CAS scenes, P2P/shared-CAS fanout, explicit pull-scene, and
//! `BCB1` cloud-broker forwarding.
use anyhow::{Context, Result, bail, ensure};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{
        Cohort, Event, Home, PullSceneEvent, RemoteRunEvent, RunHandle,
    },
    cloud_broker::{
        self, AcquiredLease, BoxFuture, BrokerError, BrokerErrorKind, BudgetSummary,
        ClientEvent, CloudBrokerBackend, CloudBrokerService, CloudSelection, LeaseGuard,
        LimitsSummary, PresetSummary, ProviderSummary,
    },
    endpoint::Network,
    ext::{
        ExtCaps, ExtRequirement, ExtRunSpec, ResolveOptions, host_target_triple,
    },
    home::Server,
    manifest::Manifest,
    sha256,
    store::Config as StoreConfig,
    trust::{Role, Trust},
    wire::Reason,
    worker::{RemoteRunChildOutput, Renderer, Worker},
};
use ba_protocol::farm::{
    Calibration, RunSpec,
    remote_run::{
        EntryMode, RemoteRunErr, RemoteRunResult, RemoteRunSpec, RemoteRunStage,
        RemoteSceneMeta, RemoteScenePin, read_input_bundle_spec, write_input_bundle,
    },
};
use ba_protocol::farm::sim_bundle::{
    FluidLayer, FluidSample, FluidTrack, SimIndex,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
    time::{Duration, Instant},
};
use tokio::{
    sync::mpsc,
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
const GENERATION: Id = [0x55; 16];
const DOC: Id = [0x3c; 16];
const SESSION: &str = "film";
const WAIT: Duration = Duration::from_secs(40);
const SCENE6: usize = 6 * 1024 * 1024;
const SCENE5: usize = 5 * 1024 * 1024;
const SMALL: usize = 512 * 1024;

fn spec_args(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect()
}

fn arg<'a>(spec: &'a RemoteRunSpec, key: &str) -> Option<&'a str> {
    spec.args
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// Production-shaped sealed scene: deterministic `.blend` prefix, a fluid
/// payload extent, and a valid canonical `BASIM001` trailer.
fn sim_scene(target_len: usize, payload_seed: u8) -> Vec<u8> {
    assert!(target_len > 128 * 1024);
    let payload_len = 64 * 1024;
    let template = SimIndex {
        blend: 1,
        fluid_tracks: vec![FluidTrack {
            name: "water".to_owned(),
            layer: FluidLayer::Liquid,
            index: None,
            frames: BTreeMap::from([(
                1,
                FluidSample {
                    number: 1,
                    data: Some(1..(1 + payload_len)),
                    scalars: None,
                },
            )]),
        }],
        snow_chunks: Vec::new(),
        snow_tracks: Vec::new(),
        liquid01_tracks: Vec::new(),
        actor_tracks: Vec::new(),
    };
    let trailer_len = template.encode_trailer().unwrap().len();
    let blend_len = target_len - payload_len - trailer_len;
    // Every 32 KiB leaf is unique so CAS accounting and P2P byte totals
    // equal the full logical scene length (no accidental chunk aliasing).
    let mut bytes = vec![0u8; blend_len];
    for (i, b) in bytes.iter_mut().enumerate() {
        let block = (i / (32 * 1024)) as u8;
        *b = (i as u8)
            .wrapping_mul(31)
            .wrapping_add(block.wrapping_mul(73));
    }
    bytes[..7].copy_from_slice(b"BLENDER");
    // A distinct marker before the payload keeps chunk boundaries unique.
    bytes[blend_len - 16..blend_len - 8].copy_from_slice(b"TAILMARK");
    let mut payload = vec![0u8; payload_len];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i as u8)
            .wrapping_mul(29)
            .wrapping_add(payload_seed);
    }
    bytes.extend_from_slice(&payload);
    let index = SimIndex {
        blend: blend_len,
        fluid_tracks: vec![FluidTrack {
            name: "water".to_owned(),
            layer: FluidLayer::Liquid,
            index: None,
            frames: BTreeMap::from([(
                1,
                FluidSample {
                    number: 1,
                    data: Some(blend_len..(blend_len + payload_len)),
                    scalars: None,
                },
            )]),
        }],
        snow_chunks: Vec::new(),
        snow_tracks: Vec::new(),
        liquid01_tracks: Vec::new(),
        actor_tracks: Vec::new(),
    };
    let trailer = index.encode_trailer().unwrap();
    assert_eq!(trailer.len(), trailer_len);
    bytes.extend_from_slice(&trailer);
    assert_eq!(bytes.len(), target_len);
    let (parsed, payload_end) = SimIndex::parse_from_scene(&bytes).unwrap().unwrap();
    assert_eq!(parsed.blend, blend_len);
    assert_eq!(payload_end, blend_len + payload_len);
    assert!(bytes.ends_with(b"BASIM001"));
    bytes
}

/// Multi-frame BASIM001 scene with a large static base .blend and distinct
/// per-frame dynamic fluid payloads for frames `1..=frame_count`.
fn multi_frame_sim_scene(base_len: usize, frame_count: i32, per_frame_len: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; base_len];
    for (i, b) in bytes.iter_mut().enumerate() {
        let block = (i / (32 * 1024)) as u8;
        *b = (i as u8).wrapping_mul(37).wrapping_add(block.wrapping_mul(71));
    }
    bytes[..7].copy_from_slice(b"BLENDER");
    let mut frames = BTreeMap::new();
    for f in 1..=frame_count {
        let start = bytes.len();
        let mut payload = vec![0u8; per_frame_len];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i as u8)
                .wrapping_mul(19)
                .wrapping_add((f as u8).wrapping_mul(53));
        }
        bytes.extend_from_slice(&payload);
        let end = bytes.len();
        frames.insert(
            f,
            FluidSample {
                number: f as u32,
                data: Some(start..end),
                scalars: None,
            },
        );
    }
    let index = SimIndex {
        blend: base_len,
        fluid_tracks: vec![FluidTrack {
            name: "fargo_snow_blood".to_owned(),
            layer: FluidLayer::Liquid,
            index: None,
            frames,
        }],
        snow_chunks: Vec::new(),
        snow_tracks: Vec::new(),
        liquid01_tracks: Vec::new(),
        actor_tracks: Vec::new(),
    };
    let trailer = index.encode_trailer().unwrap();
    bytes.extend_from_slice(&trailer);
    bytes
}

fn duplicate_chunk_sim_scene(
    base_len: usize,
    frame_count: i32,
    per_frame_len: usize,
) -> Vec<u8> {
    assert!(base_len >= 4 * 1024 * 1024);
    assert_eq!(base_len % (4 * 1024 * 1024), 0);
    assert!(frame_count >= 1);
    assert!(per_frame_len >= 256 * 1024);
    let mut bytes = vec![0u8; base_len];
    // Repeat the same marker at every projected 4 MiB leaf boundary so both
    // raw (stride) and projected base manifests contain identical chunks.
    for offset in (0..base_len).step_by(4 * 1024 * 1024) {
        bytes[offset..offset + 7].copy_from_slice(b"BLENDER");
    }
    // Deliberately keep every dynamic frame payload zero-filled so projected
    // delta slices with > 4 MiB spans also contain identical repeated leaves.
    let mut frames = BTreeMap::new();
    for f in 1..=frame_count {
        let start = bytes.len();
        bytes.resize(start + per_frame_len, 0u8);
        let end = bytes.len();
        frames.insert(
            f,
            FluidSample {
                number: f as u32,
                data: Some(start..end),
                scalars: None,
            },
        );
    }
    let index = SimIndex {
        blend: base_len,
        fluid_tracks: vec![FluidTrack {
            name: "water".to_owned(),
            layer: FluidLayer::Liquid,
            index: None,
            frames,
        }],
        snow_chunks: Vec::new(),
        snow_tracks: Vec::new(),
        liquid01_tracks: Vec::new(),
        actor_tracks: Vec::new(),
    };
    let trailer = index.encode_trailer().unwrap();
    bytes.extend_from_slice(&trailer);
    bytes
}

fn scene_for_variant(variant: &str) -> Vec<u8> {
    match variant {
        "sim6" => sim_scene(SCENE6, 0x11),
        "sim6_tail" => sim_scene(SCENE6, 0x77),
        "sim5_ext" => sim_scene(SCENE5, 0x33),
        "small" => sim_scene(SMALL, 0x55),
        "multiframe12" => multi_frame_sim_scene(4 * 1024 * 1024, 12, 64 * 1024),
        "dup24" => duplicate_chunk_sim_scene(24 * 1024 * 1024, 12, 256 * 1024),
        "dup_multi10" => duplicate_chunk_sim_scene(8 * 1024 * 1024, 12, 8 * 1024 * 1024),
        "dup_small" => duplicate_chunk_sim_scene(4 * 1024 * 1024, 2, 256 * 1024),
        "disk_budget" => multi_frame_sim_scene(6 * 1024 * 1024, 4, 512 * 1024),
        other => panic!("unknown test scene variant {other}"),
    }
}

fn make_png(frame: i32, ordinal: u32) -> Vec<u8> {
    let r = ((frame.unsigned_abs() as u8).wrapping_mul(37).wrapping_add(21)).max(1);
    let g = ((ordinal as u8).wrapping_mul(53).wrapping_add(43)).max(1);
    let b = 137u8;
    let mut bytes = Vec::new();
    {
        let mut e = png::Encoder::new(&mut bytes, 16, 16);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()
            .unwrap()
            .write_image_data(&[r, g, b, 255].repeat(256))
            .unwrap();
    }
    bytes
}

fn validate_frame(png_bytes: &[u8]) -> Result<()> {
    ba_farm::png::validate(png_bytes, [16, 16])?;
    let mut reader = png::Decoder::new(std::io::Cursor::new(png_bytes)).read_info()?;
    let mut pixels = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels)?;
    ensure!(info.width == 16 && info.height == 16, "unexpected frame size");
    ensure!(
        pixels
            .as_chunks::<4>().0.iter()
            .any(|px| px[0] != 0 || px[1] != 0 || px[2] != 0),
        "returned frame is black"
    );
    Ok(())
}

async fn wait(f: impl Fn() -> bool) -> Result<()> {
    timeout(WAIT, async {
        while !f() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("timed out waiting for farm transition")
}

struct PodState {
    name: String,
    delay: Duration,
    run_remote_calls: AtomicUsize,
    render_calls: AtomicUsize,
    verified_scene: AtomicUsize,
    rendered_frames: Mutex<Vec<i32>>,
    expected_scene: Mutex<Option<Vec<u8>>>,
    errors: Mutex<Vec<String>>,
    seen_ext_dirs: Mutex<Vec<Vec<PathBuf>>>,
    current_ext_dirs: Mutex<Vec<PathBuf>>,
    current_sim_slice: Mutex<Option<Arc<tempfile::TempPath>>>,
    seen_scene_ptrs: Mutex<BTreeSet<usize>>,
    slice_bytes_seen: Mutex<Vec<u64>>,
    remote_bundle_len: AtomicUsize,
    remote_ext_dirs: Mutex<Vec<Vec<PathBuf>>>,
    sealed_paths: Mutex<Vec<PathBuf>>,
}

impl PodState {
    fn new(name: &str, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_owned(),
            delay,
            run_remote_calls: AtomicUsize::new(0),
            render_calls: AtomicUsize::new(0),
            verified_scene: AtomicUsize::new(0),
            rendered_frames: Mutex::new(Vec::new()),
            expected_scene: Mutex::new(None),
            errors: Mutex::new(Vec::new()),
            seen_ext_dirs: Mutex::new(Vec::new()),
            current_ext_dirs: Mutex::new(Vec::new()),
            current_sim_slice: Mutex::new(None),
            seen_scene_ptrs: Mutex::new(BTreeSet::new()),
            slice_bytes_seen: Mutex::new(Vec::new()),
            remote_bundle_len: AtomicUsize::new(0),
            remote_ext_dirs: Mutex::new(Vec::new()),
            sealed_paths: Mutex::new(Vec::new()),
        })
    }

    fn set_expected(&self, bytes: Vec<u8>) {
        *self.expected_scene.lock().unwrap() = Some(bytes);
    }

    fn error(&self, msg: String) {
        self.errors.lock().unwrap().push(msg);
    }

    fn take_errors(&self) -> Vec<String> {
        std::mem::take(&mut *self.errors.lock().unwrap())
    }
}

#[derive(Clone)]
struct TestRenderer {
    state: Arc<PodState>,
}

impl Renderer for TestRenderer {
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        if !dirs.is_empty() {
            self.state.seen_ext_dirs.lock().unwrap().push(dirs.clone());
        }
        *self.state.current_ext_dirs.lock().unwrap() = dirs;
    }

    fn set_offer_sim_slice(&self, slice: Option<Arc<tempfile::TempPath>>) {
        if let Some(ref s) = slice
            && let Ok(meta) = std::fs::metadata(s.as_ref())
        {
            self.state.slice_bytes_seen.lock().unwrap().push(meta.len());
        }
        *self.state.current_sim_slice.lock().unwrap() = slice;
    }

    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        _recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        self.state.render_calls.fetch_add(1, SeqCst);
        self.state
            .seen_scene_ptrs
            .lock()
            .unwrap()
            .insert(Arc::as_ptr(&scene) as usize);
        if let Some(slice_path) = self.state.current_sim_slice.lock().unwrap().clone() {
            let slice_bytes = std::fs::read(&*slice_path).map_err(|e| {
                self.state.error(format!("reading delta sim slice: {e}"));
                Reason::Failed
            })?;
            let parsed_slice = SimIndex::parse_from_scene(&slice_bytes).map_err(|e| {
                self.state.error(format!("invalid delta BASIM001 slice: {e}"));
                Reason::Failed
            })?;
            let Some((sim, _)) = parsed_slice else {
                self.state.error("delta slice missing BASIM001 trailer".into());
                return Err(Reason::Failed);
            };
            if sim.blend != 0 {
                self.state.error(format!(
                    "delta slice must have blend == 0, got {}",
                    sim.blend
                ));
                return Err(Reason::Failed);
            }
            let has_frame = sim
                .fluid_tracks
                .iter()
                .any(|t| t.frames.contains_key(&unit.frame));
            if !has_frame {
                self.state.error(format!(
                    "delta slice missing requested frame {}",
                    unit.frame
                ));
                return Err(Reason::Failed);
            }
        }
        let actual = std::fs::read(&*scene).map_err(|e| {
            self.state.error(format!("reading staged scene: {e}"));
            Reason::Failed
        })?;
        let parsed = SimIndex::parse_from_scene(&actual).map_err(|e| {
            self.state.error(format!("invalid BASIM001 trailer: {e}"));
            Reason::Failed
        })?;
        if parsed.is_none() {
            self.state.error("scene missing BASIM001 trailer".into());
            return Err(Reason::Failed);
        }
        let expected = self.state.expected_scene.lock().unwrap().clone();
        if let Some(expected) = expected {
            if actual != expected {
                self.state.error(format!(
                    "staged scene mismatch on {}: got {} bytes, expected {} bytes",
                    self.state.name,
                    actual.len(),
                    expected.len()
                ));
                return Err(Reason::Failed);
            }
            self.state.verified_scene.fetch_add(1, SeqCst);
        }
        let delay = self.state.delay;
        let result = tokio::select! {
            _ = stop.cancelled() => Err(Reason::Cancelled),
            _ = sleep(delay) => {
                self.state.rendered_frames.lock().unwrap().push(unit.frame);
                Ok(make_png(unit.frame, unit.ordinal))
            }
        };
        result
    }

    async fn run_remote(
        &self,
        bundle_path: PathBuf,
        ext_dirs: Vec<PathBuf>,
        progress: mpsc::UnboundedSender<(u8, u64)>,
        stop: CancellationToken,
    ) -> Result<RemoteRunChildOutput, RemoteRunErr> {
        self.state.run_remote_calls.fetch_add(1, SeqCst);
        let started = Instant::now();
        let fail = |msg: String| RemoteRunErr {
            error_code: "TEST_REMOTE_FAILED".to_owned(),
            message: msg,
            hint: String::new(),
            stdout: String::new(),
        };
        let mut magic = [0u8; 8];
        {
            use std::io::Read;
            let mut f = std::fs::File::open(&bundle_path)
                .map_err(|e| fail(format!("opening bundle: {e}")))?;
            f.read_exact(&mut magic)
                .map_err(|e| fail(format!("reading bundle magic: {e}")))?;
        }
        if &magic != b"BRRB0001" {
            return Err(fail("bundle path is not BRRB0001".into()));
        }
        let bundle_len = std::fs::metadata(&bundle_path)
            .map_err(|e| fail(format!("bundle metadata: {e}")))?
            .len();
        self.state
            .remote_bundle_len
            .store(bundle_len as usize, SeqCst);
        let spec = read_input_bundle_spec(&bundle_path)
            .map_err(|e| fail(format!("reading bundle spec: {e}")))?;
        if !ext_dirs.is_empty() {
            self.state.remote_ext_dirs.lock().unwrap().push(ext_dirs.clone());
        }
        let ms = |key: &str| -> u64 {
            arg(&spec, key).and_then(|v| v.parse().ok()).unwrap_or(0)
        };
        let compile_ms = ms("compiling_ms");
        let exec_ms = ms("executing_ms");
        let pack_ms = ms("packing_ms");
        let stage_sleep = |duration: Duration| {
            let stop = stop.clone();
            async move {
                if duration.is_zero() {
                    return Ok::<(), RemoteRunErr>(());
                }
                tokio::select! {
                    _ = stop.cancelled() => Err(RemoteRunErr {
                        error_code: "CANCELLED".to_owned(),
                        message: "cancelled".to_owned(),
                        hint: String::new(),
                        stdout: String::new(),
                    }),
                    _ = sleep(duration) => Ok(()),
                }
            }
        };
        let elapsed_ms = || u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let _ = progress.send((RemoteRunStage::Compiling.code(), elapsed_ms()));
        stage_sleep(Duration::from_millis(compile_ms)).await?;
        let _ = progress.send((RemoteRunStage::Executing.code(), elapsed_ms()));
        stage_sleep(Duration::from_millis(exec_ms)).await?;
        let _ = progress.send((RemoteRunStage::Packing.code(), elapsed_ms()));
        stage_sleep(Duration::from_millis(pack_ms)).await?;
        if stop.is_cancelled() {
            return Err(fail("cancelled".into()));
        }
        let variant = arg(&spec, "scene").unwrap_or("sim6");
        let scene = scene_for_variant(variant);
        let parent = bundle_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let sealed = parent.join(format!(
            "sealed-{}-{}.blend",
            self.state.name,
            hex::encode(ba_farm::random::<8>())
        ));
        std::fs::write(&sealed, &scene).map_err(|e| fail(format!("writing sealed scene: {e}")))?;
        self.state.sealed_paths.lock().unwrap().push(sealed.clone());
        let (idx, payload_end) = SimIndex::parse_from_scene(&scene)
            .map_err(&fail)?
            .ok_or_else(|| fail("missing BASIM001 trailer".into()))?;
        let width = spec.width.unwrap_or(16);
        let height = spec.height.unwrap_or(16);
        let percentage = 100;
        let samples = spec.samples.unwrap_or(4);
        let packed_frames = if spec.frames.is_empty() {
            vec![1]
        } else {
            spec.frames.clone()
        };
        let meta = RemoteSceneMeta {
            width,
            height,
            percentage,
            samples,
            device: Device::Cpu,
            frame_start: packed_frames.first().copied().unwrap_or(1),
            frame_end: packed_frames.last().copied().unwrap_or(1),
            fps: 24.0,
            engine: "CYCLES".to_owned(),
            file_format: "PNG".to_owned(),
            color_mode: "RGBA".to_owned(),
            color_depth: "8".to_owned(),
            film_transparent: false,
            packed_frames,
            has_sim_bundle: true,
            sim_bytes: (payload_end - idx.blend) as u64,
            blend_bytes: idx.blend as u64,
            raw_scene_len: scene.len() as u64,
            raw_scene_sha256: sha256(&scene),
            has_ext_envelope: false,
            required_extensions: spec.extensions.required.clone(),
            warnings: Vec::new(),
        };
        Ok(RemoteRunChildOutput {
            sealed_scene_path: sealed,
            meta,
            stdout: format!("rendered on {}", self.state.name),
            artifact_hash: hex::encode(sha256(&scene)),
            cache_hit: false,
            compile_ms,
            exec_ms,
            pack_ms,
            qa_summary: "ok".to_owned(),
        })
    }
}

struct Pod {
    name: String,
    invite_id: String,
    worker: Arc<Worker<TestRenderer>>,
    state: Arc<PodState>,
    task: JoinHandle<Result<()>>,
    router: ba_farm::iroh::protocol::Router,
}

impl Pod {
    async fn stop(self) -> Result<()> {
        self.task.abort();
        let _ = self.task.await;
        let _ = self.worker.shutdown().await;
        let _ = self.router.shutdown().await;
        Ok(())
    }
}

struct Rig {
    home: Home,
    server: Server,
    dir: tempfile::TempDir,
}

impl Rig {
    async fn new() -> Result<Self> {
        Self::new_with_ext(None).await
    }

    async fn new_with_ext(opts: Option<ResolveOptions>) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        std::fs::create_dir_all(dir.path().join("jobs"))?;
        let trust = Trust::open(&dir.path().join("home.trust"), Role::Home)?;
        let mut home = Home::new(trust, dir.path().join("jobs"), vec![CPU])?
            .with_document_check(|name, doc| name == SESSION && doc == DOC);
        if let Some(opts) = opts {
            home = home.with_ext_resolve_options(opts);
        }
        let server = home.listen(LAN).await?;
        Ok(Self { home, server, dir })
    }

    async fn spawn_pod(
        &self,
        name: &str,
        has_blood: bool,
        shared: Option<PathBuf>,
        delay: Duration,
    ) -> Result<Pod> {
        let state = PodState::new(name, delay);
        let trust = Trust::open(&self.dir.path().join(format!("{name}.trust")), Role::Worker)?;
        let cfg = StoreConfig::default().with_shared_cache_dir(shared);
        let worker = Worker::bind_with_cache(
            trust,
            LAN,
            self.dir.path().join(format!("{name}-cas")),
            CPU,
            TestRenderer {
                state: state.clone(),
            },
            cfg,
        )
        .await?
        .with_ext_caps(ExtCaps {
            target: host_target_triple(),
            has_blood,
            installed: Vec::new(),
        });
        let worker = Arc::new(worker);
        let router = worker.seed_router().spawn();
        let (invite_id, token) =
            self.home
                .invite(SESSION, DOC, self.server.address()?, 600)?;
        let session = worker.connect(Some(&token)).await?;
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(session).await });
        wait(|| self.home.invite_state(&invite_id) == "idle").await?;
        Ok(Pod {
            name: name.to_owned(),
            invite_id,
            worker,
            state,
            task,
            router,
        })
    }

    async fn wait_idle(&self, pods: &[&Pod]) -> Result<()> {
        wait(|| {
            pods.iter()
                .all(|pod| self.home.invite_state(&pod.invite_id) == "idle")
        })
        .await
    }

    async fn mint_permit(&self, pods: &[&Pod]) -> Result<String> {
        self.wait_idle(pods).await?;
        let invites: Vec<String> = pods.iter().map(|p| p.invite_id.clone()).collect();
        self.home
            .permit_with_options(SESSION, DOC, &invites, true)
            .context("minting cloud-only permit")
    }
}

fn remote_spec(pairs: &[(&str, &str)]) -> RemoteRunSpec {
    RemoteRunSpec {
        session_id: SESSION.to_owned(),
        keep_session: false,
        reset: false,
        entry_mode: EntryMode::Path,
        entry: "main.blood".to_owned(),
        rel_cwd: String::new(),
        inputs: Vec::new(),
        args: spec_args(pairs),
        denoise: true,
        include_qa: true,
        bake_actors: false,
        frames: vec![1, 2, 3],
        width: Some(16),
        height: Some(16),
        samples: Some(4),
        provider: "mock".to_owned(),
        preset: "cpu".to_owned(),
        volume_id: String::new(),
        extensions: ExtRunSpec::default(),
        ..Default::default()
    }
}

fn build_bundle(dir: &Path, name: &str, spec: &RemoteRunSpec) -> Result<(PathBuf, u64)> {
    let script = dir.join(format!("{name}.blood"));
    std::fs::write(&script, b"// remote test entry\n")?;
    let bundle = dir.join(format!("{name}.brrb"));
    let len = write_input_bundle(&bundle, spec, &[("main.blood".to_owned(), script)])?;
    assert_eq!(
        std::fs::metadata(&bundle)?.len(),
        len,
        "write_input_bundle return length must equal file size"
    );
    Ok((bundle, len))
}

async fn drive_remote_run(
    mut handle: ba_farm::broker::RemoteRunHandle,
) -> Result<(RemoteRunResult, Vec<(u8, u64, u64)>)> {
    let mut progress = Vec::new();
    let result = timeout(WAIT, async {
        loop {
            match handle.next().await {
                Some(RemoteRunEvent::Progress {
                    stage,
                    uploaded_bytes,
                    elapsed_ms,
                }) => progress.push((stage, uploaded_bytes, elapsed_ms)),
                Some(RemoteRunEvent::Done(result)) => return Ok::<_, anyhow::Error>(result),
                Some(RemoteRunEvent::Failed(msg)) => bail!("remote run failed: {msg}"),
                None => bail!("remote run ended without a result"),
            }
        }
    })
    .await
    .map_err(|_| anyhow::anyhow!("timed out waiting for remote run"))??;
    Ok((result, progress))
}

async fn drive_render(mut run: RunHandle, expected: usize) -> Result<Vec<Vec<u8>>> {
    let mut frames = Vec::new();
    timeout(WAIT, async {
        loop {
            match run.next().await? {
                Event::Render { .. } => bail!("cloud-only run requested a local frame"),
                Event::Verified { png, done, .. } => {
                    validate_frame(&png)?;
                    ensure!(done as usize == frames.len() + 1, "verified done mismatch");
                    frames.push(png);
                }
                Event::Complete => break,
            }
        }
        ensure!(frames.len() == expected, "verified frame count mismatch");
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    Ok(frames)
}

fn render_spec(frames: Vec<i32>, chunk_size: u32, calibration: Calibration) -> RunSpec {
    RunSpec {
        worker: None,
        calibration,
        session: SESSION.to_owned(),
        job: Some("remote-render".to_owned()),
        recipe: Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 4,
        },
        frames,
        chunk_size,
        extensions: Default::default(),
    }
}

fn ok_pin(result: RemoteRunResult) -> Result<RemoteScenePin> {
    match result {
        RemoteRunResult::Ok(ok) => Ok(ok.pin),
        RemoteRunResult::Err(err) => bail!("remote run returned error: {err:?}"),
    }
}

fn print_receipts(label: &str, acct: ba_farm::broker::BakeAccounting, pin: &RemoteScenePin) {
    eprintln!(
        "{label}: home_bake_bytes_sent={} home_bake_bytes_recv={} remote_run_input_bytes_sent={} pod_to_pod_bytes={} cas_new_bytes={} cas_reused_bytes={} logical_bytes={}",
        acct.home_bake_bytes_sent,
        acct.home_bake_bytes_recv,
        acct.remote_run_input_bytes_sent,
        acct.pod_to_pod_bytes,
        pin.cas_new_bytes,
        pin.cas_reused_bytes,
        pin.logical_bytes
    );
}

fn unique_chunk_count(manifest: &Manifest) -> usize {
    manifest
        .chunks
        .iter()
        .map(|chunk| chunk.blake3)
        .collect::<BTreeSet<_>>()
        .len()
}

fn assert_pods_scene(pods: &[&Pod], errors_expected_empty: bool) -> Result<()> {
    for pod in pods {
        let errors = pod.state.take_errors();
        if errors_expected_empty {
            ensure!(errors.is_empty(), "pod {} errors: {errors:?}", pod.name);
        }
        ensure!(
            pod.state.render_calls.load(SeqCst) > 0,
            "pod {} never rendered",
            pod.name
        );
        ensure!(
            pod.state.verified_scene.load(SeqCst) > 0,
            "pod {} never verified staged scene",
            pod.name
        );
        ensure!(
            !pod.state.rendered_frames.lock().unwrap().is_empty(),
            "pod {} contributed zero frames",
            pod.name
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_pod_cloud_only_remote_run_zero_home_bake_bytes() -> Result<()> {
    let rig = Rig::new().await?;
    let mut pods = Vec::new();
    for i in 0..3 {
        pods.push(
            rig.spawn_pod(
                &format!("pod-{i}"),
                true,
                None,
                Duration::from_millis(150),
            )
            .await?,
        );
    }
    let spec = remote_spec(&[("scene", "sim6")]);
    let (bundle, bundle_len) = build_bundle(rig.dir.path(), "run1", &spec)?;
    ensure!(bundle_len < 4096, "test bundle must be tiny, got {bundle_len}");

    let all: Vec<&Pod> = pods.iter().collect();
    let permit = rig.mint_permit(&all).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let (result, _progress) = drive_remote_run(handle).await?;
    let pin = ok_pin(result)?;
    let seeder_id = pin.seeder_id;
    let seeder_idx = pods
        .iter()
        .position(|p| *p.worker.id().as_bytes() == seeder_id)
        .context("seeder is not one of the three pods")?;
    for (i, pod) in pods.iter().enumerate() {
        let calls = pod.state.run_remote_calls.load(SeqCst);
        assert_eq!(
            calls,
            usize::from(i == seeder_idx),
            "only the seeder pod should have run run_remote; pod {} had {calls} calls",
            pod.name
        );
    }
    eprintln!(
        "three_pod: seeder={} run_remote_calls={}",
        pods[seeder_idx].name,
        pods[seeder_idx].state.run_remote_calls.load(SeqCst)
    );

    let expected = sim_scene(SCENE6, 0x11);
    assert_eq!(pin.logical_bytes, expected.len() as u64);
    assert_eq!(pin.meta.raw_scene_len, expected.len() as u64);
    assert_eq!(pin.meta.raw_scene_sha256, sha256(&expected));
    assert!(pin.meta.has_sim_bundle);
    for pod in &pods {
        pod.state.set_expected(expected.clone());
    }

    let permit2 = rig.mint_permit(&all).await?;
    let run = rig.home.start_cloud_remote(
        render_spec(vec![1, 2, 3, 4, 5, 6], 1, Calibration::Off),
        None,
        &permit2,
        &pin,
    )?;
    let frames = drive_render(run, 6).await?;
    assert_eq!(frames.len(), 6);
    assert_pods_scene(&all, true)?;
    for pod in &pods {
        assert!(
            !pod.state.rendered_frames.lock().unwrap().is_empty(),
            "pod {} rendered zero frames",
            pod.name
        );
    }

    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "{acct:?}");
    assert_eq!(acct.home_bake_bytes_recv, 0, "{acct:?}");
    assert_eq!(
        acct.remote_run_input_bytes_sent, bundle_len,
        "remote run input accounting mismatch: {acct:?}"
    );
    ensure!(bundle_len < 4096);
    assert!(
        acct.pod_to_pod_bytes >= 2 * pin.logical_bytes,
        "each of the two sibling pods must pull the full scene P2P: {acct:?} logical={}",
        pin.logical_bytes
    );
    let snapshot = rig.home.snapshot();
    let jobs = snapshot["jobs"].as_array().context("jobs array")?;
    let job = jobs
        .iter()
        .find(|j| j["peer_bytes_transferred"].as_u64().unwrap_or(0) > 0)
        .context("no render job with peer_bytes_transferred")?;
    assert_eq!(job["home_scene_bytes_sent"], 0, "{job}");
    assert!(
        job["peer_bytes_transferred"].as_u64().unwrap() > 0,
        "{job}"
    );
    print_receipts(
        "three_pod_cloud_only_remote_run_zero_home_bake_bytes",
        acct,
        &pin,
    );

    for pod in pods {
        pod.stop().await?;
    }
    rig.server.shutdown().await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_cas_volume_remote_run_serves_siblings_with_p2p_blocked_and_seeder_absent()
-> Result<()> {
    use ba_farm::endpoint::{block_direct_link, unblock_direct_link};
    let rig = Rig::new().await?;
    let shared = rig.dir.path().join("shared-cas");
    std::fs::create_dir_all(&shared)?;
    let mut pods = Vec::new();
    for i in 0..3 {
        pods.push(
            rig.spawn_pod(
                &format!("shared-pod-{i}"),
                true,
                Some(shared.clone()),
                Duration::from_millis(150),
            )
            .await?,
        );
    }
    let spec = remote_spec(&[("scene", "sim6")]);
    let (bundle, _bundle_len) = build_bundle(rig.dir.path(), "shared-run", &spec)?;
    let pod0 = [&pods[0]];
    let permit = rig.mint_permit(&pod0).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let pin = ok_pin(drive_remote_run(handle).await?.0)?;
    assert!(pin.shared_volume, "shared CAS pin must advertise shared_volume");
    assert_eq!(*pods[0].worker.id().as_bytes(), pin.seeder_id);

    for i in 0..3 {
        for j in (i + 1)..3 {
            block_direct_link(pods[i].worker.id(), pods[j].worker.id());
        }
    }
    let expected = sim_scene(SCENE6, 0x11);
    for pod in &pods {
        pod.state.set_expected(expected.clone());
    }
    // Only Pods 1 and 2 are in the permit: the original seeder Pod 0 is absent.
    let siblings = [&pods[1], &pods[2]];
    let permit2 = rig.mint_permit(&siblings).await?;
    let run = rig.home.start_cloud_remote(
        render_spec(vec![1, 2, 3], 1, Calibration::Off),
        None,
        &permit2,
        &pin,
    )?;
    let frames = drive_render(run, 3).await?;
    assert_eq!(frames.len(), 3);
    assert_pods_scene(&siblings, true)?;
    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "{acct:?}");
    assert_eq!(acct.home_bake_bytes_recv, 0, "{acct:?}");
    print_receipts(
        "shared_cas_volume_remote_run_serves_siblings_with_p2p_blocked_and_seeder_absent",
        acct,
        &pin,
    );

    for i in 0..3 {
        for j in (i + 1)..3 {
            unblock_direct_link(pods[i].worker.id(), pods[j].worker.id());
        }
    }
    for pod in pods {
        pod.stop().await?;
    }
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn warm_incremental_edit_reuses_unchanged_cas_chunks() -> Result<()> {
    let rig = Rig::new().await?;
    let mut pods = Vec::new();
    for i in 0..3 {
        pods.push(
            rig.spawn_pod(
                &format!("warm-pod-{i}"),
                true,
                None,
                Duration::from_millis(150),
            )
            .await?,
        );
    }
    let spec1 = RemoteRunSpec {
        keep_session: true,
        ..remote_spec(&[("scene", "sim6")])
    };
    let (bundle1, _len1) = build_bundle(rig.dir.path(), "warm1", &spec1)?;
    let pod0 = [&pods[0]];
    let permit = rig.mint_permit(&pod0).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec1, &bundle1)?;
    let pin1 = ok_pin(drive_remote_run(handle).await?.0)?;
    assert_eq!(pin1.seeder_id, *pods[0].worker.id().as_bytes());
    assert_eq!(pin1.logical_bytes, SCENE6 as u64);
    assert_eq!(pin1.cas_reused_bytes, 0);
    let expected1 = sim_scene(SCENE6, 0x11);
    for pod in &pods {
        pod.state.set_expected(expected1.clone());
    }
    let all: Vec<&Pod> = pods.iter().collect();
    let permit_render1 = rig.mint_permit(&all).await?;
    let run1 = rig.home.start_cloud_remote(
        render_spec(vec![1, 2, 3, 4, 5, 6], 1, Calibration::Off),
        None,
        &permit_render1,
        &pin1,
    )?;
    drive_render(run1, 6).await?;
    assert_pods_scene(&all, true)?;

    let before = rig.home.bake_accounting();
    let spec2 = RemoteRunSpec {
        keep_session: true,
        preferred_seeder: Some(pin1.seeder_id),
        require_preferred_seeder: true,
        ..remote_spec(&[("scene", "sim6_tail")])
    };
    let (bundle2, _len2) = build_bundle(rig.dir.path(), "warm2", &spec2)?;
    let permit2 = rig.mint_permit(&all).await?;
    let handle2 = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit2, &spec2, &bundle2)?;
    let pin2 = ok_pin(drive_remote_run(handle2).await?.0)?;
    assert_eq!(pin2.seeder_id, pin1.seeder_id, "warm edit seeder must be preserved");
    assert_eq!(pods[0].state.run_remote_calls.load(SeqCst), 2);
    assert_eq!(pods[1].state.run_remote_calls.load(SeqCst), 0);
    assert_eq!(pods[2].state.run_remote_calls.load(SeqCst), 0);
    assert!(pin2.cas_reused_bytes > 0, "unchanged chunks must be reused: {pin2:?}");
    assert!(
        pin2.cas_new_bytes < pin2.logical_bytes,
        "only changed chunks should be new: {pin2:?}"
    );
    assert_eq!(
        pin2.cas_new_bytes + pin2.cas_reused_bytes,
        pin2.logical_bytes
    );
    let expected2 = sim_scene(SCENE6, 0x77);
    assert_eq!(&expected1[..5 * 1024 * 1024], &expected2[..5 * 1024 * 1024]);
    assert_ne!(expected1, expected2);
    for pod in &pods {
        pod.state.set_expected(expected2.clone());
    }
    let permit_render2 = rig.mint_permit(&all).await?;
    let run2 = rig.home.start_cloud_remote(
        render_spec(vec![1, 2, 3, 4, 5, 6], 1, Calibration::Off),
        None,
        &permit_render2,
        &pin2,
    )?;
    drive_render(run2, 6).await?;
    assert_pods_scene(&all, true)?;
    let after = rig.home.bake_accounting();
    assert_eq!(after.home_bake_bytes_sent, 0, "{after:?}");
    assert_eq!(after.home_bake_bytes_recv, 0, "{after:?}");
    let delta = after.pod_to_pod_bytes.saturating_sub(before.pod_to_pod_bytes);
    assert!(delta > 0, "changed chunks must be seeded P2P: {after:?}");
    assert!(
        delta < 2 * pin2.logical_bytes,
        "only changed chunks should be re-seeded P2P: delta={delta} logical={}",
        pin2.logical_bytes
    );
    assert_eq!(
        delta,
        2 * pin2.cas_new_bytes,
        "siblings should pull exactly the changed chunks each: delta={delta} cas_new={}",
        pin2.cas_new_bytes
    );
    print_receipts("warm_incremental_edit_reuses_unchanged_cas_chunks", after, &pin2);

    for pod in pods {
        pod.stop().await?;
    }
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_run_basim001_does_not_duplicate_monolithic_and_slice_cas_bytes() -> Result<()> {
    let rig = Rig::new().await?;
    let pod = rig
        .spawn_pod("disk-dedup-pod", true, None, Duration::from_millis(0))
        .await?;
    let spec = remote_spec(&[("scene", "disk_budget")]);
    let (bundle, _bundle_len) = build_bundle(rig.dir.path(), "disk-dedup", &spec)?;
    let cas_before = pod.worker.store().stats().await.bytes;
    let pods = [&pod];
    let permit = rig.mint_permit(&pods).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let pin = ok_pin(drive_remote_run(handle).await?.0)?;
    let cas_after = pod.worker.store().stats().await.bytes;
    ensure!(
        cas_after >= cas_before,
        "Pod 0 CAS bytes shrank during remote run: before={cas_before} after={cas_after}"
    );
    let actual_cas_bytes = cas_after - cas_before;

    let sealed_paths = pod.state.sealed_paths.lock().unwrap().clone();
    ensure!(
        !sealed_paths.is_empty(),
        "fake remote child must have written a sealed scene"
    );
    for path in &sealed_paths {
        ensure!(
            !path.exists(),
            "sealed scene {} must be removed after build_remote_result",
            path.display()
        );
    }

    let expected = scene_for_variant("disk_budget");
    assert_eq!(pin.meta.raw_scene_len, expected.len() as u64);
    assert_eq!(pin.meta.raw_scene_sha256, sha256(&expected));
    assert_eq!(pin.logical_bytes, expected.len() as u64);
    let sim_slices = pin
        .sim_slices
        .as_ref()
        .context("BASIM001 remote run must populate pin.sim_slices")?;
    assert_eq!(sim_slices.frames.len(), 4);

    let mut unique = BTreeMap::<[u8; 32], u32>::new();
    let base = Manifest::decode(&sim_slices.base_manifest_descriptor)?;
    for chunk in &base.chunks {
        unique.entry(chunk.blake3).or_insert(chunk.len);
    }
    for frame_slice in &sim_slices.frames {
        let delta = Manifest::decode(&frame_slice.manifest_descriptor)?;
        for chunk in &delta.chunks {
            unique.entry(chunk.blake3).or_insert(chunk.len);
        }
    }
    let base_and_delta_unique_bytes: u64 =
        unique.values().map(|&len| u64::from(len)).sum();
    let slack = 256 * 1024;
    ensure!(
        pin.cas_new_bytes <= base_and_delta_unique_bytes + slack,
        "cas_new_bytes={} must not duplicate monolithic and slice chunks (base+delta unique={})",
        pin.cas_new_bytes,
        base_and_delta_unique_bytes
    );
    ensure!(
        actual_cas_bytes <= base_and_delta_unique_bytes + slack,
        "Pod 0 CAS stored {actual_cas_bytes} bytes, duplicating monolithic and slice chunks (base+delta unique={base_and_delta_unique_bytes})"
    );
    ensure!(
        actual_cas_bytes * 100 < pin.logical_bytes * 115,
        "Pod 0 CAS stored {actual_cas_bytes} bytes for logical {} (> 1.15x single scene)",
        pin.logical_bytes
    );
    eprintln!(
        "remote_run_basim001_does_not_duplicate_monolithic_and_slice_cas_bytes: logical_bytes={} base_and_delta_unique_bytes={} actual_cas_bytes={} ratio={:.3} cas_new_bytes={} cas_reused_bytes={}",
        pin.logical_bytes,
        base_and_delta_unique_bytes,
        actual_cas_bytes,
        actual_cas_bytes as f64 / pin.logical_bytes as f64,
        pin.cas_new_bytes,
        pin.cas_reused_bytes
    );

    let dest = rig.dir.path().join("pulled/disk-dedup.blend");
    let permit_pull = rig.mint_permit(&pods).await?;
    let mut pull = rig
        .home
        .start_cloud_pull_scene(SESSION, None, &permit_pull, &pin, dest.clone())?;
    let (bytes, digest) = timeout(WAIT, async {
        loop {
            match pull.next().await {
                Some(PullSceneEvent::Progress { .. }) => continue,
                Some(PullSceneEvent::Done { bytes, sha256 }) => {
                    return Ok::<_, anyhow::Error>((bytes, sha256));
                }
                Some(PullSceneEvent::Failed(msg)) => bail!("pull scene failed: {msg}"),
                None => bail!("pull scene ended without result"),
            }
        }
    })
    .await??;
    assert_eq!(bytes, pin.meta.raw_scene_len);
    assert_eq!(digest, pin.meta.raw_scene_sha256);
    let pulled = std::fs::read(&dest)?;
    assert_eq!(pulled, expected);
    assert!(pulled.ends_with(b"BASIM001"), "pulled scene must end with BASIM001");

    pod.stop().await?;
    rig.server.shutdown().await
}

fn compile_test_ext(out_dir: &Path) -> Result<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ext_crate = manifest_dir.parent().unwrap().join("ba-ext");
    let src_dir = ext_crate.join("testdata").join("test_ext");
    let ext_dir = out_dir.join("test_ext");
    std::fs::create_dir_all(ext_dir.join("assets"))?;
    std::fs::create_dir_all(ext_dir.join("src"))?;
    std::fs::copy(
        src_dir.join("extension.toml"),
        ext_dir.join("extension.toml"),
    )?;
    std::fs::copy(src_dir.join("package.blood"), ext_dir.join("package.blood"))?;
    std::fs::copy(
        src_dir.join("src/test_ext.blood"),
        ext_dir.join("src/test_ext.blood"),
    )?;
    std::fs::write(ext_dir.join("assets/marker.bin"), b"BAKU_EXT_ASSET_OK")?;
    let blood = std::env::var_os("BLOOD_BIN")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("blood"));
    let target = ba_farm::ext::host_target_triple();
    let filename = ba_ext::native_v2::target_lib_filenames("baku_test_ext", &target)
        .into_iter()
        .next()
        .context("host target library filename")?;
    let out_lib = ext_dir.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(out_lib.parent().unwrap())?;
    let output = Command::new(&blood)
        .args([
            "--no-color",
            "build",
            "test_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(&ext_dir)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .context("spawn blood build")?;
    ensure!(
        output.status.success(),
        "failed to compile pure-Blood test_ext:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    ensure!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
    Ok(ext_dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pull_scene_opt_in_streams_raw_scene_without_ext_envelope() -> Result<()> {
    let root = tempfile::tempdir()?;
    let ext_dir = compile_test_ext(root.path())?;
    let opts = ResolveOptions {
        extra_search_dirs: vec![ext_dir.clone()],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: root.path().join("fetch"),
        allow_network: false,
    };
    let rig = Rig::new_with_ext(Some(opts)).await?;
    let mut pods = Vec::new();
    for i in 0..3 {
        pods.push(
            rig.spawn_pod(
                &format!("ext-pod-{i}"),
                true,
                None,
                Duration::from_millis(150),
            )
            .await?,
        );
    }
    let mut spec = remote_spec(&[("scene", "sim5_ext")]);
    spec.extensions = ExtRunSpec {
        required: vec![ExtRequirement {
            id: "baku.test_ext".to_owned(),
            eval_ids: vec!["baku.test_ext.eval".to_owned()],
            provenance: None,
        }],
        sources: Vec::new(),
        bake_actors: false,
    };
    let (bundle, _len) = build_bundle(rig.dir.path(), "ext-run", &spec)?;
    let pod0 = [&pods[0]];
    let permit = rig.mint_permit(&pod0).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let pin = ok_pin(drive_remote_run(handle).await?.0)?;
    let expected = sim_scene(SCENE5, 0x33);
    assert_eq!(pin.meta.raw_scene_len, expected.len() as u64);
    assert_eq!(pin.meta.raw_scene_sha256, sha256(&expected));
    assert!(pin.meta.has_ext_envelope, "pin must include BAEXTE01 envelope");
    assert!(pin.logical_bytes > pin.meta.raw_scene_len);
    assert!(
        !pods[0].state.remote_ext_dirs.lock().unwrap().is_empty(),
        "seeder must receive unpacked extension dirs for the remote run"
    );
    let acct_after_run = rig.home.bake_accounting();
    assert_eq!(acct_after_run.home_bake_bytes_sent, 0, "{acct_after_run:?}");

    for pod in &pods {
        pod.state.set_expected(expected.clone());
    }
    let all: Vec<&Pod> = pods.iter().collect();
    let permit_render = rig.mint_permit(&all).await?;
    let run = rig.home.start_cloud_remote(
        render_spec(vec![1, 2, 3], 1, Calibration::Off),
        None,
        &permit_render,
        &pin,
    )?;
    drive_render(run, 3).await?;
    assert_pods_scene(&all, true)?;
    for pod in &pods[1..] {
        let dirs = pod
            .state
            .seen_ext_dirs
            .lock()
            .unwrap()
            .last()
            .cloned()
            .with_context(|| format!("pod {} received no offer extension dirs", pod.name))?;
        ensure!(!dirs.is_empty());
        ensure!(
            dirs[0].join("extension.toml").is_file(),
            "unpacked extension dir missing manifest: {}",
            dirs[0].display()
        );
        assert_eq!(
            std::fs::read(dirs[0].join("assets/marker.bin"))?,
            b"BAKU_EXT_ASSET_OK"
        );
    }
    let acct_render = rig.home.bake_accounting();
    assert_eq!(acct_render.home_bake_bytes_sent, 0, "{acct_render:?}");
    assert_eq!(acct_render.home_bake_bytes_recv, 0, "{acct_render:?}");

    let dest = rig.dir.path().join("pulled/scene.blend");
    let permit_pull = rig.mint_permit(&all).await?;
    let mut pull = rig
        .home
        .start_cloud_pull_scene(SESSION, None, &permit_pull, &pin, dest.clone())?;
    let (bytes, digest) = timeout(WAIT, async {
        loop {
            match pull.next().await {
                Some(PullSceneEvent::Progress { .. }) => continue,
                Some(PullSceneEvent::Done { bytes, sha256 }) => return Ok::<_, anyhow::Error>((bytes, sha256)),
                Some(PullSceneEvent::Failed(msg)) => bail!("pull scene failed: {msg}"),
                None => bail!("pull scene ended without result"),
            }
        }
    })
    .await??;
    assert_eq!(bytes, pin.meta.raw_scene_len);
    assert_eq!(digest, pin.meta.raw_scene_sha256);
    let pulled = std::fs::read(&dest)?;
    assert_eq!(pulled.len() as u64, pin.meta.raw_scene_len);
    assert_eq!(pulled, expected);
    assert!(pulled.ends_with(b"BASIM001"), "pulled scene must end with BASIM001");
    assert!(!pulled.ends_with(b"BAEXTE01"), "pulled scene must strip BAEXTE01");
    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "{acct:?}");
    assert!(
        acct.home_bake_bytes_recv >= pin.meta.raw_scene_len,
        "pull must stream the raw scene to Home: {acct:?} raw={}",
        pin.meta.raw_scene_len
    );
    print_receipts("pull_scene_opt_in_streams_raw_scene_without_ext_envelope", acct, &pin);

    for pod in pods {
        pod.stop().await?;
    }
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fail_closed_when_no_eligible_cloud_worker_or_seeder_missing() -> Result<()> {
    let rig = Rig::new().await?;
    let bad = rig
        .spawn_pod("bad-blood", false, None, Duration::from_millis(0))
        .await?;
    let good0 = rig
        .spawn_pod("good-0", true, None, Duration::from_millis(0))
        .await?;
    let good1 = rig
        .spawn_pod("good-1", true, None, Duration::from_millis(0))
        .await?;
    let spec = remote_spec(&[("scene", "small")]);
    let (bundle, _len) = build_bundle(rig.dir.path(), "fail-closed", &spec)?;

    // 1. Worker with has_blood=false fails closed.
    let bad_permit = rig.mint_permit(&[&bad]).await?;
    let err = rig
        .home
        .start_cloud_remote_run(SESSION, None, &bad_permit, &spec, &bundle)
        .err()
        .context("no-blood worker must fail")?;
    let msg = format!("{err:#}");
    ensure!(msg.contains("has_blood=false"), "unexpected error: {msg}");

    // 2. Bogus permit fails closed.
    let bogus = "00".repeat(16);
    let err = rig
        .home
        .start_cloud_remote_run(SESSION, None, &bogus, &spec, &bundle)
        .err()
        .context("bogus permit must fail")?;
    ensure!(
        format!("{err:#}").contains("invalid_permit"),
        "unexpected error: {err:#}"
    );

    // 3. require_preferred_seeder with a non-member seeder fails closed.
    let prefer_spec = RemoteRunSpec {
        preferred_seeder: Some(*bad.worker.id().as_bytes()),
        require_preferred_seeder: true,
        ..RemoteRunSpec {
            args: spec_args(&[("scene", "small")]),
            ..spec.clone()
        }
    };
    let good1_permit = rig.mint_permit(&[&good1]).await?;
    let err = rig
        .home
        .start_cloud_remote_run(SESSION, None, &good1_permit, &prefer_spec, &bundle)
        .err()
        .context("non-member preferred seeder must fail")?;
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("warm remote session") && msg.contains("pinned to worker"),
        "unexpected error: {msg}"
    );

    // Produce a real non-shared-volume pin, then omit its seeder from the permit.
    let good0_permit = rig.mint_permit(&[&good0]).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &good0_permit, &spec, &bundle)?;
    let pin = ok_pin(drive_remote_run(handle).await?.0)?;
    ensure!(!pin.shared_volume, "pin must not advertise shared_volume");
    assert_eq!(pin.seeder_id, *good0.worker.id().as_bytes());
    let good1_permit2 = rig.mint_permit(&[&good1]).await?;
    let err = rig
        .home
        .start_cloud_remote(
            render_spec(vec![1], 1, Calibration::Off),
            None,
            &good1_permit2,
            &pin,
        )
        .err()
        .context("absent non-shared seeder must fail")?;
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("remote_seeder_unavailable"),
        "unexpected error: {msg}"
    );
    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0);
    assert_eq!(acct.home_bake_bytes_recv, 0);
    print_receipts("fail_closed_when_no_eligible_cloud_worker_or_seeder_missing", acct, &pin);

    for pod in [bad, good0, good1] {
        pod.stop().await?;
    }
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_remote_run_streams_progress_heartbeats() -> Result<()> {
    let rig = Rig::new().await?;
    let pod = rig
        .spawn_pod("slow-pod", true, None, Duration::from_millis(0))
        .await?;
    let spec = remote_spec(&[
        ("scene", "small"),
        ("compiling_ms", "2500"),
        ("executing_ms", "2500"),
        ("packing_ms", "2500"),
    ]);
    let (bundle, _len) = build_bundle(rig.dir.path(), "slow", &spec)?;
    let permit = rig.mint_permit(&[&pod]).await?;
    let started = Instant::now();
    let pod_id = pod.worker.id().to_string();
    let initial_snap = rig.home.snapshot();
    let initial_budget = initial_snap["workers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["id"] == pod_id)
        .and_then(|w| w["cache_budget_bytes"].as_u64())
        .unwrap_or(0);
    assert!(
        initial_budget > 0,
        "connected worker must report non-zero cache_budget_bytes before any render: {initial_snap}"
    );
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let poll_home = rig.home.clone();
    let poll_pod_id = pod_id.clone();
    let poll_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let poll_flag = poll_stop.clone();
    let sampler = tokio::spawn(async move {
        let mut seen_states = BTreeSet::new();
        let mut max_input = 0u64;
        while !poll_flag.load(std::sync::atomic::Ordering::Acquire) {
            let snap = poll_home.snapshot();
            if let Some(w) = snap["workers"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|w| w["id"] == poll_pod_id)
            {
                if let Some(st) = w["state"].as_str() {
                    seen_states.insert(st.to_owned());
                }
                max_input = max_input.max(w["input_bytes_sent"].as_u64().unwrap_or(0));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        (seen_states, max_input)
    });
    let (result, progress) = drive_remote_run(handle).await?;
    poll_stop.store(true, std::sync::atomic::Ordering::Release);
    let (seen_states, max_input) = sampler.await?;
    assert!(
        seen_states.contains("compiling")
            && seen_states.contains("executing")
            && seen_states.contains("sealing"),
        "expected live remote_run worker states (compiling/executing/sealing), got {seen_states:?}"
    );
    assert!(
        max_input > 0,
        "expected live non-zero peer input_bytes_sent during remote_run, got {max_input}"
    );
    let elapsed = started.elapsed();
    let pin = ok_pin(result)?;
    let acct = rig.home.bake_accounting();
    print_receipts("slow_remote_run_streams_progress_heartbeats", acct, &pin);
    let stages: BTreeSet<u8> = progress.iter().map(|(stage, _, _)| *stage).collect();
    assert!(
        progress.len() >= 4,
        "expected multiple progress heartbeats, got {progress:?}"
    );
    assert!(stages.contains(&RemoteRunStage::Compiling.code()), "{stages:?}");
    assert!(stages.contains(&RemoteRunStage::Executing.code()), "{stages:?}");
    assert!(stages.contains(&RemoteRunStage::Packing.code()), "{stages:?}");
    let max_elapsed = progress.iter().map(|(_, _, ms)| *ms).max().unwrap_or(0);
    assert!(
        max_elapsed >= 6_000,
        "progress must span >2 BEAT intervals: {progress:?}"
    );
    assert!(
        elapsed >= Duration::from_millis(7_000),
        "slow run completed too early: {elapsed:?}"
    );
    eprintln!(
        "slow_remote_run: progress_events={} elapsed_ms={} max_heartbeat_ms={} logical_bytes={}",
        progress.len(),
        elapsed.as_millis(),
        max_elapsed,
        pin.logical_bytes
    );
    pod.stop().await?;
    rig.server.shutdown().await
}

// --------------------------------------------------------------------------
// BCB1 cloud-broker forwarding over real QUIC
// --------------------------------------------------------------------------

struct NoopGuard;

impl LeaseGuard for NoopGuard {
    fn finish(self: Box<Self>, _committed: bool) -> BoxFuture<'static, Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

struct LivePod {
    invite_id: String,
    worker: Arc<Worker<TestRenderer>>,
    _state: Arc<PodState>,
    task: JoinHandle<Result<()>>,
    router: ba_farm::iroh::protocol::Router,
}

struct BrokerPoolState {
    pods: Vec<LivePod>,
    next: usize,
    home_addr: Option<ba_farm::iroh::EndpointAddr>,
}

#[derive(Clone)]
struct MockBackend {
    home: Home,
    root: PathBuf,
    state: Arc<Mutex<BrokerPoolState>>,
}

impl MockBackend {
    fn provider_summary() -> ProviderSummary {
        ProviderSummary {
            name: "mock".to_owned(),
            image: "mock-image".to_owned(),
            presets: vec![PresetSummary {
                name: "cpu".to_owned(),
                gpu: "CPU".to_owned(),
                vram_gb: 0,
                disk_gb: 50,
                region: "local".to_owned(),
                cloud: "local".to_owned(),
                max_usd_per_hour_micro: 0,
                has_volume: false,
            }],
            limits: LimitsSummary {
                max_instances: 8,
                max_hourly_micro: 0,
                max_total_micro: 0,
                idle_shutdown_s: 60,
                max_lifetime_s: 600,
            },
            budget: BudgetSummary {
                active_pods: 0,
                retiring_pods: 0,
                active_hourly_micro: 0,
                spent_micro: 0,
                reserved_micro: 0,
                remaining_total_micro: 0,
                remaining_hourly_micro: 0,
            },
            ready: true,
        }
    }

    fn set_home_addr(&self, addr: ba_farm::iroh::EndpointAddr) {
        self.state.lock().unwrap().home_addr = Some(addr);
    }

    fn check_selection(selection: &CloudSelection) -> std::result::Result<(), BrokerError> {
        if selection.provider != "mock" {
            return Err(BrokerError::new(
                BrokerErrorKind::UnknownProvider,
                format!("provider '{}' not installed", selection.provider),
            ));
        }
        if selection.preset != "cpu" {
            return Err(BrokerError::new(
                BrokerErrorKind::UnknownPreset,
                format!("unknown preset '{}'", selection.preset),
            ));
        }
        Ok(())
    }

    async fn ensure_pods(&self, count: usize) -> std::result::Result<Vec<String>, BrokerError> {
        loop {
            let existing: Vec<String> = {
                let st = self.state.lock().unwrap();
                st.pods.iter().take(count).map(|p| p.invite_id.clone()).collect()
            };
            if existing.len() >= count {
                let deadline = tokio::time::Instant::now() + WAIT;
                loop {
                    if existing
                        .iter()
                        .all(|id| self.home.invite_state(id) == "idle")
                    {
                        return Ok(existing);
                    }
                    if tokio::time::Instant::now() >= deadline {
                        return Err(BrokerError::new(
                            BrokerErrorKind::Unavailable,
                            "mock pod did not return idle",
                        ));
                    }
                    sleep(Duration::from_millis(10)).await;
                }
            }
            self.spawn_one_pod().await?;
        }
    }

    async fn spawn_one_pod(&self) -> std::result::Result<(), BrokerError> {
        let (idx, home_addr) = {
            let mut st = self.state.lock().unwrap();
            let idx = st.next;
            st.next += 1;
            let addr = st.home_addr.clone().ok_or_else(|| {
                BrokerError::new(BrokerErrorKind::Unavailable, "home addr not set")
            })?;
            (idx, addr)
        };
        let pod_dir = self.root.join(format!("broker-pod-{idx}"));
        std::fs::create_dir_all(&pod_dir).map_err(|e| {
            BrokerError::new(BrokerErrorKind::Unavailable, format!("pod dir: {e}"))
        })?;
        let (invite_id, token) = self
            .home
            .invite(SESSION, DOC, home_addr, 600)
            .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))?;
        let trust = Trust::open(&pod_dir.join("trust"), Role::Worker).map_err(|e| {
            BrokerError::new(BrokerErrorKind::Unavailable, format!("trust: {e}"))
        })?;
        let state = PodState::new(&format!("broker-pod-{idx}"), Duration::from_millis(250));
        let worker = Worker::bind_with_cache(
            trust,
            LAN,
            pod_dir.join("cache"),
            CPU,
            TestRenderer {
                state: state.clone(),
            },
            StoreConfig::default().with_shared_cache_dir(None),
        )
        .await
        .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))?
        .with_ext_caps(ExtCaps {
            target: host_target_triple(),
            has_blood: true,
            installed: Vec::new(),
        });
        let worker = Arc::new(worker);
        let router = worker.seed_router().spawn();
        let session = worker
            .connect(Some(&token))
            .await
            .map_err(|e| BrokerError::new(BrokerErrorKind::Unavailable, e.to_string()))?;
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(session).await });
        // Wait until Home sees this ephemeral pod idle before returning an invite.
        let deadline = tokio::time::Instant::now() + WAIT;
        loop {
            if self.home.invite_state(&invite_id) == "idle" {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(BrokerError::new(
                    BrokerErrorKind::Unavailable,
                    "mock pod never became idle",
                ));
            }
            sleep(Duration::from_millis(10)).await;
        }
        let mut st = self.state.lock().unwrap();
        st.pods.push(LivePod {
            invite_id,
            worker,
            _state: state,
            task,
            router,
        });
        Ok(())
    }

    async fn shutdown_pods(&self) {
        let pods: Vec<LivePod> = {
            let mut st = self.state.lock().unwrap();
            std::mem::take(&mut st.pods)
        };
        for pod in pods {
            pod.task.abort();
            let _ = pod.task.await;
            let _ = pod.worker.shutdown().await;
            let _ = pod.router.shutdown().await;
        }
    }
}

impl CloudBrokerBackend for MockBackend {
    fn catalog(&self) -> BoxFuture<'static, std::result::Result<Vec<ProviderSummary>, BrokerError>> {
        Box::pin(async move { Ok(vec![Self::provider_summary()]) })
    }

    fn preflight(
        &self,
        _peer: ba_farm::iroh::EndpointId,
        selection: CloudSelection,
    ) -> BoxFuture<'static, std::result::Result<ProviderSummary, BrokerError>> {
        Box::pin(async move {
            Self::check_selection(&selection)?;
            Ok(Self::provider_summary())
        })
    }

    fn acquire(
        &self,
        _peer: ba_farm::iroh::EndpointId,
        selection: CloudSelection,
        _cancel: CancellationToken,
    ) -> BoxFuture<'static, std::result::Result<AcquiredLease, BrokerError>> {
        let this = self.clone();
        Box::pin(async move {
            Self::check_selection(&selection)?;
            let invite_ids = this.ensure_pods(selection.count as usize).await?;
            Ok(AcquiredLease {
                session: SESSION.to_owned(),
                document: DOC,
                invite_ids,
                image: "mock-image".to_owned(),
                reused_pods: 0,
                diagnostics: Vec::new(),
                guard: Box::new(NoopGuard),
            })
        })
    }
}

fn broker_selection(count: u32) -> CloudSelection {
    CloudSelection {
        provider: "mock".to_owned(),
        preset: "cpu".to_owned(),
        count,
        image: None,
        keep_warm_s: Some(60),
        max_usd_micro: None,
        cloud_only: true,
        region: None,
        volume_id: None,
        volume_mount: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn bcb1_cloud_broker_forwards_remote_run_job_and_pull_scene() -> Result<()> {
    let root = tempfile::tempdir()?;
    let home_dir = root.path().join("home");
    std::fs::create_dir_all(&home_dir)?;
    let trust = Trust::open(&home_dir.join("trust"), Role::Home)?;
    std::fs::create_dir_all(home_dir.join("runs"))?;
    let home = Home::new(trust, home_dir.join("runs"), vec![CPU])?
        .with_generation_check(|name, generation| name == SESSION && generation == GENERATION)
        .with_document_check(|name, doc| name == SESSION && doc == DOC);
    let backend = MockBackend {
        home: home.clone(),
        root: root.path().join("pods"),
        state: Arc::new(Mutex::new(BrokerPoolState {
            pods: Vec::new(),
            next: 0,
            home_addr: None,
        })),
    };
    let service = CloudBrokerService::new(
        home.clone(),
        Arc::new(backend.clone()),
        home_dir.join("stage"),
    )
    .with_heartbeat(Duration::from_millis(200));
    let server = home
        .listen_with(LAN, 0, |router| service.register(router))
        .await?;
    let home_addr = server.address()?;
    backend.set_home_addr(home_addr.clone());

    // Pair a secretless LAN peer (the BCB1 client) with Home.
    let peer_state = PodState::new("broker-peer", Duration::from_millis(120));
    let peer_trust = Trust::open(&root.path().join("peer.trust"), Role::Worker)?;
    let peer = Arc::new(
        Worker::bind_with_cache(
            peer_trust,
            LAN,
            root.path().join("peer-cache"),
            CPU,
            TestRenderer {
                state: peer_state.clone(),
            },
            StoreConfig::default().with_shared_cache_dir(None),
        )
        .await?,
    );
    let invite = home
        .host(peer.id(), GENERATION, home_addr.clone())?
        .context("expected LAN pairing invite")?;
    let peer_session = peer.connect(Some(&invite.encode())).await?;
    let p = peer.clone();
    let peer_task = tokio::spawn(async move { p.serve(peer_session).await });
    wait(|| home.ready(GENERATION, Device::Cpu)).await?;
    let peer_ep = peer.endpoint();

    // 1. Forwarded remote run via BCB1 with progress heartbeats.
    let spec = remote_spec(&[
        ("scene", "small"),
        ("compiling_ms", "300"),
        ("executing_ms", "300"),
        ("packing_ms", "300"),
    ]);
    let (bundle_path, bundle_len) = build_bundle(root.path(), "broker-remote", &spec)?;
    let run_progress = Arc::new(Mutex::new(Vec::new()));
    let run_progress_out = run_progress.clone();
    let result = cloud_broker::submit_remote_run(
        LAN,
        &peer_ep,
        home_addr.clone(),
        cloud_broker::SubmitRemoteRunRequest {
            selection: broker_selection(2),
            session: SESSION.to_owned(),
            bundle: cloud_broker::SceneSource::File(bundle_path),
            ext_bundles: Vec::new(),
        },
        CancellationToken::new(),
        |ev| {
            if let ClientEvent::Progress(info) = ev {
                run_progress_out.lock().unwrap().push(info);
            }
            Ok(())
        },
    )
    .await?;
    let run_progress_events = run_progress.lock().unwrap().len();
    assert!(
        run_progress_events > 0,
        "expected BCB1 TAG_PROGRESS events during forwarded remote run"
    );
    let pin = ok_pin(result)?;
    let expected = sim_scene(SMALL, 0x55);
    assert_eq!(pin.meta.raw_scene_len, expected.len() as u64);
    assert_eq!(pin.meta.raw_scene_sha256, sha256(&expected));
    let acct_before = home.bake_accounting();
    assert_eq!(acct_before.home_bake_bytes_sent, 0, "{acct_before:?}");
    assert_eq!(acct_before.home_bake_bytes_recv, 0, "{acct_before:?}");
    assert!(
        acct_before.remote_run_input_bytes_sent >= bundle_len,
        "remote run input must reach the seeder: {acct_before:?} bundle_len={bundle_len}"
    );
    print_receipts("bcb1_after_remote_run", acct_before, &pin);

    // 2. Forwarded remote-seeded render against the pinned manifest (zero scene bytes).
    let job_progress = Arc::new(Mutex::new(Vec::new()));
    let job_progress_out = job_progress.clone();
    let frames = Arc::new(Mutex::new(BTreeMap::<i32, Vec<u8>>::new()));
    let frames_out = frames.clone();
    let outcome = cloud_broker::submit_remote_job(
        LAN,
        &peer_ep,
        home_addr.clone(),
        cloud_broker::SubmitRemoteJobRequest {
            selection: broker_selection(2),
            scene_label: Some("broker.blend".to_owned()),
            spec: render_spec(vec![1, 2, 3], 1, Calibration::Off),
            pin: pin.clone(),
        },
        CancellationToken::new(),
        |ev| {
            match ev {
                ClientEvent::Progress(info) => job_progress_out.lock().unwrap().push(info),
                ClientEvent::VerifiedFrame { meta, data } => {
                    assert_eq!(sha256(&data), meta.sha256);
                    validate_frame(&data).map_err(|e| {
                        BrokerError::new(BrokerErrorKind::RenderFailed, format!("{e:#}"))
                    })?;
                    frames_out.lock().unwrap().insert(meta.unit.frame, data);
                }
                _ => {}
            }
            Ok(())
        },
    )
    .await?;
    assert_eq!(outcome.complete.verified_frames, 3);
    assert_eq!(
        frames.lock().unwrap().keys().copied().collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert!(
        !job_progress.lock().unwrap().is_empty(),
        "expected BCB1 TAG_PROGRESS events during forwarded render"
    );
    let acct_before_pull = home.bake_accounting();
    assert_eq!(acct_before_pull.home_bake_bytes_sent, 0, "{acct_before_pull:?}");
    assert_eq!(acct_before_pull.home_bake_bytes_recv, 0, "{acct_before_pull:?}");
    print_receipts("bcb1_after_remote_job", acct_before_pull, &pin);

    // 3. Explicit forwarded pull-scene: Home receives raw scene bytes only now.
    let dest = root.path().join("pulled-broker.blend");
    let pull_progress = Arc::new(Mutex::new(0usize));
    let pull_progress_out = pull_progress.clone();
    let pulled = cloud_broker::pull_remote_scene(
        LAN,
        &peer_ep,
        home_addr.clone(),
        cloud_broker::PullSceneRequest {
            selection: broker_selection(2),
            session: SESSION.to_owned(),
            pin: pin.clone(),
            dest: dest.clone(),
        },
        CancellationToken::new(),
        |ev| {
            if matches!(ev, ClientEvent::Progress(_)) {
                *pull_progress_out.lock().unwrap() += 1;
            }
            Ok(())
        },
    )
    .await?;
    assert_eq!(pulled.bytes, pin.meta.raw_scene_len);
    assert_eq!(pulled.sha256, pin.meta.raw_scene_sha256);
    let pulled_bytes = std::fs::read(&dest)?;
    assert_eq!(pulled_bytes, expected);
    assert!(pulled_bytes.ends_with(b"BASIM001"));
    assert!(!pulled_bytes.ends_with(b"BAEXTE01"));
    let acct_after = home.bake_accounting();
    assert_eq!(acct_after.home_bake_bytes_sent, 0, "{acct_after:?}");
    assert!(
        acct_after.home_bake_bytes_recv > 0,
        "pull must receive raw scene bytes on Home: {acct_after:?}"
    );
    assert!(
        *pull_progress.lock().unwrap() > 0,
        "expected pull-scene progress events"
    );
    eprintln!(
        "bcb1_cloud_broker: run_progress_events={run_progress_events} job_progress_events={} pull_progress_events={} remote_run_input_bytes_sent={}",
        job_progress.lock().unwrap().len(),
        *pull_progress.lock().unwrap(),
        acct_after.remote_run_input_bytes_sent
    );
    print_receipts("bcb1_after_pull_scene", acct_after, &pin);

    backend.shutdown_pods().await;
    peer_task.abort();
    let _ = peer_task.await;
    let _ = peer.shutdown().await;
    server.shutdown().await?;
    Ok(())
}

fn fill_incompressible(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut state = seed | 1;
    let (chunks, rem) = out.as_chunks_mut::<8>();
    for slot in chunks {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        *slot = z.to_le_bytes();
    }
    for (i, b) in rem.iter_mut().enumerate() {
        *b = (state >> (i * 8)) as u8;
    }
    out
}

async fn run_multi_mb_ext_remote_run_case(
    payload_bytes: usize,
    throttle_bps: Option<u32>,
) -> Result<()> {
    let root = tempfile::tempdir()?;
    let ext_dir = compile_test_ext(root.path())?;
    let payload = fill_incompressible(payload_bytes, 0xBA40_6840_1234_5678);
    let payload_sha = sha256(&payload);
    std::fs::write(ext_dir.join("assets/weights.bin"), &payload)?;

    let opts = ResolveOptions {
        extra_search_dirs: vec![ext_dir.clone()],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: root.path().join("fetch"),
        allow_network: false,
    };
    let rig = Rig::new_with_ext(Some(opts)).await?;
    #[cfg(feature = "test-hooks")]
    if let Some(bps) = throttle_bps {
        ba_farm::home::testing::throttle(&rig.home, bps);
    }
    #[cfg(not(feature = "test-hooks"))]
    let _ = throttle_bps;

    let mut pods = Vec::new();
    for i in 0..3 {
        pods.push(
            rig.spawn_pod(
                &format!("multi-mb-ext-pod-{i}"),
                true,
                None,
                Duration::from_millis(300),
            )
            .await?,
        );
    }
    let mut spec = remote_spec(&[("scene", "sim5_ext")]);
    spec.extensions = ExtRunSpec {
        required: vec![ExtRequirement {
            id: "baku.test_ext".to_owned(),
            eval_ids: vec!["baku.test_ext.eval".to_owned()],
            provenance: None,
        }],
        sources: Vec::new(),
        bake_actors: false,
    };
    let (bundle, _len) = build_bundle(rig.dir.path(), "multi-mb-ext-run", &spec)?;
    let pod0 = [&pods[0]];
    let permit = rig.mint_permit(&pod0).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let (result, _progress) = drive_remote_run(handle).await?;
    let pin = ok_pin(result)?;
    let expected = sim_scene(SCENE5, 0x33);
    assert_eq!(pin.meta.raw_scene_len, expected.len() as u64);
    assert_eq!(pin.meta.raw_scene_sha256, sha256(&expected));
    assert!(pin.meta.has_ext_envelope, "pin must include BAEXTE01 envelope");
    assert!(
        pin.logical_bytes >= expected.len() as u64 + payload_bytes as u64,
        "pinned logical bytes {} must include multi-MB extension payload",
        pin.logical_bytes
    );

    let acct_after_run = rig.home.bake_accounting();
    assert_eq!(acct_after_run.home_bake_bytes_sent, 0, "{acct_after_run:?}");
    assert_eq!(acct_after_run.home_bake_bytes_recv, 0, "{acct_after_run:?}");
    assert!(
        acct_after_run.remote_run_input_bytes_sent >= payload_bytes as u64,
        "expected multi-MB remote-run extension upload: {acct_after_run:?}"
    );

    for pod in &pods {
        pod.state.set_expected(expected.clone());
    }
    let all: Vec<&Pod> = pods.iter().collect();
    let permit_render = rig.mint_permit(&all).await?;
    let run = rig.home.start_cloud_remote(
        render_spec(vec![1, 2, 3, 4, 5, 6], 1, Calibration::Off),
        None,
        &permit_render,
        &pin,
    )?;
    let frames = drive_render(run, 6).await?;
    assert_eq!(frames.len(), 6);
    assert_pods_scene(&all, true)?;
    for pod in &pods[1..] {
        let dirs = pod
            .state
            .seen_ext_dirs
            .lock()
            .unwrap()
            .last()
            .cloned()
            .with_context(|| format!("pod {} received no offer extension dirs", pod.name))?;
        ensure!(!dirs.is_empty());
        let got_weights = std::fs::read(dirs[0].join("assets/weights.bin"))?;
        assert_eq!(got_weights.len(), payload_bytes);
        assert_eq!(sha256(&got_weights), payload_sha);
    }

    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "{acct:?}");
    assert_eq!(acct.home_bake_bytes_recv, 0, "{acct:?}");
    assert!(
        acct.pod_to_pod_bytes > 0,
        "expected sibling pods to pull multi-MB scene+ext P2P: {acct:?}"
    );
    assert!(
        acct.pod_to_pod_bytes >= 2 * payload_bytes as u64,
        "expected both siblings to pull multi-MB extension P2P: {acct:?}"
    );
    print_receipts("multi_mb_ext_bundle_remote_run", acct, &pin);

    for pod in pods {
        pod.stop().await?;
    }
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_mb_ext_bundle_remote_run_and_p2p_fanout() -> Result<()> {
    // 24 MiB incompressible payload exercises multi-chunk / multi-batch send_window()
    // pipelining and P2P extension fanout.
    run_multi_mb_ext_remote_run_case(24 * 1024 * 1024, None).await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_mb_ext_bundle_remote_run_survives_staging_heartbeats() -> Result<()> {
    // 24 MiB at 5 MiB/s spans ~5 s across BEAT (3 s) mid-Need-window so any
    // heartbeat interleaving bug in stage_remote_input/send_window reproduces deterministically.
    run_multi_mb_ext_remote_run_case(24 * 1024 * 1024, Some(5 * 1024 * 1024)).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_run_late_joining_sibling_receives_swarm_upgrade_and_renders_with_zero_home_upload()
-> Result<()> {
    // Regression test for remote_seeder_unreachable when Pod 0 (the pinned
    // seeder) enters render solo BEFORE Pod 1 joins the run: Pod 1 joins late,
    // Home pushes a dynamic Message::Swarm upgrade to Pod 0 (already rendering)
    // and grants Pod 1 with Pod 0 as producer, and Pod 1 pulls all chunks P2P
    // with zero Home scene bytes.
    let dir = tempfile::tempdir()?;
    std::fs::create_dir_all(dir.path().join("jobs"))?;
    let trust = Trust::open(&dir.path().join("home.trust"), Role::Home)?;
    let home = Home::new(trust, dir.path().join("jobs"), vec![CPU])?
        .with_generation_check(|name, g| name == SESSION && g == GENERATION)
        .with_document_check(|name, doc| name == SESSION && doc == DOC);
    let server = home.listen(LAN).await?;
    let home_addr = server.address()?;

    // Spawn Pod 0 alone (no shared volume) as a LAN worker so Pod 1 can join
    // the same run dynamically AFTER Pod 0 has already entered render.
    let state0 = PodState::new("late-seeder-0", Duration::from_millis(250));
    let trust0 = Trust::open(&dir.path().join("pod0.trust"), Role::Worker)?;
    let pod0 = Arc::new(
        Worker::bind_with_cache(
            trust0,
            LAN,
            dir.path().join("pod0-cas"),
            CPU,
            TestRenderer {
                state: state0.clone(),
            },
            StoreConfig::default().with_shared_cache_dir(None),
        )
        .await?
        .with_ext_caps(ExtCaps {
            target: host_target_triple(),
            has_blood: true,
            installed: Vec::new(),
        }),
    );
    let router0 = pod0.seed_router().spawn();
    let invite0 = home
        .host(pod0.id(), GENERATION, home_addr.clone())?
        .context("invite pod0")?;
    let sess0 = pod0.connect(Some(&invite0.encode())).await?;
    let w0 = pod0.clone();
    let task0 = tokio::spawn(async move { w0.serve(sess0).await });
    wait(|| home.ready(GENERATION, Device::Cpu)).await?;

    // 1. Pod 0 runs RemoteRun solo and produces the pinned 6 MiB scene.
    let spec = remote_spec(&[("scene", "sim6")]);
    let (bundle_path, _) = build_bundle(dir.path(), "late-seeder", &spec)?;
    let run_handle =
        home.start_lan_remote_run(SESSION, GENERATION, None, &spec, &bundle_path)?;
    let (res, _) = drive_remote_run(run_handle).await?;
    let pin = ok_pin(res)?;
    ensure!(!pin.shared_volume, "test exercises pure P2P without shared CAS");
    assert_eq!(pin.seeder_id, *pod0.id().as_bytes());

    // 2. Start the remote-seeded render run while ONLY Pod 0 is connected.
    let mut render = home.start_remote(
        render_spec((1..=8).collect(), 1, Calibration::Off),
        GENERATION,
        &pin,
        None,
    )?;
    // Wait until Pod 0 has staged solo and actively entered render (frame 1 in progress or done).
    wait(|| !state0.rendered_frames.lock().unwrap().is_empty()).await?;

    // 3. Now spawn Pod 1 LATE (empty CAS, no shared volume) while Pod 0 is rendering!
    let state1 = PodState::new("late-sibling-1", Duration::from_millis(80));
    let trust1 = Trust::open(&dir.path().join("pod1.trust"), Role::Worker)?;
    let pod1 = Arc::new(
        Worker::bind_with_cache(
            trust1,
            LAN,
            dir.path().join("pod1-cas"),
            CPU,
            TestRenderer {
                state: state1.clone(),
            },
            StoreConfig::default().with_shared_cache_dir(None),
        )
        .await?
        .with_ext_caps(ExtCaps {
            target: host_target_triple(),
            has_blood: true,
            installed: Vec::new(),
        }),
    );
    let router1 = pod1.seed_router().spawn();
    let invite1 = home
        .host(pod1.id(), GENERATION, home_addr.clone())?
        .context("invite pod1")?;
    let sess1 = pod1.connect(Some(&invite1.encode())).await?;
    let w1 = pod1.clone();
    let task1 = tokio::spawn(async move { w1.serve(sess1).await });

    // 4. Drive render to completion: Pod 1 must pull chunks P2P from Pod 0 (zero
    //    Home scene bytes, zero remote_seeder_unreachable) and render frames!
    let mut verified = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match render.next().await? {
                Event::Render { .. } => bail!("remote-seeded render must not render on Home"),
                Event::Verified { unit, .. } => {
                    verified.insert(unit.frame);
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;

    assert_eq!(verified.len(), 8);
    let pod1_frames = state1.rendered_frames.lock().unwrap().len();
    assert!(
        pod1_frames > 0,
        "late-joining Pod 1 must stage via P2P from Pod 0 and render frames (got 0)"
    );
    let acct = home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "Home must send 0 scene bytes: {acct:?}");
    assert!(
        acct.pod_to_pod_bytes >= pin.logical_bytes,
        "Pod 1 must pull full scene P2P from Pod 0: {acct:?} logical={}",
        pin.logical_bytes
    );

    drop(render);
    let _ = home.revoke(&pod0.id().to_string());
    let _ = home.revoke(&pod1.id().to_string());
    let _ = timeout(Duration::from_secs(5), task0).await;
    let _ = timeout(Duration::from_secs(5), task1).await;
    let _ = router0.shutdown().await;
    let _ = router1.shutdown().await;
    let _ = pod0.shutdown().await;
    let _ = pod1.shutdown().await;
    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_run_shared_volume_pin_falls_back_to_p2p_for_pod_without_volume() -> Result<()> {
    // Regression test: Pod 0 has a shared volume mounted (pin.shared_volume == true),
    // while Pod 1 joins without a shared volume mount (e.g. fallback preset). Pod 1
    // must still pull the remote-seeded scene via P2P from Pod 0 instead of hitting
    // remote_seeder_unreachable.
    let rig = Rig::new().await?;
    let shared_dir = rig.dir.path().join("shared-cas");
    std::fs::create_dir_all(&shared_dir)?;
    let pod0 = rig
        .spawn_pod("sv-seeder", true, Some(shared_dir), Duration::from_millis(120))
        .await?;
    let pod1 = rig
        .spawn_pod("sv-p2p-sibling", true, None, Duration::from_millis(120))
        .await?;

    let spec = remote_spec(&[("scene", "sim6")]);
    let (bundle_path, _) = build_bundle(rig.dir.path(), "sv-fallback", &spec)?;
    let permit0 = rig.mint_permit(&[&pod0]).await?;
    let run_handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit0, &spec, &bundle_path)?;
    let (res, _) = drive_remote_run(run_handle).await?;
    let pin = ok_pin(res)?;
    assert!(pin.shared_volume);

    let permit = rig.mint_permit(&[&pod0, &pod1]).await?;
    let mut render = rig.home.start_cloud_remote(
        render_spec((1..=6).collect(), 1, Calibration::Off),
        None,
        &permit,
        &pin,
    )?;
    let mut verified = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match render.next().await? {
                Event::Render { .. } => bail!("cloud-only must not render on Home"),
                Event::Verified { unit, .. } => {
                    verified.insert(unit.frame);
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;

    assert_eq!(verified.len(), 6);
    assert!(
        !pod1.state.rendered_frames.lock().unwrap().is_empty(),
        "Pod 1 without shared volume must stage via P2P from Pod 0 and render"
    );
    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "{acct:?}");
    assert!(
        acct.pod_to_pod_bytes >= pin.logical_bytes,
        "expected P2P transfer to Pod 1: {acct:?}"
    );

    drop(render);
    pod0.stop().await?;
    pod1.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn remote_run_basim001_delta_slices_stage_base_once_both_pods_work_and_adaptive_chunking_fires()
-> Result<()> {
    // Real multi-pod cloud-only BASIM001 test (Bug A + Bug B):
    // 1. Pod 0 runs RemoteRun producing a 4 MiB base .blend + 12 distinct
    //    64 KiB BASIM001 frames (pin.sim_slices populated).
    // 2. Both Pod 0 and Pod 1 render 12 frames with chunk_size = 0 (adaptive)
    //    while a second disjoint cloud-only run runs concurrently on the same
    //    Home broker (verifying concurrent disjoint runs NEVER cause per-frame
    //    base re-staging!).
    // 3. Asserts:
    //    - Base .blend staged & opened ONCE per pod (base_opens == 1),
    //    - Both Pod 0 and Pod 1 actively verify frames (pod0 > 0 && pod1 > 0),
    //    - home_bake_bytes_sent == 0,
    //    - fluid_sample_bytes > 0 && max_fluid_slice_bytes > 0,
    //    - cache_hit_bytes stays far below base_blend * frames (no per-frame re-stage!),
    //    - adaptive chunking delivers chunk_size > 1 (slice_bytes_seen has deltas).
    let rig = Rig::new().await?;
    let pod0 = rig
        .spawn_pod("delta-pod-0", true, None, Duration::from_millis(60))
        .await?;
    let pod1 = rig
        .spawn_pod("delta-pod-1", true, None, Duration::from_millis(60))
        .await?;
    let pod_other = rig
        .spawn_pod("disjoint-pod-2", true, None, Duration::from_millis(120))
        .await?;

    let spec = remote_spec(&[("scene", "multiframe12")]);
    let (bundle, _) = build_bundle(rig.dir.path(), "delta-mf12", &spec)?;
    let permit_bake = rig.mint_permit(&[&pod0]).await?;
    let run_handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit_bake, &spec, &bundle)?;
    let pin = ok_pin(drive_remote_run(run_handle).await?.0)?;
    let sim_slices = pin
        .sim_slices
        .as_ref()
        .context("BASIM001 RemoteRun must populate RemoteScenePin.sim_slices")?;
    assert_eq!(sim_slices.frames.len(), 12);
    assert!(
        sim_slices.base_logical_bytes < pin.logical_bytes,
        "base scene ({}) must exclude dynamic per-frame payloads ({})",
        sim_slices.base_logical_bytes,
        pin.logical_bytes
    );

    let spec_other = remote_spec(&[("scene", "small")]);
    let (bundle_other, _) = build_bundle(rig.dir.path(), "disjoint-small", &spec_other)?;
    let permit_other_bake = rig.mint_permit(&[&pod_other]).await?;
    let pin_other = ok_pin(
        drive_remote_run(rig.home.start_cloud_remote_run(
            SESSION,
            None,
            &permit_other_bake,
            &spec_other,
            &bundle_other,
        )?)
        .await?
        .0,
    )?;

    let permit_main = rig.mint_permit(&[&pod0, &pod1]).await?;
    let permit_other = rig.mint_permit(&[&pod_other]).await?;

    let adaptive_chunk = ba_farm::scheduler::Scheduler::adaptive_chunk_size(12);
    assert!(
        adaptive_chunk > 1,
        "adaptive chunk size for 12 frames must exceed 1, got {adaptive_chunk}"
    );
    let mut main_run = rig.home.start_cloud_remote(
        render_spec((1..=12).collect(), adaptive_chunk, Calibration::Off),
        None,
        &permit_main,
        &pin,
    )?;
    let mut other_run = rig.home.start_cloud_remote(
        render_spec(
            (1..=6).collect(),
            ba_farm::scheduler::Scheduler::adaptive_chunk_size(6),
            Calibration::Off,
        ),
        None,
        &permit_other,
        &pin_other,
    )?;

    let (main_res, other_res) = tokio::join!(
        timeout(WAIT, async {
            let mut count = 0usize;
            loop {
                match main_run.next().await? {
                    Event::Render { .. } => bail!("cloud-only must not render on Home"),
                    Event::Verified { .. } => count += 1,
                    Event::Complete => break,
                }
            }
            Ok::<_, anyhow::Error>(count)
        }),
        timeout(WAIT, async {
            let mut count = 0usize;
            loop {
                match other_run.next().await? {
                    Event::Render { .. } => bail!("cloud-only must not render on Home"),
                    Event::Verified { .. } => count += 1,
                    Event::Complete => break,
                }
            }
            Ok::<_, anyhow::Error>(count)
        }),
    );
    assert_eq!(main_res??, 12);
    assert_eq!(other_res??, 6);

    assert!(pod0.state.take_errors().is_empty());
    assert!(pod1.state.take_errors().is_empty());

    let pod0_frames = pod0.state.rendered_frames.lock().unwrap().len();
    let pod1_frames = pod1.state.rendered_frames.lock().unwrap().len();
    assert!(
        pod0_frames > 0 && pod1_frames > 0,
        "both Pod 0 ({pod0_frames}) and Pod 1 ({pod1_frames}) must verify frames"
    );

    let pod0_opens = pod0.state.seen_scene_ptrs.lock().unwrap().len();
    let pod1_opens = pod1.state.seen_scene_ptrs.lock().unwrap().len();
    assert_eq!(
        pod0_opens, 1,
        "Pod 0 must stage & open base .blend ONCE (even with concurrent disjoint run), got {pod0_opens}"
    );
    assert_eq!(
        pod1_opens, 1,
        "Pod 1 must stage & open base .blend ONCE (even with concurrent disjoint run), got {pod1_opens}"
    );

    let pod0_slices = pod0.state.slice_bytes_seen.lock().unwrap().clone();
    let pod1_slices = pod1.state.slice_bytes_seen.lock().unwrap().clone();
    assert!(!pod0_slices.is_empty() && !pod1_slices.is_empty());
    for &sz in pod0_slices.iter().chain(pod1_slices.iter()) {
        assert!(
            sz < 256 * 1024,
            "delta sim slice must be lightweight (~64 KiB), not base .blend; got {sz} bytes"
        );
    }

    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "{acct:?}");
    assert!(
        acct.pod_to_pod_bytes >= sim_slices.base_logical_bytes,
        "Pod 1 must pull base + delta chunks P2P from Pod 0: {acct:?}"
    );

    let snap = rig.home.snapshot();
    let jobs = snap["jobs"].as_array().unwrap();
    let main_job = jobs
        .iter()
        .find(|j| j["total"].as_u64() == Some(12))
        .context("missing 12-frame main job in snapshot")?;
    let fluid_sample_bytes = main_job["fluid_sample_bytes"].as_u64().unwrap_or(0);
    let max_fluid_slice_bytes = main_job["max_fluid_slice_bytes"].as_u64().unwrap_or(0);
    let cache_hit_bytes = main_job["cache_hit_bytes"].as_u64().unwrap_or(0);
    assert!(
        fluid_sample_bytes >= 12 * 64 * 1024,
        "expected fluid_sample_bytes >= 12 * 64 KiB, got {fluid_sample_bytes} in {main_job}"
    );
    assert!(
        max_fluid_slice_bytes >= 64 * 1024,
        "expected max_fluid_slice_bytes >= 64 KiB, got {max_fluid_slice_bytes}"
    );
    assert!(
        cache_hit_bytes < 2 * sim_slices.base_logical_bytes + fluid_sample_bytes + 1024 * 1024,
        "cache_hit_bytes ({cache_hit_bytes}) must not re-stage base ({}) per frame",
        sim_slices.base_logical_bytes
    );

    drop(main_run);
    drop(other_run);
    pod0.stop().await?;
    pod1.stop().await?;
    pod_other.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_pod_duplicate_chunk_basim001_ext_cloud_only_pulls_p2p_without_fallback()
-> Result<()> {
    let root = tempfile::tempdir()?;
    let ext_dir = compile_test_ext(root.path())?;
    let opts = ResolveOptions {
        extra_search_dirs: vec![ext_dir.clone()],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: root.path().join("fetch"),
        allow_network: false,
    };
    let rig = Rig::new_with_ext(Some(opts)).await?;
    let mut pods = Vec::new();
    for i in 0..3 {
        pods.push(
            rig.spawn_pod(
                &format!("dup-pod-{i}"),
                true,
                None,
                Duration::from_millis(150),
            )
            .await?,
        );
    }
    let mut spec = remote_spec(&[("scene", "dup24")]);
    spec.extensions = ExtRunSpec {
        required: vec![ExtRequirement {
            id: "baku.test_ext".to_owned(),
            eval_ids: vec!["baku.test_ext.eval".to_owned()],
            provenance: None,
        }],
        sources: Vec::new(),
        bake_actors: false,
    };
    let (bundle, _bundle_len) = build_bundle(rig.dir.path(), "dup24-run", &spec)?;
    let pod0 = [&pods[0]];
    let permit = rig.mint_permit(&pod0).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let pin = ok_pin(drive_remote_run(handle).await?.0)?;
    assert!(pin.meta.has_ext_envelope, "pin must include BAEXTE01 envelope");
    let full_manifest = Manifest::decode(&pin.manifest_descriptor)?;
    let full_unique = unique_chunk_count(&full_manifest);
    assert!(
        full_unique < full_manifest.chunks.len(),
        "full duplicate-chunk manifest must have repeated chunks: unique={full_unique} total={}",
        full_manifest.chunks.len()
    );
    let sim_slices = pin
        .sim_slices
        .as_ref()
        .context("multi-frame BASIM001 RemoteRun must populate pin.sim_slices")?;
    assert_eq!(sim_slices.frames.len(), 12);
    let base_manifest = Manifest::decode(&sim_slices.base_manifest_descriptor)?;
    let base_unique = unique_chunk_count(&base_manifest);
    assert!(
        base_unique < base_manifest.chunks.len(),
        "base duplicate-chunk manifest must have repeated chunks: unique={base_unique} total={}",
        base_manifest.chunks.len()
    );
    ensure!(
        !pods[0].state.remote_ext_dirs.lock().unwrap().is_empty(),
        "seeder must receive unpacked extension dirs for the remote run"
    );

    let all: Vec<&Pod> = pods.iter().collect();
    let permit_render = rig.mint_permit(&all).await?;
    let run = rig.home.start_cloud_remote(
        render_spec((1..=12).collect(), 1, Calibration::Off),
        None,
        &permit_render,
        &pin,
    )?;
    let frames = drive_render(run, 12).await?;
    assert_eq!(frames.len(), 12);
    for pod in &pods {
        let errors = pod.state.take_errors();
        ensure!(errors.is_empty(), "pod {} errors: {errors:?}", pod.name);
        ensure!(
            pod.state.render_calls.load(SeqCst) > 0,
            "pod {} never rendered",
            pod.name
        );
        ensure!(
            !pod.state.rendered_frames.lock().unwrap().is_empty(),
            "pod {} contributed zero frames",
            pod.name
        );
        let dirs = pod
            .state
            .seen_ext_dirs
            .lock()
            .unwrap()
            .last()
            .cloned()
            .with_context(|| format!("pod {} received no extension dirs", pod.name))?;
        ensure!(!dirs.is_empty());
        assert_eq!(
            std::fs::read(dirs[0].join("assets/marker.bin"))?,
            b"BAKU_EXT_ASSET_OK"
        );
    }

    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "{acct:?}");
    assert_eq!(acct.home_bake_bytes_recv, 0, "{acct:?}");
    assert!(acct.pod_to_pod_bytes > 0, "{acct:?}");
    let snapshot = rig.home.snapshot();
    let snapshot_text = serde_json::to_string(&snapshot)?;
    ensure!(
        !snapshot_text.contains("remote_seeder_unreachable"),
        "unexpected remote_seeder_unreachable in snapshot: {snapshot}"
    );
    let jobs = snapshot["jobs"].as_array().context("jobs array")?;
    let job = jobs
        .iter()
        .find(|j| {
            j["total"].as_u64() == Some(12) && j["session"].as_str() == Some(SESSION)
        })
        .context("missing 12-frame duplicate-chunk render job")?;
    let p2p_succeeded = job["p2p_succeeded"].as_u64().unwrap_or(0);
    let peer_bytes = job["peer_bytes_transferred"].as_u64().unwrap_or(0);
    let p2p_saved = job["p2p_saved_bytes"].as_u64().unwrap_or(0);
    assert!(p2p_succeeded > 0, "{job}");
    assert!(peer_bytes > 0, "{job}");
    assert!(p2p_saved > 0, "{job}");
    assert_eq!(
        job["p2p_fallback_reasons"],
        serde_json::json!({}),
        "unexpected P2P fallback reasons: {job}"
    );
    let workers = snapshot["workers"].as_array().context("workers array")?;
    for pod in &pods[1..3] {
        let id = pod.worker.id().to_string();
        let row = workers
            .iter()
            .find(|w| w["id"].as_str() == Some(id.as_str()))
            .with_context(|| format!("missing snapshot worker row for {}", pod.name))?;
        assert!(
            row["peer_bytes_transferred"].as_u64().unwrap_or(0) > 0,
            "pod {} pulled zero bytes P2P: {row}",
            pod.name
        );
    }
    let lanes = job["lanes"].as_array().context("lanes array")?;
    let mut per_pod_frames = Vec::new();
    for pod in &pods {
        let lane_id = hex::encode(pod.worker.id().as_bytes());
        let verified = lanes
            .iter()
            .find(|lane| lane["id"].as_str() == Some(lane_id.as_str()))
            .and_then(|lane| lane["verified"].as_u64())
            .unwrap_or(0);
        assert!(
            verified >= 1,
            "pod {} verified zero frames; lanes={lanes:?}",
            pod.name
        );
        let rendered = pod.state.rendered_frames.lock().unwrap().len();
        assert!(rendered >= 1, "pod {} rendered zero frames", pod.name);
        per_pod_frames.push(verified);
    }
    eprintln!(
        "[dup_chunk_3pod] unique_chunks={full_unique} total_chunks={} base_unique_chunks={base_unique} base_total_chunks={} p2p_succeeded={p2p_succeeded} peer_bytes_transferred={peer_bytes} p2p_saved_bytes={p2p_saved} home_bake_bytes_sent={} pod_to_pod_bytes={} per_pod_verified_frames={per_pod_frames:?}",
        full_manifest.chunks.len(),
        base_manifest.chunks.len(),
        acct.home_bake_bytes_sent,
        acct.pod_to_pod_bytes
    );

    for pod in pods {
        pod.stop().await?;
    }
    rig.server.shutdown().await
}

#[cfg(feature = "test-hooks")]
async fn bake_duplicate_pin(
    rig: &Rig,
    pod_name: &str,
    variant: &str,
) -> Result<(Pod, RemoteScenePin)> {
    let pod = rig
        .spawn_pod(pod_name, true, None, Duration::from_millis(0))
        .await?;
    let spec = remote_spec(&[("scene", variant)]);
    let (bundle, _) = build_bundle(rig.dir.path(), &format!("{pod_name}-bake"), &spec)?;
    let pods = [&pod];
    let permit = rig.mint_permit(&pods).await?;
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let (result, _) = drive_remote_run(handle).await?;
    let pin = ok_pin(result)?;
    Ok((pod, pin))
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zero_push_race_raw_seed_fetch_serves_duplicate_and_delta_chunks_immediately()
-> Result<()> {
    use ba_farm::home::testing::{
        home_key, peer_epoch, raw_seed_fetch, sign_run_token, swarm_signature_count,
    };
    let rig = Rig::new().await?;
    let (pod0, pin) = bake_duplicate_pin(&rig, "race-pod-0", "dup_small").await?;
    let manifest = Manifest::decode(&pin.manifest_descriptor)?;
    let unique = unique_chunk_count(&manifest);
    assert!(
        unique < manifest.chunks.len(),
        "race scene must contain duplicate chunks: unique={unique} total={}",
        manifest.chunks.len()
    );
    let mut counts = BTreeMap::<[u8; 32], usize>::new();
    for chunk in &manifest.chunks {
        *counts.entry(chunk.blake3).or_default() += 1;
    }
    let dup_hash = counts
        .iter()
        .find_map(|(hash, count)| (*count >= 2).then_some(*hash))
        .context("scene must contain at least one duplicated chunk")?;
    let dup_chunk = *manifest
        .chunks
        .iter()
        .find(|chunk| chunk.blake3 == dup_hash)
        .context("duplicate chunk missing from manifest")?;
    let pod0_id = pod0.worker.id();
    let pod0_addr = LAN.address(&pod0.worker.endpoint())?;
    let pod0_epoch = peer_epoch(&rig.home, pod0_id).context("missing Pod 0 epoch")?;
    let pod1_ep = LAN.bind(iroh::SecretKey::generate()).await?;
    let pod1_addr = LAN.address(&pod1_ep)?;
    let run_id = ba_farm::random::<16>();
    let key = home_key(&rig.home);
    let token = sign_run_token(
        &key,
        run_id,
        0,
        vec![
            (pod0_addr.clone(), pod0_epoch),
            (pod1_addr, 42),
        ],
        Some(pod0_id),
    )?;
    assert_eq!(
        swarm_signature_count(&rig.home, run_id),
        None,
        "Home must never have signed or pushed Message::Swarm for the raw-token run"
    );
    let mut fetches = vec![
        ("manifest_first", manifest.chunks[0]),
        ("duplicate", dup_chunk),
    ];
    if let Some(slices) = pin.sim_slices.as_ref() {
        let delta = Manifest::decode(&slices.frames[0].manifest_descriptor)?;
        let delta_chunk = *delta
            .chunks
            .last()
            .context("empty delta slice manifest")?;
        fetches.push(("delta_slice", delta_chunk));
    }
    for (label, chunk) in fetches {
        let started = Instant::now();
        let res = timeout(
            Duration::from_secs(2),
            raw_seed_fetch(&pod1_ep, pod0_addr.clone(), &token, 42, chunk),
        )
        .await??;
        let elapsed = started.elapsed();
        let bytes = res
            .map_err(|status| anyhow::anyhow!("{label} raw seed fetch returned status {status}"))?;
        chunk.check(&bytes)?;
        assert!(
            elapsed < Duration::from_secs(2),
            "{label} fetch took {elapsed:?} (old HELLO admit wait is 5s)"
        );
        eprintln!(
            "[zero_push_race] label={label} elapsed_ms={} bytes={}",
            elapsed.as_millis(),
            bytes.len()
        );
    }
    pod0.stop().await?;
    rig.server.shutdown().await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_slice_delta_p2p_renders_eight_plus_frames_with_zero_per_slice_resigning()
-> Result<()> {
    use ba_farm::home::testing::swarm_signature_count;
    let rig = Rig::new().await?;
    let pod0 = rig
        .spawn_pod(
            "delta-resign-pod-0",
            true,
            None,
            Duration::from_millis(1200),
        )
        .await?;
    let pod1 = rig
        .spawn_pod("delta-resign-pod-1", true, None, Duration::from_millis(2))
        .await?;
    let spec = remote_spec(&[("scene", "dup_multi10")]);
    let (bundle, _) = build_bundle(rig.dir.path(), "delta-dup10", &spec)?;
    let seeder = [&pod0];
    let permit_bake = rig.mint_permit(&seeder).await?;
    let run_handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit_bake, &spec, &bundle)?;
    let pin = ok_pin(drive_remote_run(run_handle).await?.0)?;
    let sim_slices = pin
        .sim_slices
        .as_ref()
        .context("BASIM001 RemoteRun must populate sim_slices")?;
    assert!(
        sim_slices.frames.len() >= 8,
        "expected at least 8 delta slices, got {}",
        sim_slices.frames.len()
    );
    let base = Manifest::decode(&sim_slices.base_manifest_descriptor)?;
    let base_unique = unique_chunk_count(&base);
    assert!(
        base_unique < base.chunks.len(),
        "base manifest must contain duplicate chunks: unique={base_unique} total={}",
        base.chunks.len()
    );
    let mut delta_slices = 0usize;
    for frame_slice in &sim_slices.frames {
        let delta = Manifest::decode(&frame_slice.manifest_descriptor)?;
        let delta_unique = unique_chunk_count(&delta);
        assert!(
            delta_unique < delta.chunks.len(),
            "delta slice frame {} must contain duplicate chunks: unique={delta_unique} total={}",
            frame_slice.frame,
            delta.chunks.len()
        );
        delta_slices += 1;
    }
    assert!(delta_slices >= 8);

    let cohorts = [&pod0, &pod1];
    let permit = rig.mint_permit(&cohorts).await?;
    let expected_frames = sim_slices.frames.len();
    let mut run = rig.home.start_cloud_remote(
        render_spec((1..=expected_frames as i32).collect(), 1, Calibration::Off),
        None,
        &permit,
        &pin,
    )?;
    let run_id = run.id();
    wait(|| swarm_signature_count(&rig.home, run_id).is_some_and(|n| n >= 1)).await?;
    let sig_before = swarm_signature_count(&rig.home, run_id)
        .context("missing swarm signature count before slices")?;
    assert_eq!(
        sig_before, 1,
        "expected exactly one signed RunToken once both pods are in the swarm"
    );
    let mut verified = 0usize;
    timeout(WAIT, async {
        loop {
            match run.next().await? {
                Event::Render { .. } => {
                    bail!("cloud-only delta run must not render on Home")
                }
                Event::Verified { .. } => verified += 1,
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    let sig_after = swarm_signature_count(&rig.home, run_id)
        .context("run disappeared before post-slice signature count")?;
    assert_eq!(
        sig_after, sig_before,
        "per-slice grant re-signing detected: before={sig_before} after={sig_after}"
    );
    assert_eq!(
        sig_after, 1,
        "expected zero per-slice re-signing (1 signature total), got {sig_after}"
    );
    assert_eq!(verified, expected_frames);
    let pod1_frames = pod1.state.rendered_frames.lock().unwrap().len();
    let pod0_frames = pod0.state.rendered_frames.lock().unwrap().len();
    assert!(
        pod1_frames >= 8,
        "Pod 1 must render >= 8 consecutive delta slices via P2P, got {pod1_frames}"
    );
    let pod1_slices = pod1.state.slice_bytes_seen.lock().unwrap().len();
    assert!(
        pod1_slices >= 8,
        "Pod 1 must receive >= 8 delta sim slices, got {pod1_slices}"
    );
    let pod0_errors = pod0.state.take_errors();
    let pod1_errors = pod1.state.take_errors();
    ensure!(pod0_errors.is_empty(), "pod0 errors: {pod0_errors:?}");
    ensure!(pod1_errors.is_empty(), "pod1 errors: {pod1_errors:?}");

    let snapshot = rig.home.snapshot();
    let snapshot_text = serde_json::to_string(&snapshot)?;
    ensure!(
        !snapshot_text.contains("remote_seeder_unreachable"),
        "unexpected remote_seeder_unreachable in snapshot: {snapshot}"
    );
    let jobs = snapshot["jobs"].as_array().context("jobs array")?;
    let job = jobs
        .iter()
        .find(|j| {
            j["total"].as_u64() == Some(expected_frames as u64)
                && j["session"].as_str() == Some(SESSION)
        })
        .context("missing multi-slice delta job")?;
    let p2p_succeeded = job["p2p_succeeded"].as_u64().unwrap_or(0);
    let peer_bytes = job["peer_bytes_transferred"].as_u64().unwrap_or(0);
    assert!(p2p_succeeded > 0, "{job}");
    assert!(peer_bytes > 0, "{job}");
    assert_eq!(job["home_scene_bytes_sent"].as_u64(), Some(0), "{job}");
    let acct = rig.home.bake_accounting();
    assert_eq!(acct.home_bake_bytes_sent, 0, "{acct:?}");
    assert!(acct.pod_to_pod_bytes > 0, "{acct:?}");
    let workers = snapshot["workers"].as_array().context("workers array")?;
    let pod1_id = pod1.worker.id().to_string();
    let row = workers
        .iter()
        .find(|w| w["id"].as_str() == Some(pod1_id.as_str()))
        .context("missing Pod 1 worker row")?;
    assert!(
        row["peer_bytes_transferred"].as_u64().unwrap_or(0) > 0,
        "Pod 1 pulled zero bytes P2P: {row}"
    );
    eprintln!(
        "[delta_multi_slice_no_resign] delta_slices={delta_slices} base_unique_chunks={base_unique} base_total_chunks={} pod0_frames={pod0_frames} pod1_frames={pod1_frames} pod1_slices={pod1_slices} p2p_succeeded={p2p_succeeded} peer_bytes_transferred={peer_bytes} home_bake_bytes_sent={} sig_before={sig_before} sig_after={sig_after}",
        base.chunks.len(),
        acct.home_bake_bytes_sent
    );

    drop(run);
    pod0.stop().await?;
    pod1.stop().await?;
    rig.server.shutdown().await
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn skewed_clock_security_fail_closed_and_cloud_only_failure_telemetry() -> Result<()> {
    use ba_farm::home::testing::{
        SEED_STATUS_NOT_FOUND, SEED_STATUS_REVOKED, SEED_STATUS_UNAUTHORIZED, home_key,
        peer_epoch, raw_seed_fetch, sign_run_token, swarm_signature_count,
    };
    use ba_farm::manifest::Chunk;
    use std::time::UNIX_EPOCH;

    let rig = Rig::new().await?;
    let (pod0, pin) = bake_duplicate_pin(&rig, "sec-pod-0", "dup_small").await?;
    let manifest = Manifest::decode(&pin.manifest_descriptor)?;
    let chunk = *manifest.chunks.first().context("empty manifest")?;
    let manifest_unique = unique_chunk_count(&manifest);
    ensure!(
        manifest_unique < manifest.chunks.len(),
        "security fixture scene must contain duplicate chunks"
    );
    let pod0_id = pod0.worker.id();
    let pod0_addr = LAN.address(&pod0.worker.endpoint())?;
    let pod0_epoch = peer_epoch(&rig.home, pod0_id).context("missing Pod 0 epoch")?;
    let caller_ep = LAN.bind(iroh::SecretKey::generate()).await?;
    let caller_addr = LAN.address(&caller_ep)?;
    let key = home_key(&rig.home);
    let now_unix = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_secs();
    let peers = || {
        vec![
            (pod0_addr.clone(), pod0_epoch),
            (caller_addr.clone(), 42),
        ]
    };

    for issued in [
        0u64,
        now_unix.saturating_sub(86_400),
        now_unix.saturating_add(86_400),
        u64::MAX,
    ] {
        let token = sign_run_token(
            &key,
            ba_farm::random::<16>(),
            issued,
            peers(),
            Some(pod0_id),
        )?;
        let started = Instant::now();
        let res = timeout(
            Duration::from_secs(2),
            raw_seed_fetch(&caller_ep, pod0_addr.clone(), &token, 42, chunk),
        )
        .await??;
        let elapsed = started.elapsed();
        let bytes = res
            .map_err(|status| anyhow::anyhow!("skewed issued={issued} returned status {status}"))?;
        chunk.check(&bytes)?;
        assert!(
            elapsed < Duration::from_secs(2),
            "skewed issued={issued} fetch took {elapsed:?}"
        );
        eprintln!(
            "[security_skew] issued={issued} elapsed_ms={} bytes={}",
            elapsed.as_millis(),
            bytes.len()
        );
    }

    let forged_key = iroh::SecretKey::generate();
    let forged_token = sign_run_token(
        &forged_key,
        ba_farm::random::<16>(),
        now_unix,
        peers(),
        Some(pod0_id),
    )?;
    let res = timeout(
        Duration::from_secs(2),
        raw_seed_fetch(&caller_ep, pod0_addr.clone(), &forged_token, 42, chunk),
    )
    .await??;
    assert_eq!(
        res,
        Err(SEED_STATUS_UNAUTHORIZED),
        "forged Home key must return STATUS_UNAUTHORIZED"
    );

    let outsider_ep = LAN.bind(iroh::SecretKey::generate()).await?;
    let roster_token = sign_run_token(
        &key,
        ba_farm::random::<16>(),
        now_unix,
        peers(),
        Some(pod0_id),
    )?;
    let res = timeout(
        Duration::from_secs(2),
        raw_seed_fetch(&outsider_ep, pod0_addr.clone(), &roster_token, 42, chunk),
    )
    .await??;
    assert_eq!(
        res,
        Err(SEED_STATUS_UNAUTHORIZED),
        "peer outside signed roster must return STATUS_UNAUTHORIZED"
    );

    let epoch_token = sign_run_token(
        &key,
        ba_farm::random::<16>(),
        now_unix,
        peers(),
        Some(pod0_id),
    )?;
    let res = timeout(
        Duration::from_secs(2),
        raw_seed_fetch(&caller_ep, pod0_addr.clone(), &epoch_token, 43, chunk),
    )
    .await??;
    assert_eq!(
        res,
        Err(SEED_STATUS_UNAUTHORIZED),
        "wrong caller epoch must return STATUS_UNAUTHORIZED"
    );

    let bad_pod0_peers = vec![
        (pod0_addr.clone(), pod0_epoch.wrapping_add(1)),
        (caller_addr.clone(), 42),
    ];
    let wrong_epoch_token = sign_run_token(
        &key,
        ba_farm::random::<16>(),
        now_unix,
        bad_pod0_peers,
        Some(pod0_id),
    )?;
    let res = timeout(
        Duration::from_secs(2),
        raw_seed_fetch(&caller_ep, pod0_addr.clone(), &wrong_epoch_token, 42, chunk),
    )
    .await??;
    assert_eq!(
        res,
        Err(SEED_STATUS_UNAUTHORIZED),
        "wrong Pod 0 epoch must return STATUS_UNAUTHORIZED"
    );

    let unpinned_bytes = b"secret-unpinned-cas-chunk-that-must-never-be-served".to_vec();
    let unpinned_chunk = Chunk::new(&unpinned_bytes);
    pod0.worker
        .store()
        .put(&unpinned_chunk, &unpinned_bytes)
        .await?;
    let unpinned_token = sign_run_token(
        &key,
        ba_farm::random::<16>(),
        now_unix,
        peers(),
        Some(pod0_id),
    )?;
    let started = Instant::now();
    let res = timeout(
        Duration::from_secs(2),
        raw_seed_fetch(
            &caller_ep,
            pod0_addr.clone(),
            &unpinned_token,
            42,
            unpinned_chunk,
        ),
    )
    .await??;
    let elapsed = started.elapsed();
    assert_eq!(
        res,
        Err(SEED_STATUS_NOT_FOUND),
        "unpinned local CAS chunk must return STATUS_NOT_FOUND immediately"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "unpinned chunk check took {elapsed:?}"
    );
    eprintln!(
        "[security_unpinned] elapsed_ms={} status={SEED_STATUS_NOT_FOUND}",
        elapsed.as_millis()
    );

    let revoked_seeder = rig
        .spawn_pod("revoked-seeder-0", true, None, Duration::from_secs(3))
        .await?;
    let revoked_sibling = rig
        .spawn_pod("revoked-sibling-1", true, None, Duration::from_secs(3))
        .await?;
    let rev_spec = remote_spec(&[("scene", "dup_small")]);
    let (rev_bundle, _) = build_bundle(rig.dir.path(), "revoked-bake", &rev_spec)?;
    let seeder_only = [&revoked_seeder];
    let rev_permit_bake = rig.mint_permit(&seeder_only).await?;
    let rev_handle = rig.home.start_cloud_remote_run(
        SESSION,
        None,
        &rev_permit_bake,
        &rev_spec,
        &rev_bundle,
    )?;
    let rev_pin = ok_pin(drive_remote_run(rev_handle).await?.0)?;
    let rev_manifest = Manifest::decode(&rev_pin.manifest_descriptor)?;
    let rev_chunk = *rev_manifest.chunks.first().context("empty revoked manifest")?;
    let both = [&revoked_seeder, &revoked_sibling];
    let rev_permit = rig.mint_permit(&both).await?;
    let rev_run = rig.home.start_cloud_remote(
        render_spec(vec![1], 1, Calibration::Off),
        None,
        &rev_permit,
        &rev_pin,
    )?;
    let rev_id = rev_run.id();
    wait(|| swarm_signature_count(&rig.home, rev_id).is_some()).await?;
    let rev_addr = LAN.address(&revoked_seeder.worker.endpoint())?;
    let rev_epoch = peer_epoch(&rig.home, revoked_seeder.worker.id())
        .context("missing revoked seeder epoch")?;
    let rev_token = sign_run_token(
        &key,
        rev_id,
        now_unix,
        vec![
            (rev_addr.clone(), rev_epoch),
            (caller_addr.clone(), 42),
        ],
        Some(revoked_seeder.worker.id()),
    )?;
    let started = Instant::now();
    let pre_cancel = timeout(
        Duration::from_secs(2),
        raw_seed_fetch(&caller_ep, rev_addr.clone(), &rev_token, 42, rev_chunk),
    )
    .await??;
    let pre_cancel_bytes = pre_cancel
        .map_err(|status| anyhow::anyhow!("pre-cancel fetch returned status {status}"))?;
    rev_chunk.check(&pre_cancel_bytes)?;
    eprintln!(
        "[security_revoked] pre_cancel_elapsed_ms={}",
        started.elapsed().as_millis()
    );
    rig.home.cancel(rev_id);
    let revoke_started = Instant::now();
    let revoked_status = loop {
        let waited = timeout(
            Duration::from_secs(2),
            raw_seed_fetch(&caller_ep, rev_addr.clone(), &rev_token, 42, rev_chunk),
        )
        .await??;
        match waited {
            Err(status) => break Some(status),
            Ok(bytes) => {
                rev_chunk.check(&bytes)?;
                if revoke_started.elapsed() > Duration::from_secs(2) {
                    bail!("token for canceled run {rev_id:?} remained accepted after RevokeSwarm");
                }
                sleep(Duration::from_millis(20)).await;
            }
        }
    };
    assert_eq!(
        revoked_status,
        Some(SEED_STATUS_REVOKED),
        "canceled run token must return STATUS_REVOKED immediately"
    );
    eprintln!(
        "[security_revoked] revoked_elapsed_ms={} status={SEED_STATUS_REVOKED}",
        revoke_started.elapsed().as_millis()
    );
    drop(rev_run);
    revoked_seeder.stop().await?;
    revoked_sibling.stop().await?;

    let fail_pod1 = rig
        .spawn_pod("fail-pod-1", true, None, Duration::from_millis(50))
        .await?;
    let scene_bytes = fill_incompressible(256 * 1024, 0xFA11_0FE1_1234_5678);
    let recipe = Recipe {
        device: Device::Cpu,
        product: Product::Sequence,
        width: 16,
        height: 16,
        percentage: 100,
        samples: 4,
    };
    let fail_manifest = Manifest::from_bytes(&scene_bytes, recipe)?;
    let fail_descriptor = fail_manifest.encode()?;
    let fake_pin = RemoteScenePin {
        manifest_descriptor: fail_descriptor.clone(),
        manifest_sha256: sha256(&fail_descriptor),
        logical_bytes: fail_manifest.len,
        seeder_id: *pod0.worker.id().as_bytes(),
        shared_volume: false,
        volume_id: String::new(),
        provider: "studio".to_owned(),
        preset: "rtx4090".to_owned(),
        meta: RemoteSceneMeta {
            width: 16,
            height: 16,
            percentage: 100,
            samples: 4,
            fps: 24.0,
            frame_start: 1,
            frame_end: 3,
            engine: "CYCLES".to_owned(),
            device: Device::Cpu,
            file_format: "PNG".to_owned(),
            color_mode: "RGBA".to_owned(),
            color_depth: "8".to_owned(),
            film_transparent: false,
            packed_frames: vec![1, 2, 3],
            has_sim_bundle: false,
            sim_bytes: 0,
            blend_bytes: 0,
            has_ext_envelope: false,
            required_extensions: Vec::new(),
            raw_scene_len: scene_bytes.len() as u64,
            raw_scene_sha256: sha256(&scene_bytes),
            warnings: Vec::new(),
        },
        input_bytes_uploaded: 0,
        input_cache_hit_bytes: 0,
        cas_new_bytes: fail_manifest.len,
        cas_reused_bytes: 0,
        sim_slices: None,
    };
    let fail_pods = [&pod0, &fail_pod1];
    let fail_permit = rig.mint_permit(&fail_pods).await?;
    let mut fail_run = rig.home.start_cloud_remote(
        render_spec(vec![1, 2, 3], 1, Calibration::Off),
        None,
        &fail_permit,
        &fake_pin,
    )?;
    let fail_error = timeout(WAIT, async {
        loop {
            match fail_run.next().await {
                Ok(Event::Render { .. }) => {
                    bail!("cloud-only failure test must not render on Home")
                }
                Ok(_) => continue,
                Err(err) => return Ok::<_, anyhow::Error>(format!("{err:#}")),
            }
        }
    })
    .await??;
    eprintln!("[cloud_only_failure] run_error={fail_error}");

    let fail_snapshot = rig.home.snapshot();
    let jobs = fail_snapshot["jobs"].as_array().context("jobs array")?;
    let fail_job = jobs
        .iter()
        .find(|j| {
            j["total"].as_u64() == Some(3)
                && j["session"].as_str() == Some(SESSION)
                && j["job"].as_str() == Some("remote-render")
        })
        .context("missing cloud-only failure job")?;
    let p2p_attempted = fail_job["p2p_attempted"].as_u64().unwrap_or(0);
    assert!(
        p2p_attempted > 0,
        "expected p2p_attempted > 0: {fail_job}"
    );
    let reasons = fail_job["p2p_fallback_reasons"]
        .as_object()
        .context("p2p_fallback_reasons object")?;
    let not_found_count = reasons
        .get("not_found")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    assert!(
        not_found_count > 0,
        "expected not_found fallback reason count > 0, got {reasons:?} in {fail_job}"
    );
    let fail_workers = fail_snapshot["workers"]
        .as_array()
        .context("workers array")?;
    let mut details = Vec::new();
    if let Some(detail) = fail_job["ineligibility"]["detail"].as_str() {
        details.push(detail.to_owned());
    }
    for worker in fail_workers {
        if let Some(detail) = worker["ineligibility"]["detail"].as_str() {
            details.push(detail.to_owned());
        }
    }
    let pod0_text = pod0.worker.id().to_string();
    let matching_detail = details
        .iter()
        .find(|detail| {
            detail.contains("remote_seeder_unreachable")
                && detail.contains("not_found")
                && detail.contains(&pod0_text)
                && detail.contains("127.0.0.1:")
        })
        .with_context(|| {
            format!(
                "no refusal detail contained remote_seeder_unreachable + not_found + pod0 id {pod0_text} + route 127.0.0.1:; details={details:?}"
            )
        })?;
    assert!(matching_detail.contains("remote_seeder_unreachable"));
    assert!(matching_detail.contains("not_found"));
    assert!(matching_detail.contains(&pod0_text));
    assert!(matching_detail.contains("127.0.0.1:"));
    eprintln!(
        "[cloud_only_failure] p2p_attempted={p2p_attempted} reasons={reasons:?} detail={matching_detail}"
    );

    drop(fail_run);
    pod0.stop().await?;
    fail_pod1.stop().await?;
    rig.server.shutdown().await
}
