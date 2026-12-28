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

fn scene_for_variant(variant: &str) -> Vec<u8> {
    match variant {
        "sim6" => sim_scene(SCENE6, 0x11),
        "sim6_tail" => sim_scene(SCENE6, 0x77),
        "sim5_ext" => sim_scene(SCENE5, 0x33),
        "small" => sim_scene(SMALL, 0x55),
        "multiframe12" => multi_frame_sim_scene(4 * 1024 * 1024, 12, 64 * 1024),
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

fn compile_test_ext(out_dir: &Path) -> Result<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ext_crate = manifest_dir.parent().unwrap().join("ba-ext");
    let include_dir = ext_crate.join("include");
    let src_dir = ext_crate.join("testdata").join("test_ext");
    let ext_dir = out_dir.join("test_ext");
    std::fs::create_dir_all(ext_dir.join("assets"))?;
    std::fs::copy(
        src_dir.join("extension.toml"),
        ext_dir.join("extension.toml"),
    )?;
    std::fs::write(ext_dir.join("assets/marker.bin"), b"BAKU_EXT_ASSET_OK")?;
    let out_lib = ext_dir.join(format!(
        "{}baku_test_ext.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    let status = Command::new("cc")
        .args(["-shared", "-fPIC", "-O2", "-I"])
        .arg(&include_dir)
        .arg(src_dir.join("test_ext.c"))
        .arg("-o")
        .arg(&out_lib)
        .arg("-lm")
        .status()
        .context("invoke cc")?;
    ensure!(status.success(), "failed to compile test_ext.c");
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
    let handle = rig
        .home
        .start_cloud_remote_run(SESSION, None, &permit, &spec, &bundle)?;
    let (result, progress) = drive_remote_run(handle).await?;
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
