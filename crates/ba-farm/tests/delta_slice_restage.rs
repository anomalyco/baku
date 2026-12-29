//! Real-QUIC integration tests proving that multi-chunk BASIM001 sliced runs
//! stage and open the base `.blend` ONCE per worker (zero per-chunk base
//! re-staging or cold reopen), transfer ONLY per-chunk delta sim-slices on
//! chunks 2..K, produce `grant_unavailable == 0` across sibling workers, and
//! deliver distinct per-frame snow/fluid geometry on both `SceneBacking::Local`
//! and `SceneBacking::Remote`.

use anyhow::{Context, Result, bail};
use ba_farm::{
    CancellationToken, Device, Product, Recipe, Unit,
    broker::{Cohort, Event, Home},
    endpoint::Network,
    manifest::Manifest,
    store::{Config as StoreConfig, Store},
    trust::{Role, Trust},
    worker::{Renderer, Worker},
};
use ba_protocol::farm::{
    Calibration, RunSpec,
    remote_run::{RemoteSceneMeta, RemoteScenePin},
    sim_bundle::{self, Liquid01Sample, Liquid01Track, SimIndex, SnowChunk, SnowSample, SnowTrack},
};
use std::{
    collections::{BTreeMap, HashSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tempfile::tempdir;

const LAN: Network = Network {
    relay: false,
    mdns: false,
    loopback: true,
};

fn cohort() -> Cohort {
    Cohort {
        abi: [0x11; 32],
        profile: [0x22; 32],
        device: Device::Cpu,
    }
}

fn recipe() -> Recipe {
    Recipe {
        product: Product::Sequence,
        device: Device::Cpu,
        width: 16,
        height: 16,
        percentage: 100,
        samples: 1,
    }
}

fn tagged_png(tag: [u8; 3]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, 16, 16);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().unwrap();
    let mut px = Vec::with_capacity(16 * 16 * 4);
    for _ in 0..(16 * 16) {
        px.extend_from_slice(&[tag[0], tag[1], tag[2], 255]);
    }
    w.write_image_data(&px).unwrap();
    drop(w);
    out
}

fn decode_first_rgb(png_bytes: &[u8]) -> [u8; 3] {
    let dec = png::Decoder::new(std::io::Cursor::new(png_bytes));
    let mut reader = dec.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut buf).unwrap();
    [buf[0], buf[1], buf[2]]
}

fn build_basim_scene(base_blend_bytes: usize, num_frames: u32) -> Result<(Vec<u8>, usize)> {
    let mut data = Vec::with_capacity(base_blend_bytes + (num_frames as usize) * 200_000);
    data.extend_from_slice(b"BLENDER-v305");
    for i in 12..base_blend_bytes {
        data.push(((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8);
    }
    let blend_len = data.len();

    let mut push = |bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        start..data.len()
    };

    // Static hillside snow chunk shared by all frames.
    let static_chunk_bytes = vec![0x5Au8; 64 * 1024];
    let static_hash = [0x00u8; 32];
    let static_span = push(&static_chunk_bytes);

    let mut snow_chunks = vec![SnowChunk {
        hash: static_hash,
        span: static_span,
    }];
    let mut snow_frames = BTreeMap::new();
    let mut liq_frames = BTreeMap::new();

    for f in 1..=num_frames {
        let mut h = [0u8; 32];
        h[0] = (f & 0xff) as u8;
        h[1] = 0x01;
        let dyn_chunk: Vec<u8> = (0..(64 * 1024))
            .map(|i| ((i as u32).wrapping_add(f.wrapping_mul(17)) & 0xff) as u8)
            .collect();
        let dyn_span = push(&dyn_chunk);
        let chunk_idx = snow_chunks.len() as u32;
        snow_chunks.push(SnowChunk {
            hash: h,
            span: dyn_span,
        });

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"BSNOWHDR");
        hdr.extend_from_slice(&f.to_le_bytes());
        hdr.push((f.wrapping_mul(29) & 0xff) as u8);
        hdr.push((f.wrapping_mul(53) & 0xff) as u8);
        hdr.push((f.wrapping_mul(97) & 0xff) as u8);
        let hdr_span = push(&hdr);
        snow_frames.insert(
            f as i32,
            SnowSample {
                number: f,
                data: Some(hdr_span),
                chunk_refs: vec![0, chunk_idx],
            },
        );

        let mut liq = vec![0u8; 64 * 1024];
        liq[..8].copy_from_slice(b"BFLUID01");
        liq[8..12].copy_from_slice(&f.to_le_bytes());
        liq[12] = (f.wrapping_mul(41) & 0xff) as u8;
        let liq_span = push(&liq);
        liq_frames.insert(
            f as i32,
            Liquid01Sample {
                number: f,
                data: Some(liq_span),
            },
        );
    }

    let sim = SimIndex {
        blend: blend_len,
        fluid_tracks: Vec::new(),
        snow_chunks,
        snow_tracks: vec![SnowTrack {
            index: 0,
            target_object: String::new(),
            fps: 24.0,
            show_powder_mesh: true,
            mist_density: 0.0,
            mist_cell: 0.1,
            snow_material: "Snow.Look".into(),
            flake_material: "Snow.Flake".into(),
            powder_material: "Snow.Flake".into(),
            frames: snow_frames,
        }],
        liquid01_tracks: vec![Liquid01Track {
            index: 0,
            fps: 24.0,
            body_material: "Liquid.0.Body".into(),
            spray_material: "Liquid.0.Spray".into(),
            pool_material: "Liquid.0.Pool".into(),
            frames: liq_frames,
        }],
        actor_tracks: Vec::new(),
    };
    let trailer = sim.encode_trailer().map_err(anyhow::Error::msg)?;
    data.extend_from_slice(&trailer);
    Ok((data, blend_len))
}

#[derive(Clone, Default)]
struct TrackingRenderer {
    opened_scene_ptrs: Arc<Mutex<Vec<usize>>>,
    scene_open_count: Arc<AtomicUsize>,
    sim_slice: Arc<Mutex<Option<Arc<tempfile::TempPath>>>>,
    slice_updates: Arc<AtomicUsize>,
    rendered_frames: Arc<Mutex<Vec<i32>>>,
}

impl Renderer for TrackingRenderer {
    fn busy(&self) -> bool {
        false
    }

    fn set_offer_sim_slice(&self, slice: Option<Arc<tempfile::TempPath>>) {
        if slice.is_some() {
            self.slice_updates.fetch_add(1, Ordering::Relaxed);
        }
        *self.sim_slice.lock().unwrap() = slice;
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        _recipe: Recipe,
        unit: Unit,
        _stop: CancellationToken,
    ) -> std::result::Result<Vec<u8>, ba_farm::wire::Reason> {
        let ptr = Arc::as_ptr(&scene) as usize;
        {
            let mut seen = self.opened_scene_ptrs.lock().unwrap();
            if seen.last().copied() != Some(ptr) {
                seen.push(ptr);
                self.scene_open_count.fetch_add(1, Ordering::Relaxed);
            }
        }
        let base_bytes = std::fs::read(&*scene).map_err(|_| ba_farm::wire::Reason::SceneInput)?;
        let (base_sim, _) = sim_bundle::SimIndex::parse_from_scene(&base_bytes)
            .ok()
            .flatten()
            .ok_or(ba_farm::wire::Reason::SceneInput)?;
        assert!(base_sim.blend > 0, "base scene must carry the .blend prefix");

        let slice_path = self.sim_slice.lock().unwrap().clone();
        let (sim_bytes, sim_index) = if let Some(sp) = slice_path {
            let sb = std::fs::read(&*sp).map_err(|_| ba_farm::wire::Reason::SceneInput)?;
            let (si, _) = sim_bundle::SimIndex::parse_from_scene(&sb)
                .ok()
                .flatten()
                .ok_or(ba_farm::wire::Reason::SceneInput)?;
            assert_eq!(si.blend, 0, "delta sim slice must carry zero base .blend bytes");
            (sb, si)
        } else {
            (base_bytes.clone(), base_sim.clone())
        };

        let snow_sample = sim_index.snow_tracks[0]
            .frames
            .get(&unit.frame)
            .ok_or(ba_farm::wire::Reason::FrameAssets)?;
        let snow_hdr = &sim_bytes[snow_sample.data.clone().unwrap()];
        assert_eq!(&snow_hdr[..8], b"BSNOWHDR");
        let hdr_frame = u32::from_le_bytes(snow_hdr[8..12].try_into().unwrap());
        assert_eq!(hdr_frame as i32, unit.frame);
        assert!(
            base_sim.find_snow_chunk(&[0x00u8; 32]).is_some(),
            "shared static snow chunk missing from base scene"
        );
        let mut dyn_hash = [0u8; 32];
        dyn_hash[0] = (unit.frame as u32 & 0xff) as u8;
        dyn_hash[1] = 0x01;
        assert!(
            sim_index.find_snow_chunk(&dyn_hash).is_some(),
            "dynamic snow chunk missing for frame {}",
            unit.frame
        );

        let liq_sample = sim_index.liquid01_tracks[0]
            .frames
            .get(&unit.frame)
            .ok_or(ba_farm::wire::Reason::FrameAssets)?;
        let liq_bytes = &sim_bytes[liq_sample.data.clone().unwrap()];
        assert_eq!(&liq_bytes[..8], b"BFLUID01");
        let liq_frame = u32::from_le_bytes(liq_bytes[8..12].try_into().unwrap());
        assert_eq!(liq_frame as i32, unit.frame);

        self.rendered_frames.lock().unwrap().push(unit.frame);
        Ok(tagged_png([snow_hdr[12], snow_hdr[13], liq_bytes[12]]))
    }
}

async fn wait_for(timeout: Duration, mut pred: impl FnMut() -> bool) -> Result<()> {
    let deadline = tokio::time::Instant::now() + timeout;
    while tokio::time::Instant::now() < deadline {
        if pred() {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    bail!("timed out waiting for condition");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_basim_multi_chunk_stages_base_once_and_zero_grant_unavailable() -> Result<()> {
    let root = tempdir()?;
    let c = cohort();
    let home_trust = Trust::open(&root.path().join("home-trust"), Role::Home)?;
    let home = Home::new(home_trust, root.path().join("runs"), vec![c])?
        .with_mixed_gpu_profiles(true);
    let server = home.listen(LAN).await?;
    let home_addr = server.address()?;
    let generation = [0x44u8; 16];

    let mut renderers = Vec::new();
    let mut routers = Vec::new();
    let mut tasks = Vec::new();
    let mut workers = Vec::new();
    for i in 0..2usize {
        let w_trust = Trust::open(&root.path().join(format!("w{i}-trust")), Role::Worker)?;
        let renderer = TrackingRenderer::default();
        let worker = Arc::new(
            Worker::bind_with_cache(
                w_trust,
                LAN,
                root.path().join(format!("w{i}-cas")),
                c,
                renderer.clone(),
                StoreConfig::default(),
            )
            .await?,
        );
        let router = worker.seed_router().spawn();
        let invite = home
            .host(worker.id(), generation, home_addr.clone())?
            .context("expected invite")?;
        let ticket = invite.encode();
        let sess = worker.connect(Some(&ticket)).await?;
        let w_clone = worker.clone();
        let task = tokio::spawn(async move { w_clone.serve(sess).await });
        workers.push(worker);
        routers.push(router);
        renderers.push(renderer);
        tasks.push(task);
    }

    wait_for(Duration::from_secs(10), || {
        home.snapshot()["workers"]
            .as_array()
            .is_some_and(|p| {
                p.iter()
                    .filter(|row| row["id"] != "home" && row["state"] == "idle")
                    .count()
                    == 2
            })
    })
    .await
    .with_context(|| format!("workers never became idle: {}", home.snapshot()))?;

    // 10 MiB base .blend + 8 frames of distinct BASIM001 snow/liquid data,
    // chunk_size = 1 (worst-case 8 separate chunks across 2 workers -> 4 chunks/worker).
    let base_blend_bytes = 10 * 1024 * 1024;
    let num_frames = 8u32;
    let (scene_bytes, _) = build_basim_scene(base_blend_bytes, num_frames)?;

    let spec = RunSpec {
        worker: None,
        calibration: Calibration::Off,
        session: "delta-shot".into(),
        job: Some("delta-local".into()),
        recipe: recipe(),
        frames: (1..=num_frames as i32).collect(),
        chunk_size: 1,
        extensions: Default::default(),
    };

    let mut run = home.start_raw(spec, generation, None, true, true, scene_bytes)?;
    let mut results = BTreeMap::<i32, [u8; 3]>::new();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            match run.next().await? {
                Event::Render { .. } => bail!("skip_home run requested local render"),
                Event::Verified { unit, png, .. } => {
                    results.insert(unit.frame, decode_first_rgb(&png));
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await
    .context("timed out waiting for local delta run")??;

    let status = home.snapshot();
    let job = &status["jobs"][0];
    let cache_hit_bytes = job["cache_hit_bytes"].as_u64().unwrap_or(0);
    let home_bytes_sent = job["home_bytes_sent"].as_u64().unwrap_or(0);
    let p2p_saved_bytes = job["p2p_saved_bytes"].as_u64().unwrap_or(0);
    let grant_unavail = job["p2p_fallback_reasons"]["grant_unavailable"]
        .as_u64()
        .unwrap_or(0);

    // 1. Every frame rendered with its exact distinct per-frame snow + liquid signature.
    assert_eq!(results.len(), num_frames as usize);
    for f in 1..=num_frames {
        let expected = [
            (f.wrapping_mul(29) & 0xff) as u8,
            (f.wrapping_mul(53) & 0xff) as u8,
            (f.wrapping_mul(41) & 0xff) as u8,
        ];
        assert_eq!(results[&(f as i32)], expected, "frame {f} pixel mismatch");
    }

    // 2. Each worker opened the base .blend AT MOST ONCE (not once per chunk!).
    let mut total_opens = 0usize;
    let mut total_slices = 0usize;
    for (idx, r) in renderers.iter().enumerate() {
        let opens = r.scene_open_count.load(Ordering::Relaxed);
        let frames_n = r.rendered_frames.lock().unwrap().len();
        let slices_n = r.slice_updates.load(Ordering::Relaxed);
        assert!(
            opens <= 1,
            "worker {idx} opened base .blend {opens} times across {frames_n} frames (expected <= 1)"
        );
        if frames_n > 0 {
            assert_eq!(opens, 1, "worker {idx} rendered {frames_n} frames without opening base");
            assert!(slices_n >= 1, "worker {idx} received 0 delta slices");
        }
        total_opens += opens;
        total_slices += slices_n;
    }
    assert!((1..=2).contains(&total_opens), "total_opens={total_opens}");
    assert!(
        total_slices >= 4,
        "expected >= 4 delta sim-slice deliveries across 8 chunks, got {total_slices}"
    );

    // 3. Base .blend was NOT re-staged per chunk: total cache_hit_bytes must be
    //    well below 2x base_blend_bytes (the old bug produced num_chunks * base = 80 MiB!).
    assert!(
        cache_hit_bytes < (base_blend_bytes as u64) * 2,
        "cache_hit_bytes={cache_hit_bytes} indicates base .blend ({base_blend_bytes} B) was re-staged per chunk!"
    );

    // 4. Zero grant_unavailable across all multi-chunk swarm offers!
    assert_eq!(
        grant_unavail, 0,
        "expected grant_unavailable == 0, got {grant_unavail} (reasons={})",
        job["p2p_fallback_reasons"]
    );

    eprintln!(
        "[delta_slice_local] base_blend_bytes={base_blend_bytes} frames={num_frames} total_opens={total_opens} total_slices={total_slices} home_bytes_sent={home_bytes_sent} p2p_saved_bytes={p2p_saved_bytes} cache_hit_bytes={cache_hit_bytes} grant_unavailable={grant_unavail}"
    );

    drop(run);
    for t in tasks {
        t.abort();
    }
    for r in routers {
        let _ = r.shutdown().await;
    }
    drop(workers);
    server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remote_backing_basim_multi_chunk_stages_once_and_zero_home_bake_bytes() -> Result<()> {
    let root = tempdir()?;
    let c = cohort();
    let home_trust = Trust::open(&root.path().join("home-trust"), Role::Home)?;
    let home = Home::new(home_trust, root.path().join("runs"), vec![c])?
        .with_mixed_gpu_profiles(true);
    let server = home.listen(LAN).await?;
    let home_addr = server.address()?;
    let generation = [0x55u8; 16];

    let base_blend_bytes = 6 * 1024 * 1024;
    let num_frames = 6u32;
    let (scene_bytes, _) = build_basim_scene(base_blend_bytes, num_frames)?;
    let manifest = Manifest::from_bytes(&scene_bytes, recipe())?;
    let unique_chunks = manifest
        .chunks
        .iter()
        .map(|chunk| chunk.blake3)
        .collect::<HashSet<_>>()
        .len();
    assert!(
        unique_chunks < manifest.chunks.len(),
        "duplicate-chunk fixture must repeat leaves: unique={unique_chunks} total={}",
        manifest.chunks.len()
    );
    let descriptor = manifest.encode()?;
    let manifest_sha256 = ba_farm::sha256(&descriptor);

    // Pre-populate Pod 0's CAS store before binding Worker 0.
    let pod0_cas_dir = root.path().join("rw0-cas");
    {
        let cache = Store::open(&pod0_cas_dir).await?;
        let mut seen = HashSet::new();
        for (idx, chunk) in manifest.chunks.iter().enumerate() {
            if seen.insert(*chunk) {
                let bytes = manifest.chunk(idx as u32, &scene_bytes)?;
                cache.put(chunk, bytes).await?;
                cache.pin(chunk).await?;
            }
        }
        cache.close().await?;
    }

    let mut renderers = Vec::new();
    let mut routers = Vec::new();
    let mut tasks = Vec::new();
    let mut workers = Vec::new();
    let mut seeder_id = None;
    for i in 0..2usize {
        let w_trust = Trust::open(&root.path().join(format!("rw{i}-trust")), Role::Worker)?;
        let renderer = TrackingRenderer::default();
        let cas_dir = if i == 0 {
            pod0_cas_dir.clone()
        } else {
            root.path().join(format!("rw{i}-cas"))
        };
        let worker = Arc::new(
            Worker::bind_with_cache(
                w_trust,
                LAN,
                cas_dir,
                c,
                renderer.clone(),
                StoreConfig::default(),
            )
            .await?,
        );
        if i == 0 {
            seeder_id = Some(worker.id());
        }
        let router = worker.seed_router().spawn();
        let invite = home
            .host(worker.id(), generation, home_addr.clone())?
            .context("expected invite")?;
        let ticket = invite.encode();
        let sess = worker.connect(Some(&ticket)).await?;
        let w_clone = worker.clone();
        let task = tokio::spawn(async move { w_clone.serve(sess).await });
        workers.push(worker);
        routers.push(router);
        renderers.push(renderer);
        tasks.push(task);
    }

    wait_for(Duration::from_secs(10), || {
        home.snapshot()["workers"]
            .as_array()
            .is_some_and(|p| {
                p.iter()
                    .filter(|row| row["id"] != "home" && row["state"] == "idle")
                    .count()
                    == 2
            })
    })
    .await
    .with_context(|| format!("workers never became idle: {}", home.snapshot()))?;

    let pin = RemoteScenePin {
        manifest_descriptor: descriptor,
        manifest_sha256,
        logical_bytes: manifest.len,
        seeder_id: *seeder_id.unwrap().as_bytes(),
        shared_volume: false,
        volume_id: String::new(),
        provider: "studio".into(),
        preset: "rtx4090".into(),
        meta: RemoteSceneMeta {
            width: 16,
            height: 16,
            percentage: 100,
            samples: 1,
            fps: 24.0,
            frame_start: 1,
            frame_end: num_frames as i32,
            engine: "CYCLES".into(),
            device: Device::Cpu,
            file_format: "PNG".into(),
            color_mode: "RGBA".into(),
            color_depth: "8".into(),
            film_transparent: false,
            packed_frames: (1..=num_frames as i32).collect(),
            has_sim_bundle: true,
            sim_bytes: (scene_bytes.len() - base_blend_bytes) as u64,
            blend_bytes: base_blend_bytes as u64,
            has_ext_envelope: false,
            required_extensions: Vec::new(),
            raw_scene_len: scene_bytes.len() as u64,
            raw_scene_sha256: ba_farm::sha256(&scene_bytes),
            warnings: Vec::new(),
        },
        input_bytes_uploaded: 0,
        input_cache_hit_bytes: 0,
        cas_new_bytes: manifest.len,
        cas_reused_bytes: 0,
        sim_slices: None,
    };

    let spec = RunSpec {
        worker: None,
        calibration: Calibration::Off,
        session: "remote-delta".into(),
        job: Some("delta-remote".into()),
        recipe: recipe(),
        frames: (1..=num_frames as i32).collect(),
        chunk_size: 1,
        extensions: Default::default(),
    };

    let mut run = home.start_remote(spec, generation, &pin, None)?;
    let mut results = BTreeMap::<i32, [u8; 3]>::new();
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            match run.next().await? {
                Event::Render { .. } => bail!("remote run requested local render"),
                Event::Verified { unit, png, .. } => {
                    results.insert(unit.frame, decode_first_rgb(&png));
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await
    .context("timed out waiting for remote delta run")??;

    let acct = home.bake_accounting();
    let status = home.snapshot();
    assert!(
        !serde_json::to_string(&status)?.contains("remote_seeder_unreachable"),
        "unexpected remote_seeder_unreachable on duplicate-chunk remote backing: {status}"
    );
    let job = &status["jobs"][0];
    let grant_unavail = job["p2p_fallback_reasons"]["grant_unavailable"]
        .as_u64()
        .unwrap_or(0);

    assert_eq!(acct.home_bake_bytes_sent, 0, "SceneBacking::Remote must send 0 scene bytes from Home");
    assert_eq!(grant_unavail, 0, "expected grant_unavailable == 0 on remote run");
    for f in 1..=num_frames {
        let expected = [
            (f.wrapping_mul(29) & 0xff) as u8,
            (f.wrapping_mul(53) & 0xff) as u8,
            (f.wrapping_mul(41) & 0xff) as u8,
        ];
        assert_eq!(results[&(f as i32)], expected, "remote frame {f} mismatch");
    }
    for (idx, r) in renderers.iter().enumerate() {
        let opens = r.scene_open_count.load(Ordering::Relaxed);
        assert!(opens <= 1, "remote worker {idx} opened scene {opens} times (expected <= 1)");
    }

    eprintln!(
        "[delta_slice_remote] base_blend_bytes={base_blend_bytes} frames={num_frames} home_bake_bytes_sent={} pod_to_pod_bytes={} grant_unavailable={grant_unavail}",
        acct.home_bake_bytes_sent, acct.pod_to_pod_bytes
    );

    drop(run);
    for t in tasks {
        t.abort();
    }
    for r in routers {
        let _ = r.shutdown().await;
    }
    drop(workers);
    server.shutdown().await?;
    Ok(())
}

/// Real multi-worker QUIC failover test (BUG B):
/// Drop 1 of 2 workers mid-sequence (`worker_offline`) on a `skip_home = true`
/// (cloud-only) BASIM001 sequence and prove the broker immediately requeues its
/// leased frames onto the surviving worker and completes 100% of frames with 0
/// lost frames and `run.refusal() == None`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_worker_going_offline_mid_sequence_completes_on_surviving_worker() -> Result<()> {
    let root = tempdir()?;
    let c = cohort();
    let home_trust = Trust::open(&root.path().join("home-trust"), Role::Home)?;
    let home = Home::new(home_trust, root.path().join("runs"), vec![c])?
        .with_mixed_gpu_profiles(true);
    let server = home.listen(LAN).await?;
    let home_addr = server.address()?;
    let generation = [0x66u8; 16];

    let mut renderers = Vec::new();
    let mut routers = Vec::new();
    let mut tasks = Vec::new();
    let mut workers = Vec::new();
    for i in 0..2usize {
        let w_trust = Trust::open(&root.path().join(format!("fo{i}-trust")), Role::Worker)?;
        let renderer = TrackingRenderer::default();
        let worker = Arc::new(
            Worker::bind_with_cache(
                w_trust,
                LAN,
                root.path().join(format!("fo{i}-cas")),
                c,
                renderer.clone(),
                StoreConfig::default(),
            )
            .await?,
        );
        let router = worker.seed_router().spawn();
        let invite = home
            .host(worker.id(), generation, home_addr.clone())?
            .context("expected invite")?;
        let ticket = invite.encode();
        let sess = worker.connect(Some(&ticket)).await?;
        let w_clone = worker.clone();
        let task = tokio::spawn(async move { w_clone.serve(sess).await });
        workers.push(worker);
        routers.push(router);
        renderers.push(renderer);
        tasks.push(task);
    }

    wait_for(Duration::from_secs(10), || {
        home.snapshot()["workers"]
            .as_array()
            .is_some_and(|p| {
                p.iter()
                    .filter(|row| row["id"] != "home" && row["state"] == "idle")
                    .count()
                    == 2
            })
    })
    .await?;

    let num_frames = 10u32;
    let (scene_bytes, _) = build_basim_scene(4 * 1024 * 1024, num_frames)?;
    let spec = RunSpec {
        worker: None,
        calibration: Calibration::Off,
        session: "failover-shot".into(),
        job: Some("failover-2-to-1".into()),
        recipe: recipe(),
        frames: (1..=num_frames as i32).collect(),
        chunk_size: 1,
        extensions: Default::default(),
    };

    let mut run = home.start_raw(spec, generation, None, true, true, scene_bytes)?;
    let mut results = BTreeMap::<i32, [u8; 3]>::new();
    let mut killed_worker0 = false;
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match run.next().await? {
                Event::Render { .. } => bail!("skip_home run must never render locally"),
                Event::Verified { unit, png, .. } => {
                    results.insert(unit.frame, decode_first_rgb(&png));
                    // Drop Worker 0 right after the first verified frame arrives,
                    // then report it Terminated (simulating cloud pod eviction).
                    if !killed_worker0 {
                        killed_worker0 = true;
                        let w0_id = workers[0].id();
                        tasks[0].abort();
                        let _ = routers[0].shutdown().await;
                        let _ = workers[0].shutdown().await;
                        let home_for_evict = home.clone();
                        tokio::spawn(async move {
                            // Wait briefly for disconnect_unclean to put Worker 0 in
                            // reconnecting, then confirm Terminated via health verdict.
                            for _ in 0..40 {
                                if home_for_evict.report_health(
                                    w0_id,
                                    ba_farm::health::HealthStatus::Terminated,
                                ) {
                                    break;
                                }
                                tokio::time::sleep(Duration::from_millis(25)).await;
                            }
                        });
                    }
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await
    .with_context(|| {
        format!(
            "timed out waiting for failover (got {:?}): snapshot={}",
            results.keys().collect::<Vec<_>>(),
            home.snapshot()
        )
    })??;

    // 100% of frames completed with exact distinct per-frame sim pixels, and
    // run.refusal() stayed None because the surviving worker finished the run!
    assert!(killed_worker0, "test must have killed worker 0 mid-sequence");
    assert_eq!(results.len(), num_frames as usize);
    for f in 1..=num_frames {
        let expected = [
            (f.wrapping_mul(29) & 0xff) as u8,
            (f.wrapping_mul(53) & 0xff) as u8,
            (f.wrapping_mul(41) & 0xff) as u8,
        ];
        assert_eq!(results[&(f as i32)], expected, "failover frame {f} mismatch");
    }
    assert!(
        run.refusal().is_none(),
        "1-of-2 worker going offline must NOT poison run.refusal when surviving worker completes the run: {:?}",
        run.refusal()
    );
    let survivor_frames = renderers[1].rendered_frames.lock().unwrap().len();
    assert!(
        survivor_frames > 0,
        "surviving worker 1 must take over remaining frames"
    );
    eprintln!(
        "[worker_offline_failover] frames={num_frames} survivor_frames={survivor_frames} worker0_frames={} refusal={:?}",
        renderers[0].rendered_frames.lock().unwrap().len(),
        run.refusal()
    );

    drop(run);
    tasks[1].abort();
    let _ = routers[1].shutdown().await;
    drop(workers);
    server.shutdown().await?;
    Ok(())
}
