//! Before vs After Throughput Benchmarks for Extreme Farm Mesh Mog.
#![cfg(feature = "test-hooks")]

use anyhow::{Context, Result};
use ba_farm::{
    CancellationToken, Device, Product, Recipe, Unit,
    broker::{Cohort, Event, Home},
    endpoint::Network,
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};

use ba_protocol::farm::{Calibration, RunSpec};
use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
    time::{Duration, Instant},
};
use tokio::time::{sleep, timeout};

const LAN: Network = Network {
    loopback: true,
    mdns: false,
    relay: false,
};
const GENERATION: ba_farm::Id = [3; 16];
const CPU: Cohort = Cohort {
    abi: [1; 32],
    profile: [2; 32],
    device: Device::Cpu,
};

fn make_3mb_png(frame_seed: u32) -> Vec<u8> {
    let w = 1024u32;
    let h = 1024u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let mut x: u64 =
        0x9e37_79b9_7f4a_7c15 ^ u64::from(frame_seed).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    for px in rgba.as_chunks_mut::<4>().0 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        px[0] = (x & 0xff) as u8;
        px[1] = ((x >> 8) & 0xff) as u8;
        px[2] = ((x >> 16) & 0xff) as u8;
        px[3] = 255;
    }
    encode_rgba(w, h, &rgba)
}

fn encode_rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.write_header()
        .expect("png header")
        .write_image_data(rgba)
        .expect("png body");
    out
}

fn small_png(seed: u32) -> Vec<u8> {
    let rgba = [seed as u8, 42, 99, 255].repeat(64);
    encode_rgba(8, 8, &rgba)
}

struct BenchLane {
    delay: Duration,
    pngs: Arc<Vec<Vec<u8>>>,
    calls: AtomicUsize,
    timings: Mutex<Vec<(Instant, Instant, u32)>>,
}

struct BenchRenderer(Arc<BenchLane>);

impl Renderer for BenchRenderer {
    fn busy(&self) -> bool {
        false
    }
    async fn render(
        &self,
        _scene: Arc<tempfile::TempPath>,
        _recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let t0 = Instant::now();
        if !self.0.delay.is_zero() {
            tokio::select! {
                _ = stop.cancelled() => return Err(Reason::Cancelled),
                _ = sleep(self.0.delay) => {}
            }
        }
        let t1 = Instant::now();
        self.0.calls.fetch_add(1, SeqCst);
        self.0.timings.lock().unwrap().push((t0, t1, unit.ordinal));
        let idx = (unit.ordinal as usize) % self.0.pngs.len();
        Ok(self.0.pngs[idx].clone())
    }
}

fn trust(dir: &Path, name: &str, role: Role) -> Result<Trust> {
    Trust::open(&dir.join(name), role)
}

async fn wait_for(limit: Duration, f: impl Fn() -> bool) -> Result<()> {
    timeout(limit, async {
        while !f() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("timed out waiting")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
#[ignore = "benchmark A: 6-worker 256 MiB cold staging at 10 MiB/s"]
async fn bench_a_cold_staging_6w_256mib_10mibs() -> Result<()> {
    let disk_root = std::env::current_dir()?;
    let dir = tempfile::tempdir_in(&disk_root)?;
    let home = Home::new(
        trust(dir.path(), "home", Role::Home)?,
        dir.path().join("runs"),
        vec![CPU],
    )?
    .with_decoder(|png, _| Ok(png.to_vec()));
    ba_farm::home::testing::throttle(&home, 10 << 20);
    let server = home.listen(LAN).await?;
    let addr = server.address()?;

    let pngs = Arc::new(vec![small_png(1)]);
    let n = 6usize;
    let mut workers = Vec::new();
    let mut routers = Vec::new();
    let mut tasks = Vec::new();
    for i in 0..n {
        let worker = Arc::new(
            Worker::bind(
                trust(dir.path(), &format!("w{i}"), Role::Worker)?,
                LAN,
                dir.path().join(format!("cache-{i}")),
                CPU,
                BenchRenderer(Arc::new(BenchLane {
                    delay: Duration::from_millis(5),
                    pngs: pngs.clone(),
                    calls: AtomicUsize::new(0),
                    timings: Mutex::new(Vec::new()),
                })),
            )
            .await?,
        );
        routers.push(worker.seed_router().spawn());
        let ticket = home
            .host(worker.id(), GENERATION, addr.clone())?
            .context("invite")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let w = worker.clone();
        tasks.push(tokio::spawn(async move { w.serve(session).await }));
        workers.push(worker);
    }

    wait_for(Duration::from_secs(15), || {
        home.snapshot()["workers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["id"] != "home" && p["state"] == "idle")
            .count()
            == n
    })
    .await?;

    let mut data = vec![0u8; 256 << 20];
    data[..12].copy_from_slice(b"BLENDER-v503");
    for (i, block) in data.chunks_mut(32 << 10).enumerate() {
        let tag = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        block[16..24].copy_from_slice(&tag.to_le_bytes());
        block[32..40].copy_from_slice(&(i as u64).to_le_bytes());
    }
    let payload_len = data.len() as u64;
    let spec = RunSpec {
        session: "bench-a".into(),
        job: Some("cold-256m".into()),
        worker: None,
        calibration: Calibration::Off,
        recipe: Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 8,
            height: 8,
            percentage: 100,
            samples: 1,
        },
        frames: (1..=12).collect(),
        chunk_size: 2,
        extensions: Default::default(),
    };

    let t0 = Instant::now();
    let mut run = home.start(spec, GENERATION, data)?.context("start run")?;
    if let Event::Render { attempt, unit } = run.next().await? {
        run.rendered(attempt, unit, small_png(unit.ordinal), 30_000)
            .await?;
    }

    let mut last_log = Instant::now();
    timeout(Duration::from_secs(240), async {
        while !workers.iter().all(|w| {
            let s = &w.snapshot()["workers"][0];
            s["input_bytes_sent"].as_u64().unwrap_or(0) > 0
                || s["peer_bytes_transferred"].as_u64().unwrap_or(0) > 0
        }) {
            anyhow::ensure!(
                tasks.iter().all(|t| !t.is_finished()),
                "worker exited early: {}",
                home.snapshot()
            );
            if last_log.elapsed() >= Duration::from_secs(5) {
                last_log = Instant::now();
                eprintln!("BENCH_A_PROGRESS t={:.1}s: {}", t0.elapsed().as_secs_f64(), home.snapshot());
            }
            sleep(Duration::from_millis(20)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    let staging_wall = t0.elapsed();

    loop {
        match run.next().await? {
            Event::Render { attempt, unit } => {
                run.rendered(attempt, unit, small_png(unit.ordinal), 5)
                    .await?;
            }
            Event::Verified { .. } => {}
            Event::Complete => break,
        }
    }
    drop(run);
    let job = &home.snapshot()["jobs"][0];
    let home_sent = job["home_bytes_sent"].as_u64().unwrap();
    let peer_sent = job["peer_bytes_transferred"].as_u64().unwrap();
    let egress_ratio = home_sent as f64 / payload_len as f64;
    println!(
        "BENCH_A_RESULT: workers={n} payload_mib=256 staging_wall_s={:.3} home_bytes={home_sent} egress_ratio={:.4}x peer_bytes={peer_sent}",
        staging_wall.as_secs_f64(),
        egress_ratio
    );

    for w in workers {
        w.shutdown().await?;
    }
    for t in tasks {
        let _ = t.await;
    }
    for r in routers {
        r.shutdown().await?;
    }
    server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "benchmark B: 24-frame sequence with 3 MB PNGs + 50 ms decode/RTT"]
async fn bench_b_multiframe_24f_3mb_50ms() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let pngs: Vec<Vec<u8>> = (0..4).map(make_3mb_png).collect();
    let avg_png_mb = pngs.iter().map(|p| p.len()).sum::<usize>() as f64 / (4.0 * 1_048_576.0);
    println!("BENCH_B_PNG_SIZE: avg={:.2} MiB", avg_png_mb);
    let pngs = Arc::new(pngs);
    let expected_hashes: Vec<ba_farm::Hash> = pngs.iter().map(|p| ba_farm::sha256(p)).collect();

    let home = Home::new(
        trust(dir.path(), "home", Role::Home)?,
        dir.path().join("runs"),
        vec![CPU],
    )?
    .with_decoder(|png, _| {
        std::thread::sleep(Duration::from_millis(50));
        Ok(png.to_vec())
    });
    let server = home.listen(LAN).await?;
    let addr = server.address()?;

    let lane = Arc::new(BenchLane {
        delay: Duration::from_millis(80),
        pngs: pngs.clone(),
        calls: AtomicUsize::new(0),
        timings: Mutex::new(Vec::new()),
    });
    let worker = Arc::new(
        Worker::bind(
            trust(dir.path(), "w0", Role::Worker)?,
            LAN,
            dir.path().join("cache-0"),
            CPU,
            BenchRenderer(lane.clone()),
        )
        .await?,
    );
    let router = worker.seed_router().spawn();
    let ticket = home.host(worker.id(), GENERATION, addr)?.context("invite")?;
    let session = worker.connect(Some(&ticket.encode())).await?;
    let w = worker.clone();
    let task = tokio::spawn(async move { w.serve(session).await });

    wait_for(Duration::from_secs(15), || {
        home.snapshot()["workers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["id"] != "home" && p["state"] == "idle")
    })
    .await?;

    let mut scene_data = vec![0u8; 64 << 10];
    scene_data[..12].copy_from_slice(b"BLENDER-v503");
    let spec = RunSpec {
        session: "bench-b".into(),
        job: Some("24f-3mb".into()),
        worker: Some(worker.id().to_string()),
        calibration: Calibration::Off,
        recipe: Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 1024,
            height: 1024,
            percentage: 100,
            samples: 1,
        },
        frames: (1..=24).collect(),
        chunk_size: 4,
        extensions: Default::default(),
    };

    let t0 = Instant::now();
    let mut run = home.start(spec, GENERATION, scene_data)?.context("start run")?;
    let mut verified_count = 0usize;
    loop {
        match run.next().await? {
            Event::Render { .. } => unreachable!("direct worker owns all frames"),
            Event::Verified { unit, png, .. } => {
                let expected = expected_hashes[(unit.ordinal as usize) % 4];
                assert_eq!(
                    ba_farm::sha256(&png),
                    expected,
                    "pixel-exact mismatch on frame {}",
                    unit.frame
                );
                verified_count += 1;
            }
            Event::Complete => break,
        }
    }
    let wall = t0.elapsed();
    assert_eq!(verified_count, 24);

    let timings = lane.timings.lock().unwrap().clone();
    assert_eq!(timings.len(), 24);
    let mut bubbles_ms = Vec::new();
    for pair in timings.windows(2) {
        let gap = pair[1].0.saturating_duration_since(pair[0].1);
        bubbles_ms.push(gap.as_secs_f64() * 1000.0);
    }
    bubbles_ms.sort_by(|a, b| a.total_cmp(b));
    let mean_bubble = bubbles_ms.iter().sum::<f64>() / bubbles_ms.len() as f64;
    let p50_bubble = bubbles_ms[bubbles_ms.len() / 2];
    let max_bubble = *bubbles_ms.last().unwrap();
    let gpu_util = (24.0 * 80.0) / (wall.as_secs_f64() * 1000.0) * 100.0;
    println!(
        "BENCH_B_RESULT: frames=24 wall_s={:.3} mean_bubble_ms={:.2} p50_bubble_ms={:.2} max_bubble_ms={:.2} gpu_util_pct={:.1} exact=24/24",
        wall.as_secs_f64(),
        mean_bubble,
        p50_bubble,
        max_bubble,
        gpu_util
    );

    drop(run);
    worker.shutdown().await?;
    let _ = task.await;
    router.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bench_c_shared_volume_cas_cross_run_zero_home_upload() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let shared_cas = dir.path().join("shared-volume-cas");
    std::fs::create_dir_all(&shared_cas)?;
    let shared_cas = shared_cas.canonicalize()?;

    let home = Home::new(
        trust(dir.path(), "home", Role::Home)?,
        dir.path().join("runs"),
        vec![CPU],
    )?
    .with_decoder(|png, _| Ok(png.to_vec()));
    let server = home.listen(LAN).await?;
    let addr = server.address()?;

    // Multi-chunk deterministic scene payload (2 MiB = 64 unique 32 KiB chunks)
    let mut scene_data = vec![0u8; 2 << 20];
    scene_data[..12].copy_from_slice(b"BLENDER-v503");
    for (i, block) in scene_data.chunks_mut(32 << 10).enumerate() {
        let tag = (i as u64 + 7).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        block[16..24].copy_from_slice(&tag.to_le_bytes());
    }
    let payload_len = scene_data.len() as u64;
    let manifest = ba_farm::manifest::Manifest::from_bytes(
        &scene_data,
        Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 8,
            height: 8,
            percentage: 100,
            samples: 1,
        },
    )?;
    let descriptor_len = manifest.encode()?.len() as u64;

    let pngs = Arc::new(vec![small_png(7)]);
    let cfg = || {
        ba_farm::store::Config::default().with_shared_cache_dir(Some(shared_cas.clone()))
    };

    // === RUN 1: 2 concurrent workers populate shared-volume CAS (0 lock errors, 0 corrupt) ===
    let mut r1_workers = Vec::new();
    let mut r1_routers = Vec::new();
    let mut r1_tasks = Vec::new();
    for i in 0..2 {
        let w = Arc::new(
            Worker::bind_with_cache(
                trust(dir.path(), &format!("r1-w{i}"), Role::Worker)?,
                LAN,
                dir.path().join(format!("r1-cas-{i}")),
                CPU,
                BenchRenderer(Arc::new(BenchLane {
                    delay: Duration::from_millis(5),
                    pngs: pngs.clone(),
                    calls: AtomicUsize::new(0),
                    timings: Mutex::new(Vec::new()),
                })),
                cfg(),
            )
            .await?,
        );
        r1_routers.push(w.seed_router().spawn());
        let ticket = home
            .host(w.id(), GENERATION, addr.clone())?
            .context("r1 invite")?;
        let session = w.connect(Some(&ticket.encode())).await?;
        let wc = w.clone();
        r1_tasks.push(tokio::spawn(async move { wc.serve(session).await }));
        r1_workers.push(w);
    }
    wait_for(Duration::from_secs(15), || {
        home.snapshot()["workers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["id"] != "home" && p["state"] == "idle")
            .count()
            == 2
    })
    .await?;

    let spec1 = RunSpec {
        session: "bench-c".into(),
        job: Some("run1-populate".into()),
        worker: None,
        calibration: Calibration::Off,
        recipe: manifest.recipe,
        frames: (1..=6).collect(),
        chunk_size: 2,
        extensions: Default::default(),
    };
    let mut run1 = home
        .start(spec1, GENERATION, scene_data.clone())?
        .context("run1")?;
    if let Event::Render { attempt, unit } = run1.next().await? {
        run1.rendered(attempt, unit, small_png(unit.ordinal), 30_000)
            .await?;
    }
    wait_for(Duration::from_secs(30), || {
        r1_workers.iter().all(|w| {
            let s = &w.snapshot()["workers"][0];
            s["input_bytes_sent"].as_u64().unwrap_or(0) > 0
                || s["peer_bytes_transferred"].as_u64().unwrap_or(0) > 0
        })
    })
    .await?;
    loop {
        match run1.next().await? {
            Event::Render { attempt, unit } => {
                run1.rendered(attempt, unit, small_png(unit.ordinal), 5)
                    .await?;
            }
            Event::Verified { .. } => {}
            Event::Complete => break,
        }
    }
    drop(run1);
    let r1_job = &home.snapshot()["jobs"][0];
    let r1_home_chunks = r1_job["home_bytes_sent"]
        .as_u64()
        .unwrap()
        .saturating_sub(descriptor_len * 2);
    assert_eq!(r1_home_chunks, payload_len, "run 1 uploads ~1.0x payload");
    for w in r1_workers {
        let id = w.id().to_string();
        w.shutdown().await?;
        let _ = home.revoke(&id);
    }
    for t in r1_tasks {
        let _ = t.await;
    }
    for r in r1_routers {
        r.shutdown().await?;
    }

    // === RUN 2: 2 brand-new ephemeral workers with empty local CAS mounting same shared dir ===
    let mut r2_workers = Vec::new();
    let mut r2_routers = Vec::new();
    let mut r2_tasks = Vec::new();
    for i in 0..2 {
        let w = Arc::new(
            Worker::bind_with_cache(
                trust(dir.path(), &format!("r2-w{i}"), Role::Worker)?,
                LAN,
                dir.path().join(format!("r2-fresh-cas-{i}")),
                CPU,
                BenchRenderer(Arc::new(BenchLane {
                    delay: Duration::from_millis(5),
                    pngs: pngs.clone(),
                    calls: AtomicUsize::new(0),
                    timings: Mutex::new(Vec::new()),
                })),
                cfg(),
            )
            .await?,
        );
        r2_routers.push(w.seed_router().spawn());
        let ticket = home
            .host(w.id(), GENERATION, addr.clone())?
            .context("r2 invite")?;
        let session = w.connect(Some(&ticket.encode())).await?;
        let wc = w.clone();
        r2_tasks.push(tokio::spawn(async move { wc.serve(session).await }));
        r2_workers.push(w);
    }
    wait_for(Duration::from_secs(15), || {
        home.snapshot()["workers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["id"] != "home" && p["state"] == "idle")
            .count()
            == 2
    })
    .await?;

    let spec2 = RunSpec {
        session: "bench-c".into(),
        job: Some("run2-shared-hit".into()),
        worker: None,
        calibration: Calibration::Off,
        recipe: manifest.recipe,
        frames: (1..=6).collect(),
        chunk_size: 2,
        extensions: Default::default(),
    };
    let mut run2 = home.start(spec2, GENERATION, scene_data)?.context("run2")?;
    if let Event::Render { attempt, unit } = run2.next().await? {
        run2.rendered(attempt, unit, small_png(unit.ordinal), 30_000)
            .await?;
    }
    wait_for(Duration::from_secs(30), || {
        r2_workers.iter().all(|w| {
            let s = &w.snapshot()["workers"][0];
            s["cache_hit_bytes"].as_u64().unwrap_or(0) == payload_len
        })
    })
    .await?;
    loop {
        match run2.next().await? {
            Event::Render { attempt, unit } => {
                run2.rendered(attempt, unit, small_png(unit.ordinal), 5)
                    .await?;
            }
            Event::Verified { .. } => {}
            Event::Complete => break,
        }
    }
    drop(run2);
    let r2_job = &home.snapshot()["jobs"][0];
    let r2_home_sent = r2_job["home_bytes_sent"].as_u64().unwrap();
    let r2_chunk_bytes = r2_home_sent.saturating_sub(descriptor_len * 2);
    let r2_hits = r2_job["cache_hit_bytes"].as_u64().unwrap();
    println!(
        "BENCH_C_RESULT: run1_chunk_bytes={r1_home_chunks} run2_chunk_bytes={r2_chunk_bytes} run2_cache_hits={r2_hits} expected_hits={}",
        payload_len * 2
    );
    assert_eq!(r2_chunk_bytes, 0, "Run 2 must transfer 0 B scene chunks from Home!");
    assert_eq!(r2_hits, payload_len * 2, "Run 2 must achieve 100% shared CAS hit!");

    for w in r2_workers {
        w.shutdown().await?;
    }
    for t in r2_tasks {
        let _ = t.await;
    }
    for r in r2_routers {
        r.shutdown().await?;
    }
    server.shutdown().await?;
    Ok(())
}
