//! Real multi-worker chaos proofs for the Self-Healing Render Mesh (Pillars 1-4).
//!
//! Uses real iroh QUIC endpoints, real Ed25519 `SwarmGrant`s, real local
//! crash-safe `Outbox`, real `Journal`, real `Home` and `Worker` state machines,
//! and real PNG verification (`PSNR = ∞` byte-exact RGBA).
#![cfg(feature = "test-hooks")]

use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{Cohort, Event, Home, RunHandle},
    endpoint::{Network, block_direct_link, unblock_direct_link},
    health::{DEFAULT_DISCONNECT_GRACE_SECS, HealthStatus, MIN_DISCONNECT_GRACE_SECS},
    home::{
        Server,
        testing::{Driver, Participant},
    },
    invite::Invite,
    mesh::{MESH_ALPN, MESH_HELLO_LEN, MESH_HOP_COUNT, MESH_VERSION, MeshHello},
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::RunSpec;
use std::{
    collections::BTreeSet,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst},
    },
    time::{Duration, Instant},
};
use tempfile::TempDir;
use tokio::{
    task::JoinHandle,
    time::{sleep, timeout},
};

const LAN: Network = Network {
    relay: false,
    mdns: false,
    loopback: true,
};
const CPU: Cohort = Cohort {
    abi: [4; 32],
    profile: [6; 32],
    device: Device::Cpu,
};
const GENERATION: Id = [9; 16];

fn spec(frames: Vec<i32>, chunk_size: u32) -> RunSpec {
    RunSpec {
        worker: None,
        calibration: Default::default(),
        session: "chaos".into(),
        job: Some("mesh-chaos".into()),
        recipe: Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 8,
        },
        frames,
        chunk_size,
        extensions: Default::default(),
    }
}

fn scene() -> Vec<u8> {
    let mut data = vec![57; 98_321];
    data[32_768] = 43;
    data[65_536] = 31;
    data[0..7].copy_from_slice(b"BLENDER");
    data
}

fn expected_rgba(ordinal: u32) -> Vec<u8> {
    [ordinal as u8, 31, 37, 255].repeat(256)
}

fn pixels(ordinal: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut e = png::Encoder::new(&mut bytes, 16, 16);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()
            .unwrap()
            .write_image_data(&expected_rgba(ordinal))
            .unwrap();
    }
    bytes
}

#[derive(Default)]
struct ChaosLane {
    calls: AtomicUsize,
    active: AtomicUsize,
    stopped: AtomicUsize,
    completed: AtomicUsize,
    hold: AtomicBool,
    frame_delay_ms: AtomicUsize,
}

struct ChaosRenderer(Arc<ChaosLane>);

impl Renderer for ChaosRenderer {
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
        let mut magic = [0; 7];
        std::io::Read::read_exact(&mut std::fs::File::open(&*scene).unwrap(), &mut magic).unwrap();
        assert_eq!(&magic, b"BLENDER");
        self.0.calls.fetch_add(1, SeqCst);
        self.0.active.fetch_add(1, SeqCst);
        let delay_ms = self.0.frame_delay_ms.load(SeqCst).max(15) as u64;
        let work = async {
            while self.0.hold.load(SeqCst) {
                sleep(Duration::from_millis(10)).await;
            }
            sleep(Duration::from_millis(delay_ms)).await;
        };
        let res = tokio::select! {
            _ = stop.cancelled() => {
                self.0.stopped.fetch_add(1, SeqCst);
                Err(Reason::Cancelled)
            }
            _ = work => {
                self.0.completed.fetch_add(1, SeqCst);
                Ok(pixels(unit.ordinal))
            }
        };
        self.0.active.fetch_sub(1, SeqCst);
        res
    }
}

struct ChaosClient {
    worker: Arc<Worker<ChaosRenderer>>,
    lane: Arc<ChaosLane>,
    task: JoinHandle<Result<()>>,
    router: ba_farm::iroh::protocol::Router,
}

impl ChaosClient {
    async fn stop(self) -> Result<()> {
        self.task.abort();
        let _ = self.task.await;
        let _ = self.router.shutdown().await;
        self.worker.shutdown().await
    }
}

struct ChaosRig {
    home: Home,
    server: Server,
    dir: TempDir,
}

fn trust(dir: &Path, name: &str, role: Role) -> Result<Trust> {
    Trust::open(&dir.join(name), role)
}

async fn wait_for(limit: Duration, f: impl Fn() -> bool) -> Result<()> {
    timeout(limit, async {
        while !f() {
            sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .context("timed out waiting for chaos condition")
}

impl ChaosRig {
    async fn with_home(build: impl FnOnce(Home) -> Home) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let home = build(Home::new(
            trust(dir.path(), "home", Role::Home)?,
            dir.path().join("jobs"),
            vec![CPU],
        )?);
        let server = home.listen(LAN).await?;
        Ok(Self { home, server, dir })
    }

    async fn new() -> Result<Self> {
        Self::with_home(|h| h).await
    }

    async fn spawn_worker(&self, name: &str, delay_ms: usize) -> Result<ChaosClient> {
        let lane = Arc::new(ChaosLane::default());
        lane.frame_delay_ms.store(delay_ms, SeqCst);
        let worker = Arc::new(
            Worker::bind(
                trust(self.dir.path(), name, Role::Worker)?,
                LAN,
                self.dir.path().join(format!("{name}-cas")),
                CPU,
                ChaosRenderer(lane.clone()),
            )
            .await?,
        );
        let router = worker.seed_router().spawn();
        let invite: Invite = self
            .home
            .host(worker.id(), GENERATION, self.server.address()?)?
            .context("invite")?;
        let session = worker.connect(Some(&invite.encode())).await?;
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(session).await });
        wait_for(Duration::from_secs(10), || {
            self.home.snapshot()["workers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p["id"] == worker.id().to_string() && p["state"] == "idle")
        })
        .await?;
        Ok(ChaosClient {
            worker,
            lane,
            task,
            router,
        })
    }
}

async fn finish_verified(
    mut run: RunHandle,
    frames: &[i32],
    local_delay: Duration,
    limit: Duration,
) -> Result<()> {
    let mut verified = BTreeSet::new();
    timeout(limit, async {
        loop {
            match run.next().await? {
                Event::Render { attempt, unit } => {
                    sleep(local_delay).await;
                    run.rendered(attempt, unit, pixels(unit.ordinal), local_delay.as_millis() as u64)
                        .await?;
                }
                Event::Verified {
                    unit, png, done, ..
                } => {
                    ensure!(verified.insert(unit.ordinal), "duplicate frame delivery");
                    assert_eq!(done as usize, verified.len());
                    assert_eq!(unit.frame, frames[unit.ordinal as usize]);
                    let mut reader = png::Decoder::new(std::io::Cursor::new(png)).read_info()?;
                    let mut image = vec![0; reader.output_buffer_size().unwrap()];
                    reader.next_frame(&mut image)?;
                    // Exact pixel match => PSNR = infinity!
                    assert_eq!(image, expected_rgba(unit.ordinal), "PSNR != inf");
                }
                Event::Complete => break,
            }
        }
        ensure!(verified.len() == frames.len(), "missing frames");
        Ok(())
    })
    .await?
}

/// TEST 1 — Hard 15 s Disconnect Mid-Render (Zero Lost Work, PSNR = ∞).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chaos_1_hard_15s_disconnect_mid_render_zero_lost_work() -> Result<()> {
    let rig = ChaosRig::new().await?;
    assert!(rig.home.disconnect_grace() >= Duration::from_secs(MIN_DISCONNECT_GRACE_SECS));
    let worker_a = rig.spawn_worker("w-outbox", 50).await?;
    worker_a.lane.hold.store(true, SeqCst);

    let frames: Vec<i32> = (1..=6).collect();
    let mut run_spec = spec(frames.clone(), 2);
    // Pin direct to worker_a so Home doesn't race the frames locally while we test 15 s disconnect!
    run_spec.worker = Some(worker_a.worker.id().to_string());
    let run = rig
        .home
        .start(run_spec, GENERATION, scene())?
        .context("no run")?;

    // Wait until Worker A is actively mid-frame.
    wait_for(Duration::from_secs(10), || {
        worker_a.lane.active.load(SeqCst) > 0
    })
    .await?;

    // Block direct QUIC AND abruptly drop the active link mid-frame!
    let home_id = rig.home.id();
    let w_id = worker_a.worker.id();
    block_direct_link(home_id, w_id);
    assert!(worker_a.worker.drop_link_unclean());

    // Home must transition worker to `reconnecting` with generous >= 60 s grace.
    wait_for(Duration::from_secs(5), || {
        rig.home.telemetry().nodes.iter().any(|n| {
            n.id == *w_id.as_bytes() && n.state == "reconnecting" && n.grace_remaining_s > 45
        })
    })
    .await?;

    // Release hold: Cycles MUST finish its active frame into the local verified outbox!
    worker_a.lane.hold.store(false, SeqCst);
    wait_for(Duration::from_secs(5), || worker_a.worker.outbox_len() >= 1).await?;
    assert_eq!(
        worker_a.lane.stopped.load(SeqCst),
        0,
        "disconnect MUST NOT kill active render"
    );

    // Keep link hard-down for a full 15 seconds (past normal 15 s LEASE_TTL!).
    sleep(Duration::from_secs(15)).await;
    assert!(
        rig.home.telemetry().nodes.iter().any(|n| {
            n.id == *w_id.as_bytes() && n.state == "reconnecting" && n.grace_remaining_s >= 35
        }),
        "Home must still hold lease after 15 s outage"
    );
    assert_eq!(
        rig.home.snapshot()["jobs"][0]["retries"].as_u64().unwrap(),
        0,
        "zero thrashing during grace window"
    );

    // Restore link: worker reconnects, flushes verified outbox PNGs, finishes all 6 frames!
    unblock_direct_link(home_id, w_id);
    finish_verified(run, &frames, Duration::from_millis(5), Duration::from_secs(20)).await?;

    let job = &rig.home.snapshot()["jobs"][0];
    assert_eq!(job["verified"], frames.len());
    assert_eq!(job["retries"], 0, "ZERO duplicate/re-rendered frames!");
    assert_eq!(worker_a.worker.outbox_len(), 0, "outbox fully drained");
    assert_eq!(
        worker_a.lane.calls.load(SeqCst),
        frames.len(),
        "every frame rendered exactly once"
    );

    worker_a.stop().await?;
    rig.server.shutdown().await
}

/// TEST 2 — Asymmetric Partition -> 1-Hop Mesh Healing (`path: "mesh_hop"`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chaos_2_asymmetric_partition_heals_via_1hop_mesh_zero_lost_work() -> Result<()> {
    let rig = ChaosRig::new().await?;
    let worker_a = rig.spawn_worker("mesh-a", 40).await?;
    let worker_b = rig.spawn_worker("mesh-b", 40).await?;
    worker_a.lane.hold.store(true, SeqCst);
    worker_b.lane.hold.store(true, SeqCst);

    let frames: Vec<i32> = (1..=12).collect();
    let run = rig
        .home
        .start(spec(frames.clone(), 2), GENERATION, scene())?
        .context("no run")?;

    // Wait until BOTH workers have staged (and received Home-signed SwarmGrant!) and started rendering.
    wait_for(Duration::from_secs(10), || {
        worker_a.lane.active.load(SeqCst) > 0 && worker_b.lane.active.load(SeqCst) > 0
    })
    .await?;

    // COMPLETELY PARTITION Home <-> Worker-B while Worker-A stays connected to Home & Worker-B!
    let home_id = rig.home.id();
    let a_id = worker_a.worker.id();
    let b_id = worker_b.worker.id();
    block_direct_link(home_id, b_id);
    assert!(worker_b.worker.drop_link_unclean());

    // Release Worker-B so it completes its frame into local outbox and bridges via Worker-A!
    worker_b.lane.hold.store(false, SeqCst);

    // Verify Home live telemetry sees Worker-B bridged via 1-hop mesh through Worker-A!
    wait_for(Duration::from_secs(12), || {
        let tele = rig.home.telemetry();
        tele.nodes.iter().any(|n| {
            n.id == *b_id.as_bytes()
                && n.path == "mesh_hop"
                && n.relay_peer_id == Some(*a_id.as_bytes())
        })
    })
    .await?;

    // Also verify snapshot JSON exposes `path: "mesh_hop"` and `relay_peer_id`!
    let snap = rig.home.snapshot();
    let wb_json = snap["workers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["id"] == b_id.to_string())
        .context("worker b missing from snapshot")?;
    assert_eq!(wb_json["path"], "mesh_hop");
    assert_eq!(wb_json["relay_peer_id"], a_id.to_string());

    // Now release Worker-A too and finish the entire 12-frame run while Home<->Worker-B stays 100% blocked!
    worker_a.lane.hold.store(false, SeqCst);
    finish_verified(
        run,
        &frames,
        Duration::from_millis(60),
        Duration::from_secs(20),
    )
    .await?;

    let final_snap = rig.home.snapshot();
    assert_eq!(final_snap["jobs"][0]["verified"], frames.len());
    assert_eq!(final_snap["jobs"][0]["retries"], 0, "ZERO lost work over mesh!");
    assert!(
        worker_b.lane.completed.load(SeqCst) >= 2,
        "Worker-B completed multiple frames via 1-hop mesh"
    );
    assert_eq!(
        worker_b.lane.stopped.load(SeqCst),
        0,
        "Worker-B never aborted a render"
    );
    // Verify BKU1 telemetry links recorded `mesh_hop` traffic!
    let tele = rig.home.telemetry();
    assert!(
        tele.links
            .iter()
            .any(|l| l.kind == "mesh_hop" && l.bytes_transferred > 0),
        "telemetry must track mesh_hop bytes"
    );

    unblock_direct_link(home_id, b_id);
    worker_a.stop().await?;
    worker_b.stop().await?;
    rig.server.shutdown().await
}

/// TEST 3A — Provider Health Probe Fast-Fail (`Terminated` / `Unhealthy` < 3 s).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chaos_3a_health_probe_fast_fail_on_terminated_and_unhealthy() -> Result<()> {
    for dead_verdict in [HealthStatus::Terminated, HealthStatus::Unhealthy] {
        let mode = Arc::new(AtomicU8::new(0)); // 0=Healthy, 1=dead_verdict
        let probe_mode = mode.clone();
        let rig = ChaosRig::with_home(move |h| {
            h.with_health_probe(move |_q| {
                let m = probe_mode.load(SeqCst);
                async move {
                    if m == 1 {
                        dead_verdict
                    } else {
                        HealthStatus::Healthy
                    }
                }
            })
        })
        .await?;

        let worker_a = rig.spawn_worker("dead-pod", 30).await?;
        let worker_b = rig.spawn_worker("healthy-pod", 15).await?;
        worker_a.lane.hold.store(true, SeqCst);

        let frames: Vec<i32> = (1..=6).collect();
        let run = rig
            .home
            .start(spec(frames.clone(), 2), GENERATION, scene())?
            .context("no run")?;
        wait_for(Duration::from_secs(10), || {
            worker_a.lane.active.load(SeqCst) > 0
        })
        .await?;

        // Flip mock provider to Terminated / Unhealthy and drop Worker-A!
        mode.store(1, SeqCst);
        let home_id = rig.home.id();
        let a_id = worker_a.worker.id();
        block_direct_link(home_id, a_id);
        assert!(worker_a.worker.drop_link_unclean());

        let started = Instant::now();
        finish_verified(
            run,
            &frames,
            Duration::from_millis(20),
            Duration::from_secs(10),
        )
        .await?;
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(3),
            "dead provider ({dead_verdict:?}) MUST fail fast in < 3 s, took {elapsed:?}"
        );
        assert!(
            rig.home.snapshot()["jobs"][0]["retries"].as_u64().unwrap() >= 1,
            "frames reassigned immediately"
        );

        unblock_direct_link(home_id, a_id);
        worker_a.stop().await?;
        worker_b.stop().await?;
        rig.server.shutdown().await?;
    }
    Ok(())
}

/// TEST 3B — Provider returns `Healthy` during 20 s outage -> Hold lease (0 thrash) & commit on reconnect!
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chaos_3b_healthy_probe_holds_lease_during_20s_outage_zero_thrash() -> Result<()> {
    let rig = ChaosRig::with_home(|h| {
        h.with_health_probe(|_q| async { HealthStatus::Healthy })
    })
    .await?;
    let worker_a = rig.spawn_worker("healthy-20s", 40).await?;
    worker_a.lane.hold.store(true, SeqCst);

    let frames: Vec<i32> = (1..=4).collect();
    let mut run_spec = spec(frames.clone(), 2);
    run_spec.worker = Some(worker_a.worker.id().to_string());
    let run = rig
        .home
        .start(run_spec, GENERATION, scene())?
        .context("no run")?;
    wait_for(Duration::from_secs(10), || {
        worker_a.lane.active.load(SeqCst) > 0
    })
    .await?;

    let home_id = rig.home.id();
    let a_id = worker_a.worker.id();
    block_direct_link(home_id, a_id);
    assert!(worker_a.worker.drop_link_unclean());
    worker_a.lane.hold.store(false, SeqCst);

    // Wait for health probe to report Healthy while reconnecting!
    wait_for(Duration::from_secs(5), || {
        rig.home.telemetry().nodes.iter().any(|n| {
            n.id == *a_id.as_bytes() && n.state == "reconnecting" && n.health_status == "healthy"
        })
    })
    .await?;

    // Hold outage for a full 20 seconds: ZERO thrashing!
    sleep(Duration::from_secs(20)).await;
    assert_eq!(rig.home.snapshot()["jobs"][0]["retries"], 0);
    assert!(worker_a.worker.outbox_len() >= 1);

    // Reconnect and flush outbox!
    unblock_direct_link(home_id, a_id);
    finish_verified(
        run,
        &frames,
        Duration::from_millis(5),
        Duration::from_secs(15),
    )
    .await?;
    assert_eq!(rig.home.snapshot()["jobs"][0]["retries"], 0);
    assert_eq!(rig.home.snapshot()["jobs"][0]["verified"], frames.len());

    worker_a.stop().await?;
    rig.server.shutdown().await
}

/// TEST 3C — Permanent outage with `Healthy`/`Unknown` -> Full >= 60 s grace expiry + late duplicate dedup.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chaos_3c_permanent_outage_respects_full_60s_grace_and_dedups_late_flush() -> Result<()> {
    const { assert!(DEFAULT_DISCONNECT_GRACE_SECS >= 60) };
    let dir = tempfile::tempdir()?;
    let mut driver = Driver::new(
        trust(dir.path(), "home", Role::Home)?,
        dir.path().join("runs"),
        CPU,
    )?;
    let w_key = ba_farm::iroh::SecretKey::generate();
    let mut lane_a = Participant::new(w_key.public(), CPU);
    let home_addr = ba_farm::iroh::EndpointAddr::new(driver.home.id());
    let invite = driver
        .home
        .host(lane_a.id, GENERATION, home_addr)?
        .context("invite")?;
    assert!(driver.connect(&mut lane_a, Some(&invite.encode()))?);

    let frames = vec![1, 2, 3, 4];
    let mut run = driver
        .home
        .start(spec(frames.clone(), 2), GENERATION, scene())?
        .context("no run")?;
    // Commit Home's initial pre-pulled local frame 0 (just like live Home actor).
    let Event::Render {
        attempt: local_a0,
        unit: local_u0,
    } = run.next().await?
    else {
        anyhow::bail!("expected initial local frame");
    };
    run.rendered(local_a0, local_u0, pixels(local_u0.ordinal), 10_000)
        .await?;
    let env = driver.offer(lane_a)?.context("offer")?;
    let _ = driver.fetch(&env)?;
    let lease = driver.take(&env)?.context("lease")?;
    let leased_unit = lease.units[0];

    // Unclean disconnect -> enters >= 60 s grace window!
    assert!(driver.disconnect_unclean(lane_a));
    assert!(driver.report_health(lane_a, HealthStatus::Healthy));
    assert_eq!(driver.home.disconnect_grace(), Duration::from_secs(60));

    // At t = 59 s: STILL held, NOT evicted!
    driver.advance(Duration::from_secs(59));
    assert!(driver.tick_grace().is_empty());
    let tele59 = driver.home.telemetry();
    assert!(tele59.nodes.iter().any(|n| {
        n.id == *lane_a.id.as_bytes()
            && n.state == "reconnecting"
            && n.health_status == "healthy"
            && n.grace_remaining_s == 1
    }));

    // At t = 60 s: grace expires cleanly, frames reassigned to Home and finished 100%!
    driver.advance(Duration::from_secs(1));
    let evicted = driver.tick_grace();
    assert_eq!(evicted, vec![lane_a.id]);

    // Home finishes the first frame that lane_a lost; meanwhile lane_a reconnects late!
    let mut verified_count = 0usize;
    let mut late_flushed = false;
    loop {
        match run.next().await? {
            Event::Render { attempt, unit } => {
                run.rendered(attempt, unit, pixels(unit.ordinal), 10)
                    .await?;
                if unit.ordinal == leased_unit.ordinal && !late_flushed {
                    // Simulate lane_a reconnecting AFTER Home already finished leased_unit!
                    assert!(driver.connect_reconnecting(&mut lane_a, None)?);
                    let fresh = driver
                        .flush_reconnected(
                            lane_a,
                            env.run(),
                            lease.attempt,
                            leased_unit,
                            pixels(leased_unit.ordinal),
                        )
                        .await?;
                    assert!(!fresh, "late flush of already-committed frame MUST be idempotent dedup (false)");
                    late_flushed = true;
                }
            }
            Event::Verified { .. } => verified_count += 1,
            Event::Complete => break,
        }
    }
    assert!(late_flushed);
    assert_eq!(verified_count, frames.len());
    Ok(())
}

/// TEST 4 — Security & Integrity Chaos:
/// revoked SwarmGrant, unauthorized peer, multi-hop injection, tampered PNG SHA-256,
/// and forged cross-worker flush attempts are ALL rejected!
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn chaos_4_security_and_integrity_enforced_across_mesh_and_outbox() -> Result<()> {
    let rig = ChaosRig::new().await?;
    let worker_a = rig.spawn_worker("sec-a", 30).await?;
    let worker_b = rig.spawn_worker("sec-b", 30).await?;
    worker_a.lane.hold.store(true, SeqCst);
    worker_b.lane.hold.store(true, SeqCst);

    let frames: Vec<i32> = (1..=6).collect();
    let run = rig
        .home
        .start(spec(frames.clone(), 2), GENERATION, scene())?
        .context("no run")?;
    wait_for(Duration::from_secs(10), || {
        worker_a.lane.active.load(SeqCst) > 0 && worker_b.lane.active.load(SeqCst) > 0
    })
    .await?;

    // 4a. Unauthorized stranger peer CANNOT open a 1-hop mesh relay on Worker-A!
    let stranger_ep = LAN.bind(ba_farm::iroh::SecretKey::generate()).await?;
    let a_addr = LAN.address(&worker_a.worker.endpoint())?;
    let stranger_conn = stranger_ep.connect(a_addr.clone(), MESH_ALPN).await?;
    let (mut stx, mut srx) = stranger_conn.open_bi().await?;
    let fake_hello = MeshHello {
        version: MESH_VERSION,
        hop_count: MESH_HOP_COUNT,
        run: run.id(),
        grant_sig: [0xaa; 64],
    };
    stx.write_all(&fake_hello.encode()).await?;
    let mut challenge_buf = [0u8; 105];
    assert!(
        timeout(Duration::from_secs(2), srx.read_exact(&mut challenge_buf))
            .await
            .map_or(true, |r| r.is_err()),
        "unauthorized peer MUST be rejected on MESH_ALPN"
    );

    // 4b. Multi-hop (`hop_count == 2`) MUST be rejected on MESH_ALPN!
    let hop2_conn = worker_b.worker.endpoint().connect(a_addr.clone(), MESH_ALPN).await?;
    let (mut htx, mut hrx) = hop2_conn.open_bi().await?;
    let mut bad_hop = [0u8; MESH_HELLO_LEN];
    bad_hop[0] = MESH_VERSION;
    bad_hop[1] = 2; // multi-hop attack!
    bad_hop[2..18].copy_from_slice(&run.id());
    htx.write_all(&bad_hop).await?;
    assert!(
        timeout(Duration::from_secs(2), hrx.read_exact(&mut challenge_buf))
            .await
            .map_or(true, |r| r.is_err()),
        "hop_count=2 MUST be rejected"
    );

    // 4c. Revoke/cancel run -> SwarmGrant revoked immediately -> Worker-B can NEVER relay through Worker-A!
    let run_id = run.id();
    run.cancel();
    wait_for(Duration::from_secs(5), || {
        worker_a.lane.stopped.load(SeqCst) >= 1 && worker_b.lane.stopped.load(SeqCst) >= 1
    })
    .await?;
    drop(run);

    let post_revoke = worker_b.worker.endpoint().connect(a_addr, MESH_ALPN).await?;
    let (mut rtx, mut rrx) = post_revoke.open_bi().await?;
    let revoked_hello = MeshHello {
        version: MESH_VERSION,
        hop_count: MESH_HOP_COUNT,
        run: run_id,
        grant_sig: [0x11; 64],
    };
    rtx.write_all(&revoked_hello.encode()).await?;
    assert!(
        timeout(Duration::from_secs(2), rrx.read_exact(&mut challenge_buf))
            .await
            .map_or(true, |r| r.is_err()),
        "revoked SwarmGrant MUST NOT relay"
    );

    // 4d. Tampered PNG bytes & forged cross-peer flush rejected at Home!
    let dir2 = tempfile::tempdir()?;
    let mut driver = Driver::new(
        trust(dir2.path(), "home2", Role::Home)?,
        dir2.path().join("runs"),
        CPU,
    )?;
    let ka = ba_farm::iroh::SecretKey::generate();
    let kb = ba_farm::iroh::SecretKey::generate();
    let mut pa = Participant::new(ka.public(), CPU);
    let mut pb = Participant::new(kb.public(), CPU);
    let haddr = ba_farm::iroh::EndpointAddr::new(driver.home.id());
    let ia = driver.home.host(pa.id, GENERATION, haddr.clone())?.context("ia")?;
    let ib = driver.home.host(pb.id, GENERATION, haddr)?.context("ib")?;
    assert!(driver.connect(&mut pa, Some(&ia.encode()))?);
    assert!(driver.connect(&mut pb, Some(&ib.encode()))?);
    let _run2 = driver
        .home
        .start(spec(vec![1, 2, 3], 1), GENERATION, scene())?
        .context("run2")?;
    let env_a = driver.offer(pa)?.context("env_a")?;
    let _ = driver.fetch(&env_a)?;
    let lease_a = driver.take(&env_a)?.context("lease_a")?;

    // Worker-B tries to flush Worker-A's leased attempt -> MUST fail!
    let valid_png = pixels(lease_a.units[0].ordinal);
    assert!(
        driver
            .flush_reconnected(pb, env_a.run(), lease_a.attempt, lease_a.units[0], valid_png.clone())
            .await
            .is_err(),
        "peer B MUST NOT flush peer A's attempt"
    );

    // Tampered PNG bytes (corrupted header/body) -> MUST fail canonical decode & never commit!
    let mut tampered = valid_png;
    tampered[20] ^= 0xff;
    assert!(
        driver
            .flush_reconnected(pa, env_a.run(), lease_a.attempt, lease_a.units[0], tampered)
            .await
            .is_err(),
        "tampered PNG bytes MUST be rejected"
    );

    stranger_ep.close().await;
    worker_a.stop().await?;
    worker_b.stop().await?;
    rig.server.shutdown().await
}
/// REGRESSION TEST 5 (Carbon P0-2, P2-2):
/// Multi-peer `spawn_grace_monitor` MUST NOT spin-loop on `Notify` wakeups, and
/// a panicking `HealthProbe` MUST degrade cleanly to `HealthStatus::Unknown`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn regression_5_grace_monitor_rate_limited_and_panic_isolated() -> Result<()> {
    let probe_calls = Arc::new(AtomicUsize::new(0));
    let counter = probe_calls.clone();
    let rig = ChaosRig::with_home(move |h| {
        h.with_health_probe(move |_q| {
            let n = counter.fetch_add(1, SeqCst);
            async move {
                if n == 0 {
                    panic!("simulated provider SDK panic");
                }
                HealthStatus::Unknown
            }
        })
    })
    .await?;

    let w1 = rig.spawn_worker("spin-1", 40).await?;
    let w2 = rig.spawn_worker("spin-2", 40).await?;
    w1.lane.hold.store(true, SeqCst);
    w2.lane.hold.store(true, SeqCst);

    let frames: Vec<i32> = (1..=8).collect();
    let run = rig
        .home
        .start(spec(frames.clone(), 2), GENERATION, scene())?
        .context("no run")?;
    wait_for(Duration::from_secs(10), || {
        w1.lane.active.load(SeqCst) > 0 && w2.lane.active.load(SeqCst) > 0
    })
    .await?;

    let home_id = rig.home.id();
    block_direct_link(home_id, w1.worker.id());
    block_direct_link(home_id, w2.worker.id());
    assert!(w1.worker.drop_link_unclean());
    assert!(w2.worker.drop_link_unclean());

    wait_for(Duration::from_secs(5), || {
        rig.home
            .telemetry()
            .nodes
            .iter()
            .filter(|n| n.state == "reconnecting")
            .count()
            == 2
    })
    .await?;

    // Sleep 2 s while BOTH peers are reconnecting: rate-limited monitor MUST NOT spin!
    sleep(Duration::from_secs(2)).await;
    let calls = probe_calls.load(SeqCst);
    assert!(
        (2..=6).contains(&calls),
        "grace monitor must be rate-limited (expected 2..=6 probes in 2s, got {calls})"
    );
    // Both peers still held (panic degraded cleanly to Unknown).
    assert_eq!(
        rig.home
            .telemetry()
            .nodes
            .iter()
            .filter(|n| n.state == "reconnecting")
            .count(),
        2
    );

    run.cancel();
    drop(run);
    // Carbon P2-1: cancelling/dropping all runs prunes orphaned reconnecting peers!
    assert_eq!(
        rig.home
            .telemetry()
            .nodes
            .iter()
            .filter(|n| n.state == "reconnecting")
            .count(),
        0
    );
    unblock_direct_link(home_id, w1.worker.id());
    unblock_direct_link(home_id, w2.worker.id());
    w1.stop().await?;
    w2.stop().await?;
    rig.server.shutdown().await
}

/// REGRESSION TEST 6 (Carbon P0-3 & P1-4):
/// 1) Racing late outbox flush while Home `LOCAL` is mid-render on the same
///    reassigned ordinal MUST NOT fail `RunHandle::rendered` or `Journal`.
/// 2) Repeated reconnect+drop flap cycles without committing MUST NOT reset the
///    60 s grace ceiling indefinitely.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn regression_6_racing_local_commit_and_grace_flap_ceiling() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut driver = Driver::new(
        trust(dir.path(), "home", Role::Home)?,
        dir.path().join("runs"),
        CPU,
    )?;
    let w_key = ba_farm::iroh::SecretKey::generate();
    let mut lane_a = Participant::new(w_key.public(), CPU);
    let home_addr = ba_farm::iroh::EndpointAddr::new(driver.home.id());
    let invite = driver
        .home
        .host(lane_a.id, GENERATION, home_addr)?
        .context("invite")?;
    assert!(driver.connect(&mut lane_a, Some(&invite.encode()))?);

    let frames = vec![1, 2, 3, 4];
    let mut run = driver
        .home
        .start(spec(frames.clone(), 2), GENERATION, scene())?
        .context("no run")?;
    // Commit Home's initial ordinal 0
    let Event::Render { attempt: a0, unit: u0 } = run.next().await? else {
        anyhow::bail!("expected local ordinal 0");
    };
    run.rendered(a0, u0, pixels(u0.ordinal), 10_000).await?;
    let Event::Verified { .. } = run.next().await? else {
        anyhow::bail!("expected verified ordinal 0");
    };

    let env = driver.offer(lane_a)?.context("offer")?;
    let _ = driver.fetch(&env)?;
    let lease = driver.take(&env)?.context("lease")?;
    let u1 = lease.units[0];

    // Part A: Flap disconnect -> reconnect -> disconnect without committing:
    // grace ceiling MUST stay anchored to t=60 s, NOT reset to t=90 s!
    assert!(driver.disconnect_unclean(lane_a));
    driver.advance(Duration::from_secs(30));
    assert!(driver.connect_reconnecting(&mut lane_a, None)?);
    assert!(driver.disconnect_unclean(lane_a));
    driver.advance(Duration::from_secs(30)); // total 60 s since first drop!
    let evicted = driver.tick_grace();
    assert_eq!(
        evicted,
        vec![lane_a.id],
        "flap reconnect without commit MUST NOT extend 60 s grace ceiling"
    );

    // Part B: A reconnects while Home is rendering the reassigned unit.
    // The expired attempt cannot win, even with byte-identical pixels.
    let mut verified = BTreeSet::from([u0.ordinal]);
    let mut raced = false;
    loop {
        match run.next().await? {
            Event::Render { attempt, unit } => {
                if unit.ordinal == u1.ordinal && !raced {
                    assert!(driver.connect_reconnecting(&mut lane_a, None)?);
                    let committed = driver
                        .flush_reconnected(lane_a, env.run(), lease.attempt, u1, pixels(u1.ordinal))
                        .await?;
                    assert!(!committed, "expired attempt stole the replacement lease");
                    assert_eq!(driver.home.stale_rejections(), 1);
                    assert_eq!(driver.home.snapshot()["jobs"][0]["stale_rejections"], 1);
                    raced = true;
                }
                run.rendered(attempt, unit, pixels(unit.ordinal), 10_000)
                    .await
                    .context("replacement LOCAL lease must still commit after a stale flush")?;
            }
            Event::Verified { unit, .. } => {
                ensure!(verified.insert(unit.ordinal), "double verified delivery!");
            }
            Event::Complete => break,
        }
    }
    assert!(raced, "racing flush scenario must have executed");
    assert_eq!(verified.len(), frames.len());

    // Part C (GPT-6 Cyber P1): authoritative 600 s render-progress deadline
    // expires repeated Renew/ResumeLease calls even if heartbeats arrive every 10 s!
    let mut sched = ba_farm::scheduler::Scheduler::new(&[1, 2], 1)?;
    let start = Instant::now();
    let owner = ba_farm::leases::Owner::new([7; 32], 1);
    let lease = sched.pull(owner, 1, start).context("pull")?;
    let mut t = start;
    for _ in 0..59 {
        t += Duration::from_secs(10);
        assert!(sched.renew(owner, lease.attempt, t));
    }
    t += Duration::from_secs(10); // 600 s total with zero commits -> MUST refuse renew & expire!
    assert!(!sched.renew(owner, lease.attempt, t));
    assert_eq!(sched.expire(t), vec![owner]);
    Ok(())
}
/// REGRESSION TEST 7 (Carbon [NEW-P1-1]):
/// Remote sibling worker B finishes rendering a reassigned ordinal via real
/// QUIC `Worker::return_image` AFTER Worker A's late outbox flush already
/// committed that ordinal -> Worker B receives early `Message::Committed`
/// with its own matching SHA-256 and stays connected cleanly (zero drop, zero
/// "expected credit" / "missing receipt" error, 100% frames verified)!
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn regression_7_remote_sibling_return_image_racing_late_outbox_flush() -> Result<()> {
    // Use short test grace (1 s) so Worker A is evicted cleanly and Worker B
    // picks up the reassigned frame while Worker A holds it in outbox.
    let rig = ChaosRig::with_home(|h| h.with_test_disconnect_grace(Duration::from_secs(1))).await?;
    let worker_a = rig.spawn_worker("race-a", 30).await?;
    let worker_b = rig.spawn_worker("race-b", 30).await?;
    worker_a.lane.hold.store(true, SeqCst);
    worker_b.lane.hold.store(true, SeqCst);

    let frames: Vec<i32> = (1..=8).collect();
    let run = rig
        .home
        .start(spec(frames.clone(), 2), GENERATION, scene())?
        .context("no run")?;
    wait_for(Duration::from_secs(10), || {
        worker_a.lane.active.load(SeqCst) > 0 && worker_b.lane.active.load(SeqCst) > 0
    })
    .await?;

    // Block and drop Worker A, let it finish its frame into local outbox,
    // wait past its 1 s grace so Home evicts it and Worker B picks up its frame!
    let home_id = rig.home.id();
    let a_id = worker_a.worker.id();
    block_direct_link(home_id, a_id);
    assert!(worker_a.worker.drop_link_unclean());
    worker_a.lane.hold.store(false, SeqCst);
    wait_for(Duration::from_secs(5), || worker_a.worker.outbox_len() >= 1).await?;

    // Wait past 1 s grace so Worker A is evicted while Worker B is still holding!
    sleep(Duration::from_millis(1400)).await;
    rig.home.tick_grace();

    // Unblock Worker A so it reconnects and flushes its outbox frame while
    // Worker B stays mid-render past one full 3 s BEAT renewal tick (exercises
    // Carbon [P1-RENEW] in Home::renew before Worker B sends Message::Result!).
    unblock_direct_link(home_id, a_id);
    wait_for(Duration::from_secs(5), || worker_a.worker.outbox_len() == 0).await?;
    sleep(Duration::from_millis(3200)).await;
    worker_b.lane.hold.store(false, SeqCst);

    finish_verified(
        run,
        &frames,
        Duration::from_millis(40),
        Duration::from_secs(20),
    )
    .await?;

    assert_eq!(rig.home.snapshot()["jobs"][0]["verified"], frames.len());
    assert!(
        !worker_b.task.is_finished(),
        "sibling Worker B MUST stay connected without expected-credit/missing-receipt error"
    );

    worker_a.stop().await?;
    worker_b.stop().await?;
    rig.server.shutdown().await
}