//! Real iroh endpoints, signed tickets, QUIC streams, FsStore and a durable
//! home journal. The only stand-in is the bounded, deterministic CPU pixel lane.
use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{Cohort, Event, Home, RunHandle},
    endpoint::Network,
    home::Server,
    invite::Invite,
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
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    },
    time::Duration,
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
const WAIT: Duration = Duration::from_secs(20);

fn spec() -> RunSpec {
    RunSpec {
        worker: None,
        calibration: Default::default(),
        session: "film".into(),
        job: Some("job-1-3".into()),
        recipe: Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 8,
        },
        frames: (-3..45).step_by(2).collect(),
        chunk_size: 2,
        extensions: Default::default(),
    }
}

fn scene() -> Vec<u8> {
    // Independently verified leaves, including a short tail.
    let mut data = vec![57; 98_321];
    data[32_768] = 43;
    data[65_536] = 31;
    data[0..7].copy_from_slice(b"BLENDER");
    data
}

fn pixels(n: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut e = png::Encoder::new(&mut bytes, 16, 16);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()
            .unwrap()
            .write_image_data(&[n as u8, 31, 37, 255].repeat(256))
            .unwrap();
    }
    bytes
}

#[derive(Default)]
struct Lane {
    retired: AtomicUsize,
    calls: AtomicUsize,
    active: AtomicUsize,
    stopped: AtomicUsize,
    busy: AtomicBool,
    hold: AtomicBool,
    corrupt: AtomicBool,
    unavailable: AtomicBool,
    disk_full: AtomicBool,
    probe_error: AtomicBool,
}

struct Cpu(Arc<Lane>);
impl Renderer for Cpu {
    async fn retire(&self) {
        self.0.retired.fetch_add(1, SeqCst);
    }
    fn contained(&self) -> bool {
        !self.0.unavailable.load(SeqCst)
    }
    async fn warmup(&self) -> Result<(), Reason> {
        if self.0.disk_full.load(SeqCst) {
            Err(Reason::CacheFull)
        } else if self.0.probe_error.load(SeqCst) {
            Err(Reason::NoSandbox)
        } else {
            Ok(())
        }
    }
    fn busy(&self) -> bool {
        self.0.busy.load(SeqCst)
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let mut magic = [0; 7];
        std::io::Read::read_exact(&mut std::fs::File::open(&*scene).unwrap(), &mut magic).unwrap();
        assert_eq!(&magic, b"BLENDER");
        assert_eq!(recipe, spec().recipe);
        self.0.calls.fetch_add(1, SeqCst);
        self.0.active.fetch_add(1, SeqCst);
        let delay = async {
            while self.0.hold.load(SeqCst) {
                sleep(Duration::from_millis(5)).await;
            }
            sleep(Duration::from_millis(8)).await;
        };
        let result = tokio::select! {
            _=stop.cancelled()=>{
                self.0.stopped.fetch_add(1,SeqCst);
                Err(Reason::Cancelled)
            }
            _=delay=>{
                let mut bytes=pixels(unit.ordinal);
                if self.0.corrupt.load(SeqCst) {bytes.truncate(19);}
                Ok(bytes)
            }
        };
        self.0.active.fetch_sub(1, SeqCst);
        result
    }
}

struct Rig {
    upgrading: Arc<AtomicBool>,
    home: Home,
    server: Server,
    dir: TempDir,
}
struct Client {
    worker: Arc<Worker<Cpu>>,
    lane: Arc<Lane>,
    task: JoinHandle<Result<()>>,
}

impl Client {
    async fn stop(self) -> Result<()> {
        self.task.abort();
        let _ = self.task.await;
        self.worker.shutdown().await
    }
}

fn trust(dir: &Path, name: &str, role: Role) -> Result<Trust> {
    Trust::open(&dir.join(name), role)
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

impl Rig {
    async fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let upgrading = Arc::new(AtomicBool::new(false));
        let check = upgrading.clone();
        let home = Home::new(
            trust(dir.path(), "home", Role::Home)?,
            dir.path().join("jobs"),
            vec![CPU],
        )?
        .with_upgrade_check(move || check.load(SeqCst));
        let server = home.listen(LAN).await?;
        Ok(Self {
            upgrading,
            home,
            server,
            dir,
        })
    }

    async fn prepare(
        &self,
        name: &str,
        cohort: Cohort,
    ) -> Result<(Arc<Worker<Cpu>>, Arc<Lane>, Invite)> {
        let lane = Arc::new(Lane::default());
        let worker = Arc::new(
            Worker::bind(
                trust(self.dir.path(), name, Role::Worker)?,
                LAN,
                self.dir.path().join(format!("{name}-cas")),
                cohort,
                Cpu(lane.clone()),
            )
            .await?,
        );
        let ticket = self
            .home
            .host(worker.id(), GENERATION, self.server.address()?)?
            .context("invite")?;
        Ok((worker, lane, ticket))
    }

    async fn pair(&self, name: &str) -> Result<Client> {
        self.pair_with_limit(name, None).await
    }

    async fn pair_with_limit(&self, name: &str, limit: Option<u64>) -> Result<Client> {
        let (worker, lane, invite) = self.prepare(name, CPU).await?;
        let check = self.upgrading.clone();
        let worker = Arc::new(
            Arc::into_inner(worker)
                .unwrap()
                .with_scene_quota(limit)
                .with_upgrade_check(move || check.load(SeqCst)),
        );
        let session = worker.connect(Some(&invite.encode())).await?;
        let peer = worker.clone();
        let task = tokio::spawn(async move { peer.serve(session).await });
        wait(|| {
            self.home.snapshot()["workers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p["id"] == worker.id().to_string() && p["state"] == "idle")
        })
        .await?;
        Ok(Client { worker, lane, task })
    }

    fn run(&self) -> Result<RunHandle> {
        self.home
            .start(spec(), GENERATION, scene())?
            .context("no eligible peers")
    }
}

async fn finish(mut run: RunHandle) -> Result<()> {
    let spec = spec();
    let mut verified = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match run.next().await? {
                Event::Render { attempt, unit } => {
                    sleep(Duration::from_millis(14)).await;
                    run.rendered(attempt, unit, pixels(unit.ordinal), 14)
                        .await?;
                }
                Event::Verified {
                    unit, png, done, ..
                } => {
                    ensure!(verified.insert(unit.ordinal), "double commit");
                    assert_eq!(done as usize, verified.len());
                    assert_eq!(unit.frame, spec.frames[unit.ordinal as usize]);
                    let mut reader = png::Decoder::new(std::io::Cursor::new(png)).read_info()?;
                    let mut image = vec![0; reader.output_buffer_size().unwrap()];
                    reader.next_frame(&mut image)?;
                    assert_eq!(image[0], unit.ordinal as u8);
                }
                Event::Complete => break,
            }
        }
        ensure!(verified.len() == spec.frames.len(), "lost units");
        Ok(())
    })
    .await?
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn quota_decline_has_byte_counts_on_both_ends() -> Result<()> {
    let rig = Rig::new().await?;
    let client = rig.pair_with_limit("limited", Some(1024)).await?;
    let bytes = scene();
    let len = bytes.len() as u64;
    let run = rig
        .home
        .start_stream(spec(), GENERATION, len, &bytes[..])?
        .unwrap();
    wait(|| rig.home.snapshot()["jobs"][0]["ineligibility"]["reason"] == "worker_quota").await?;
    for detail in [
        &rig.home.snapshot()["jobs"][0]["ineligibility"],
        &client.worker.snapshot()["workers"][0]["ineligibility"],
    ] {
        assert_eq!(detail["reason"], "worker_quota");
        assert_eq!(detail["required_bytes"], len);
        assert_eq!(detail["available_bytes"], 1024);
    }
    finish(run).await?;
    let status = rig.home.snapshot();
    assert_eq!(
        status["jobs"][0]["last_committed_frame"],
        spec().frames.last().copied().unwrap()
    );
    assert_eq!(status["jobs"][0]["ineligibility"]["reason"], "worker_quota");
    client.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_workers_and_home_share_a_stepped_sequence_and_warm_cas() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("a").await?;
    let b = rig.pair("b").await?;
    for warm in [false, true] {
        finish(rig.run()?).await?;
        let status = rig.home.snapshot();
        let job = &status["jobs"][0];
        assert!(job["home_frames"].as_u64().unwrap() > 0, "{status}");
        assert_eq!(job["lanes"].as_array().unwrap().len(), 2, "{status}");
        assert_eq!(job["verified"], 24, "{status}");
        assert_eq!(job["retries"], 0, "{status}");
        if warm {
            assert_eq!(
                job["cache_hit_bytes"],
                (scene().len() * 2) as u64,
                "{status}"
            );
            assert!(
                job["input_bytes_sent"].as_u64().unwrap() < 65536,
                "{status}"
            );
        }
        wait(|| {
            rig.home.snapshot()["workers"]
                .as_array()
                .unwrap()
                .iter()
                .all(|p| p["state"] == "idle")
        })
        .await?;
        for peer in [&a, &b] {
            let status = peer.worker.snapshot();
            let lane = &status["workers"][0];
            assert_eq!(lane["path"], "direct");
            assert_eq!(lane["rtt_us"].as_u64().unwrap() / 1000, lane["rtt_ms"]);
            assert_eq!(lane["leased"], serde_json::json!([]));
        }
    }
    a.stop().await?;
    b.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn direct_worker_owns_even_the_last_frame_and_revoke_never_falls_back() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("selected").await?;
    let b = rig.pair("other").await?;
    let mut direct = spec();
    let id = a.worker.id().to_string();
    direct.worker = Some(id.clone());
    let run = rig
        .home
        .start(direct.clone(), GENERATION, scene())?
        .unwrap();
    finish(run).await?;
    assert_eq!(a.lane.calls.load(SeqCst), direct.frames.len());
    let status = rig.home.snapshot();
    let job = &status["jobs"][0];
    assert_eq!(job["home_frames"], 0);
    assert_eq!(job["calibration_mode"], "single_worker");
    assert_eq!(job["lanes"][0]["id"], id);
    wait(|| rig.home.roster(GENERATION).resolve(&id).is_ok()).await?;
    direct.frames.truncate(1);
    a.lane.hold.store(true, SeqCst);
    let mut run = rig
        .home
        .start(direct.clone(), GENERATION, scene())?
        .unwrap();
    wait(|| a.lane.active.load(SeqCst) == 1).await?;
    assert!(rig.home.revoke(&id)?);
    assert!(timeout(WAIT, run.next()).await?.is_err());
    assert!(rig.home.start(direct, GENERATION, scene())?.is_none());
    assert_eq!(b.lane.calls.load(SeqCst), 0);
    drop(run);
    a.stop().await?;
    b.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn direct_cancellation_stops_the_only_remote_lane() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("selected").await?;
    let b = rig.pair("other").await?;
    a.lane.hold.store(true, SeqCst);
    let mut direct = spec();
    direct.worker = Some(a.worker.id().to_string());
    let mut run = rig.home.start(direct, GENERATION, scene())?.unwrap();
    wait(|| a.lane.active.load(SeqCst) == 1).await?;
    run.cancel();
    assert!(timeout(WAIT, run.next()).await?.is_err());
    drop(run);
    wait(|| a.lane.stopped.load(SeqCst) == 1).await?;
    assert_eq!(b.lane.calls.load(SeqCst), 0);
    assert_eq!(rig.home.snapshot()["jobs"][0]["home_frames"], 0);
    a.stop().await?;
    b.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disconnect_mid_lease_only_reissues_unfinished_frames() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("a").await?;
    let b = rig.pair("b").await?;
    a.lane.hold.store(true, SeqCst);
    let run = rig.run()?;
    wait(|| a.lane.active.load(SeqCst) > 0).await?;
    a.stop().await?;
    finish(run).await?;
    assert!(rig.home.snapshot()["jobs"][0]["retries"].as_u64().unwrap() >= 1);
    b.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_stops_both_workers_and_fences_publication() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("a").await?;
    let b = rig.pair("b").await?;
    a.lane.hold.store(true, SeqCst);
    b.lane.hold.store(true, SeqCst);
    let mut run = rig.run()?;
    wait(|| a.lane.active.load(SeqCst) > 0 && b.lane.active.load(SeqCst) > 0).await?;
    run.cancel();
    assert!(run.next().await.is_err());
    wait(|| a.lane.stopped.load(SeqCst) == 1 && b.lane.stopped.load(SeqCst) == 1).await?;
    assert_eq!(rig.home.snapshot()["jobs"][0]["verified"], 0);
    drop(run);
    a.stop().await?;
    b.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_priority_interrupts_a_lease_and_returns_credit_only_when_idle() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("a").await?;
    a.lane.hold.store(true, SeqCst);
    let run = rig.run()?;
    wait(|| a.lane.active.load(SeqCst) > 0).await?;
    a.lane.busy.store(true, SeqCst);
    wait(|| rig.home.snapshot()["workers"][1]["reason"] == "local_priority").await?;
    assert_eq!(a.lane.stopped.load(SeqCst), 1);
    finish(run).await?;
    assert_eq!(a.lane.calls.load(SeqCst), 1);
    a.lane.busy.store(false, SeqCst);
    wait(|| rig.home.ready(GENERATION, Device::Cpu)).await?;
    a.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn binding_replay_revocation_and_generation_fences_precede_scene_access() -> Result<()> {
    let rig = Rig::new().await?;
    let (worker, lane, ticket) = rig.prepare("a", CPU).await?;
    let (wrong, _, wrong_ticket) = rig.prepare("b", CPU).await?;
    assert!(wrong.connect(Some(&ticket.encode())).await.is_err());
    assert!(rig.home.revoke(&hex::encode(wrong_ticket.id))?);
    assert!(wrong.connect(Some(&wrong_ticket.encode())).await.is_err());
    let text = ticket.encode();
    let session = worker.connect(Some(&text)).await?;
    let w = worker.clone();
    let task = tokio::spawn(async move { w.serve(session).await });
    wait(|| rig.home.ready(GENERATION, Device::Cpu)).await?;
    assert!(worker.connect(Some(&text)).await.is_err());
    assert!(rig.home.start(spec(), [8; 16], scene())?.is_none());
    assert!(rig.home.revoke(&worker.id().to_string())?);
    assert!(rig.home.start(spec(), GENERATION, scene())?.is_none());
    assert!(worker.connect(None).await.is_err());
    assert_eq!(lane.calls.load(SeqCst), 0);
    assert_eq!(worker.snapshot()["workers"][0]["input_bytes_sent"], 0);
    task.abort();
    worker.shutdown().await?;
    wrong.shutdown().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn incompatible_build_receives_no_offer() -> Result<()> {
    let rig = Rig::new().await?;
    let (worker, lane, ticket) = rig
        .prepare(
            "stale",
            Cohort {
                abi: [2; 32],
                ..CPU
            },
        )
        .await?;
    let session = worker.connect(Some(&ticket.encode())).await?;
    assert!(timeout(WAIT, worker.serve(session)).await?.is_err());
    assert_eq!(rig.home.snapshot()["reason"], "abi_mismatch");
    assert!(!rig.home.ready(GENERATION, Device::Cpu));
    assert_eq!(lane.calls.load(SeqCst), 0);
    assert_eq!(worker.snapshot()["workers"][0]["input_bytes_sent"], 0);
    worker.shutdown().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn corrupt_but_correctly_hashed_png_never_wins() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("a").await?;
    a.lane.corrupt.store(true, SeqCst);
    finish(rig.run()?).await?;
    let snapshot = rig.home.snapshot();
    assert_eq!(snapshot["jobs"][0]["home_frames"], 24, "{snapshot}");
    assert_eq!(snapshot["jobs"][0]["retries"], 1, "{snapshot}");
    a.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stolen_ticket_cannot_authorize_a_different_tls_identity() -> Result<()> {
    use ba_farm::{
        endpoint::ALPN,
        iroh::SecretKey,
        wire::{Message, Reader, Writer},
    };
    let rig = Rig::new().await?;
    let (intended, _, invite) = rig.prepare("intended", CPU).await?;
    // Bypass the well-behaved worker's local binder: present the actual secret
    // to the home over an unrelated, fully authenticated QUIC connection.
    let stranger = LAN.bind(SecretKey::generate()).await?;
    assert!(
        timeout(
            WAIT,
            stranger.connect(rig.server.address()?, b"baku/render/2")
        )
        .await?
        .is_err()
    );
    let conn = stranger.connect(rig.server.address()?, ALPN).await?;
    let received = timeout(WAIT, async {
        let (mut tx, mut rx) = conn.open_bi().await?;
        Writer::new()
            .send(
                &mut tx,
                &Message::Pair {
                    invite_id: invite.id,
                    token: invite.token,
                },
            )
            .await?;
        Reader::new().recv(&mut rx).await
    })
    .await?;
    assert!(received.is_err());
    assert!(timeout(WAIT, conn.accept_uni()).await?.is_err());
    assert!(!rig.home.ready(GENERATION, Device::Cpu));
    stranger.close().await;
    // The wrong ID cannot burn the legitimate worker's ticket either.
    let text = invite.encode();
    let (a, b) = tokio::join!(intended.connect(Some(&text)), intended.connect(Some(&text)));
    assert_ne!(a.is_ok(), b.is_ok(), "one redemption must win");
    drop((a, b));
    intended.shutdown().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn revoke_kills_an_active_attempt_and_fences_the_old_epoch() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("a").await?;
    a.lane.hold.store(true, SeqCst);
    let run = rig.run()?;
    wait(|| a.lane.active.load(SeqCst) == 1).await?;
    assert!(rig.home.revoke(&a.worker.id().to_string())?);
    wait(|| a.lane.stopped.load(SeqCst) == 1)
        .await
        .context("revoke did not stop compute")?;
    wait(|| a.task.is_finished())
        .await
        .context("revoked worker did not close")?;
    assert!(
        a.worker.home().is_none(),
        "revoked connection retained a grant"
    );
    assert!(a.worker.connect(None).await.is_err());
    finish(run).await?;
    let snapshot = rig.home.snapshot();
    assert_eq!(snapshot["jobs"][0]["home_frames"], 24);
    assert_eq!(snapshot["jobs"][0]["retries"], 1);
    a.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resume_reopens_the_store_but_never_reuses_an_attempt() -> Result<()> {
    let rig = Rig::new().await?;
    let a = rig.pair("persistent").await?;
    finish(rig.run()?).await?;
    let id = a.worker.id();
    a.stop().await?;
    wait(|| !rig.home.ready(GENERATION, Device::Cpu)).await?;
    let dir = rig.dir.path();
    let w = Arc::new(
        Worker::bind(
            trust(dir, "persistent", Role::Worker)?,
            LAN,
            dir.join("persistent-cas"),
            CPU,
            Cpu(Default::default()),
        )
        .await?,
    );
    assert_eq!(w.id(), id);
    let session = w.connect(None).await?;
    let peer = w.clone();
    let server = tokio::spawn(async move { peer.serve(session).await });
    wait(|| rig.home.ready(GENERATION, Device::Cpu)).await?;
    finish(rig.run()?).await?;
    assert_eq!(
        rig.home.snapshot()["jobs"][0]["cache_hit_bytes"],
        scene().len() as u64
    );
    server.abort();
    let _ = server.await;
    w.shutdown().await?;
    rig.server.shutdown().await
}

/// Replay a heterogeneous preview without touching a GPU. The physical
/// certification uses the same code with installed Cycles render children.
struct Candidate {
    pressure: AtomicBool,
    reject_optix: bool,
    failure: Option<(usize, Reason)>,
    drift: bool,
    calls: AtomicUsize,
}

struct Gpu(Arc<Candidate>, Device);
impl Renderer for Gpu {
    async fn warmup(&self) -> Result<(), Reason> {
        if self.0.pressure.load(SeqCst) {
            return Err(Reason::LocalPriority);
        }
        if self.1 == Device::Optix && self.0.reject_optix {
            return Err(Reason::Failed);
        }
        Ok(())
    }
    fn busy(&self) -> bool {
        false
    }
    async fn render(
        &self,
        _: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        _: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        assert_eq!(recipe.device, self.1);
        let call = self.0.calls.fetch_add(1, SeqCst);
        if let Some((at, reason)) = self.0.failure
            && at == call
        {
            return Err(reason);
        }
        sleep(Duration::from_millis(8)).await;
        Ok(pixels(if self.0.drift { 240 } else { unit.ordinal }))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn render_failures_reach_job_and_both_lane_snapshots() -> Result<()> {
    // First calibration, then the first production slice after a good calibration.
    for (call, reason, code) in [
        (0, Reason::ReloadMismatch, "scene_digest_mismatch"),
        (2, Reason::Kernels, "cycles_kernel_failed"),
        (1, Reason::Kernels, "cycles_kernel_failed"),
    ] {
        let dir = tempfile::tempdir()?;
        let home = Home::new(
            trust(dir.path(), "host", Role::Home)?,
            dir.path().join("journal"),
            vec![Cohort {
                device: Device::Metal,
                ..CPU
            }],
        )?
        .with_mixed_gpu_profiles(true);
        let server = home.listen(LAN).await?;
        let candidate = Arc::new(Candidate {
            pressure: AtomicBool::new(false),
            reject_optix: false,
            failure: Some((call, reason)),
            drift: false,
            calls: AtomicUsize::new(0),
        });
        let worker = Arc::new(
            Worker::bind(
                trust(dir.path(), "worker", Role::Worker)?,
                LAN,
                dir.path().join("cache"),
                Cohort {
                    device: Device::Optix,
                    profile: [7; 32],
                    ..CPU
                },
                Gpu(candidate.clone(), Device::Optix),
            )
            .await?,
        );
        let invite = home
            .host(worker.id(), GENERATION, server.address()?)?
            .unwrap();
        let session = worker.connect(Some(&invite.encode())).await?;
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(session).await });
        wait(|| home.ready(GENERATION, Device::Metal)).await?;
        let mut run = spec();
        run.recipe.device = Device::Metal;
        let direct = call == 2;
        if direct {
            run.worker = Some(worker.id().to_string());
            run.calibration = ba_protocol::farm::Calibration::Strict;
            assert!(home.start(run.clone(), GENERATION, scene())?.is_none());
            run.calibration = Default::default();
            let mut handle = home.start(run, GENERATION, scene())?.unwrap();
            for _ in 0..call {
                assert!(matches!(
                    timeout(WAIT, handle.next()).await??,
                    Event::Verified { .. }
                ));
            }
            assert!(timeout(WAIT, handle.next()).await?.is_err());
            assert_eq!(handle.refusal().unwrap()["error_code"], code);
        } else {
            finish(home.start(run, GENERATION, scene())?.unwrap()).await?;
        }
        let status = home.snapshot();
        let job = &status["jobs"][0];
        assert_eq!(
            job["calibration"].as_array().unwrap().len(),
            if direct { 0 } else { call }
        );
        assert_eq!(job["home_frames"], if direct { 0 } else { 24 });
        let remote = worker.snapshot();
        for report in [job, &status["workers"][1], &remote["workers"][0]] {
            let refusal = &report["ineligibility"];
            assert_eq!(refusal["reason"], "worker_render_failed");
            assert_eq!(refusal["error_code"], code);
            assert_eq!(refusal["detail"], reason.render_failure().unwrap().1);
        }
        // A successful new offer must clear the previous refusal on both ends.
        let mut next = spec();
        next.recipe.device = Device::Metal;
        wait(|| home.ready(GENERATION, Device::Metal)).await?;
        finish(home.start(next, GENERATION, scene())?.unwrap()).await?;
        assert!(candidate.calls.load(SeqCst) > call + 2);
        assert!(worker.snapshot()["workers"][0]["ineligibility"].is_null());
        assert!(home.snapshot()["workers"][1]["ineligibility"].is_null());
        task.abort();
        let _ = task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn mixed_gpu_needs_a_matching_abi_and_an_accepted_real_frame() -> Result<()> {
    use ba_protocol::farm::Calibration;
    for (device, drift, policy) in [
        (Device::Metal, false, Calibration::Default),
        (Device::Metal, true, Calibration::Default),
        (Device::Metal, false, Calibration::Off),
        (Device::Cuda, false, Calibration::Strict),
        (Device::Hip, false, Calibration::Default),
        (Device::Oneapi, false, Calibration::Default),
    ] {
        let dir = tempfile::tempdir()?;
        let home = Home::new(
            trust(dir.path(), "host", Role::Home)?,
            dir.path().join("journal"),
            // CUDA is also available on home. An OptiX request must still
            // calibrate it as a different backend before distributing frames.
            vec![
                Cohort {
                    device: Device::Optix,
                    ..CPU
                },
                Cohort {
                    device: Device::Cuda,
                    profile: [8; 32],
                    ..CPU
                },
            ],
        )?
        .with_mixed_gpu_profiles(true);
        let server = home.listen(LAN).await?;
        let candidate = Arc::new(Candidate {
            pressure: AtomicBool::new(false),
            failure: None,
            reject_optix: device == Device::Cuda,
            drift,
            calls: AtomicUsize::new(0),
        });
        // Simulate a Windows worker trying OptiX before CUDA. No lease or
        // scene bytes may be delivered on the failed probe.
        let retry = device == Device::Cuda;
        let initial = if retry { Device::Optix } else { device };
        let mut worker = Worker::bind(
            trust(dir.path(), "worker", Role::Worker)?,
            LAN,
            dir.path().join("cache"),
            Cohort {
                device: initial,
                profile: [7; 32],
                ..CPU
            },
            Gpu(candidate.clone(), initial),
        )
        .await?
        .with_probe_retry(retry);
        let invite = home
            .host(worker.id(), GENERATION, server.address()?)?
            .unwrap();
        let mut session = worker.connect(Some(&invite.encode())).await?;
        if retry {
            timeout(Duration::from_secs(5), worker.serve(session)).await??;
            assert!(worker.probe_failed());
            assert_eq!(worker.snapshot()["workers"][0]["input_bytes_sent"], 0);
            assert!(!home.ready(GENERATION, Device::Optix));
            worker.retry_probe(
                Cohort {
                    device,
                    profile: [8; 32],
                    ..CPU
                },
                false,
                |gpu| gpu.1 = device,
            )?;
            session = worker.connect(None).await?;
        }
        let worker = Arc::new(worker);
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(session).await });
        wait(|| home.ready(GENERATION, Device::Optix)).await?;
        assert_eq!(home.snapshot()["workers"][1]["cycles"], device.backend());
        assert!(!home.ready(GENERATION, Device::Cpu));
        let mut run = spec();
        run.recipe.device = Device::Optix;
        run.calibration = policy;
        finish(home.start(run, GENERATION, scene())?.unwrap()).await?;
        let status = home.snapshot();
        let job = &status["jobs"][0];
        if policy == Calibration::Off {
            assert_eq!(job["calibration"], serde_json::json!([]));
            assert_eq!(
                candidate.calls.load(SeqCst) as u64,
                24 - job["home_frames"].as_u64().unwrap()
            );
        } else {
            let m = &job["calibration"][0];
            assert_eq!(m["worker"], worker.id().to_string());
            assert_eq!(m["reference_device"], "OPTIX");
            assert_eq!(m["device"], device.backend());
            assert_eq!(m["accepted"], !drift, "{job}");
            assert_eq!(m["p99_99"], m["max"]);
            assert_eq!(m["outliers_gt32"].as_u64().unwrap() > 0, drift);
        }
        assert_eq!(job["verified"], 24, "probe counted as public frame");
        assert_eq!(job["provenance"].as_array().unwrap().len(), 24);
        if drift {
            assert_eq!(candidate.calls.load(SeqCst), 1);
            assert_eq!(job["home_frames"], 24);
        } else {
            assert!(candidate.calls.load(SeqCst) > 1);
            assert!(job["home_frames"].as_u64().unwrap() < 24);
            assert!(
                job["provenance"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|f| f["cycles"] == device.backend())
            );
        }
        task.abort();
        let _ = task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn cross_platform_cpu_profiles_are_opt_in_and_never_change_compute_class() -> Result<()> {
    for mixed in [false, true] {
        let dir = tempfile::tempdir()?;
        let home = Home::new(
            trust(dir.path(), "host", Role::Home)?,
            dir.path().join("journal"),
            vec![CPU],
        )?
        .with_mixed_profiles(mixed);
        let server = home.listen(LAN).await?;
        let worker = Arc::new(
            Worker::bind(
                trust(dir.path(), "worker", Role::Worker)?,
                LAN,
                dir.path().join("cache"),
                Cohort {
                    profile: [19; 32],
                    ..CPU
                },
                Cpu(Default::default()),
            )
            .await?,
        );
        let ticket = home
            .host(worker.id(), GENERATION, server.address()?)?
            .unwrap();
        let session = worker.connect(Some(&ticket.encode())).await?;
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(session).await });
        if mixed {
            wait(|| home.ready(GENERATION, Device::Cpu)).await?;
            assert!(!home.ready(GENERATION, Device::Optix));
            finish(home.start(spec(), GENERATION, scene())?.unwrap()).await?;
            let snapshot = home.snapshot();
            assert_eq!(snapshot["jobs"][0]["calibration"][0]["accepted"], true);
            assert!(snapshot["jobs"][0]["home_frames"].as_u64().unwrap() < 24);
        } else {
            wait(|| home.snapshot()["reason"] == "abi_mismatch").await?;
            assert!(!home.ready(GENERATION, Device::Cpu));
            assert_eq!(worker.snapshot()["workers"][0]["input_bytes_sent"], 0);
        }
        task.abort();
        let _ = task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
    }
    Ok(())
}

/// Optional full-size transport proof. The fast manifest test exercises the
/// same byte and leaf boundaries in CI without writing production-sized files.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "streams 601 MiB of unique leaves via real QUIC and iroh-blobs"]
async fn large_scene_streams_to_a_verified_worker_spool() -> Result<()> {
    use std::io::Read;
    let rig = Rig::new().await?;
    let client = rig.pair("large").await?;
    let len = (601u64 << 20) + 7;
    // Unique leaf prefixes force a cold transfer of every byte.
    struct Source(u64);
    impl Read for Source {
        fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
            let pos = self.0;
            dst.fill(0);
            if pos == 0 {
                dst[..7].copy_from_slice(b"BLENDER");
            }
            if dst.len() >= 16 {
                dst[8..16].copy_from_slice(&pos.to_le_bytes());
            }
            self.0 += dst.len() as u64;
            Ok(dst.len())
        }
    }
    let run = rig
        .home
        .start_stream(spec(), GENERATION, len, Source(0))?
        .unwrap();
    timeout(Duration::from_secs(180), async {
        while client.lane.calls.load(SeqCst) == 0 {
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await?;
    let job = &rig.home.snapshot()["jobs"][0];
    assert!(job["input_bytes_sent"].as_u64().unwrap() >= len, "{job}");
    assert_eq!(job["cache_hit_bytes"], 0);
    drop(run);
    client.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn upgrade_drains_exactly_one_live_lease_and_fences_new_runs() -> Result<()> {
    let rig = Rig::new().await?;
    let client = rig.pair("old").await?;
    client.lane.hold.store(true, SeqCst);
    let run = rig.run()?;
    wait(|| client.lane.active.load(SeqCst) == 1).await?;
    let units = client.worker.snapshot()["workers"][0]["leased"]
        .as_array()
        .unwrap()
        .len();
    assert!(units > 0);
    rig.upgrading.store(true, SeqCst);
    assert!(!rig.home.upgrade_ready());
    assert!(!client.worker.upgrade_ready());
    assert!(rig.home.start(spec(), GENERATION, scene())?.is_none());
    client.lane.hold.store(false, SeqCst);
    finish(run).await?;
    wait(|| client.task.is_finished()).await?;
    assert!(rig.home.upgrade_ready());
    assert!(client.worker.upgrade_ready());
    assert_eq!(client.lane.stopped.load(SeqCst), 0);
    assert_eq!(client.lane.calls.load(SeqCst), units);
    client.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn contended_factory_probe_keeps_gpu_identity_and_resumes_credit() -> Result<()> {
    for device in [Device::Metal, Device::Optix] {
        let dir = tempfile::tempdir()?;
        let cohort = Cohort { device, ..CPU };
        let home = Home::new(
            trust(dir.path(), "home", Role::Home)?,
            dir.path().join("runs"),
            vec![cohort],
        )?;
        let server = home.listen(LAN).await?;
        let lane = Arc::new(Candidate {
            pressure: AtomicBool::new(true),
            failure: None,
            reject_optix: false,
            drift: false,
            calls: AtomicUsize::new(0),
        });
        let worker = Arc::new(
            Worker::bind(
                trust(dir.path(), "peer", Role::Worker)?,
                LAN,
                dir.path().join("cache"),
                cohort,
                Gpu(lane.clone(), device),
            )
            .await?
            .with_probe_retry(true),
        );
        let ticket = home
            .host(worker.id(), GENERATION, server.address()?)?
            .unwrap();
        let session = worker.connect(Some(&ticket.encode())).await?;
        let peer = worker.clone();
        let task = tokio::spawn(async move { peer.serve(session).await });
        wait(|| home.snapshot()["workers"][1]["reason"] == "local_priority").await?;
        for status in [
            &home.snapshot()["workers"][1],
            &worker.snapshot()["workers"][0],
        ] {
            assert_eq!(status["cycles"], device.backend());
            assert_eq!(status["state"], "yielded");
            assert_eq!(status["reason"], "local_priority");
        }
        assert!(!worker.probe_failed());
        assert!(!home.ready(GENERATION, device));
        lane.pressure.store(false, SeqCst);
        wait(|| home.ready(GENERATION, device)).await?;
        assert_eq!(home.snapshot()["workers"][1]["cycles"], device.backend());
        assert!(!worker.probe_failed());
        task.abort();
        let _ = task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn readiness_failure_releases_connection_and_rechecks_same_lane() -> Result<()> {
    let rig = Rig::new().await?;
    let (worker, lane, ticket) = rig.prepare("late", CPU).await?;
    lane.unavailable.store(true, SeqCst);
    let session = worker.connect(Some(&ticket.encode())).await?;
    timeout(Duration::from_secs(5), worker.serve(session)).await??;
    assert!(!worker.probe_failed());
    lane.unavailable.store(false, SeqCst);
    lane.probe_error.store(true, SeqCst);
    let session = worker.connect(None).await?;
    timeout(Duration::from_secs(5), worker.serve(session)).await??;
    assert!(!worker.probe_failed());
    lane.probe_error.store(false, SeqCst);
    let session = worker.connect(None).await?;
    let peer = worker.clone();
    let task = tokio::spawn(async move { peer.serve(session).await });
    wait(|| rig.home.ready(GENERATION, Device::Cpu)).await?;
    Client { worker, lane, task }.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn verified_remote_frame_survives_decoder_slower_than_lease() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let decoding = Arc::new(AtomicBool::new(false));
    let first = decoding.clone();
    let home = Home::new(
        trust(dir.path(), "home", Role::Home)?,
        dir.path().join("runs"),
        vec![CPU],
    )?
    .with_decoder(move |data, size| {
        if !first.swap(true, SeqCst) {
            std::thread::sleep(ba_farm::leases::LEASE_TTL + Duration::from_secs(1));
        }
        ba_farm::png::canonical(data, size)
    });
    let server = home.listen(LAN).await?;
    let rig = Rig {
        home,
        server,
        dir,
        upgrading: Default::default(),
    };
    let peer = rig.pair("slow").await?;
    let run = rig.run()?;
    // No local render submitted yet: the first decode is the worker's.
    wait(|| decoding.load(SeqCst)).await?;
    finish(run).await?;
    let status = rig.home.snapshot();
    assert_eq!(status["jobs"][0]["retries"], 0, "{status}");
    peer.stop().await?;
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn accepted_upload_fences_upgrade_through_fallback() -> Result<()> {
    let rig = Rig::new().await?;
    let upload = rig.home.reserve_upload().unwrap();
    rig.upgrading.store(true, SeqCst);
    assert!(rig.home.reserve_upload().is_none());
    assert!(!rig.home.upgrade_ready());
    assert!(
        timeout(Duration::from_millis(20), rig.home.drain())
            .await
            .is_err()
    );
    assert!(
        rig.home
            .start_stream(spec(), GENERATION, 1, &[0][..])?
            .is_none()
    );
    drop(upload);
    rig.home.drain().await;
    assert!(rig.home.upgrade_ready());
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn runtime_copy_refusal_is_neither_backend_failure_nor_contention() -> Result<()> {
    let rig = Rig::new().await?;
    let (worker, lane, ticket) = rig.prepare("full", CPU).await?;
    lane.disk_full.store(true, SeqCst);
    let session = worker.connect(Some(&ticket.encode())).await?;
    timeout(Duration::from_secs(5), worker.serve(session)).await??;
    assert!(!worker.probe_failed());
    assert_eq!(worker.snapshot()["workers"][0]["reason"], "cache_full");
    assert!(!rig.home.ready(GENERATION, Device::Cpu));
    worker.shutdown().await?;
    rig.server.shutdown().await
}

#[tokio::test]
async fn shutdown_retires_the_lane_after_aborting_the_control_task() -> Result<()> {
    let rig = Rig::new().await?;
    let client = rig.pair("shutdown").await?;
    let lane = client.lane.clone();
    let before = lane.retired.load(SeqCst);
    client.stop().await?;
    assert!(lane.retired.load(SeqCst) > before);
    rig.server.shutdown().await
}

#[derive(Debug)]
struct CorruptPeer(Arc<AtomicUsize>);

impl ba_farm::iroh::protocol::ProtocolHandler for CorruptPeer {
    async fn accept(
        &self,
        conn: ba_farm::iroh::endpoint::Connection,
    ) -> Result<(), ba_farm::iroh::protocol::AcceptError> {
        let (mut tx, mut rx) = conn.accept_bi().await?;
        let _ = rx
            .read_to_end(ba_farm::wire::MAX_GRANT + 256)
            .await
            .unwrap();
        // STATUS_OK, then a correct length with a false Bao parent pair. The
        // requester must discard this leg and reissue only its missing credits
        // to Home.
        tx.write_all(&[0u8]).await.unwrap();
        tx.write_all(&(32u64 << 10).to_le_bytes()).await.unwrap();
        tx.write_all(&[0; 64]).await.unwrap();
        tx.finish().unwrap();
        self.0.fetch_add(1, SeqCst);
        let _ = timeout(WAIT, tx.stopped()).await;
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cold_stripes_conserve_payload_and_single_lane_skips_swarm() -> Result<()> {
    for (n, corrupt) in [(1, false), (4, false), (2, true)] {
        cold_stripes(n, corrupt, false).await?;
    }
    Ok(())
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
#[ignore = "512 MiB over one throttled home uplink; uses ~6 GiB of temporary storage"]
async fn slow_home_six_workers() -> Result<()> {
    cold_stripes(6, false, true).await
}

async fn cold_stripes(n: usize, corrupt: bool, large: bool) -> Result<()> {
    let bad = Arc::new(AtomicUsize::new(0));
    let rig = Rig::new().await?;
    let mut clients = vec![];
    let mut routers = vec![];
    for i in 0..n {
        let (worker, lane, ticket) = rig.prepare(&format!("seed{i}"), CPU).await?;
        let mut router = worker.seed_router();
        if corrupt {
            router = router.accept(b"baku/seed/1", CorruptPeer(bad.clone()));
        }
        routers.push(router.spawn());
        let session = worker.connect(Some(&ticket.encode())).await?;
        let peer = worker.clone();
        let task = tokio::spawn(async move { peer.serve(session).await });
        clients.push(Client { worker, lane, task });
    }
    wait(|| {
        rig.home.snapshot()["workers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["id"] != "home" && p["state"] == "idle")
            .count()
            == n
    })
    .await?;
    let mut data = scene();
    if large {
        #[cfg(feature = "test-hooks")]
        ba_farm::home::testing::throttle(&rig.home, 5 << 20);
        data.resize(512 << 20, 0);
        for (i, leaf) in data.chunks_mut(1 << 20).enumerate() {
            leaf[16..24].copy_from_slice(&(i as u64).to_le_bytes());
        }
    } else {
        for i in 0u8..8 {
            data.extend(std::iter::repeat_n(i, 32 << 10));
        }
    }
    let manifest = ba_farm::manifest::Manifest::from_bytes(&data, spec().recipe)?;
    let descriptors = manifest.encode()?.len() as u64 * n as u64;
    let mut run = rig
        .home
        .start(spec(), GENERATION, data)?
        .context("no peers")?;
    if large {
        // Home already owns ordinal zero. Commit it before waiting on
        // staging, just as the live render actor does, or its lease expires.
        let Event::Render { attempt, unit } = run.next().await? else {
            anyhow::bail!("missing first home frame")
        };
        run.rendered(attempt, unit, pixels(unit.ordinal), 10_000)
            .await?;
    }
    // Give the real workers the whole staging interval without racing
    // a local lane that can otherwise drain this tiny fixture alone.
    let started = tokio::time::Instant::now();
    timeout(
        if large {
            Duration::from_secs(360)
        } else {
            WAIT
        },
        async {
            while clients
                .iter()
                .any(|c| c.worker.snapshot()["workers"][0]["input_bytes_sent"] == 0)
            {
                ensure!(
                    clients.iter().all(|c| !c.task.is_finished()),
                    "worker disconnected"
                );
                sleep(Duration::from_millis(20)).await;
            }
            Ok::<_, anyhow::Error>(())
        },
    )
    .await??;
    if large {
        assert!(started.elapsed() >= Duration::from_secs(100));
    }
    finish(run).await?;
    let job = &rig.home.snapshot()["jobs"][0];
    assert_eq!(job["cache_hit_bytes"], 0);
    if large {
        eprintln!(
            "staged {:?}: home={} peer={} descriptors={descriptors}",
            started.elapsed(),
            job["home_bytes_sent"],
            job["peer_bytes_transferred"]
        );
        assert!(clients.iter().all(|c| !c.task.is_finished()));
    }
    if corrupt {
        assert!(bad.load(SeqCst) > 0);
        assert_eq!(job["peer_bytes_transferred"], 0);
        assert_eq!(
            job["home_bytes_sent"],
            manifest.len * n as u64 + descriptors
        );
    } else {
        assert_eq!(
            job["peer_bytes_transferred"],
            (n as u64 - 1) * manifest.len,
            "{job}"
        );
        assert_eq!(job["home_bytes_sent"], manifest.len + descriptors);
    }
    assert_eq!(job["retries"], 0);
    for client in clients {
        client.stop().await?;
    }
    for router in routers {
        router.shutdown().await?;
    }
    rig.server.shutdown().await?;
    Ok(())
}

#[cfg(feature = "test-hooks")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn async_late_join_pod2_pulls_from_pod1_with_single_home_upload() -> Result<()> {
    for post_stage in [true, false] {
        let rig = Rig::new().await?;
        let mut routers = Vec::new();
        let mut clients = Vec::new();

        let mut data = scene();
        for i in 0u8..32 {
            data.extend(std::iter::repeat_n(
                i.wrapping_mul(7).wrapping_add(3),
                32 << 10,
            ));
        }
        let manifest = ba_farm::manifest::Manifest::from_bytes(&data, spec().recipe)?;
        assert!(manifest.chunks.len() >= 8, "expected multi-chunk manifest");
        let descriptor_len = manifest.encode()?.len() as u64;

        let (w1, lane1, t1) = rig.prepare("async-pod-1", CPU).await?;
        if post_stage {
            lane1.hold.store(true, SeqCst);
        } else {
            w1.hold_next_input();
        }
        routers.push(w1.seed_router().spawn());
        let s1 = w1.connect(Some(&t1.encode())).await?;
        let p1 = w1.clone();
        let task1 = tokio::spawn(async move { p1.serve(s1).await });
        clients.push(Client {
            worker: w1,
            lane: lane1,
            task: task1,
        });
        wait(|| {
            rig.home.snapshot()["workers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p["id"] != "home" && p["state"] == "idle")
        })
        .await?;

        let run = rig
            .home
            .start(spec(), GENERATION, data)?
            .context("start run with pod 1")?;

        if post_stage {
            wait(|| clients[0].lane.active.load(SeqCst) == 1).await?;
            assert_eq!(
                clients[0].worker.snapshot()["workers"][0]["input_bytes_sent"],
                manifest.len + descriptor_len,
                "pod 1 must finish solo staging before pod 2 boots"
            );
        } else {
            wait(|| clients[0].worker.snapshot()["workers"][0]["state"] == "staging").await?;
        }

        let (w2, lane2, t2) = rig.prepare("async-pod-2", CPU).await?;
        routers.push(w2.seed_router().spawn());
        let s2 = w2.connect(Some(&t2.encode())).await?;
        let p2 = w2.clone();
        let task2 = tokio::spawn(async move { p2.serve(s2).await });
        clients.push(Client {
            worker: w2,
            lane: lane2,
            task: task2,
        });

        timeout(WAIT, async {
            while clients[1].worker.snapshot()["workers"][0]["peer_bytes_transferred"]
                .as_u64()
                .unwrap_or(0)
                == 0
            {
                ensure!(
                    clients.iter().all(|c| !c.task.is_finished()),
                    "worker disconnected during late-join P2P stage"
                );
                sleep(Duration::from_millis(20)).await;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;

        clients[0].lane.hold.store(false, SeqCst);
        finish(run).await?;

        let job = &rig.home.snapshot()["jobs"][0];
        let peer_bytes = job["peer_bytes_transferred"].as_u64().unwrap();
        let home_bytes = job["home_bytes_sent"].as_u64().unwrap();
        assert!(peer_bytes > 0, "expected positive P2P peer_bytes: {job}");
        assert_eq!(
            peer_bytes, manifest.len,
            "post_stage={post_stage}: Pod 2 must pull 100% of scene chunks from Pod 1: {job}"
        );
        assert_eq!(
            home_bytes,
            manifest.len + 2 * descriptor_len,
            "post_stage={post_stage}: Home must upload scene payload only 1x instead of 2x: {job}"
        );
        assert_eq!(job["retries"], 0);

        for client in clients {
            client.stop().await?;
        }
        for router in routers {
            router.shutdown().await?;
        }
        rig.server.shutdown().await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live_telemetry_tracks_verified_fanout_and_frame_ownership() -> Result<()> {
    let rig = Rig::new().await?;
    let mut clients = Vec::new();
    let mut routers = Vec::new();
    for i in 0..3 {
        let (worker, lane, ticket) = rig.prepare(&format!("meter{i}"), CPU).await?;
        #[cfg(feature = "test-hooks")]
        if i == 0 {
            worker.hold_next_input();
        }
        routers.push(worker.seed_router().spawn());
        let session = worker.connect(Some(&ticket.encode())).await?;
        let p = worker.clone();
        let task = tokio::spawn(async move { p.serve(session).await });
        clients.push(Client { worker, lane, task });
    }
    wait(|| {
        rig.home
            .telemetry()
            .nodes
            .iter()
            .filter(|n| n.role == "lan" && n.state == "idle")
            .count()
            == 3
    })
    .await?;
    let mut data = scene();
    for i in 0..16u8 {
        data.extend(std::iter::repeat_n(i, 32768));
    }
    let mut spec = spec();
    spec.frames = (1..=100).collect();
    let mut run = rig.home.start(spec, GENERATION, data)?.context("no run")?;
    #[cfg(feature = "test-hooks")]
    {
        wait(|| {
            rig.home
                .telemetry()
                .nodes
                .iter()
                .any(|n| n.congestion == "stalled")
        })
        .await?;
        wait(|| {
            rig.home
                .telemetry()
                .nodes
                .iter()
                .all(|n| n.congestion != "stalled")
        })
        .await?;
    }
    wait(|| clients.iter().all(|c| c.lane.calls.load(SeqCst) > 0)).await?;
    let mut encoder = ba_farm::broker::telemetry::Encoder::default();
    let mut samples = Vec::new();
    let mut kinds = BTreeSet::new();
    let mut owners = BTreeSet::new();
    loop {
        let start = std::time::Instant::now();
        let snapshot = rig.home.telemetry();
        let body = encoder.encode(&snapshot).unwrap();
        samples.push(start.elapsed());
        assert_eq!(snapshot.nodes.len(), 4);
        assert!(body.len() < 65536);
        for e in &snapshot.links {
            if e.bytes_transferred > 0 {
                kinds.insert(e.kind);
            }
            assert_ne!(e.from_id, e.to_id);
            assert!(e.bytes_transferred <= e.bytes_total);
        }
        let job = &snapshot.jobs[0];
        assert_eq!(job.frames.len(), 100);
        assert_eq!(
            job.frames.iter().filter(|f| f.state == 2).count(),
            job.verified as usize
        );
        for f in &*job.frames {
            if f.state == 2 {
                owners.insert(f.owner.unwrap());
            }
        }
        match run.next().await? {
            Event::Render { unit, attempt } => {
                sleep(Duration::from_millis(10)).await;
                run.rendered(attempt, unit, pixels(unit.ordinal), 10)
                    .await?;
            }
            Event::Verified { .. } => {}
            Event::Complete => break,
        }
    }
    drop(run);
    let final_view = rig.home.telemetry();
    assert_eq!(final_view.jobs[0].verified, 100);
    assert!(final_view.jobs[0].p2p_saved_bytes() > 0);
    assert_eq!(owners.len(), 4);
    assert_eq!(
        kinds,
        BTreeSet::from(["scene_upload", "p2p_seed", "frame_download"])
    );
    assert!(final_view.nodes[1..].iter().all(|n| n.cache_used_bytes > 0));
    samples.sort();
    let mean = samples.iter().sum::<Duration>() / samples.len() as u32;
    let p99 = samples[samples.len() * 99 / 100];
    eprintln!(
        "100 frame capture+encode: mean {mean:?} median {:?} p99 {p99:?} max {:?}",
        samples[samples.len() / 2],
        samples.last().unwrap()
    );
    assert!(p99 < Duration::from_millis(5));
    for client in clients {
        client.stop().await?;
    }
    for router in routers {
        router.shutdown().await?;
    }
    rig.server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn legacy_lane_receives_only_legacy_saves() -> Result<()> {
    let rig = Rig::new().await?;
    let client = rig.pair("legacy").await?;
    let mut job = spec();
    job.worker = Some(client.worker.id().to_string());
    job.frames = vec![1];
    assert!(
        rig.home
            .start_bsg1(job.clone(), GENERATION, b"not evaluated", &[], [1; 32])?
            .is_none()
    );
    rig.upgrading.store(true, SeqCst);
    assert!(
        rig.home
            .start_negotiated(
                job.clone(),
                GENERATION,
                &[],
                &[],
                [1; 32],
                || -> Result<Vec<u8>> { panic!("saving while draining") }
            )?
            .is_none()
    );
    rig.upgrading.store(false, SeqCst);
    let mut run = rig
        .home
        .start_negotiated(job, GENERATION, b"unused", &[], [1; 32], || Ok(scene()))?
        .context("legacy lane")?;
    assert!(matches!(
        timeout(WAIT, run.next()).await??,
        Event::Verified { .. }
    ));
    assert!(matches!(timeout(WAIT, run.next()).await??, Event::Complete));
    assert_eq!(client.lane.calls.load(SeqCst), 1);
    client.stop().await?;
    rig.server.shutdown().await
}
