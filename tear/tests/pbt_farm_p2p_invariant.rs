//! Cold staging, including disposable identities and loss of a stripe owner.
use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Product, Recipe, Unit,
    broker::{Cohort, Home},
    endpoint::Network,
    health::HealthStatus,
    home::testing::throttle,
    iroh::{EndpointAddr, EndpointId, TransportAddr},
    manifest::Manifest,
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::RunSpec;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
    time::Duration,
};
use tokio::time::{sleep, timeout};

const CPU: Cohort = Cohort {
    abi: [4; 32],
    profile: [5; 32],
    device: Device::Cpu,
};
const DOC: [u8; 16] = [7; 16];
const CHILD: &str = "BA_TEAR_P2P_POD";
fn spec() -> RunSpec {
    RunSpec {
        session: "shot".into(),
        job: None,
        worker: None,
        calibration: Default::default(),
        frames: (1..=96).collect(),
        chunk_size: 1,
        recipe: Recipe {
            product: Product::Sequence,
            device: Device::Cpu,
            width: 8,
            height: 8,
            percentage: 100,
            samples: 1,
        },
        extensions: Default::default(),
    }
}

fn scene(size: usize, salt: u64) -> Vec<u8> {
    let mut data = vec![0; size];
    blake3::Hasher::new()
        .update(&salt.to_le_bytes())
        .finalize_xof()
        .fill(&mut data);
    data[..7].copy_from_slice(b"BLENDER");
    data
}

// The boundary under test ends at the private spool, before rendering.
// Read every byte handed off by the real worker. No frames are synthesized.
struct Digest(PathBuf);
fn proof(data: &[u8], recipe: Recipe) -> Result<Vec<u8>> {
    let manifest = Manifest::from_bytes(data, recipe)?;
    let mut result = blake3::hash(data).as_bytes().to_vec();
    for chunk in manifest.chunks {
        result.extend(chunk.blake3);
    }
    Ok(result)
}
impl Renderer for Digest {
    fn busy(&self) -> bool {
        false
    }
    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        _: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let bytes = fs::read(&*scene).map_err(|_| Reason::Failed)?;
        let hashes = proof(&bytes, recipe).map_err(|_| Reason::Failed)?;
        fs::write(self.0.join("pending"), hashes).map_err(|_| Reason::Failed)?;
        fs::rename(self.0.join("pending"), self.0.join("proof")).map_err(|_| Reason::Failed)?;
        stop.cancelled().await;
        Err(Reason::Cancelled)
    }
}
fn network() -> Network {
    if let Ok(port) = std::env::var("BAKU_TEAR_RELAY_PORT") {
        ba_farm::endpoint::relay_only(port.parse().expect("relay port"));
        return Network {
            relay: true,
            ..Default::default()
        };
    }
    Network {
        loopback: true,
        ..Default::default()
    }
}
async fn pod(root: &Path) -> Result<()> {
    let mut ticket = String::new();
    std::io::stdin().read_line(&mut ticket)?;
    let mut worker = Worker::bind_with_cache(
        Trust::fixture(&root.join("identity"), Role::Worker, ba_farm::random())?,
        network(),
        root.join("cache"),
        CPU,
        Digest(root.into()),
        ba_farm::store::Config::default().with_shared_cache_dir(None),
    )
    .await?;
    fs::write(root.join("id"), worker.id().to_string())?;
    // No usable direct hint: the private NIC is unreachable and relay
    // dialing is disabled by policy. Only Home observes the mapped socket.
    if network().loopback {
        worker.advertise_routes(EndpointAddr::from_parts(
            worker.id(),
            [
                TransportAddr::Ip("10.0.0.1:49000".parse()?),
                TransportAddr::Relay("https://relay.invalid/".parse()?),
            ],
        ));
    }
    let _router = worker.seed_router().spawn();
    let session = worker.connect(Some(ticket.trim())).await?;
    ensure!(!worker.is_paired(), "disposable worker became permanent");
    worker.serve(session).await
}

struct Pod(Child);
impl Drop for Pod {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
async fn live(kill: bool) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let home = Home::new(
        Trust::fixture(&root.join("home"), Role::Home, ba_farm::random())?,
        root.join("runs"),
        vec![CPU],
    )?
    .with_document_check(|name, doc| name == "shot" && doc == DOC);
    let server = home.listen(network()).await?;
    let mut ids = Vec::new();
    let mut pods = Vec::new();
    let path = |i: usize| root.join(format!("pod{i}"));
    for i in 0..3 {
        let (id, invite) = home.invite("shot", DOC, server.address()?, 300)?;
        ids.push(id);
        fs::create_dir(path(i))?;
        let mut child = Pod(Command::new(std::env::current_exe()?)
            .args(["--exact", "p_fp_3", "--nocapture"])
            .env(CHILD, path(i))
            .stdin(Stdio::piped())
            .spawn()?);
        writeln!(child.0.stdin.take().context("pipe")?, "{invite}")?;
        pods.push(child);
    }
    while !ids.iter().all(|id| home.invite_state(id) == "idle") {
        for p in &mut pods {
            ensure!(p.0.try_wait()?.is_none(), "lost pod before Ready");
        }
        sleep(Duration::from_millis(10)).await;
    }
    ensure!(
        home.telemetry()
            .nodes
            .iter()
            .filter(|n| n.role == "cloud")
            .count()
            == 3
    );
    let first: EndpointId = fs::read_to_string(path(0).join("id"))?.parse()?;
    let permit = home.permit("shot", DOC, &ids)?;
    if kill {
        throttle(&home, 12 << 20);
    }
    let data = scene((24 << 20) + 173, ba_farm::random::<1>()[0].into());
    let expected = proof(&data, spec().recipe)?;
    let size = data.len() as u64;
    let run = home
        .start_cloud_stream(spec(), None, &permit, size, data.as_slice())?
        .context("no run")?;
    if kill {
        while !home.telemetry().links.iter().any(|edge| {
            edge.kind == "p2p_seed"
                && edge.path == if network().relay { "relay" } else { "direct" }
                && edge.from_id == *first.as_bytes()
                && edge.bytes_transferred > 0
        }) {
            ensure!(
                home.telemetry().jobs[0].home_bytes_sent < size,
                "no live seed from pod 1"
            );
            sleep(Duration::from_millis(5)).await;
        }
        ensure!(!path(0).join("proof").exists());
        pods[0].0.kill()?;
        pods[0].0.wait()?;
        home.report_cloud_health(&ids[0], HealthStatus::Terminated);
    }
    for (i, p) in pods.iter_mut().enumerate().skip(usize::from(kill)) {
        while !path(i).join("proof").exists() {
            ensure!(p.0.try_wait()?.is_none(), "pod {i} left during staging");
            sleep(Duration::from_millis(10)).await;
        }
        ensure!(
            fs::read(path(i).join("proof"))? == expected,
            "pod {i} corrupt"
        );
    }
    let snapshot = home.snapshot();
    let j = &snapshot["jobs"][0];
    let t = home.telemetry();
    let job = &t.jobs[0];
    eprintln!(
        "P-FP-3 kill={kill} unique={size} home={} peer={} saved={} relay={} attempted={} succeeded={} fallback={}",
        job.home_bytes_sent,
        job.peer_bytes_transferred,
        job.p2p_saved_bytes(),
        job.relay_bytes,
        j["p2p_attempted"],
        j["p2p_succeeded"],
        j["p2p_fallback_reasons"]
    );
    if kill {
        ensure!(j["p2p_attempted"].as_u64() > j["p2p_succeeded"].as_u64());
    } else {
        if network().relay {
            ensure!(job.relay_bytes >= job.home_bytes_sent + job.peer_bytes_transferred);
        }
        ensure!(job.cache_hit_bytes == 0 && job.home_bytes_sent * 4 <= size * 5);
        ensure!(job.peer_bytes_transferred >= size && job.p2p_saved_bytes() >= size);
        ensure!(j["p2p_succeeded"].as_u64().unwrap_or_default() > 0);
        ensure!(j["p2p_fallback_reasons"] == serde_json::json!({}));
    }
    drop(pods);
    drop(run);
    server.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p_fp_3() -> Result<()> {
    if let Some(dir) = std::env::var_os(CHILD) {
        return pod(Path::new(&dir)).await;
    }
    for kill in [false, true] {
        timeout(Duration::from_secs(60), live(kill)).await??;
    }
    Ok(())
}

mod randomized {
    use super::*;
    use ba_farm::home::testing::{Driver, Participant};
    use tear_pbt::prelude::*;

    fn route(id: EndpointId) -> EndpointAddr {
        EndpointAddr::from_parts(id, [TransportAddr::Ip(([127, 0, 0, 1], 4444).into())])
    }

    // The controlled boundary replaces network delivery only. Home authenticates
    // each ticket, selects each offer, signs the roster, charges every read
    // (including descriptors and retries), and checks Prepared accounting.
    async fn trial(n: usize, leaves: usize, seed: u64, fault: bool) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut d = Driver::new(
            Trust::fixture(&root.join("h"), Role::Home, [1; 32])?,
            root.join("runs"),
            CPU,
        )?;
        d.home = d.home.with_document_check(|s, id| s == "shot" && id == DOC);
        let home = &d.home.clone();
        let mut lanes = vec![];
        let mut invites = vec![];
        for i in 0..n {
            let id = ba_farm::iroh::SecretKey::from_bytes(&[10 + i as u8; 32]).public();
            let mut lane = Participant::new(id, CPU);
            let ticket = if seed >> i & 1 == 0 {
                home.host(id, DOC, route(home.id()))?
                    .context("LAN ticket")?
                    .encode()
            } else {
                let (grant, ticket) = home.invite("shot", DOC, route(home.id()), 300)?;
                invites.push(grant);
                ticket
            };
            ensure!(d.connect(&mut lane, Some(&ticket))?);
            d.advertise(lane, route(id))?;
            lanes.push(lane);
        }
        let size = (leaves - 1) * 32768 + 4096 + (seed as usize % 28673);
        let data = scene(size, seed);
        let _run = if invites.is_empty() {
            home.start(spec(), DOC, data.clone())?
        } else {
            let permit = home.permit("shot", DOC, &invites)?;
            home.start_cloud_stream(spec(), Some(DOC), &permit, size as u64, data.as_slice())?
        }
        .context("start")?;
        let offers = lanes
            .iter()
            .map(|&lane| d.offer(lane)?.context("not selected"))
            .collect::<Result<Vec<_>>>()?;
        let mut waves = vec![];
        let mut descriptors = 0u64;
        for offer in &offers {
            let manifest = d.descriptor(offer)?;
            ensure!(manifest.chunks.len() == leaves);
            descriptors += offer.descriptor_len() as u64;
            waves.push(d.wave(offer)?);
        }
        let mut spools = vec![Vec::with_capacity(size); n];
        let mut received = vec![0u64; n];
        let cut = (seed.rotate_left(17) as usize) % leaves;
        let victim = waves[0][cut];
        let stall = seed & 0x100 != 0;
        let mut retries = 0;
        for (i, &assigned) in waves[0].iter().enumerate() {
            ensure!(
                waves.iter().all(|wave| wave[i] == assigned),
                "inconsistent roster"
            );
            let owners = (0..n)
                .filter(|&w| waves[w][i] == lanes[w].id)
                .collect::<Vec<_>>();
            ensure!(owners.len() == 1, "expected one primary");
            let primary = owners[0];
            let lost = fault && i >= cut;
            let bytes = if lost && lanes[primary].id == victim && i != cut {
                None
            } else {
                Some(d.leaf(&offers[primary], i)?)
            };
            if fault && i == cut && !stall {
                d.disconnect(lanes[primary]);
                ensure!(d.leaf(&offers[primary], i).is_err());
            }
            for pos in 0..n {
                let w = (pos + (seed as usize % n)) % n;
                if lost && lanes[w].id == victim {
                    continue;
                }
                let bytes = if w == primary {
                    bytes.context("no primary bytes")?
                } else {
                    let blocked = lost && stall && waves[w][i] == victim;
                    let response = if blocked { None } else { bytes };
                    let (b, peer) = d.resolve(&offers[w], i, response, Duration::ZERO).await?;
                    if peer {
                        received[w] += b.len() as u64;
                    } else {
                        retries += 1;
                    }
                    b
                };
                spools[w].extend_from_slice(bytes);
            }
        }
        let expected = blake3::hash(&data);
        for w in 0..n {
            if fault && lanes[w].id == victim {
                continue;
            }
            ensure!(blake3::hash(&spools[w]) == expected && spools[w] == data);
            d.prepared(&offers[w], &spools[w], received[w])?;
        }
        let t = home.telemetry();
        let j = &t.jobs[0];
        if fault {
            ensure!(retries > 0, "fault missed");
        } else {
            ensure!(j.home_bytes_sent == descriptors + size as u64);
            ensure!(j.home_bytes_sent * 4 <= 5 * size as u64);
            ensure!(j.peer_bytes_transferred >= ((n - 1) * size) as u64 && j.p2p_saved_bytes() > 0);
        }
        Ok(())
    }

    fn check(fault: bool) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let report = property(
            r#gen::tuple((
                r#gen::usize_range(2..=8),
                r#gen::usize_range(1..=32),
                r#gen::u64_range(0..=u64::MAX),
            )),
            |_, (n, leaves, seed)| {
                runtime.block_on(async {
                    timeout(Duration::from_secs(10), trial(n, leaves, seed, fault))
                        .await
                        .expect("fan-out deadline")
                        .unwrap();
                });
            },
        )
        .runs(1024)
        .total_generation_timeout_ms(None)
        .property_id(if fault { "P-FP-2" } else { "P-FP-1" })
        .suppress_health_check(HealthCheck::TooSlow)
        .seed(0x464_5000 + u64::from(fault))
        .check();
        assert!(report.runs >= 1024);
        eprintln!("P-FP-{}: {} trials", if fault { 2 } else { 1 }, report.runs);
    }
    #[test]
    fn p_fp_1() {
        check(false)
    }
    #[test]
    fn p_fp_2() {
        check(true)
    }
}
