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

/// P-FP-4: a shared-volume CAS deduplicates identical content across
/// simultaneous workers, rejects partial/corrupt blobs, and cleanly repairs
/// an uploader killed mid-stream without ever exposing a partial blob.
#[cfg(unix)]
mod shared_cas {
    use super::*;
    use ba_farm::{
        manifest::Chunk,
        store::{Config, Store},
    };
    use std::{
        path::{Path, PathBuf},
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        time::{Duration, SystemTime},
    };

    fn payload(seed: u64, len: usize) -> Vec<u8> {
        let mut data = vec![0u8; len];
        let mut h = blake3::Hasher::new();
        h.update(b"shared-cas");
        h.update(&seed.to_le_bytes());
        h.finalize_xof().fill(&mut data);
        data[..7].copy_from_slice(b"BLENDER");
        data
    }

    fn shared_config(root: &Path) -> Config {
        Config::default().with_shared_cache_dir(Some(root.to_path_buf()))
    }

    fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk_files(&path, out);
            } else if path.is_file() {
                out.push(path);
            }
        }
    }

    fn tmp_files(dir: &Path) -> Vec<PathBuf> {
        let mut all = Vec::new();
        walk_files(dir, &mut all);
        all.into_iter()
            .filter(|p| {
                p.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with(".tmp."))
            })
            .collect()
    }

    fn hex_of(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn chunk_file(shared: &Path, chunk: &Chunk) -> PathBuf {
        let hex = hex_of(&chunk.blake3);
        shared.join(&hex[..2]).join(format!("{hex}.chunk"))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 6)]
    async fn concurrent_workers_dedup_and_partial_uploads_never_visible() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shared_dir = dir.path().join("shared-cas");
        fs::create_dir_all(&shared_dir)?;
        let shared = shared_dir.canonicalize()?;

        let common: Vec<(Chunk, Vec<u8>)> = (0..2u64)
            .map(|i| {
                let data = payload(100 + i, 512 * 1024 + i as usize * 137);
                (Chunk::new(&data), data)
            })
            .collect();
        let worker_count = 4usize;
        let unique: Vec<(Chunk, Vec<u8>)> = (0..worker_count)
            .map(|i| {
                let data = payload(200 + i as u64, 64 * 1024 + i * 53);
                (Chunk::new(&data), data)
            })
            .collect();

        let mut workers = Vec::new();
        for i in 0..worker_count {
            let store = Store::open_with(
                &dir.path().join(format!("worker-{i}")),
                shared_config(&shared),
            )
            .await?;
            workers.push(Arc::new(store));
        }

        let barrier = Arc::new(tokio::sync::Barrier::new(worker_count));
        let done = Arc::new(AtomicBool::new(false));
        let reader_bad = Arc::new(AtomicBool::new(false));
        let mut reader_stores = Vec::new();
        for i in 0..2 {
            reader_stores.push(Arc::new(
                Store::open_with(
                    &dir.path().join(format!("reader-{i}")),
                    shared_config(&shared),
                )
                .await?,
            ));
        }
        let reader_chunks = common.clone();
        let reader_done = done.clone();
        let reader_bad_flag = reader_bad.clone();
        let readers = reader_stores.clone();
        let reader_task = tokio::spawn(async move {
            let mut turn = 0usize;
            while !reader_done.load(Ordering::SeqCst) {
                let store = &readers[turn % readers.len()];
                for (chunk, expected) in &reader_chunks {
                    match store.get(chunk).await {
                        Ok(Some(bytes)) => {
                            if bytes != *expected {
                                reader_bad_flag.store(true, Ordering::SeqCst);
                            }
                        }
                        Ok(None) => {}
                        Err(_) => reader_bad_flag.store(true, Ordering::SeqCst),
                    }
                }
                turn += 1;
                tokio::task::yield_now().await;
            }
        });

        let mut tasks = Vec::new();
        for (i, store) in workers.iter().cloned().enumerate() {
            let barrier = barrier.clone();
            let common = common.clone();
            let unique = unique[i].clone();
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                for (chunk, data) in common.iter().rev().chain(std::iter::once(&unique)) {
                    store.put(chunk, data).await.expect("concurrent put");
                }
            }));
        }
        for task in tasks {
            task.await?;
        }
        done.store(true, Ordering::SeqCst);
        reader_task.await?;
        ensure!(
            !reader_bad.load(Ordering::SeqCst),
            "a concurrent reader observed partial or corrupt bytes"
        );

        // Every worker deduplicated the local accounting and the shared volume
        // holds exactly one file per distinct content address.
        let distinct: Vec<(Chunk, Vec<u8>)> = common
            .iter()
            .cloned()
            .chain(unique.iter().cloned())
            .collect();
        let distinct_bytes: u64 = distinct.iter().map(|(c, _)| u64::from(c.len)).sum();
        for (i, store) in workers.iter().enumerate() {
            let stats = store.stats().await;
            let local_bytes = common
                .iter()
                .chain(std::iter::once(&unique[i]))
                .map(|(c, _)| u64::from(c.len))
                .sum::<u64>();
            ensure!(
                stats.bytes == local_bytes && stats.chunks == 3,
                "worker {i} accounting was not deduplicated: {stats:?}"
            );
            for (chunk, data) in common.iter().chain(std::iter::once(&unique[i])) {
                ensure!(store.get(chunk).await?.as_deref() == Some(data.as_slice()));
            }
        }
        let mut finals = Vec::new();
        walk_files(&shared, &mut finals);
        ensure!(
            finals.iter().all(|p| p
                .file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with(".chunk"))),
            "unexpected non-chunk files in shared CAS: {finals:?}"
        );
        ensure!(
            finals.len() == distinct.len(),
            "shared CAS stored {} files for {} distinct chunks (duplicate upload)",
            finals.len(),
            distinct.len()
        );
        ensure!(
            tmp_files(&shared).is_empty(),
            "completed concurrent uploads left temporary files"
        );
        for (chunk, data) in &distinct {
            let file = chunk_file(&shared, chunk);
            ensure!(fs::read(&file)? == *data, "shared blob bytes differ");
            chunk.check(data)?;
        }

        let observer =
            Store::open_with(&dir.path().join("observer"), shared_config(&shared)).await?;
        for (chunk, data) in &distinct {
            ensure!(
                observer.get(chunk).await?.as_deref() == Some(data.as_slice()),
                "fresh shared reader missed verified blob"
            );
        }
        ensure!(observer.stats().await.bytes == distinct_bytes);

        // A truncated file left by an aborted non-atomic publisher must never be
        // visible. Concurrent authentic uploads repair it atomically.
        let partial_data = payload(777, 200 * 1024 + 9);
        let partial_chunk = Chunk::new(&partial_data);
        let final_path = chunk_file(&shared, &partial_chunk);
        fs::create_dir_all(final_path.parent().unwrap())?;
        fs::write(&final_path, &partial_data[..partial_data.len() / 2])?;
        let reject_store =
            Store::open_with(&dir.path().join("reject-partial"), shared_config(&shared)).await?;
        ensure!(
            reject_store.get(&partial_chunk).await?.is_none(),
            "truncated shared blob was accepted"
        );
        ensure!(reject_store.stats().await.chunks == 0);

        let orphan_tmp = final_path.parent().unwrap().join(format!(
            ".tmp.{}.{}",
            std::process::id(),
            hex_of(&[9u8; 8])
        ));
        fs::write(&orphan_tmp, &partial_data[..4096])?;

        let repaired_done = Arc::new(AtomicBool::new(false));
        let repaired_bad = Arc::new(AtomicBool::new(false));
        let watcher_store =
            Arc::new(Store::open_with(&dir.path().join("watcher"), shared_config(&shared)).await?);
        let watcher_done = repaired_done.clone();
        let watcher_bad = repaired_bad.clone();
        let watch_chunk = partial_chunk;
        let watch_expected = partial_data.clone();
        let watcher = tokio::spawn(async move {
            while !watcher_done.load(Ordering::SeqCst) {
                match watcher_store.get(&watch_chunk).await {
                    Ok(Some(bytes)) if bytes == watch_expected => {}
                    Ok(None) => {}
                    _ => watcher_bad.store(true, Ordering::SeqCst),
                }
                tokio::task::yield_now().await;
            }
        });
        let repair_barrier = Arc::new(tokio::sync::Barrier::new(worker_count));
        let mut repairs = Vec::new();
        for store in &workers {
            let store = Arc::clone(store);
            let barrier = repair_barrier.clone();
            let chunk = partial_chunk;
            let data = partial_data.clone();
            repairs.push(tokio::spawn(async move {
                barrier.wait().await;
                store.put(&chunk, &data).await.expect("repair put");
            }));
        }
        for task in repairs {
            task.await?;
        }
        repaired_done.store(true, Ordering::SeqCst);
        watcher.await?;
        ensure!(
            !repaired_bad.load(Ordering::SeqCst),
            "a reader observed a partial shared blob during repair"
        );
        ensure!(
            fs::read(&final_path)? == partial_data,
            "concurrent authentic uploads did not atomically repair shared blob"
        );
        let after_repair =
            Store::open_with(&dir.path().join("after-repair"), shared_config(&shared)).await?;
        ensure!(
            after_repair.get(&partial_chunk).await?.as_deref() == Some(partial_data.as_slice())
        );

        // Same-length corruption is rejected and repaired by another upload.
        let mut same_len = fs::read(&final_path)?;
        let mid = same_len.len() / 2;
        same_len[mid] ^= 0x5a;
        fs::write(&final_path, same_len)?;
        let corrupt_reader =
            Store::open_with(&dir.path().join("corrupt-reader"), shared_config(&shared)).await?;
        ensure!(
            corrupt_reader.get(&partial_chunk).await?.is_none(),
            "same-length corrupt shared blob was accepted"
        );
        workers[0].put(&partial_chunk, &partial_data).await?;
        ensure!(fs::read(&final_path)? == partial_data);
        let repaired_reader =
            Store::open_with(&dir.path().join("repaired-reader"), shared_config(&shared)).await?;
        ensure!(
            repaired_reader.get(&partial_chunk).await?.as_deref() == Some(partial_data.as_slice())
        );

        // An orphaned temp file is never a hit and is reclaimed once stale.
        let file = fs::OpenOptions::new().write(true).open(&orphan_tmp)?;
        file.set_modified(SystemTime::now() - Duration::from_secs(3600))?;
        drop(file);
        corrupt_reader.maintain().await?;
        ensure!(
            !orphan_tmp.exists(),
            "stale aborted-upload temp file was not swept"
        );
        ensure!(fs::read(&final_path)? == partial_data);

        for store in workers {
            if let Ok(store) = Arc::try_unwrap(store) {
                store.close().await?;
            }
        }
        observer.close().await?;
        reject_store.close().await?;
        after_repair.close().await?;
        corrupt_reader.close().await?;
        repaired_reader.close().await?;
        Ok(())
    }

    const ABORT_CHILD: &str = "BA_TEAR_CAS_ABORT_CHILD";
    const ABORT_CHUNKS: usize = 24;

    fn abort_chunk(index: usize) -> (Chunk, Vec<u8>) {
        let data = payload(900 + index as u64, 256 * 1024 + index * 97);
        (Chunk::new(&data), data)
    }

    /// A real uploader process is killed after its shared temp file appears.
    /// Its partial temp and any completed chunks are never visible as corrupt
    /// blobs, and authentic uploads recover every content address afterward.
    #[test]
    fn aborted_uploader_never_exposes_partial_blob_and_recovers() -> Result<()> {
        if let Some(root) = std::env::var_os(ABORT_CHILD) {
            let root = PathBuf::from(root);
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            let child_local = root.join("child-local");
            let shared = root.join("shared");
            let store = runtime.block_on(Store::open_with(&child_local, shared_config(&shared)))?;
            for i in 0..ABORT_CHUNKS {
                let (chunk, data) = abort_chunk(i);
                runtime.block_on(store.put(&chunk, &data))?;
            }
            runtime.block_on(store.close())?;
            return Ok(());
        }

        let dir = tempfile::tempdir()?;
        let shared_dir = dir.path().join("shared");
        fs::create_dir_all(&shared_dir)?;
        let shared = shared_dir.canonicalize()?;
        let child_root = dir.path().canonicalize()?;
        let mut child = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "shared_cas::aborted_uploader_never_exposes_partial_blob_and_recovers",
                "--nocapture",
            ])
            .env(ABORT_CHILD, child_root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;

        let started = std::time::Instant::now();
        let saw_tmp = loop {
            if !tmp_files(&shared).is_empty() {
                break true;
            }
            if let Some(status) = child.try_wait()? {
                anyhow::bail!("uploader child exited before a temp appeared: {status}");
            }
            if started.elapsed() > Duration::from_secs(30) {
                break false;
            }
            std::thread::sleep(Duration::from_micros(200));
        };
        if !saw_tmp {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("never observed an in-progress upload temp");
        }
        child.kill()?;
        let status = child.wait()?;
        ensure!(!status.success(), "aborted uploader unexpectedly succeeded");

        let generated: Vec<(Chunk, Vec<u8>)> = (0..ABORT_CHUNKS).map(abort_chunk).collect();
        let mut finals = Vec::new();
        walk_files(&shared, &mut finals);
        let final_files: Vec<_> = finals
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "chunk"))
            .cloned()
            .collect();
        let mut completed = 0usize;
        for file in &final_files {
            let hex_name = file
                .file_stem()
                .and_then(|s| s.to_str())
                .context("chunk filename")?
                .to_owned();
            let bytes = fs::read(file)?;
            let found = generated
                .iter()
                .find(|(chunk, _)| hex_of(&chunk.blake3) == hex_name);
            let Some((chunk, expected)) = found else {
                anyhow::bail!("unexpected completed chunk {hex_name}");
            };
            ensure!(
                bytes == *expected,
                "a partial/corrupt final chunk became visible after abort"
            );
            chunk.check(&bytes)?;
            completed += 1;
        }
        ensure!(
            completed < ABORT_CHUNKS,
            "uploader completed every chunk before being killed"
        );

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let observer_dir = dir.path().join("observer");
        let observer = runtime.block_on(Store::open_with(&observer_dir, shared_config(&shared)))?;
        let mut readable = 0usize;
        for (chunk, data) in &generated {
            if let Some(bytes) = runtime.block_on(observer.get(chunk))? {
                ensure!(
                    bytes == *data,
                    "aborted uploader exposed wrong bytes for a chunk"
                );
                readable += 1;
            }
        }
        ensure!(
            readable == completed,
            "reader saw {readable} blobs but {completed} complete finals existed"
        );

        let tmps = tmp_files(&shared);
        for tmp in &tmps {
            let file = fs::OpenOptions::new().write(true).open(tmp)?;
            file.set_modified(SystemTime::now() - Duration::from_secs(3600))?;
        }
        runtime.block_on(observer.maintain())?;
        ensure!(
            tmp_files(&shared).is_empty(),
            "original aborted-upload temps were not reclaimed"
        );

        let receiver_dir = dir.path().join("receiver");
        let receiver = runtime.block_on(Store::open_with(&receiver_dir, shared_config(&shared)))?;
        for (chunk, data) in &generated {
            runtime.block_on(receiver.put(chunk, data))?;
        }
        let verifier_dir = dir.path().join("verifier");
        let verifier = runtime.block_on(Store::open_with(&verifier_dir, shared_config(&shared)))?;
        for (chunk, data) in &generated {
            ensure!(
                runtime.block_on(verifier.get(chunk))?.as_deref() == Some(data.as_slice()),
                "aborted upload was not recovered completely"
            );
        }
        let mut after = Vec::new();
        walk_files(&shared, &mut after);
        let after_finals = after
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "chunk"))
            .count();
        ensure!(
            after_finals == ABORT_CHUNKS,
            "recovery left {after_finals} final chunks for {ABORT_CHUNKS} contents"
        );
        ensure!(tmp_files(&shared).is_empty());
        for store in [&observer, &receiver, &verifier] {
            runtime.block_on(store.close())?;
        }
        Ok(())
    }
}

/// P-FP-5: an authentic hash-verified cached frame matching the exact proof is
/// reused without rendering, while corrupt, truncated, wrong-hash, wrong-frame
/// or wrong-scene-revision cache entries are strictly rejected and re-rendered.
mod frame_cache {
    use anyhow::{Result, anyhow, ensure};
    use ba_frames::{FrameFormat, Frozen, Manifest, Store, path_for, verify};
    use ba_imaging::{PngChannels, encode_png_rgba8};
    use std::{
        fs,
        path::{Path, PathBuf},
    };
    use tear_pbt::prelude::*;

    #[derive(Clone)]
    struct Plan {
        seed: u64,
        scene: u64,
        renderer: u64,
        size: [u32; 2],
    }

    impl Plan {
        fn proof(&self) -> Frozen {
            Frozen::new(
                self.size,
                &("scene", self.scene),
                &("renderer", self.renderer),
            )
            .expect("proof")
        }
    }

    fn frame_png(plan: &Plan, frame: i32) -> Vec<u8> {
        let (w, h) = (plan.size[0], plan.size[1]);
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"frame-cache");
        hasher.update(&plan.seed.to_le_bytes());
        hasher.update(&plan.scene.to_le_bytes());
        hasher.update(&plan.renderer.to_le_bytes());
        hasher.update(&frame.to_le_bytes());
        hasher.finalize_xof().fill(&mut pixels);
        for px in pixels.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        encode_png_rgba8(w, h, &pixels, PngChannels::Rgba).expect("encode PNG")
    }

    fn write_frames(plan: &Plan, frames: &[i32], stage: &Path) -> Result<()> {
        for &frame in frames {
            fs::write(
                path_for(stage, frame, FrameFormat::Png),
                frame_png(plan, frame),
            )?;
        }
        Ok(())
    }

    fn receipt_path(root: &Path, proof: &Frozen, frame: i32) -> Result<PathBuf> {
        ensure!(proof.is_legacy_png(), "expected legacy PNG receipt");
        Ok(root
            .join("frames")
            .join(format!("{}.json", proof.frame_key(frame)?)))
    }

    fn cold(
        store: &Store,
        proof: &Frozen,
        plan: &Plan,
        frames: &[i32],
        chunk: usize,
    ) -> Result<Manifest> {
        let mut called = Vec::new();
        let (manifest, report) = store.resolve(proof, frames, 1, chunk, None, |run, stage| {
            called.extend_from_slice(run);
            write_frames(plan, run, stage)
        })?;
        ensure!(
            called.as_slice() == frames,
            "cold run rendered wrong frames"
        );
        ensure!(report.requested == frames.len());
        ensure!(report.hit_verified == 0);
        ensure!(report.rendered == frames.len());
        ensure!(report.rejected == 0);
        ensure!(manifest.frames.len() == frames.len());
        for (receipt, &frame) in manifest.frames.iter().zip(frames) {
            ensure!(receipt.frame == frame);
            let bytes = frame_png(plan, frame);
            ensure!(verify(proof, frame, &bytes)? == *receipt);
        }
        Ok(manifest)
    }

    fn assert_warm(
        store: &Store,
        proof: &Frozen,
        frames: &[i32],
        chunk: usize,
        expected: &Manifest,
    ) -> Result<()> {
        let mut renders = 0usize;
        let (manifest, report) = store.resolve(proof, frames, 1, chunk, None, |_, _| {
            renders += 1;
            Err(anyhow!("verified frame cache was not reused"))
        })?;
        ensure!(renders == 0);
        ensure!(report.requested == frames.len());
        ensure!(report.hit_verified == frames.len());
        ensure!(report.rendered == 0 && report.rejected == 0);
        ensure!(manifest.frames == expected.frames);
        Ok(())
    }

    fn warm_with_delivery(
        store: &Store,
        proof: &Frozen,
        plan: &Plan,
        frames: &[i32],
        chunk: usize,
        delivery: (&Path, usize),
        expected: &Manifest,
    ) -> Result<()> {
        let (out, expected_rematerialized) = delivery;
        let mut renders = 0usize;
        let (manifest, report) = store.resolve(proof, frames, 1, chunk, Some(out), |_, _| {
            renders += 1;
            Err(anyhow!("verified delivery was not reused"))
        })?;
        ensure!(renders == 0);
        ensure!(report.hit_verified == frames.len());
        ensure!(report.rendered == 0 && report.rejected == 0);
        ensure!(report.rematerialized == expected_rematerialized);
        ensure!(manifest.frames == expected.frames);
        for &frame in frames {
            ensure!(fs::read(path_for(out, frame, FrameFormat::Png))? == frame_png(plan, frame));
        }
        Ok(())
    }

    fn trial(seed: u64) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let store = Store::new(root);
        let k = 1 + (seed % 4) as usize;
        let first = 1 + ((seed >> 3) % 3) as i32;
        let frames: Vec<i32> = (first..first + k as i32).collect();
        let chunk = 1 + ((seed >> 6) % 3) as usize;
        let sizes = [[4, 4], [8, 6], [16, 12], [24, 20]];
        let size = sizes[((seed >> 9) % sizes.len() as u64) as usize];
        let plan_a = Plan {
            seed,
            scene: 10,
            renderer: 20,
            size,
        };
        let plan_b = Plan {
            seed: seed.wrapping_add(1),
            scene: 11,
            renderer: 20,
            size,
        };
        let proof_a = plan_a.proof();
        let proof_b = plan_b.proof();
        ensure!(proof_a.frame_key(1)? != proof_b.frame_key(1)?);

        // Cold render and exact warm reuse with verified delivery repair.
        let manifest_a = cold(&store, &proof_a, &plan_a, &frames, chunk)?;
        assert_warm(&store, &proof_a, &frames, chunk, &manifest_a)?;
        let out = root.join("delivery");
        warm_with_delivery(
            &store,
            &proof_a,
            &plan_a,
            &frames,
            chunk,
            (&out, frames.len()),
            &manifest_a,
        )?;
        let damaged = path_for(&out, frames[0], FrameFormat::Png);
        let mut bytes = fs::read(&damaged)?;
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&damaged, bytes)?;
        warm_with_delivery(
            &store,
            &proof_a,
            &plan_a,
            &frames,
            chunk,
            (&out, 1),
            &manifest_a,
        )?;

        // A new scene revision never reuses the old frames, even with the same
        // frame numbers, dimensions and renderer identity.
        let manifest_b = cold(&store, &proof_b, &plan_b, &frames, chunk)?;
        for (a, b) in manifest_a.frames.iter().zip(&manifest_b.frames) {
            ensure!(a.key != b.key);
            ensure!(a.blob != b.blob);
            ensure!(a.pixels != b.pixels);
        }
        assert_warm(&store, &proof_b, &frames, chunk, &manifest_b)?;
        assert_warm(&store, &proof_a, &frames, chunk, &manifest_a)?;

        let target_is_b = (seed >> 12) & 1 == 0;
        let (target_plan, target_proof, target_manifest, other_proof, other_manifest) =
            if target_is_b {
                (&plan_b, &proof_b, &manifest_b, &proof_a, &manifest_a)
            } else {
                (&plan_a, &proof_a, &manifest_a, &proof_b, &manifest_b)
            };
        let idx = ((seed >> 13) as usize) % k;
        let faulty_frame = frames[idx];
        let fault = ((seed >> 16) % 6) as u8;
        let blob_path = store.blob(&target_manifest.frames[idx])?;
        let target_receipt = receipt_path(root, target_proof, faulty_frame)?;
        match fault {
            0 => {
                let mut corrupt = fs::read(&blob_path)?;
                let pos = ((seed >> 24) as usize) % corrupt.len();
                corrupt[pos] ^= 0x80;
                fs::write(&blob_path, corrupt)?;
            }
            1 => {
                let mut short = fs::read(&blob_path)?;
                let keep = (short.len() * 2 / 3).max(1);
                short.truncate(keep);
                fs::write(&blob_path, short)?;
            }
            2 => {
                let wrong_plan = Plan {
                    scene: target_plan.scene + 1000,
                    ..target_plan.clone()
                };
                fs::write(&blob_path, frame_png(&wrong_plan, faulty_frame))?;
            }
            3 => {
                let mut receipt: serde_json::Value =
                    serde_json::from_slice(&fs::read(&target_receipt)?)?;
                receipt["blob"] = serde_json::Value::String("00".repeat(32));
                fs::write(&target_receipt, serde_json::to_vec(&receipt)?)?;
            }
            4 => {
                let foreign = receipt_path(root, other_proof, faulty_frame)?;
                fs::copy(foreign, &target_receipt)?;
            }
            _ => {
                if let Some(other_idx) = (0..k).find(|&i| i != idx) {
                    let source = receipt_path(root, target_proof, frames[other_idx])?;
                    fs::copy(source, &target_receipt)?;
                } else {
                    let raw = fs::read(&target_receipt)?;
                    fs::write(&target_receipt, &raw[..raw.len() / 2])?;
                }
            }
        }

        let mut called = Vec::new();
        let (repaired, report) =
            store.resolve(target_proof, &frames, 1, chunk, None, |run, stage| {
                called.extend_from_slice(run);
                write_frames(target_plan, run, stage)
            })?;
        ensure!(report.requested == frames.len());
        ensure!(
            report.rejected == 1,
            "fault {fault} was not strictly rejected (report={report:?})"
        );
        ensure!(report.rendered == 1);
        ensure!(report.hit_verified == frames.len() - 1);
        ensure!(called.as_slice() == [faulty_frame]);
        ensure!(repaired.frames == target_manifest.frames);
        assert_warm(&store, target_proof, &frames, chunk, target_manifest)?;
        assert_warm(&store, other_proof, &frames, chunk, other_manifest)?;
        Ok(())
    }

    #[test]
    fn p_farm_frame_cache_stale_rejection_and_verified_reuse() {
        property(r#gen::u64_range(0..=u64::MAX), |cx, seed| {
            cx.collect(match (seed >> 16) % 6 {
                0 => "corrupt blob",
                1 => "truncated blob",
                2 => "wrong-hash valid PNG",
                3 => "wrong receipt hash",
                4 => "foreign scene revision receipt",
                _ => "wrong frame receipt",
            });
            trial(seed).unwrap();
        })
        .runs(64)
        .seed(0x4652_414d_4505)
        .suppress_health_check(HealthCheck::TooSlow)
        .property_id("P-FP-5")
        .title("stale or corrupt cached frames are rejected and re-rendered while verified frames are reused")
        .check();
    }
}
