//! Regression & invariant tests for:
//! 1. Multi-pod single-upload P2P swarming + fast zstd wire compression.
//! 2. Mid-upload network hiccup/disconnect resilience + CAS chunk resume.
//! 3. Zero arbitrary wall-clock timeouts on active uploads, P2P syncs, and renders.
//! 4. Generic declarative cloud provider request-body mapping (RunPod v2 + custom shapes).

use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Product, Recipe, Unit,
    broker::{Cohort, Event, Home},
    endpoint::Network,
    home::testing::{throttle, uplink_bytes},
    leases::Owner,
    manifest::Manifest,
    scheduler::{MAX_PROGRESS_TTL, Scheduler},
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::RunSpec;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::time::{sleep, timeout};

const CPU: Cohort = Cohort {
    abi: [11; 32],
    profile: [12; 32],
    device: Device::Cpu,
};
const DOC: [u8; 16] = [19; 16];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn loopback_net() -> Network {
    Network {
        loopback: true,
        ..Default::default()
    }
}

fn spec(frames: Vec<i32>) -> RunSpec {
    RunSpec {
        session: "shot6".into(),
        job: None,
        worker: None,
        calibration: Default::default(),
        frames,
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

/// Build a large multi-chunk compressible `.blend`-like payload where every
/// 32 KiB / 4 MiB slice has a distinct hash (so deduplication cannot hide
/// duplicate Home sends) while still compressing dramatically with zstd.
fn compressible_scene(size: usize) -> Vec<u8> {
    let mut data = vec![0u8; size];
    data[..7].copy_from_slice(b"BLENDER");
    for (block_idx, block) in data.chunks_mut(4096).enumerate() {
        // Unique header per 4 KiB block ensures every manifest leaf is distinct.
        let tag = (block_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let start = if block_idx == 0 { 8 } else { 0 };
        if block.len() >= start + 8 {
            block[start..start + 8].copy_from_slice(&tag.to_le_bytes());
        }
        // Structured repeating mesh/DNA-like pattern for realistic compressibility.
        for (i, b) in block.iter_mut().enumerate().skip(start + 8) {
            *b = ((i & 0x1f) as u8).wrapping_add((block_idx & 0x03) as u8);
        }
    }
    data
}

/// Build an incompressible multi-chunk `.blend`-like payload so throttling
/// keeps an upload deterministically in flight across a simulated disconnect.
fn incompressible_scene(size: usize, salt: u64) -> Vec<u8> {
    let mut data = vec![0u8; size];
    blake3::Hasher::new()
        .update(&salt.to_le_bytes())
        .finalize_xof()
        .fill(&mut data);
    data[..7].copy_from_slice(b"BLENDER");
    data
}

fn tiny_png(w: u32, h: u32, shade: u8) -> Vec<u8> {
    let mut img = image::RgbaImage::new(w, h);
    for p in img.pixels_mut() {
        *p = image::Rgba([shade, shade, shade, 255]);
    }
    let mut out = Vec::new();
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode png");
    out
}

fn scene_proof(data: &[u8], recipe: Recipe) -> Result<Vec<u8>> {
    let manifest = Manifest::from_bytes(data, recipe)?;
    let mut out = blake3::hash(data).as_bytes().to_vec();
    for c in manifest.chunks {
        out.extend(c.blake3);
    }
    Ok(out)
}

struct ProofAndHold {
    dir: PathBuf,
}

impl Renderer for ProofAndHold {
    fn busy(&self) -> bool {
        false
    }
    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        _unit: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let bytes = fs::read(&*scene).map_err(|_| Reason::Failed)?;
        let hashes = scene_proof(&bytes, recipe).map_err(|_| Reason::Failed)?;
        let tmp = self.dir.join("proof.tmp");
        fs::write(&tmp, hashes).map_err(|_| Reason::Failed)?;
        fs::rename(&tmp, self.dir.join("proof")).map_err(|_| Reason::Failed)?;
        stop.cancelled().await;
        Err(Reason::Cancelled)
    }
}

struct FastPngRenderer {
    expected_hash: [u8; 32],
    rendered: Arc<AtomicUsize>,
}

impl Renderer for FastPngRenderer {
    fn busy(&self) -> bool {
        false
    }
    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        _stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let bytes = fs::read(&*scene).map_err(|_| Reason::Failed)?;
        if blake3::hash(&bytes).as_bytes() != &self.expected_hash {
            return Err(Reason::Failed);
        }
        self.rendered.fetch_add(1, Ordering::SeqCst);
        Ok(tiny_png(recipe.width, recipe.height, (unit.frame & 0xff) as u8))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_simultaneous_pods_single_upload_and_zstd_wire_compression() -> Result<()> {
    timeout(Duration::from_secs(60), async {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home = Home::new(
            Trust::fixture(&root.join("home"), Role::Home, ba_farm::random())?,
            root.join("runs"),
            vec![CPU],
        )?
        .with_document_check(|name, doc| name == "shot6" && doc == DOC);
        let server = home.listen(loopback_net()).await?;

        let mut ids = Vec::new();
        let mut tasks = Vec::new();
        let mut routers = Vec::new();
        let mut pod_dirs = Vec::new();
        for i in 0..2 {
            let (id, ticket) = home.invite("shot6", DOC, server.address()?, 600)?;
            ids.push(id);
            let pdir = root.join(format!("pod{i}"));
            fs::create_dir(&pdir)?;
            pod_dirs.push(pdir.clone());
            let worker = Arc::new(
                Worker::bind_with_cache(
                    Trust::fixture(&pdir.join("id"), Role::Worker, ba_farm::random())?,
                    loopback_net(),
                    pdir.join("cache"),
                    CPU,
                    ProofAndHold { dir: pdir },
                    ba_farm::store::Config::default().with_shared_cache_dir(None),
                )
                .await?,
            );
            routers.push(worker.seed_router().spawn());
            tasks.push(tokio::spawn(async move {
                let session = worker.connect(Some(&ticket)).await?;
                worker.serve(session).await
            }));
        }

        while !ids.iter().all(|id| home.invite_state(id) == "idle") {
            sleep(Duration::from_millis(10)).await;
        }

        // Throttle Home uplink to ~4 MiB/s (simulating a ~25-32 Mbit/s home link).
        throttle(&home, 4 << 20);
        let mut run_spec = spec((1..=16).collect());
        run_spec.calibration = ba_protocol::farm::Calibration::Off;
        let data = compressible_scene((24 << 20) + 313);
        let size = data.len() as u64;
        let expected = scene_proof(&data, run_spec.recipe)?;
        let permit = home.permit_with_options("shot6", DOC, &ids, true)?;
        let run = home
            .start_cloud_stream(run_spec, None, &permit, size, data.as_slice())?
            .context("start cloud run")?;

        for (i, pdir) in pod_dirs.iter().enumerate() {
            while !pdir.join("proof").exists() {
                sleep(Duration::from_millis(15)).await;
            }
            ensure!(
                fs::read(pdir.join("proof"))? == expected,
                "pod {i} received corrupt scene"
            );
        }

        let snap = home.snapshot();
        let j = &snap["jobs"][0];
        let tel = home.telemetry();
        let job = &tel.jobs[0];
        let wire = uplink_bytes(&home);
        let multiplier = job.home_bytes_sent as f64 / size as f64;
        eprintln!(
            "single-upload: raw={size} home_logical={} multiplier={multiplier:.4}x wire={wire} ({:.2}%) peer={} fallbacks={}",
            job.home_bytes_sent,
            (wire as f64 / size as f64) * 100.0,
            job.peer_bytes_transferred,
            j["p2p_fallback_reasons"]
        );
        ensure!(
            multiplier <= 1.05,
            "expected home_upload_multiplier <= 1.05x, got {multiplier:.4}x (home={}, raw={size})",
            job.home_bytes_sent
        );
        ensure!(
            job.peer_bytes_transferred > 0 && j["p2p_succeeded"].as_u64().unwrap_or(0) > 0,
            "expected active P2P chunk exchange between pods"
        );
        ensure!(
            j["p2p_fallback_reasons"] == json!({}),
            "unexpected P2P fallback: {}",
            j["p2p_fallback_reasons"]
        );
        ensure!(
            wire < size / 4,
            "expected compressed wire bytes dramatically smaller than raw ({wire} vs {size})"
        );

        drop(run);
        for t in tasks {
            t.abort();
        }
        for r in routers {
            let _ = r.shutdown().await;
        }
        server.shutdown().await
    })
    .await?
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mid_upload_disconnect_survives_grace_and_resumes_from_cas_cache() -> Result<()> {
    timeout(Duration::from_secs(60), async {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home = Home::new(
            Trust::fixture(&root.join("home"), Role::Home, ba_farm::random())?,
            root.join("runs"),
            vec![CPU],
        )?
        .with_document_check(|name, doc| name == "shot6" && doc == DOC);
        let server = home.listen(loopback_net()).await?;

        let (invite_id, ticket) = home.invite("shot6", DOC, server.address()?, 600)?;
        let pdir = root.join("pod0");
        fs::create_dir(&pdir)?;
        let data = incompressible_scene(8 << 20, 42);
        let size = data.len() as u64;
        let expected_hash = *blake3::hash(&data).as_bytes();
        let rendered = Arc::new(AtomicUsize::new(0));

        let worker = Arc::new(
            Worker::bind_with_cache(
                Trust::fixture(&pdir.join("id"), Role::Worker, ba_farm::random())?,
                loopback_net(),
                pdir.join("cache"),
                CPU,
                FastPngRenderer {
                    expected_hash,
                    rendered: rendered.clone(),
                },
                ba_farm::store::Config::default().with_shared_cache_dir(None),
            )
            .await?,
        );
        let router = worker.seed_router().spawn();

        // First connection: start serving, then simulate an abrupt mid-upload drop.
        let w1 = worker.clone();
        let t1 = ticket.clone();
        let session1 = w1.connect(Some(&t1)).await?;
        let serve1 = tokio::spawn(async move { w1.serve(session1).await });

        while home.invite_state(&invite_id) != "idle" {
            sleep(Duration::from_millis(10)).await;
        }

        // Throttle to 2 MiB/s so an 8 MiB upload takes ~4 s, giving us a clean
        // deterministic window to drop the connection mid-upload.
        throttle(&home, 2 << 20);
        let permit = home.permit_with_options("shot6", DOC, std::slice::from_ref(&invite_id), true)?;
        let mut run = home
            .start_cloud_stream(spec(vec![1, 2]), None, &permit, size, data.as_slice())?
            .context("start cloud-only run")?;

        // Wait until at least 1.5 MiB (several verified chunks) have been sent,
        // well before the full 8 MiB finishes.
        while uplink_bytes(&home) < (3 << 19) {
            sleep(Duration::from_millis(20)).await;
        }
        let sent_before_drop = uplink_bytes(&home);
        ensure!(
            sent_before_drop < size,
            "upload finished before simulated hiccup ({sent_before_drop} >= {size})"
        );

        // Simulate abrupt mid-upload network drop (unclean, NOT graceful b"end")
        // followed by a brief outage stall.
        ensure!(worker.drop_link_unclean(), "expected active worker link to drop");
        let _ = timeout(Duration::from_secs(5), serve1).await;
        // Wait for Home to observe the unclean drop and enter the grace window.
        for _ in 0..100 {
            if home.invite_state(&invite_id) == "reconnecting" {
                break;
            }
            sleep(Duration::from_millis(20)).await;
        }
        ensure!(
            home.invite_state(&invite_id) == "reconnecting",
            "expected worker to enter reconnecting grace mid-upload, got {}",
            home.invite_state(&invite_id)
        );
        sleep(Duration::from_millis(300)).await;

        // Reconnect the SAME worker (same identity + durable CAS cache) via
        // `connect(None)` (resuming its paired/cloud session) or fresh connect.
        let w2 = worker.clone();
        let session2 = w2.connect(None).await?;
        let serve2 = tokio::spawn(async move { w2.serve(session2).await });

        // Drive the run to completion — must NOT fail with `cloud workers unavailable`.
        let mut verified = 0u32;
        loop {
            match run.next().await? {
                Event::Verified { done, .. } => verified = done,
                Event::Complete => break,
                Event::Render { .. } => anyhow::bail!("skip_home run must not render locally"),
            }
        }
        ensure!(verified == 2, "expected 2 verified frames, got {verified}");
        ensure!(rendered.load(Ordering::SeqCst) == 2);

        let job = &home.telemetry().jobs[0];
        let total_wire = uplink_bytes(&home);
        eprintln!(
            "mid-upload-resume: size={size} before_drop={sent_before_drop} total_wire={total_wire} cache_hits={}",
            job.cache_hit_bytes
        );
        ensure!(
            job.cache_hit_bytes > 0,
            "expected already-received verified chunks to be reused from CAS cache"
        );
        ensure!(
            total_wire < size + sent_before_drop,
            "expected resume to avoid re-uploading from byte 0 (total_wire={total_wire}, size={size}, before_drop={sent_before_drop})"
        );

        drop(run);
        serve2.abort();
        let _ = router.shutdown().await;
        server.shutdown().await
    })
    .await?
}

#[test]
fn no_arbitrary_wall_clock_timeouts_in_farm_pipeline() -> Result<()> {
    let root = repo_root();
    let forbidden: &[(&str, &[&str])] = &[
        (
            "crates/ba-daemon/src/farm/ipc.rs",
            &["from_secs(620)", "const RENDER:"],
        ),
        ("crates/ba-daemon/src/farm.rs", &["from_secs(620)"]),
        (
            "crates/ba-daemon/src/farm/launcher.rs",
            &["from_secs(600)", "Reason::RenderTimeout"],
        ),
        (
            "crates/ba-daemon/src/farm/linux_pool.rs",
            &["from_secs(600)", "Reason::RenderTimeout"],
        ),
        (
            "crates/ba-daemon/src/farm/metal.rs",
            &["1200 } else { 600", "Reason::RenderTimeout"],
        ),
        ("crates/ba-farm/src/cycles.rs", &["from_secs(600)"]),
        ("crates/ba-farm/src/home.rs", &["timing_ms <= 600_000"]),
        ("crates/ba-farm/src/mesh.rs", &["timing_ms <= 600_000"]),
        (
            "crates/ba-commands/src/handlers/render/farm.rs",
            &["MAX_RETURNED_BYTES"],
        ),
    ];
    for (rel, needles) in forbidden {
        let src = fs::read_to_string(root.join(rel)).with_context(|| format!("read {rel}"))?;
        for needle in *needles {
            ensure!(
                !src.contains(needle),
                "arbitrary wall-clock/size cap `{needle}` crept back into {rel}"
            );
        }
    }

    // Runtime invariant: Scheduler::note_progress keeps an active lease alive
    // well past 3x MAX_PROGRESS_TTL, while a silent lease still expires.
    let t0 = Instant::now();
    let mut sched = Scheduler::new(&[1], 1)?;
    let owner = Owner::new([7; 32], 1);
    let lease = sched.pull(owner, 1, t0).context("pull lease")?;
    let mut now = t0;
    let target = t0 + MAX_PROGRESS_TTL * 3 + Duration::from_secs(30);
    while now < target {
        now += Duration::from_secs(5);
        ensure!(
            sched.note_progress(owner, lease.attempt, now),
            "active lease expired despite continuous progress"
        );
    }
    // Stop reporting progress; only bare renew() cannot exceed MAX_PROGRESS_TTL.
    let stalled_at = now + MAX_PROGRESS_TTL + Duration::from_secs(1);
    ensure!(
        !sched.renew(owner, lease.attempt, stalled_at),
        "silent stalled lease must still expire after MAX_PROGRESS_TTL"
    );
    Ok(())
}

#[test]
fn generic_provider_body_mapper_supports_distinct_schemas_without_special_casing() -> Result<()> {
    let root = repo_root();
    let runpod_src = fs::read_to_string(root.join("crates/ba-cli/src/cloud/providers/runpod.json"))?;
    let shade_src =
        fs::read_to_string(root.join("crates/ba-cli/src/cloud/providers/shadeform.json"))?;

    // 1. RunPod REST v2: nested array-of-objects `mounts.network: [{ volumeId, path }]`.
    let rp_plain = ba_cli::cloud::render_create_body_for_test(&runpod_src, "rtx5090", None, &[])?;
    ensure!(rp_plain.pointer("/mounts").is_none());
    ensure!(rp_plain.pointer("/networkVolumeId").is_none());
    ensure!(rp_plain.pointer("/volumeMountPath").is_none());

    let dcs = vec!["EU-RO-1".to_owned(), "EU-NL-1".to_owned()];
    let rp_vol = ba_cli::cloud::render_create_body_for_test(
        &runpod_src,
        "rtx5090",
        Some(("vol_eu_99", "/runpod-volume")),
        &dcs,
    )?;
    assert_eq!(
        rp_vol.pointer("/mounts"),
        Some(&json!({
            "network": [{
                "volumeId": "vol_eu_99",
                "path": "/runpod-volume"
            }]
        }))
    );
    assert_eq!(rp_vol.pointer("/dataCenterIds"), Some(&json!(dcs)));
    assert_eq!(
        rp_vol.pointer("/env/BAKU_SHARED_CACHE_DIR"),
        Some(&json!("/runpod-volume"))
    );

    // 2. Second distinct provider schema (flat nested object + list-style env).
    let mut flat_cfg: Value = serde_json::from_str(&shade_src)?;
    flat_cfg["adapter"]["create"]["body"]["volume_id"] = json!("/storage/volume_id");
    flat_cfg["adapter"]["create"]["body"]["volume_mount"] = json!("/storage/mount_point");
    let flat_json = serde_json::to_string(&flat_cfg)?;
    let flat_plain = ba_cli::cloud::render_create_body_for_test(&flat_json, "rtx4090", None, &[])?;
    ensure!(flat_plain.pointer("/storage").is_none());
    let flat_vol = ba_cli::cloud::render_create_body_for_test(
        &flat_json,
        "rtx4090",
        Some(("efs-77", "/mnt/baku-cas")),
        &[],
    )?;
    assert_eq!(
        flat_vol.pointer("/storage"),
        Some(&json!({
            "volume_id": "efs-77",
            "mount_point": "/mnt/baku-cas"
        }))
    );

    // 3. Third distinct provider schema (K8s-style arrays-of-objects + conditional volume_constants).
    let mut k8s_cfg: Value = serde_json::from_str(&shade_src)?;
    k8s_cfg["adapter"]["create"]["body"]["volume_id"] = json!("/spec/volumes/0/claimName");
    k8s_cfg["adapter"]["create"]["body"]["volume_mount"] =
        json!("/spec/volumeMounts/0/mountPath");
    k8s_cfg["adapter"]["create"]["body"]["volume_constants"] = json!({
        "/spec/volumes/0/driver": "nfs",
        "/spec/volumeMounts/0/readOnly": false
    });
    let k8s_json = serde_json::to_string(&k8s_cfg)?;
    let k8s_plain = ba_cli::cloud::render_create_body_for_test(&k8s_json, "rtx4090", None, &[])?;
    ensure!(k8s_plain.pointer("/spec").is_none());
    let k8s_vol = ba_cli::cloud::render_create_body_for_test(
        &k8s_json,
        "rtx4090",
        Some(("pvc-12", "/shared/baku-cas")),
        &[],
    )?;
    assert_eq!(
        k8s_vol.pointer("/spec"),
        Some(&json!({
            "volumes": [{ "claimName": "pvc-12", "driver": "nfs" }],
            "volumeMounts": [{ "mountPath": "/shared/baku-cas", "readOnly": false }]
        }))
    );

    // 4. Verify adapter.rs non-test code has zero hardcoded `mounts.network` or `volumeId`.
    let adapter_src = fs::read_to_string(root.join("crates/ba-cli/src/cloud/adapter.rs"))?;
    let prod_src = adapter_src.split("#[cfg(test)]").next().unwrap_or(&adapter_src);
    for needle in ["mounts.network", "volumeId", "networkVolumeId", "volumeMountPath"] {
        ensure!(
            !prod_src.contains(needle),
            "provider-specific `{needle}` leaked into adapter.rs production code"
        );
    }
    Ok(())
}

struct UnblockPairs(Vec<(ba_farm::iroh::EndpointId, ba_farm::iroh::EndpointId)>);

impl UnblockPairs {
    fn block_all(peers: &[ba_farm::iroh::EndpointId]) -> Self {
        let mut pairs = Vec::new();
        for i in 0..peers.len() {
            for j in (i + 1)..peers.len() {
                ba_farm::endpoint::block_direct_link(peers[i], peers[j]);
                pairs.push((peers[i], peers[j]));
            }
        }
        Self(pairs)
    }

    fn unblock_all(&self) {
        for &(a, b) in &self.0 {
            ba_farm::endpoint::unblock_direct_link(a, b);
        }
    }
}

impl Drop for UnblockPairs {
    fn drop(&mut self) {
        self.unblock_all();
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn four_concurrent_pods_shared_cas_single_upload_with_p2p_blocked() -> Result<()> {
    timeout(Duration::from_secs(90), async {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let shared_cas = root.join("shared-cas");
        fs::create_dir(&shared_cas)?;

        let home = Home::new(
            Trust::fixture(&root.join("home"), Role::Home, ba_farm::random())?,
            root.join("runs"),
            vec![CPU],
        )?
        .with_document_check(|name, doc| name == "shot6" && doc == DOC);
        let server = home.listen(loopback_net()).await?;

        let mut ids = Vec::new();
        let mut peer_ids = Vec::new();
        let mut tasks = Vec::new();
        let mut routers = Vec::new();
        let mut pod_dirs = Vec::new();
        for i in 0..4 {
            let (id, ticket) = home.invite("shot6", DOC, server.address()?, 600)?;
            ids.push(id);
            let pdir = root.join(format!("pod{i}"));
            fs::create_dir(&pdir)?;
            pod_dirs.push(pdir.clone());
            let worker = Arc::new(
                Worker::bind_with_cache(
                    Trust::fixture(&pdir.join("id"), Role::Worker, ba_farm::random())?,
                    loopback_net(),
                    pdir.join("cache"),
                    CPU,
                    ProofAndHold { dir: pdir },
                    ba_farm::store::Config::default()
                        .with_shared_cache_dir(Some(shared_cas.clone())),
                )
                .await?,
            );
            peer_ids.push(worker.id());
            routers.push(worker.seed_router().spawn());
            tasks.push(tokio::spawn(async move {
                let session = worker.connect(Some(&ticket)).await?;
                worker.serve(session).await
            }));
        }

        while !ids.iter().all(|id| home.invite_state(id) == "idle") {
            sleep(Duration::from_millis(10)).await;
        }

        // Completely block all pod-to-pod P2P dials while keeping Home<->pod open.
        let _blocked = UnblockPairs::block_all(&peer_ids);

        throttle(&home, 8 << 20);
        let mut run_spec = spec((1..=16).collect());
        run_spec.calibration = ba_protocol::farm::Calibration::Off;
        let data = incompressible_scene((32 << 20) + 511, 0x5A17);
        let size = data.len() as u64;
        let expected = scene_proof(&data, run_spec.recipe)?;
        let permit = home.permit_with_options("shot6", DOC, &ids, true)?;
        let run = home
            .start_cloud_stream(run_spec, None, &permit, size, data.as_slice())?
            .context("start cloud run")?;

        for (i, pdir) in pod_dirs.iter().enumerate() {
            while !pdir.join("proof").exists() {
                sleep(Duration::from_millis(15)).await;
            }
            ensure!(
                fs::read(pdir.join("proof"))? == expected,
                "pod {i} received corrupt scene"
            );
        }

        let snap = home.snapshot();
        let j = &snap["jobs"][0];
        let tel = home.telemetry();
        let job = &tel.jobs[0];
        let multiplier = job.home_bytes_sent as f64 / size as f64;
        eprintln!(
            "shared-cas-4pod: raw={size} home={} mult={multiplier:.4}x hits={} peer={} fallbacks={}",
            job.home_bytes_sent,
            job.cache_hit_bytes,
            job.peer_bytes_transferred,
            j["p2p_fallback_reasons"]
        );
        ensure!(
            multiplier <= 1.05,
            "expected shared-CAS home_upload_multiplier <= 1.05x (not 4x), got {multiplier:.4}x (home={}, raw={size})",
            job.home_bytes_sent
        );
        ensure!(
            job.peer_bytes_transferred == 0,
            "expected P2P to be fully blocked, got peer_bytes={}",
            job.peer_bytes_transferred
        );
        ensure!(
            job.cache_hit_bytes >= size * 2,
            "expected siblings to hit shared CAS, got cache_hit_bytes={} (raw={size})",
            job.cache_hit_bytes
        );

        drop(run);
        for t in tasks {
            t.abort();
        }
        for r in routers {
            let _ = r.shutdown().await;
        }
        server.shutdown().await
    })
    .await?
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn five_concurrent_pods_recover_from_transient_p2p_dial_failures() -> Result<()> {
    timeout(Duration::from_secs(90), async {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home = Home::new(
            Trust::fixture(&root.join("home"), Role::Home, ba_farm::random())?,
            root.join("runs"),
            vec![CPU],
        )?
        .with_document_check(|name, doc| name == "shot6" && doc == DOC);
        let server = home.listen(loopback_net()).await?;

        let mut ids = Vec::new();
        let mut peer_ids = Vec::new();
        let mut tasks = Vec::new();
        let mut routers = Vec::new();
        let mut pod_dirs = Vec::new();
        for i in 0..5 {
            let (id, ticket) = home.invite("shot6", DOC, server.address()?, 600)?;
            ids.push(id);
            let pdir = root.join(format!("pod{i}"));
            fs::create_dir(&pdir)?;
            pod_dirs.push(pdir.clone());
            let worker = Arc::new(
                Worker::bind_with_cache(
                    Trust::fixture(&pdir.join("id"), Role::Worker, ba_farm::random())?,
                    loopback_net(),
                    pdir.join("cache"),
                    CPU,
                    ProofAndHold { dir: pdir },
                    ba_farm::store::Config::default().with_shared_cache_dir(None),
                )
                .await?,
            );
            peer_ids.push(worker.id());
            routers.push(worker.seed_router().spawn());
            tasks.push(tokio::spawn(async move {
                let session = worker.connect(Some(&ticket)).await?;
                worker.serve(session).await
            }));
        }

        while !ids.iter().all(|id| home.invite_state(id) == "idle") {
            sleep(Duration::from_millis(10)).await;
        }

        // Block all 10 pod-to-pod pairs initially so every pod sees transient
        // dial failures across all 4 siblings (previously triggering permanent
        // per-peer quarantine AND the `failed.len() >= 4` global kill switch).
        let blocked = UnblockPairs::block_all(&peer_ids);

        // 40 MiB incompressible at 8 MiB/s -> ~5 s for disjoint primary stripes.
        throttle(&home, 8 << 20);
        let mut run_spec = spec((1..=20).collect());
        run_spec.calibration = ba_protocol::farm::Calibration::Off;
        let data = incompressible_scene((40 << 20) + 257, 0x9E37);
        let size = data.len() as u64;
        let expected = scene_proof(&data, run_spec.recipe)?;
        let permit = home.permit_with_options("shot6", DOC, &ids, true)?;
        let run = home
            .start_cloud_stream(run_spec, None, &permit, size, data.as_slice())?
            .context("start cloud run")?;

        // Keep P2P partitioned long enough for initial dials across all 4
        // siblings to fail and enter cooldown, then lift the partition.
        sleep(Duration::from_millis(1200)).await;
        blocked.unblock_all();

        for (i, pdir) in pod_dirs.iter().enumerate() {
            while !pdir.join("proof").exists() {
                sleep(Duration::from_millis(15)).await;
            }
            ensure!(
                fs::read(pdir.join("proof"))? == expected,
                "pod {i} received corrupt scene"
            );
        }

        let snap = home.snapshot();
        let j = &snap["jobs"][0];
        let tel = home.telemetry();
        let job = &tel.jobs[0];
        let multiplier = job.home_bytes_sent as f64 / size as f64;
        eprintln!(
            "p2p-recover-5pod: raw={size} home={} mult={multiplier:.4}x peer={} succeeded={} fallbacks={}",
            job.home_bytes_sent,
            job.peer_bytes_transferred,
            j["p2p_succeeded"],
            j["p2p_fallback_reasons"]
        );
        ensure!(
            multiplier <= 1.1,
            "expected recovered P2P home_upload_multiplier <= 1.1x (not 5x), got {multiplier:.4}x (home={}, raw={size})",
            job.home_bytes_sent
        );
        ensure!(
            job.peer_bytes_transferred >= size * 3
                && j["p2p_succeeded"].as_u64().unwrap_or(0) > 0,
            "expected real P2P transfer after recovery, got peer={} succeeded={}",
            job.peer_bytes_transferred,
            j["p2p_succeeded"]
        );

        drop(run);
        for t in tasks {
            t.abort();
        }
        for r in routers {
            let _ = r.shutdown().await;
        }
        server.shutdown().await
    })
    .await?
}