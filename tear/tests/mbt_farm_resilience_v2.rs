//! P-FR-1..5: exercise the production broker, pool, cache and QUIC boundary.
#[path = "support/farm_fixture.rs"]
mod farm_fixture;

use anyhow::{Context, Result, ensure};
use ba_farm::{
    broker::{
        Event, RunHandle,
        telemetry::{Costs, Encoder, Pod},
    },
    health::HealthStatus,
    home::testing::Driver,
    leases::LEASE_TTL,
};
use farm_fixture::{COHORT, GENERATION, address, broker, peer, sequence};
use std::{collections::BTreeSet, time::Duration};

fn png(n: u32) -> Vec<u8> {
    ba_imaging::encode_png_rgba8(8, 8, &[n as u8; 256], ba_imaging::PngChannels::Rgba).unwrap()
}

async fn reference(run: &mut RunHandle) -> Result<()> {
    let Event::Render { attempt, unit } = run.next().await? else {
        anyhow::bail!("missing reference")
    };
    run.rendered(attempt, unit, png(unit.ordinal), 1000).await
}

async fn finish(d: &Driver, mut run: RunHandle) -> Result<()> {
    let mut seen = BTreeSet::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match run.next().await? {
                Event::Render { attempt, unit } => {
                    run.rendered(attempt, unit, png(unit.ordinal), 1).await?
                }
                Event::Verified { unit, .. } => {
                    ensure!(seen.insert(unit.frame), "duplicate receipt")
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    ensure!(seen == (1..=8).collect());
    drop(run);
    let s = d.home.telemetry();
    ensure!(s.jobs[0].in_flight == 0 && s.nodes.iter().all(|n| n.leased_frames.is_empty()));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p_fr_1_cloud_termination_never_creates_a_lan_node() -> Result<()> {
    use ba_ui_rpc::binary::farm::Watch;
    let dir = tempfile::tempdir()?;
    let mut d = broker(dir.path());
    d.home = d
        .home
        .with_document_check(|name, id| name == "shot" && id == GENERATION);
    let mut lanes = [peer(0, COHORT), peer(1, COHORT)];
    let mut ids = vec![];
    let mut costs = Costs::default();
    for lane in &mut lanes {
        let (id, ticket) = d
            .home
            .invite("shot", GENERATION, address(d.home.id()), 780)?;
        ensure!(d.connect(lane, Some(&ticket))?);
        costs.pods.insert(
            id.clone(),
            Pod {
                instance_id: id.clone(),
                provider: "mock".into(),
                preset: "studio".into(),
                hourly: 1_390_000,
                ttl: 260,
                retiring: false,
            },
        );
        ids.push(id);
    }
    d.home.update_costs(costs);
    let mut encoder = Encoder::default();
    let mut watch = Watch::default();
    let home = d.home.clone();
    let mut check = |active, retired: bool| -> Result<()> {
        let bytes = encoder.encode(&home.telemetry()).context("wire")?;
        let snapshot = watch.apply(&bytes)?;
        ensure!(
            snapshot.active_pods == active,
            "active pods: {}",
            snapshot.active_pods
        );
        ensure!(home.snapshot()["cloud_summary"]["active_pods"] == active);
        for n in snapshot.nodes.iter().skip(1) {
            ensure!(
                n.role == "cloud" && n.cycles == "CPU" && n.provider == "mock",
                "wrong identity {n:?}"
            );
        }
        if retired {
            ensure!(snapshot.nodes.len() == 1 + active as usize, "ghost");
        } else if active == 1 {
            let i = snapshot
                .nodes
                .iter()
                .position(|n| n.id == lanes[0].id.to_string())
                .context("lost frame owner")?;
            ensure!(snapshot.nodes[i].leased_frames.is_empty());
            ensure!(
                snapshot.jobs[0]
                    .frames
                    .iter()
                    .any(|f| f.state == 2 && usize::from(f.owner) == i)
            );
        }
        Ok(())
    };
    check(2, false)?;
    let permit = d.home.permit("shot", GENERATION, &ids)?;
    let scene = b"BLENDER scene";
    let mut run = d
        .home
        .start_cloud_stream(
            sequence((1..=8).collect()),
            Some(GENERATION),
            &permit,
            scene.len() as u64,
            scene.as_slice(),
        )?
        .context("run")?;
    reference(&mut run).await?;
    let lane = lanes[0];
    let offer = d.offer(lane)?.context("offer")?;
    d.fetch(&offer)?;
    let first = d.take(&offer)?.context("first lease")?;
    let unit = first.units[0];
    d.deliver(&offer, first.attempt, unit, png(unit.ordinal))
        .await?;
    let next = d.take(&offer)?.context("next lease")?;
    ensure!(d.disconnect_unclean(lane));
    check(2, false)?;
    ensure!(
        d.home
            .report_cloud_health(&ids[0], HealthStatus::Terminated)
    );
    check(1, false)?;
    ensure!(
        d.deliver(
            &offer,
            next.attempt,
            next.units[0],
            png(next.units[0].ordinal)
        )
        .await
        .is_err()
    );
    // A newly paired replacement was absent when the job started. Its
    // first contribution must retain its own identity through a later EOF.
    let mut late = peer(2, COHORT);
    let ticket = d
        .home
        .host(late.id, GENERATION, address(d.home.id()))?
        .context("late invite")?;
    ensure!(d.connect(&mut late, Some(&ticket.encode()))?);
    let replacement = d.offer(late)?.context("late offer")?;
    d.fetch(&replacement)?;
    let lease = d.take(&replacement)?.context("replacement lease")?;
    let unit = lease.units[0];
    d.deliver(&replacement, lease.attempt, unit, png(unit.ordinal))
        .await?;
    d.disconnect(late);
    ensure!(
        d.home
            .telemetry()
            .nodes
            .iter()
            .any(|n| n.id == *late.id.as_bytes()
                && n.role == "lan"
                && n.cycles == "CPU"
                && n.verified_frames == 1)
    );
    finish(&d, run).await?;
    check(1, true)?;
    ensure!(d.home.permit("shot", GENERATION, &ids[1..]).is_ok());
    ensure!(d.home.revoke(&ids[1])?);
    check(0, true)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p_fr_5_exact_expiry_and_heartbeat_histories() -> Result<()> {
    let mut rng = 0x6dc9_741b_e5f2_3ae1u64;
    let mut draw = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let epsilon = Duration::from_nanos(1);
    for _ in 0..100 {
        let dir = tempfile::tempdir()?;
        let mut d = broker(dir.path());
        let mut lane = peer(0, COHORT);
        let ticket = d
            .home
            .host(lane.id, GENERATION, address(d.home.id()))?
            .context("invite")?;
        ensure!(d.connect(&mut lane, Some(&ticket.encode()))?);
        let mut run = d
            .home
            .start(sequence((1..=8).collect()), GENERATION, b"BLENDER scene")?
            .context("run")?;
        reference(&mut run).await?;
        let offer = d.offer(lane)?.context("offer")?;
        d.fetch(&offer)?;
        let lease = d.take(&offer)?.context("lease")?;
        let unit = lease.units[0];
        for _ in 0..(1 + draw() % 6) {
            d.advance(Duration::from_millis(draw() % 14_999));
            d.heartbeat(&offer, lease.attempt)?;
            ensure!(d.expire(run.id())?.is_empty());
        }
        assert_eq!(LEASE_TTL, Duration::from_secs(15));
        d.advance(LEASE_TTL - epsilon);
        ensure!(d.expire(run.id())?.is_empty());
        d.advance(epsilon);
        // At detection the transport either times out an ordinary lease
        // or suspends it; the 60s clock starts at disconnect, not last ping.
        if draw() % 4 == 0 {
            assert_eq!(d.expire(run.id())?, [lane.owner]);
            ensure!(d.heartbeat(&offer, lease.attempt).is_err());
        } else {
            ensure!(d.disconnect_unclean(lane));
            assert_eq!(d.home.disconnect_grace(), Duration::from_secs(60));
            let first = Duration::from_millis(draw() % 59_999);
            d.advance(first);
            assert_eq!(d.held(run.id(), lane.owner)?, [unit.ordinal]);
            match draw() % 4 {
                0 => ensure!(d.report_health(lane, HealthStatus::Unhealthy)),
                1 => ensure!(d.connect_warming(&mut lane, None)?),
                _ => {
                    ensure!(d.report_health(lane, HealthStatus::Healthy));
                    d.advance(Duration::from_secs(60) - first - epsilon);
                    ensure!(d.tick_grace().is_empty());
                    assert_eq!(d.held(run.id(), lane.owner)?, [unit.ordinal]);
                    d.advance(epsilon);
                    assert_eq!(d.tick_grace(), [lane.id]);
                    ensure!(d.tick_grace().is_empty());
                }
            }
        }
        ensure!(d.held(run.id(), lane.owner)?.is_empty());
        ensure!(
            d.deliver(&offer, lease.attempt, unit, png(unit.ordinal))
                .await
                .is_err()
        );
        finish(&d, run).await?;
        assert_eq!(d.home.telemetry().jobs[0].retries, 1);
    }
    Ok(())
}
#[path = "../../crates/ba-cli/src/cloud/reuse.rs"]
mod reuse;

#[test]
fn p_fr_2_up_render_delete_render() -> anyhow::Result<()> {
    use ba_supervisor::farm::cloud::{Ledger, Limits, Request};
    use std::collections::BTreeSet;
    let limits = Limits {
        max_instances: 2,
        max_hourly_micro: 4_000_000,
        max_total_micro: 100_000_000,
        idle_shutdown_s: 300,
        max_lifetime_s: 780,
    };
    for seed in 1..=100u64 {
        let mut rng = seed;
        let mut ledger = Ledger::default();
        let mut expected = BTreeSet::new();
        let mut created = 0u32;
        let mut now = 1000;
        for step in 0..40 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            now += 1 + (rng >> 32) % 16;
            // Reaper observes a confirmed DELETE of one peer. The other may
            // still be staging/rewarming after the previous job, even past
            // BOOT_S. Never remove the survivor from the eligible set.
            if step > 0 && (rng >> 32).is_multiple_of(3) {
                let i = rng as usize % ledger.instances.len();
                let tag = ledger.instances[i].tag.clone();
                expected.remove(&ledger.instances[i].invite);
                ledger.release(&tag, now)?;
            }
            let count = if step == 0 || (rng & 1) == 0 { 2 } else { 1 };
            let req = Request {
                session: "film",
                preset: "studio",
                rate_micro: 1_390_000,
                count,
                keep_warm_s: 260,
                now,
                max_usd_micro: None,
            };
            let previous = expected.clone();
            let presets = [req.preset.to_owned()];
            let used = reuse::reusable(
                &ledger.instances,
                req.session,
                &presets,
                count,
                now,
                |row| {
                    let n = u64::from_str_radix(&row.invite, 16)?;
                    let state =
                        ["idle", "busy", "pending", "reconnecting"][((rng >> 16) + n) as usize % 4];
                    Ok::<_, anyhow::Error>(reuse::rank(state).map(|rank| ((), rank)))
                },
            )?;
            let new = count - used.len() as u32;
            assert_eq!(new, count.saturating_sub(previous.len() as u32));
            let plan = ledger.plan(limits, Request { count: new, ..req })?;
            assert_eq!(plan.additional_micro, plan.unit_micro * u64::from(new));
            for (invite, _) in used {
                assert!(previous.contains(&invite));
                ledger
                    .instances
                    .iter_mut()
                    .find(|r| r.invite == invite)
                    .unwrap()
                    .touch(now);
            }
            for _ in 0..new {
                created += 1;
                let invite = format!("{created:032x}");
                ledger.reserve(limits, Request { count: 1, ..req }, &invite)?;
                ledger.instances.last_mut().unwrap().id = Some(format!("pod-{created}"));
                expected.insert(invite);
            }
            assert_eq!(
                ledger
                    .instances
                    .iter()
                    .map(|r| r.invite.clone())
                    .collect::<BTreeSet<_>>(),
                expected
            );
            assert!(ledger.instances.len() <= 2);
        }
    }
    Ok(())
}
#[cfg(unix)]
#[test]
fn p_fr_3_probe_snapshot_survives_sigkill() -> anyhow::Result<()> {
    use ba_daemon::farm::{restore_probe_cache, save_probe};
    use std::{
        fs,
        io::{BufRead, BufReader, Write},
        os::unix::process::ExitStatusExt,
        process::{Command, Stdio},
    };
    const CHILD: &str = "BA_TEAR_FR3_CHILD";
    if let Some(dir) = std::env::var_os(CHILD) {
        let state = std::path::Path::new(&dir);
        for bucket in ["cycles-metal-cache", "cycles-optix-cache"] {
            let scratch = state.join("render-first").join(bucket);
            fs::create_dir_all(scratch.join("kernels/PSO_GENERIC"))?;
            let file = scratch.join("kernels/PSO_GENERIC/probe.bin");
            fs::write(&file, b"factory pipeline")?;
            if bucket == "cycles-metal-cache" {
                fs::create_dir_all(scratch.join("kernels/PSO_SPECIALIZED_SHADE"))?;
                fs::write(
                    scratch.join("kernels/PSO_SPECIALIZED_SHADE/live.bin"),
                    b"partial",
                )?;
            }
            save_probe(state, &scratch, bucket, 1024, b"build-1");
            // Changes after opening the remote scene are never published.
            fs::write(&file, b"private scene")?;
        }
        println!("probe-ready");
        std::io::stdout().flush()?;
        std::io::stdin().read_line(&mut String::new())?;
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let state = dir.path();
    let mut worker = Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            "p_fr_3_probe_snapshot_survives_sigkill",
            "--nocapture",
        ])
        .env(CHILD, state)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let output = BufReader::new(worker.stdout.take().unwrap());
    let ready = output
        .lines()
        .any(|line| line.is_ok_and(|s| s.contains("probe-ready")));
    worker.kill()?;
    assert_eq!(worker.wait()?.signal(), Some(libc::SIGKILL));
    assert!(ready);
    fs::remove_dir_all(state.join("render-first"))?;
    // Exercise a tmpfs child sandbox against disk-backed state when available.
    #[cfg(target_os = "linux")]
    let second = tempfile::tempdir_in("/dev/shm").or_else(|_| tempfile::tempdir())?;
    #[cfg(not(target_os = "linux"))]
    let second = tempfile::tempdir()?;
    for bucket in ["cycles-metal-cache", "cycles-optix-cache"] {
        let scratch = second.path().join(bucket);
        fs::create_dir_all(&scratch)?;
        assert!(!restore_probe_cache(
            state, &scratch, bucket, 1024, b"build-2"
        ));
        assert!(restore_probe_cache(
            state, &scratch, bucket, 1024, b"build-1"
        ));
        assert!(!scratch.join("kernels/PSO_SPECIALIZED_SHADE").exists());
        let file = scratch.join("kernels/PSO_GENERIC/probe.bin");
        assert_eq!(fs::read(&file)?, b"factory pipeline");
        fs::write(&file, b"")?;
        save_probe(state, &scratch, bucket, 1024, b"build-2");
        fs::write(&file, b"corrupt")?;
        std::os::unix::fs::symlink(&file, scratch.join("alias"))?;
        save_probe(state, &scratch, bucket, 1024, b"build-1");
        assert_eq!(
            fs::read(
                state
                    .join(bucket)
                    .join("data/kernels/PSO_GENERIC/probe.bin")
            )?,
            b"factory pipeline"
        );
        fs::remove_file(scratch.join("alias"))?;
        fs::write(&file, b"new generation")?;
        save_probe(state, &scratch, bucket, 1024, b"build-2");
        assert!(!restore_probe_cache(
            state, &scratch, bucket, 1024, b"build-1"
        ));
        assert!(restore_probe_cache(
            state, &scratch, bucket, 1024, b"build-2"
        ));
        assert_eq!(fs::read(&file)?, b"new generation");
    }
    Ok(())
}
mod fanout {
    use anyhow::{Context, Result, ensure};
    use ba_farm::{
        CancellationToken, Device, Product, Recipe, Unit,
        broker::{Cohort, Event, Home},
        endpoint::Network,
        trust::{Role, Trust},
        wire::Reason,
        worker::{Renderer, Worker},
    };
    use ba_protocol::farm::RunSpec;
    use std::{
        collections::BTreeSet,
        sync::Arc,
        time::{Duration, Instant},
    };
    use tokio::sync::{Barrier, Notify};

    fn pixels(unit: Unit) -> Vec<u8> {
        let pixels =
            image::ImageBuffer::from_pixel(16, 16, image::Rgba([unit.ordinal as u8, 1, 2, 255]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        pixels
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        bytes.into_inner()
    }

    // Only the GPU is simulated. Once both lanes have staged, hold the slow
    // lane's first frame until its peer pulls work beyond the first chunk.
    struct Lane {
        slow: bool,
        calls: std::sync::atomic::AtomicUsize,
        staged: Arc<Barrier>,
        release: Arc<Notify>,
    }
    impl Renderer for Lane {
        fn busy(&self) -> bool {
            false
        }
        async fn render(
            &self,
            _: Arc<tempfile::TempPath>,
            _: Recipe,
            unit: Unit,
            _: CancellationToken,
        ) -> Result<Vec<u8>, Reason> {
            let index = self
                .calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if index == 0 {
                self.staged.wait().await;
                if self.slow {
                    self.release.notified().await;
                }
            } else if !self.slow && index == 3 {
                self.release.notify_one();
            }
            Ok(pixels(unit))
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 6)]
    async fn p_fr_4_heavy_scene_two_cloud_lanes_steal_work() -> Result<()> {
        tokio::time::timeout(Duration::from_secs(90), run()).await?
    }

    async fn run() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let net = Network {
            loopback: true,
            relay: false,
            mdns: false,
        };
        let cohort = Cohort {
            abi: [1; 32],
            profile: [2; 32],
            device: Device::Cpu,
        };
        let doc = [7; 16];
        let home = Home::new(
            Trust::open(&root.join("h"), Role::Home)?,
            root.join("runs"),
            vec![cohort],
        )?
        .with_document_check(move |name, id| name == "film" && id == doc);
        let server = home.listen(net).await?;
        let staged = Arc::new(Barrier::new(3));
        let release = Arc::new(Notify::new());
        let mut lanes = vec![];
        let mut ids = vec![];
        for i in 0..2 {
            let (id, ticket) = home.invite("film", doc, server.address()?, 300)?;
            let worker = Arc::new(
                Worker::bind(
                    Trust::open(&root.join(format!("w{i}")), Role::Worker)?,
                    net,
                    root.join(format!("cache{i}")),
                    cohort,
                    Lane {
                        slow: i == 0,
                        calls: Default::default(),
                        staged: staged.clone(),
                        release: release.clone(),
                    },
                )
                .await?,
            );
            let router = worker.seed_router().spawn();
            let session = worker.connect(Some(&ticket)).await?;
            let peer = worker.clone();
            let task = tokio::spawn(async move { peer.serve(session).await });
            ids.push(id);
            lanes.push((worker, router, task));
        }
        while !ids.iter().all(|id| home.invite_state(id) == "idle") {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let permit = home.permit("film", doc, &ids)?;
        let spec = RunSpec {
            session: "film".into(),
            job: None,
            worker: None,
            calibration: Default::default(),
            frames: (1..=24).collect(),
            chunk_size: 2,
            recipe: Recipe {
                product: Product::Sequence,
                device: Device::Cpu,
                width: 16,
                height: 16,
                percentage: 100,
                samples: 1,
            },
            extensions: Default::default(),
        };
        let data = if let Some(scene) = std::env::var_os("BAKU_FR_CLASSROOM") {
            {
                let mut engine = ba_commands::NativeEngine::new().unwrap();
                let dir = tempfile::tempdir().unwrap();
                engine.file_open(scene).unwrap();
                engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
                engine
                    .rna_set_bool("scene.render.use_compositing", false)
                    .unwrap();
                ba_commands::render_export::seal_detailed(&engine, dir.path())
                    .unwrap()
                    .to_vec()
            }
        } else {
            // Classroom-sized, non-repeating leaves and a short final tail.
            let mut data = vec![0u8; 80_669_517];
            for (i, block) in data.chunks_mut(32768).enumerate() {
                block[8..16].copy_from_slice(&(i as u64).to_le_bytes());
            }
            data[..7].copy_from_slice(b"BLENDER");
            data
        };
        let size = data.len() as u64;
        let mut job = home
            .start_cloud_stream(spec, None, &permit, size, data.as_slice())?
            .context("no lanes")?;
        drop(data);
        let start = Instant::now();
        let Event::Render { attempt, unit } = job.next().await? else {
            anyhow::bail!("missing reference")
        };
        job.rendered(attempt, unit, pixels(unit), 1000).await?;
        staged.wait().await;
        let view = home.telemetry();
        let j = &view.jobs[0];
        eprintln!(
            "P-FR-4 scene {size} B, both leased at {:?}, Home {} B, peer {} B",
            start.elapsed(),
            j.home_bytes_sent,
            j.peer_bytes_transferred
        );
        ensure!(j.peer_bytes_transferred > 0 && j.home_bytes_sent < 2 * size);
        // Let the remote schedulers drain the queue; Home remains available for failover.
        while home.telemetry().jobs[0].verified < 24 {
            ensure!(
                lanes.iter().all(|(_, _, task)| !task.is_finished()),
                "lost cloud worker"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let mut seen = BTreeSet::new();
        while let Event::Verified { unit, .. } = job.next().await? {
            ensure!(seen.insert(unit.ordinal));
        }
        ensure!(seen.len() == 24);
        let view = home.telemetry();
        let j = &view.jobs[0];
        ensure!(j.in_flight == 0 && j.retries == 0);
        for (worker, _, _) in &lanes {
            ensure!(
                j.frames
                    .iter()
                    .any(|f| f.owner == Some(*worker.id().as_bytes()))
            );
        }
        drop(job);

        for (worker, router, task) in lanes {
            task.abort();
            let _ = task.await;
            router.shutdown().await?;
            worker.shutdown().await?;
        }
        server.shutdown().await
    }
}

mod resilience_extra {
    use anyhow::{Context, Result, ensure};
    use ba_farm::{
        CancellationToken, Device, Product, Recipe, Unit,
        broker::{Cohort, Event, Home, RawPeer, RunHandle},
        endpoint::Network,
        health::HealthStatus,
        iroh::{EndpointAddr, EndpointId},
        trust::{Role, Trust},
        wire::Reason,
        worker::{Renderer, Worker},
    };
    use ba_protocol::farm::RunSpec;
    use std::{
        collections::{BTreeMap, BTreeSet},
        path::Path,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        time::Duration,
    };
    use tokio::{
        sync::{Barrier, Notify},
        task::JoinHandle,
        time::{sleep, timeout},
    };

    const CPU_COHORT: Cohort = Cohort {
        abi: [4; 32],
        profile: [5; 32],
        device: Device::Cpu,
    };
    const GEN: [u8; 16] = [0x5A; 16];
    const NET: Network = Network {
        relay: false,
        mdns: false,
        loopback: true,
    };

    fn render_png(frame: i32) -> Vec<u8> {
        let shade = frame.rem_euclid(256) as u8;
        let pixels = [shade, 7, 11, 255].repeat(16 * 16);
        ba_imaging::encode_png_rgba8(16, 16, &pixels, ba_imaging::PngChannels::Rgba).unwrap()
    }

    fn check_png(frame: i32, png: &[u8]) -> Result<()> {
        let image = image::load_from_memory(png)?.to_rgba8();
        ensure!(
            image.dimensions() == (16, 16),
            "unexpected png dimensions for frame {frame}: {:?}",
            image.dimensions()
        );
        let shade = frame.rem_euclid(256) as u8;
        ensure!(
            image.pixels().all(|p| p.0 == [shade, 7, 11, 255]),
            "png pixels mismatch for frame {frame}"
        );
        Ok(())
    }

    fn spec(session: &str, worker: Option<&str>, frames: Vec<i32>) -> RunSpec {
        RunSpec {
            worker: worker.map(str::to_owned),
            calibration: Default::default(),
            session: session.into(),
            job: None,
            frames,
            chunk_size: 1,
            recipe: Recipe {
                product: Product::Sequence,
                device: Device::Cpu,
                width: 16,
                height: 16,
                percentage: 100,
                samples: 1,
            },
            extensions: Default::default(),
        }
    }

    #[derive(Clone)]
    struct RenderGate {
        frame: i32,
        started: Arc<AtomicBool>,
        started_notify: Arc<Notify>,
        release: Arc<Notify>,
        consumed: Arc<AtomicBool>,
    }

    impl RenderGate {
        fn new(frame: i32) -> Self {
            Self {
                frame,
                started: Arc::new(AtomicBool::new(false)),
                started_notify: Arc::new(Notify::new()),
                release: Arc::new(Notify::new()),
                consumed: Arc::new(AtomicBool::new(false)),
            }
        }

        async fn wait_started(&self) -> Result<()> {
            timeout(Duration::from_secs(15), async {
                loop {
                    let notified = self.started_notify.notified();
                    if self.started.load(Ordering::SeqCst) {
                        break;
                    }
                    notified.await;
                }
            })
            .await
            .context("gated render did not start")?;
            Ok(())
        }

        fn release(&self) {
            self.release.notify_one();
        }
    }

    #[derive(Clone)]
    struct RecordingRenderer {
        log: Arc<Mutex<Vec<i32>>>,
        busy: Arc<AtomicBool>,
        gate: Arc<Mutex<Option<RenderGate>>>,
        renders: Arc<AtomicUsize>,
    }

    impl RecordingRenderer {
        fn new() -> Self {
            Self {
                log: Arc::new(Mutex::new(Vec::new())),
                busy: Arc::new(AtomicBool::new(false)),
                gate: Arc::new(Mutex::new(None)),
                renders: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn set_gate(&self, gate: RenderGate) {
            *self.gate.lock().unwrap() = Some(gate);
        }

        fn log(&self) -> Vec<i32> {
            self.log.lock().unwrap().clone()
        }

        fn renders(&self) -> usize {
            self.renders.load(Ordering::SeqCst)
        }

        fn set_busy(&self, busy: bool) {
            self.busy.store(busy, Ordering::SeqCst);
        }
    }

    impl Renderer for RecordingRenderer {
        fn busy(&self) -> bool {
            self.busy.load(Ordering::SeqCst)
        }

        async fn render(
            &self,
            _scene: Arc<tempfile::TempPath>,
            _recipe: Recipe,
            unit: Unit,
            stop: CancellationToken,
        ) -> std::result::Result<Vec<u8>, Reason> {
            self.renders.fetch_add(1, Ordering::SeqCst);
            let gate = { self.gate.lock().unwrap().clone() };
            if let Some(gate) = gate
                && gate.frame == unit.frame
                && !gate.consumed.swap(true, Ordering::SeqCst)
            {
                gate.started.store(true, Ordering::SeqCst);
                gate.started_notify.notify_waiters();
                tokio::select! {
                    _ = stop.cancelled() => return Err(Reason::Cancelled),
                    _ = gate.release.notified() => {}
                }
            }
            self.log.lock().unwrap().push(unit.frame);
            Ok(render_png(unit.frame))
        }
    }

    async fn bind_worker<R: Renderer>(
        root: &Path,
        key_name: &str,
        cache_name: &str,
        renderer: R,
    ) -> Result<Arc<Worker<R>>> {
        Ok(Arc::new(
            Worker::bind(
                Trust::open(&root.join(key_name), Role::Worker)?,
                NET,
                root.join(cache_name),
                CPU_COHORT,
                renderer,
            )
            .await?,
        ))
    }

    async fn attach_worker<R: Renderer>(
        root: &Path,
        key_name: &str,
        home: &Home,
        home_addr: EndpointAddr,
        renderer: R,
    ) -> Result<(Arc<Worker<R>>, JoinHandle<()>)> {
        let worker = bind_worker(root, key_name, &format!("{key_name}-cache"), renderer).await?;
        let invite = home
            .host(worker.id(), GEN, home_addr)?
            .context("expected pairing invite")?;
        let session = worker.connect(Some(&invite.encode())).await?;
        let handle = worker.clone();
        let task = tokio::spawn(async move {
            let _ = handle.serve(session).await;
        });
        Ok((worker, task))
    }

    async fn resume_worker<R: Renderer>(worker: &Arc<Worker<R>>) -> Result<JoinHandle<()>> {
        let session = worker.connect(None).await?;
        let handle = worker.clone();
        Ok(tokio::spawn(async move {
            let _ = handle.serve(session).await;
        }))
    }

    async fn wait_until(what: &str, mut check: impl FnMut() -> bool) -> Result<()> {
        timeout(Duration::from_secs(20), async {
            loop {
                if check() {
                    break;
                }
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .with_context(|| format!("timed out waiting for {what}"))?;
        Ok(())
    }

    fn peer_entry(home: &Home, id: EndpointId) -> Option<RawPeer> {
        home.raw_peers()
            .into_iter()
            .find(|p| p.id == *id.as_bytes())
    }

    async fn wait_worker_idle(home: &Home, id: EndpointId) -> Result<()> {
        timeout(Duration::from_secs(20), async {
            loop {
                if peer_entry(home, id).is_some_and(|p| p.state == "idle" && p.reason.is_none()) {
                    break;
                }
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .with_context(|| {
            format!(
                "timed out waiting for worker {id} idle; last peer state: {:?}",
                peer_entry(home, id)
            )
        })?;
        Ok(())
    }

    async fn wait_peer_offline(home: &Home, id: EndpointId) -> Result<()> {
        wait_until("peer offline", || {
            peer_entry(home, id).is_none_or(|p| p.state == "offline")
        })
        .await
    }

    async fn drain_events(run: &mut RunHandle) -> Result<Vec<i32>> {
        let mut frames = Vec::new();
        let mut seen = BTreeSet::new();
        loop {
            match timeout(Duration::from_secs(25), run.next())
                .await
                .context("run stalled waiting for worker events")??
            {
                Event::Render { .. } => anyhow::bail!("unexpected local render request"),
                Event::Verified { unit, png, .. } => {
                    ensure!(
                        seen.insert(unit.frame),
                        "duplicate verified receipt for frame {}",
                        unit.frame
                    );
                    check_png(unit.frame, &png)?;
                    frames.push(unit.frame);
                }
                Event::Complete => break,
            }
        }
        Ok(frames)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pinned_worker_concurrent_fifo_admission_and_independent_progress() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home = Home::new(
            Trust::open(&root.join("fifo-home"), Role::Home)?,
            root.join("fifo-runs"),
            vec![CPU_COHORT],
        )?;
        let server = home.listen(NET).await?;
        let addr = server.address()?;
        let r1 = RecordingRenderer::new();
        let r2 = RecordingRenderer::new();
        let (w1, t1) = attach_worker(root, "fifo-w1", &home, addr.clone(), r1.clone()).await?;
        let (w2, t2) = attach_worker(root, "fifo-w2", &home, addr, r2.clone()).await?;
        let w1_id = w1.id();
        let w2_id = w2.id();
        let w1_str = w1_id.to_string();
        let w2_str = w2_id.to_string();
        wait_worker_idle(&home, w1_id).await?;
        wait_worker_idle(&home, w2_id).await?;

        let gate = RenderGate::new(100);
        r1.set_gate(gate.clone());
        let mut blocker = home
            .start(
                spec("fifo-blocker", Some(&w1_str), vec![100]),
                GEN,
                b"BLENDER-v300".to_vec(),
            )?
            .context("start blocker")?;
        let blocker_task = tokio::spawn(async move {
            let frames = drain_events(&mut blocker).await?;
            Ok::<_, anyhow::Error>(frames)
        });
        gate.wait_started().await?;

        let count = 8usize;
        let waiter_id = |rank: usize| -> [u8; 16] {
            let mut id = [0u8; 16];
            id[0] = 0x21;
            id[1] = rank as u8;
            id
        };
        let barrier = Arc::new(Barrier::new(count));
        let mut enqueue_tasks = Vec::with_capacity(count);
        for rank in 0..count {
            let home = home.clone();
            let wid = w1_str.clone();
            let barrier = barrier.clone();
            let waiter = waiter_id(rank);
            let session = format!("fifo-order-{rank}");
            enqueue_tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                let pos = home
                    .enqueue_waiter_for_session(GEN, &session, &wid, waiter)
                    .context("enqueue waiter")?;
                Ok::<_, anyhow::Error>((rank, waiter, session, pos))
            }));
        }
        let mut by_pos = BTreeMap::new();
        for task in enqueue_tasks {
            let (rank, waiter, session, pos) = task.await??;
            ensure!(
                by_pos.insert(pos, (rank, waiter, session)).is_none(),
                "duplicate FIFO admission position {pos}"
            );
        }
        ensure!(
            by_pos.len() == count && (0..count).all(|p| by_pos.contains_key(&p)),
            "FIFO positions were not contiguous 0..{count}: {:?}",
            by_pos.keys().collect::<Vec<_>>()
        );

        let mut order_tasks = Vec::with_capacity(count);
        for pos in (0..count).rev() {
            let (rank, waiter, session) = by_pos[&pos].clone();
            let home = home.clone();
            let wid = w1_str.clone();
            let poll = if pos == 0 {
                Duration::from_millis(25)
            } else {
                Duration::from_millis(1)
            };
            let initial_delay = if pos == 0 {
                Duration::from_millis(40)
            } else {
                Duration::ZERO
            };
            let frame = 1000 + rank as i32;
            order_tasks.push(tokio::spawn(async move {
                if !initial_delay.is_zero() {
                    sleep(initial_delay).await;
                }
                let run_spec = spec(&session, Some(&wid), vec![frame]);
                let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
                let mut run = loop {
                    ensure!(
                        tokio::time::Instant::now() < deadline,
                        "waiter rank {rank} starved"
                    );
                    home.enqueue_waiter_for_session(GEN, &session, &wid, waiter)
                        .context("refresh waiter")?;
                    if let Some(run) = home.start_as_waiter(
                        run_spec.clone(),
                        GEN,
                        b"BLENDER-v300".to_vec(),
                        Some(waiter),
                    )? {
                        break run;
                    }
                    sleep(poll).await;
                };
                let frames = drain_events(&mut run).await?;
                drop(run);
                home.release_waiter(GEN, &wid, waiter);
                Ok::<_, anyhow::Error>((rank, frames))
            }));
        }

        // Wait until the aggressive pollers have hammered the queue while the
        // active blocker still owns W1.
        sleep(Duration::from_millis(120)).await;
        let mut w2_run = home
            .start(
                spec("independent-w2", Some(&w2_str), vec![200, 201]),
                GEN,
                b"BLENDER-v300".to_vec(),
            )?
            .context("start independent W2 job")?;
        let w2_frames = timeout(Duration::from_secs(10), drain_events(&mut w2_run))
            .await
            .context("independent worker starved behind W1 queue")??;
        ensure!(
            w2_frames == vec![200, 201],
            "independent worker frames: {w2_frames:?}"
        );
        ensure!(
            r2.log() == vec![200, 201],
            "independent renderer log: {:?}",
            r2.log()
        );
        ensure!(
            !blocker_task.is_finished(),
            "blocker finished before its gate was released"
        );
        ensure!(
            r1.log().is_empty(),
            "queued waiters jumped ahead of the active blocker: {:?}",
            r1.log()
        );

        gate.release();
        let blocker_frames = timeout(Duration::from_secs(10), blocker_task)
            .await
            .context("blocker did not finish")???;
        ensure!(
            blocker_frames == vec![100],
            "blocker frames: {blocker_frames:?}"
        );

        let mut admitted = Vec::new();
        for task in order_tasks {
            let (rank, frames) = timeout(Duration::from_secs(30), task)
                .await
                .context("FIFO waiter task stalled")???;
            ensure!(
                frames == vec![1000 + rank as i32],
                "rank {rank} rendered {frames:?}"
            );
            admitted.push(rank);
        }
        ensure!(admitted.len() == count, "not every waiter was admitted");
        let mut expected_log = vec![100];
        expected_log.extend((0..count).map(|pos| 1000 + by_pos[&pos].0 as i32));
        ensure!(
            r1.log() == expected_log,
            "strict per-worker FIFO admission violated: {:?} != {:?}",
            r1.log(),
            expected_log
        );
        ensure!(
            r2.renders() == 2,
            "independent worker rendered {} frames",
            r2.renders()
        );
        wait_worker_idle(&home, w1_id).await?;
        wait_worker_idle(&home, w2_id).await?;

        t1.abort();
        let _ = t1.await;
        t2.abort();
        let _ = t2.await;
        let _ = w1.shutdown().await;
        let _ = w2.shutdown().await;
        server.shutdown().await?;
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn local_priority_preemption_preserves_fifo_and_keepalive_survives_idle() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home = Home::new(
            Trust::open(&root.join("lp-home"), Role::Home)?,
            root.join("lp-runs"),
            vec![CPU_COHORT],
        )?;
        let server = home.listen(NET).await?;
        let renderer = RecordingRenderer::new();
        let (worker, serve_task) =
            attach_worker(root, "lp-w1", &home, server.address()?, renderer.clone()).await?;
        let worker_id = worker.id();
        let worker_str = worker_id.to_string();
        wait_worker_idle(&home, worker_id).await?;

        let prior = [0x51; 16];
        let next = [0x52; 16];
        assert_eq!(
            home.enqueue_waiter_for_session(GEN, "lp-order-1", &worker_str, prior),
            Some(0)
        );
        assert_eq!(
            home.enqueue_waiter_for_session(GEN, "lp-order-2", &worker_str, next),
            Some(1)
        );

        let gate = RenderGate::new(2);
        renderer.set_gate(gate.clone());
        let mut first = home
            .start_as_waiter(
                spec("lp-order-1", Some(&worker_str), vec![1, 2]),
                GEN,
                b"BLENDER-v300".to_vec(),
                Some(prior),
            )?
            .context("head order was not admitted")?;
        let event = timeout(Duration::from_secs(10), first.next())
            .await
            .context("order 1 never verified its first frame")??;
        let Event::Verified { unit, png, .. } = event else {
            anyhow::bail!("expected Verified for order 1 frame 1");
        };
        ensure!(
            unit.frame == 1,
            "unexpected first verified frame {}",
            unit.frame
        );
        check_png(1, &png)?;
        gate.wait_started().await?;
        ensure!(
            renderer.renders() >= 2,
            "order 1 did not enter its second render"
        );

        // Local foreground work preempts the in-flight frame.
        renderer.set_busy(true);
        wait_until("worker yields with local_priority", || {
            peer_entry(&home, worker_id)
                .is_some_and(|p| p.state == "yielded" && p.reason == Some("local_priority"))
        })
        .await?;
        let interrupted = timeout(Duration::from_secs(10), first.next())
            .await
            .context("local_priority yield did not settle order 1")?;
        let err = match interrupted {
            Ok(_) => anyhow::bail!("local_priority must interrupt the direct run"),
            Err(err) => err,
        };
        ensure!(
            err.to_string().contains("worker unavailable"),
            "unexpected local_priority error: {err:#}"
        );
        drop(first);
        ensure!(
            home.telemetry().stale_rejections == 0,
            "local_priority must not look like a stale lease"
        );
        // The preempted head-of-line order keeps its original queue position.
        assert_eq!(
            home.enqueue_waiter_for_session(GEN, "lp-order-1", &worker_str, prior),
            Some(0)
        );
        assert_eq!(
            home.enqueue_waiter_for_session(GEN, "lp-order-2", &worker_str, next),
            Some(1)
        );
        ensure!(
            peer_entry(&home, worker_id).is_some_and(|p| p.state == "yielded"),
            "local_priority preemption must keep the QUIC connection alive"
        );

        renderer.set_busy(false);
        wait_worker_idle(&home, worker_id).await?;

        // Order 2 hammers admission while Order 1 retries at the head.
        let home_for_order2 = home.clone();
        let wid2 = worker_str.clone();
        let order2 = tokio::spawn(async move {
            let run_spec = spec("lp-order-2", Some(&wid2), vec![3]);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
            let mut run = loop {
                ensure!(
                    tokio::time::Instant::now() < deadline,
                    "order 2 was starved behind local_priority retry"
                );
                home_for_order2
                    .enqueue_waiter_for_session(GEN, "lp-order-2", &wid2, next)
                    .context("refresh order 2 waiter")?;
                if let Some(run) = home_for_order2.start_as_waiter(
                    run_spec.clone(),
                    GEN,
                    b"BLENDER-v300".to_vec(),
                    Some(next),
                )? {
                    break run;
                }
                sleep(Duration::from_millis(2)).await;
            };
            let frames = drain_events(&mut run).await?;
            drop(run);
            home_for_order2.release_waiter(GEN, &wid2, next);
            Ok::<_, anyhow::Error>(frames)
        });
        sleep(Duration::from_millis(50)).await;

        let mut retry = home
            .start_as_waiter(
                spec("lp-order-1", Some(&worker_str), vec![2]),
                GEN,
                b"BLENDER-v300".to_vec(),
                Some(prior),
            )?
            .context("preempted head waiter was not re-admitted")?;
        let retry_frames = drain_events(&mut retry).await?;
        ensure!(
            retry_frames == vec![2],
            "order 1 retry frames: {retry_frames:?}"
        );
        drop(retry);
        home.release_waiter(GEN, &worker_str, prior);
        let order2_frames = timeout(Duration::from_secs(15), order2)
            .await
            .context("order 2 stalled after order 1 completed")???;
        ensure!(
            order2_frames == vec![3],
            "order 2 frames: {order2_frames:?}"
        );
        ensure!(
            renderer.log() == vec![1, 2, 3],
            "local_priority ordering violated: {:?}",
            renderer.log()
        );
        wait_worker_idle(&home, worker_id).await?;
        ensure!(
            home.telemetry().stale_rejections == 0,
            "preemption cycle created stale rejections"
        );

        // Idle connection must stay alive across multiple 3-second QUIC
        // keepalive intervals (link::BEAT) with no spurious eviction.
        let idle_deadline = tokio::time::Instant::now() + Duration::from_secs(7);
        while tokio::time::Instant::now() < idle_deadline {
            sleep(Duration::from_millis(250)).await;
            let peer = peer_entry(&home, worker_id).context("worker evicted while idle")?;
            ensure!(
                peer.state == "idle" && peer.reason.is_none(),
                "spurious state change across keepalive interval: {peer:?}"
            );
            let node = home
                .telemetry()
                .nodes
                .into_iter()
                .find(|n| n.id == *worker_id.as_bytes())
                .context("worker node disappeared while idle")?;
            ensure!(
                node.grace_remaining_s == 0,
                "spurious reconnect grace during idle: {node:?}"
            );
        }
        ensure!(
            !serve_task.is_finished(),
            "idle worker connection task exited across keepalive intervals"
        );

        let mut after_idle = home
            .start(
                spec("post-keepalive", Some(&worker_str), vec![4, 5]),
                GEN,
                b"BLENDER-v300".to_vec(),
            )?
            .context("post-idle job was not admitted on the same connection")?;
        let after_frames = drain_events(&mut after_idle).await?;
        ensure!(
            after_frames == vec![4, 5],
            "post-keepalive frames: {after_frames:?}"
        );
        drop(after_idle);
        wait_worker_idle(&home, worker_id).await?;
        ensure!(
            !serve_task.is_finished(),
            "worker connection was dropped after the idle window"
        );
        ensure!(
            renderer.log() == vec![1, 2, 3, 4, 5],
            "unexpected renderer history: {:?}",
            renderer.log()
        );

        serve_task.abort();
        let _ = serve_task.await;
        let _ = worker.shutdown().await;
        server.shutdown().await?;
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn worker_drop_midflight_autoheals_same_session_and_accepts_new_session() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home = Home::new(
            Trust::open(&root.join("heal-home"), Role::Home)?,
            root.join("heal-runs"),
            vec![CPU_COHORT],
        )?;
        let server = home.listen(NET).await?;
        let renderer = RecordingRenderer::new();
        let (worker, serve_task) =
            attach_worker(root, "heal-w1", &home, server.address()?, renderer.clone()).await?;
        let worker_id = worker.id();
        let worker_str = worker_id.to_string();
        wait_worker_idle(&home, worker_id).await?;

        let gate = RenderGate::new(2);
        renderer.set_gate(gate.clone());
        let mut run = home
            .start(
                spec("autoheal", Some(&worker_str), vec![1, 2, 3]),
                GEN,
                b"BLENDER-v300".to_vec(),
            )?
            .context("auto-heal run not admitted")?;
        let run_id = run.id();
        let first = timeout(Duration::from_secs(10), run.next())
            .await
            .context("auto-heal run never verified frame 1")??;
        let Event::Verified { unit, png, .. } = first else {
            anyhow::bail!("expected Verified for frame 1");
        };
        ensure!(
            unit.frame == 1,
            "unexpected first verified frame {}",
            unit.frame
        );
        check_png(1, &png)?;
        gate.wait_started().await?;

        ensure!(
            worker.drop_link_unclean(),
            "worker connection was already gone"
        );
        wait_until("broker observes unclean disconnect", || {
            peer_entry(&home, worker_id)
                .is_some_and(|p| p.state == "reconnecting" && p.reason == Some("reconnecting"))
        })
        .await?;
        let node = home
            .telemetry()
            .nodes
            .into_iter()
            .find(|n| n.id == *worker_id.as_bytes())
            .context("reconnecting worker node missing")?;
        ensure!(
            node.leased_frames.contains(&2),
            "in-flight frame 2 lease must be held across grace: {:?}",
            node.leased_frames
        );
        ensure!(
            node.grace_remaining_s > 0,
            "grace deadline missing: {node:?}"
        );
        let before = home
            .raw_run_status(run_id)
            .context("auto-heal run disappeared")?;
        ensure!(
            !before.cancelled && !before.failed && before.in_flight_frames >= 1,
            "run must wait on the held lease: {before:?}"
        );

        gate.release();
        let rest = timeout(Duration::from_secs(30), drain_events(&mut run))
            .await
            .context("auto-healed run stalled")??;
        ensure!(rest == vec![2, 3], "remaining verified frames: {rest:?}");
        let after = home
            .raw_run_status(run_id)
            .context("auto-heal run closed too early")?;
        ensure!(
            after.verified_frames == 3
                && after.in_flight_frames == 0
                && after.retries == 0
                && !after.failed
                && !after.cancelled,
            "unexpected auto-heal run status: {after:?}"
        );
        ensure!(
            home.telemetry().stale_rejections == 0,
            "auto-heal rebound a live lease as stale"
        );
        ensure!(
            worker.stale_rejections() == 0,
            "worker reported stale rejections during clean resume"
        );
        drop(run);
        wait_worker_idle(&home, worker_id).await?;
        ensure!(
            !serve_task.is_finished(),
            "worker serve task exited instead of healing the same session"
        );

        // Explicit fresh session after an idle unclean drop: broker removes the
        // old peer and accepts the new Resume session cleanly.
        ensure!(
            worker.drop_link_unclean(),
            "idle worker connection was already gone"
        );
        timeout(Duration::from_secs(5), serve_task)
            .await
            .context("idle worker serve task did not finish after drop")??;
        wait_peer_offline(&home, worker_id).await?;
        let restarted = resume_worker(&worker).await?;
        wait_worker_idle(&home, worker_id).await?;
        let mut second = home
            .start(
                spec("restarted-session", Some(&worker_str), vec![9, 10]),
                GEN,
                b"BLENDER-v300".to_vec(),
            )?
            .context("new-session run was not admitted after reconnect")?;
        let frames = drain_events(&mut second).await?;
        ensure!(frames == vec![9, 10], "new-session frames: {frames:?}");
        drop(second);
        wait_worker_idle(&home, worker_id).await?;
        ensure!(
            !restarted.is_finished(),
            "new session connection task exited unexpectedly"
        );

        restarted.abort();
        let _ = restarted.await;
        let _ = worker.shutdown().await;
        server.shutdown().await?;
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn worker_evicted_midflight_requeues_lease_and_accepts_restarted_worker() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home = Home::new(
            Trust::open(&root.join("requeue-home"), Role::Home)?,
            root.join("requeue-runs"),
            vec![CPU_COHORT],
        )?;
        let server = home.listen(NET).await?;
        let addr = server.address()?;
        let r1 = RecordingRenderer::new();
        let r2 = RecordingRenderer::new();
        r2.set_busy(true);
        let (w1, t1) = attach_worker(root, "requeue-w1", &home, addr.clone(), r1.clone()).await?;
        let (w2, t2) = attach_worker(root, "requeue-w2", &home, addr, r2.clone()).await?;
        let w1_id = w1.id();
        let w2_id = w2.id();
        let w1_str = w1_id.to_string();
        wait_worker_idle(&home, w1_id).await?;
        wait_until("second worker yields for local priority", || {
            peer_entry(&home, w2_id)
                .is_some_and(|p| p.state == "yielded" && p.reason == Some("local_priority"))
        })
        .await?;

        // Unpinned LAN run: Home keeps one local reference lease while W1 is
        // the only eligible remote lane. W2 stays yielded until W1 is evicted.
        let gate = RenderGate::new(2);
        r1.set_gate(gate.clone());
        let run = home
            .start(
                spec("requeue", None, vec![1, 2, 3]),
                GEN,
                b"BLENDER-v300".to_vec(),
            )?
            .context("unpinned LAN run not admitted")?;
        let run_id = run.id();
        gate.wait_started().await?;
        let node = home
            .telemetry()
            .nodes
            .into_iter()
            .find(|n| n.id == *w1_id.as_bytes())
            .context("W1 node missing while rendering frame 2")?;
        ensure!(
            node.leased_frames.contains(&2),
            "W1 must hold frame 2 lease: {:?}",
            node.leased_frames
        );

        ensure!(w1.drop_link_unclean(), "W1 connection already dropped");
        wait_until("broker observes W1 disconnect", || {
            peer_entry(&home, w1_id)
                .is_some_and(|p| p.state == "reconnecting" && p.reason == Some("reconnecting"))
        })
        .await?;
        let before = home
            .raw_run_status(run_id)
            .context("run missing after W1 drop")?;
        ensure!(
            before.in_flight_frames >= 2,
            "expected local + W1 in-flight leases: {before:?}"
        );
        ensure!(
            home.report_health(w1_id, HealthStatus::Terminated),
            "Terminated health verdict must evict reconnecting W1"
        );
        wait_peer_offline(&home, w1_id).await?;
        let after_evict = home
            .raw_run_status(run_id)
            .context("run missing after W1 eviction")?;
        ensure!(
            !after_evict.failed
                && !after_evict.cancelled
                && after_evict.in_flight_frames < before.in_flight_frames,
            "eviction did not release W1's in-flight lease: before={before:?} after={after_evict:?}"
        );

        // Wake W2: it must take the requeued frame instead of the dead lane.
        let gate2 = RenderGate::new(2);
        r2.set_gate(gate2.clone());
        r2.set_busy(false);
        gate2.wait_started().await?;

        let driver = tokio::spawn(async move {
            let mut run = run;
            let mut verified = Vec::new();
            let mut seen = BTreeSet::new();
            loop {
                match timeout(Duration::from_secs(30), run.next())
                    .await
                    .context("recovered unpinned run stalled")??
                {
                    Event::Render { attempt, unit } => {
                        run.rendered(attempt, unit, render_png(unit.frame), 1)
                            .await?;
                    }
                    Event::Verified { unit, png, .. } => {
                        ensure!(
                            seen.insert(unit.frame),
                            "double completion of frame {}",
                            unit.frame
                        );
                        check_png(unit.frame, &png)?;
                        verified.push(unit.frame);
                    }
                    Event::Complete => break,
                }
            }
            drop(run);
            Ok::<_, anyhow::Error>(verified)
        });
        gate2.release();
        let mut verified = timeout(Duration::from_secs(30), driver)
            .await
            .context("replacement worker did not complete the recovered job")???;
        verified.sort_unstable();
        ensure!(
            verified == vec![1, 2, 3],
            "recovered run verified frames: {verified:?}"
        );
        ensure!(
            r1.log().is_empty(),
            "evicted worker W1 completed a frame before healing: {:?}",
            r1.log()
        );
        ensure!(
            r2.log().contains(&2),
            "replacement worker W2 did not render requeued frame 2: {:?}",
            r2.log()
        );
        ensure!(
            r2.log().iter().all(|f| *f == 2 || *f == 3),
            "unexpected W2 render log: {:?}",
            r2.log()
        );
        ensure!(
            !t1.is_finished() && !t2.is_finished(),
            "worker serve task exited unexpectedly"
        );

        // Release the evicted worker's stale render. Its resume/flush must be
        // rejected as stale without producing any duplicate completion.
        gate.release();
        wait_worker_idle(&home, w1_id).await?;
        let stale = home.telemetry().stale_rejections + w1.stale_rejections();
        ensure!(
            stale >= 1,
            "evicted worker's late upload was not counted as stale"
        );

        // The restarted/reconnected W1 accepts a new pinned job under a new session.
        let mut follow_up = home
            .start(
                spec("restarted-worker", Some(&w1_str), vec![4, 5]),
                GEN,
                b"BLENDER-v300".to_vec(),
            )?
            .context("restarted W1 did not accept a new pinned job")?;
        let follow_frames = drain_events(&mut follow_up).await?;
        ensure!(
            follow_frames == vec![4, 5],
            "restarted W1 frames: {follow_frames:?}"
        );
        drop(follow_up);
        wait_worker_idle(&home, w1_id).await?;
        wait_worker_idle(&home, w2_id).await?;

        t1.abort();
        let _ = t1.await;
        t2.abort();
        let _ = t2.await;
        let _ = w1.shutdown().await;
        let _ = w2.shutdown().await;
        server.shutdown().await?;
        Ok(())
    }
}
