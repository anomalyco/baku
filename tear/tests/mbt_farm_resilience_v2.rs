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
            let used = reuse::reusable(
                &ledger.instances,
                req.session,
                req.preset,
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
