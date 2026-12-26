//! P-CH-1..5: broker fault histories, real RPC and render eligibility.
mod farm_watch {
    use anyhow::{Context, Result, ensure};
    use ba_daemon::farm::WatchService;
    use ba_farm::{
        Device,
        broker::{Cohort, Home, telemetry::Encoder},
        endpoint::Network,
        iroh::EndpointAddr,
        trust::{Role, Trust},
        watch::Peers,
    };
    use ba_supervisor::farm;
    use ba_ui_rpc::binary::{self, Call, Frame, Response};
    use std::{
        collections::BTreeMap,
        io::BufReader,
        sync::{Arc, Mutex},
        time::Duration,
    };
    use tokio::time::timeout;

    // Both sides use the production socket, capability, router and QUIC stream
    // handlers. All clients retain their first buffer until every peer is live.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn p_ch_3_concurrent_local_and_paired_watch_resume_and_revoke() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let home_root = root.join("h");
        let worker_root = root.join("w");
        for r in [&home_root, &worker_root] {
            std::fs::create_dir_all(r)?;
            farm::prepare_endpoints(r)?;
        }
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let mut trust = Trust::open(&root.join("owner"), Role::Home)?;
        let mut worker = Trust::open(&root.join("viewer"), Role::Worker)?;
        let viewer = worker.id();
        let other = ba_farm::iroh::SecretKey::generate();
        for id in [viewer, other.public()] {
            let invitation = trust
                .host(id, [7; 16], EndpointAddr::new(trust.id()))?
                .context("invite")?;
            trust.redeem(id, invitation.id, invitation.token)?;
        }
        let home = Home::new(
            trust,
            root.join("jobs"),
            vec![Cohort {
                device: Device::Cpu,
                abi: [1; 32],
                profile: [2; 32],
            }],
        )?;
        let service = WatchService::new(home_root.clone(), Peers::home(home.clone()))
            .with_farm_grants(serde_json::from_value(
                serde_json::json!({viewer.to_string(): "watch"}),
            )?);
        let server = home
            .listen_with(net, 0, |r| service.clone().register(r))
            .await?;
        service.proxy(server.endpoint(), BTreeMap::new())?;
        let addr = server.address()?;
        // An ordinary pairing with a valid session grant is not farm-wide.
        let denied = net.bind(other).await?;
        let conn = denied
            .connect(addr.clone(), ba_protocol::watch::ALPN)
            .await?;
        let (mut tx, mut rx) = conn.open_bi().await?;
        tx.write_all(&Call::FarmWatch {}.request(4, None, None)?)
            .await?;
        tx.finish()?;
        let bytes = timeout(Duration::from_secs(5), rx.read_to_end(4096)).await??;
        assert!(matches!(
            Frame::read(&mut bytes.as_slice(), 4)?.response,
            Response::Error { .. }
        ));
        denied.close().await;

        worker.pin(addr.clone())?;
        worker.paired(addr.id)?;
        let endpoint = net.bind(worker.key()).await?;
        let client = WatchService::new(
            worker_root.clone(),
            Peers::worker(Arc::new(Mutex::new(worker)), net),
        );
        client.proxy(
            endpoint.clone(),
            BTreeMap::from([("home".into(), addr.id.to_string())]),
        )?;
        let golden = Encoder::default()
            .encode(&home.telemetry())
            .context("missing full sample")?;
        let decoded = binary::farm::Update::decode(&golden)?;
        assert_eq!(decoded.encode()?, golden);
        let mut cursor = binary::farm::Watch::default();
        let snapshot = cursor.apply(&golden)?;
        assert_eq!(snapshot.nodes[0].id, home.id().to_string());
        assert_eq!(snapshot.nodes[0].role, "home");
        assert_eq!(snapshot.nodes[0].cycles, "CPU");
        assert_eq!(snapshot.nodes[0].health_status, "healthy");
        // Keep a client open across shutdown. A disconnected client alone
        // must not be the trigger that releases the listener's Trust lock.
        let mut survivor = binary::connect(&home_root, None, 101, &Call::FarmWatch {})?;
        assert_eq!(Frame::read(&mut survivor, 101)?.buffers[0], golden);
        let broker = home.clone();
        timeout(
            Duration::from_secs(15),
            tokio::task::spawn_blocking(move || -> Result<()> {
                let open = |id, remote| {
                    let (base, peer) = if remote {
                        (&worker_root, Some("home"))
                    } else {
                        (&home_root, None)
                    };
                    let s = binary::connect(base, peer, id, &Call::FarmWatch {})?;
                    s.set_read_timeout(Some(Duration::from_secs(4)))?;
                    Ok::<_, anyhow::Error>(BufReader::new(s))
                };
                // Launch the entire burst before reading any reply. Each pair of
                // subscribers gets a distinct stream and a distinct delta cursor.
                // A caller that has connected but not sent its capability must
                // not stall unrelated authenticated reads.
                let _partial = ba_protocol::transport::connect(&farm::watch_path(&home_root))?;
                let mut clients = Vec::new();
                for id in 1..=24 {
                    clients.push((id, open(id, id % 2 == 0)?));
                }
                for (id, s) in &mut clients {
                    let frame = Frame::read(s, *id)?;
                    assert_eq!(frame.response, Response::FarmWatch {});
                    assert_eq!(frame.buffers[0], golden);
                    assert_eq!(&golden[..4], &2u32.to_le_bytes());
                    assert_eq!(&golden[12..16], &7u32.to_le_bytes());
                }
                let list = binary::exchange(&worker_root, Some("home"), 91, &Call::List {})?;
                assert!(matches!(list.response, Response::List { .. }));
                drop(clients.pop());
                let mut resumed = open(99, true)?;
                assert_eq!(Frame::read(&mut resumed, 99)?.buffers[0], golden);
                for (id, s) in &mut clients {
                    let frame = Frame::read(s, *id)?;
                    assert_eq!(frame.response, Response::FarmWatch {});
                    assert_eq!(&frame.buffers[0][4..12], &1u64.to_le_bytes());
                }
                // A successful revocation must end already-open streams, not just
                // deny the next handshake. Allow in-transit frames to drain.
                ensure!(broker.revoke(&viewer.to_string())?);
                for _ in 0..5 {
                    match Frame::read(&mut resumed, 99) {
                        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
                        Ok(frame) if matches!(frame.response, Response::Error { .. }) => {
                            return Ok(());
                        }
                        Err(e) => return Err(e.into()),
                        _ => (),
                    }
                }
                anyhow::bail!("revoked subscriber still receiving farm data")
            }),
        )
        .await???;
        timeout(Duration::from_secs(4), client.shutdown()).await??;
        timeout(Duration::from_secs(4), service.shutdown()).await??;
        assert!(
            (0..8).any(|_| Frame::read(&mut survivor, 101).is_err()),
            "local subscriber survived shutdown"
        );
        endpoint.close().await;
        server.shutdown().await
    }
}

mod eligibility {
    use ba_commands::{
        CommandContext, HandlerRegistry, SessionState, handlers::render::preflight_farm_sequence,
    };
    use serde_json::json;

    #[test]
    fn p_ch_4_original_export_preflight() {
        let root = std::env::var_os("BAKU_CHAOS_CORPUS").map(std::path::PathBuf::from);
        let mut raw_engine = ba_commands::NativeEngine::new().unwrap();
        let engine = &mut raw_engine;
        {
            let specs = ba_spec::SpecRegistry::load_all();
            let handlers = HandlerRegistry::new();
            let mut state = SessionState::new("farm-chaos");
            let mut config = ba_protocol::BaConfig {
                farm: true,
                ..Default::default()
            };
            let out = tempfile::tempdir().unwrap();
            let params = json!({"out_dir":out.path(), "frame_start":1,"frame_end":2,"width":1280,"height":720,"percentage":100,"samples":8,"device":"CPU"});
            let mut check = |path: &std::path::Path| {
                handlers
                    .dispatch(
                        "session.open",
                        &json!({"path":path,"read_only":true}),
                        engine,
                        &mut state,
                        &mut config,
                        &specs,
                    )
                    .unwrap();
                // As in the field runs, select Cycles and turn compositing
                // off in memory. Keep the original nodes, assets and PNG settings.
                engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
                engine
                    .rna_set_bool("scene.render.use_compositing", false)
                    .unwrap();
                let mut ctx = CommandContext {
                    engine,
                    state: &mut state,
                    config: &mut config,
                    registry: &specs,
                    registered_commands: &[],
                };
                let result = preflight_farm_sequence(&mut ctx, &params, false);
                eprintln!("preflight {}: {result:?}", path.display());
                let reply = result.unwrap();
                assert_eq!(reply["eligible"], true);
                let sealed = ba_commands::render_export::seal_detailed(engine, out.path()).unwrap();
                eprintln!("sealed {}: {} bytes", path.display(), sealed.len());
                let bundle = ba_commands::render_export::fluids::Bundle::parse(sealed).unwrap();
                let worker = tempfile::tempdir().unwrap();
                if let Some(index) = ba_protocol::farm::linked::Index::parse(&bundle.bytes).unwrap()
                {
                    let mut bytes = &bundle.bytes[..];
                    for (name, len) in index.entries() {
                        let (file, rest) = bytes.split_at(len);
                        let target = worker.path().join(name);
                        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
                        std::fs::write(target, file).unwrap();
                        bytes = rest;
                    }
                    engine.file_open(worker.path().join(index.scene)).unwrap();
                    bundle.recheck(engine, Some(worker.path())).unwrap();
                } else {
                    let copy = worker.path().join("scene.blend");
                    std::fs::write(&copy, bundle.blend()).unwrap();
                    engine.file_open_copy(&copy).unwrap();
                    bundle.recheck(engine, None).unwrap();
                }
                if path.ends_with("a_italian_flat.blend") {
                    let warnings = reply["warnings"].to_string();
                    assert!(
                        warnings.contains("three-lobe-vee.ies") && warnings.contains("IES Texture")
                    );
                    assert_eq!(
                        engine
                            .rna_get_json("scene.render.image_settings.color_depth")
                            .unwrap(),
                        r#""16""#
                    );
                }
                eprintln!("worker rechecked {}", path.display());
            };
            if let Some(root) = root {
                for file in ["a_classroom.blend", "a_italian_flat.blend"] {
                    check(&root.join(file));
                }
            }
            // Exercise all channel/depth pairs and the border predicate on a
            // real camera scene even where the external corpus isn't mounted.
            engine.file_reset(1280, 720, 1, 24).unwrap();
            let mut fixture = SessionState::new("boundary");
            handlers
                .dispatch(
                    "script.run",
                    &json!({"code":r#"
                const cam = D.objects.new("Camera",D.cameras.new("Camera"));
                C.scene.collection.objects.link(cam);
                C.scene.camera = cam;
                const tree = D.node_groups.new("Dormant","CompositorNodeTree");
                tree.nodes.new("CompositorNodeOutputFile");
                tree.nodes.new("CompositorNodeViewer");
                C.scene.compositing_node_group = tree;
                C.scene.render.use_compositing = false;
                const image = D.images.new("Packed",4,4);
                image.pack();
                return true;
            "#}),
                    engine,
                    &mut fixture,
                    &mut config,
                    &specs,
                )
                .unwrap();
            engine.rna_set_str("scene.render.engine", "CYCLES").unwrap();
            engine
                .rna_set_str("scene.render.image_settings.file_format", "PNG")
                .unwrap();
            engine
                .rna_set_bool("scene.render.use_border", true)
                .unwrap();
            let mut ctx = CommandContext {
                engine,
                state: &mut fixture,
                config: &mut config,
                registry: &specs,
                registered_commands: &[],
            };
            for mode in ["RGB", "RGBA"] {
                for depth in ["8", "16"] {
                    ctx.engine
                        .rna_set_str("scene.render.image_settings.color_mode", mode)
                        .unwrap();
                    ctx.engine
                        .rna_set_str("scene.render.image_settings.color_depth", depth)
                        .unwrap();
                    assert_eq!(
                        preflight_farm_sequence(&mut ctx, &params, false).unwrap()["eligible"],
                        true
                    );
                }
            }
            ctx.engine
                .rna_set_f64("scene.render.border_max_x", 0.5)
                .unwrap();
            let err = preflight_farm_sequence(&mut ctx, &params, false).unwrap_err();
            assert!(err.message.contains("border"), "{err:?}");
            ctx.engine
                .rna_set_bool("scene.render.use_border", false)
                .unwrap();
            ctx.engine
                .rna_set_bool("scene.render.use_compositing", true)
                .unwrap();
            let err = preflight_farm_sequence(&mut ctx, &params, false).unwrap_err();
            assert!(err.message.contains("compositor_output"), "{err:?}");
        }
    }
}
mod warm_lane {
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
        sync::{Arc, Mutex},
        time::Duration,
    };

    /// Instrument the child boundary only. The offers, verified spool,
    /// Release, uploads, canonical PNG and next credit all cross real QUIC.
    #[derive(Default)]
    struct Child {
        starts: usize,
        alive: bool,
        scenes: Vec<u8>,
    }
    #[derive(Default)]
    struct Disconnect {
        rendering: tokio::sync::Notify,
        resume: tokio::sync::Notify,
    }
    struct Lane(Arc<Mutex<Child>>, Arc<Disconnect>);
    impl Renderer for Lane {
        fn warm_after_offer(&self) -> bool {
            self.0.lock().unwrap().alive
        }
        fn busy(&self) -> bool {
            false
        }
        async fn warmup(&self) -> Result<(), Reason> {
            let mut child = self.0.lock().unwrap();
            if !child.alive {
                child.starts += 1;
                child.alive = true;
            }
            Ok(())
        }
        async fn retire(&self) {
            self.0.lock().unwrap().alive = false;
        }
        async fn render(
            &self,
            scene: Arc<tempfile::TempPath>,
            _: Recipe,
            _: Unit,
            _: CancellationToken,
        ) -> Result<Vec<u8>, Reason> {
            let scene = std::fs::read(&*scene).unwrap();
            let revision = *scene.last().unwrap();
            if revision == 2 {
                self.1.rendering.notify_one();
                self.1.resume.notified().await;
            }
            let mut child = self.0.lock().unwrap();
            assert!(child.alive, "P-CH-5: lease without a warm child");
            child.scenes.push(revision);
            let pixels = image::ImageBuffer::from_pixel(
                16,
                16,
                image::Rgba([u16::from(revision), 257, 65534, 32769]),
            );
            let mut png = std::io::Cursor::new(Vec::new());
            pixels.write_to(&mut png, image::ImageFormat::Png).unwrap();
            Ok(png.into_inner())
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn p_ch_5_reuse_child_across_distinct_approved_scenes() -> Result<()> {
        for metered in [false, true] {
            exercise_lane(metered).await?;
        }
        Ok(())
    }

    async fn exercise_lane(metered: bool) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let net = Network {
            loopback: true,
            ..Default::default()
        };
        let cohort = Cohort {
            abi: [1; 32],
            profile: [2; 32],
            device: Device::Metal,
        };
        let home = Home::new(
            Trust::open(&root.join("home"), Role::Home)?,
            root.join("jobs"),
            vec![cohort],
        )?;
        let server = home.listen(net).await?;
        let history = Arc::new(Mutex::new(Child::default()));
        let fault = Arc::new(Disconnect::default());
        let worker = Worker::bind(
            Trust::open(&root.join("worker"), Role::Worker)?,
            net,
            root.join("cache"),
            cohort,
            Lane(history.clone(), fault.clone()),
        )
        .await?;
        // Production workers register the seed router and negotiate the
        // pipelined, metered render protocol. Exercise both release paths.
        let router = metered.then(|| worker.seed_router().spawn());
        let generation = [9; 16];
        let invite = home
            .host(worker.id(), generation, server.address()?)?
            .context("invite")?;
        let session = worker.connect(Some(&invite.encode())).await?;
        let drive = async {
            for revision in [1, 2, 3, 1] {
                while !home.ready(generation, Device::Metal) {
                    tokio::task::yield_now().await;
                }
                let spec = RunSpec {
                    session: "shot".into(),
                    job: None,
                    worker: Some(worker.id().to_string()),
                    calibration: Default::default(),
                    frames: vec![1],
                    chunk_size: 1,
                    recipe: Recipe {
                        width: 16,
                        height: 16,
                        percentage: 100,
                        samples: 1,
                        product: Product::Sequence,
                        device: Device::Metal,
                    },
                    extensions: Default::default(),
                };
                let mut scene = b"BLENDER".to_vec();
                scene.push(revision);
                let mut run = home.start(spec, generation, scene)?.context("no worker")?;
                // Lose the transport mid-render. A clean outbox flush over
                // the rebound epoch must not throw the warm process away.
                if revision == 2 {
                    fault.rendering.notified().await;
                    ensure!(worker.drop_link_unclean());
                    while !home
                        .telemetry()
                        .nodes
                        .iter()
                        .any(|n| n.state == "reconnecting")
                    {
                        tokio::task::yield_now().await;
                    }
                    fault.resume.notify_one();
                }
                let Event::Verified { png, .. } = run.next().await? else {
                    anyhow::bail!("did not receive worker pixels")
                };
                let image = image::load_from_memory(&png)?;
                assert_eq!(image.color(), image::ColorType::Rgba16);
                assert_eq!(
                    image.to_rgba16().get_pixel(0, 0).0,
                    [u16::from(revision), 257, 65534, 32769]
                );
                ensure!(matches!(run.next().await?, Event::Complete));
                assert_eq!(
                    history.lock().unwrap().starts,
                    1,
                    "P-CH-5 metered={metered}"
                );
            }
            assert_eq!(history.lock().unwrap().scenes, [1, 2, 3, 1]);
            Ok::<_, anyhow::Error>(())
        };
        tokio::select! {
            result=worker.serve(session)=>anyhow::bail!("worker lost connection: {result:?}"),
            result=tokio::time::timeout(Duration::from_secs(20),drive)=> result??,
        }
        if let Some(router) = router {
            router.shutdown().await?;
        }
        worker.shutdown().await?;
        assert!(!history.lock().unwrap().alive);
        server.shutdown().await
    }
}

#[allow(dead_code)]
#[path = "../../crates/ba-cli/tests/cloud_farm/process.rs"]
mod process;

/// P-CH-2: Stop at the first local budget check *after* daemon preflight.
/// Even one connection to this loopback tripwire (including create) fails.
#[test]
#[ignore = "requires BAKU_CLOUD_BIN with test-hooks binaries and an isolated GPU"]
fn p_ch_2_real_provider_gpu_preflight() -> anyhow::Result<()> {
    use anyhow::ensure;
    use process::{KEY, Node, run};
    use std::net::TcpListener;
    let provider = TcpListener::bind(("127.0.0.1", 0))?;
    provider.set_nonblocking(true)?;
    let no_requests = || match provider.accept() {
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(()),
        _ => anyhow::bail!("P-CH-2: provider contacted before admission"),
    };
    for gpu in [false, true] {
        let home = Node::new()?;
        let invoke = |args: &[&str], success| {
            let mut cmd = home.command("ba");
            cmd.env("BAKU_FARM_MOCK_HTTP", provider.local_addr()?.to_string())
                .env("BAKU_MOCK_API_KEY", KEY)
                .args(["--daemon", "--session", "film"])
                .args(args);
            if gpu {
                cmd.env("BAKU_GPU", "1")
                    .env("BAKU_CYCLES_DEVICE", "AUTO")
                    .env_remove("CUDA_VISIBLE_DEVICES")
                    .env_remove("HIP_VISIBLE_DEVICES")
                    .env_remove("ROCR_VISIBLE_DEVICES");
            }
            run(&mut cmd, success, 180, no_requests)
                .map_err(|e| anyhow::anyhow!("{} gpu={gpu}: {e:#}", args[0]))
        };
        invoke(
            &[
                "farm",
                "provider",
                "add",
                "studio",
                "--builtin",
                "runpod",
                "--api-key-env",
                "BAKU_MOCK_API_KEY",
                "--image",
                "example.org/team/worker@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "--funding-project",
                "isolated",
                "--funding-cap-usd",
                "50",
                "--sandbox-ready",
                "--namespace",
                "isolated",
                "--max-instances",
                "1",
            ],
            true,
        )?;
        invoke(
            &["session.reset", "--width", "512", "--height", "512"],
            true,
        )?;
        let result = (|| -> anyhow::Result<()> {
            invoke(
                &[
                    "script.run",
                    "--json",
                    &serde_json::json!({"code":r#"
                C.scene.render.engine="CYCLES";
                const cam=D.objects.new("Cam", D.cameras.new("Cam"));
                C.scene.collection.objects.link(cam);
                C.scene.camera=cam;
                return true;
            "#})
                    .to_string(),
                ],
                true,
            )?;
            if gpu {
                invoke(&["session.ping", "--init_gpu", "true"], true)?;
            }
            let state = invoke(&["status"], true)?;
            let status = state.get("data").unwrap_or(&state);
            ensure!(
                status["gpu"]["enabled"] == gpu,
                "unexpected GPU state {state}"
            );
            if gpu {
                let backend = status["gpu"]["cycles_device"].as_str();
                ensure!(
                    matches!(backend, Some("OPTIX" | "METAL" | "CUDA" | "HIP" | "ONEAPI")),
                    "no active accelerator: {status}"
                );
                eprintln!("P-CH-2 isolated Cycles: {backend:?}");
            }
            let sequence = |device: &str| {
                invoke(
                    &[
                        "render.sequence",
                        "--provider",
                        "studio",
                        "--preset",
                        "rtx5090",
                        "--count",
                        "1",
                        "--max-usd",
                        "0.01",
                        "--device",
                        device,
                        "--frame_start",
                        "1",
                        "--frame_end",
                        "4",
                        "--samples",
                        "1",
                        "--out_dir",
                        home.path().join("out").to_str().unwrap(),
                    ],
                    false,
                )
            };
            let response = sequence("GPU")?;
            let message = response["error"]["message"].as_str().unwrap_or_default();
            if gpu {
                ensure!(
                    message.contains("--max-usd"),
                    "unexpected preflight failure: {response}"
                );
                // A deferred preference must override a previously warm
                // OptiX/Metal replica on AUTO, but not an explicit GPU call.
                let script = |code: &str| {
                    invoke(
                        &[
                            "script.run",
                            "--json",
                            &serde_json::json!({"code":code}).to_string(),
                        ],
                        true,
                    )
                };
                script("C.scene.cycles.device='GPU'; return true;")?;
                invoke(
                    &[
                        "config.set",
                        "--json",
                        r#"{"cycles_device":"CPU","apply_engine":false}"#,
                    ],
                    true,
                )?;
                let auto = sequence("AUTO")?;
                ensure!(
                    auto["error"]["message"]
                        .as_str()
                        .is_some_and(|s| s.contains("cpu_only_device")),
                    "stale replica admitted: {auto}"
                );
                let temporary = sequence("GPU")?;
                ensure!(
                    temporary["error"]["message"]
                        .as_str()
                        .is_some_and(|s| s.contains("--max-usd")),
                    "explicit GPU override failed: {temporary}"
                );
                let restored = invoke(&["status"], true)?;
                ensure!(
                    restored.get("data").unwrap_or(&restored)["gpu"]["cycles_device"] == "CPU",
                    "GPU override leaked into the session: {restored}"
                );
                script(
                    "C.scene.render.use_border=true; C.scene.render.border_max_x=0.5; return true;",
                )?;
                let refused = sequence("GPU")?;
                ensure!(
                    refused["error"]["message"]
                        .as_str()
                        .is_some_and(|s| s.contains("border")),
                    "ineligible GPU scene got past preflight: {refused}"
                );
            } else {
                ensure!(
                    response["error"]["code"] == "INVALID_STATE" && message.contains("GPU"),
                    "expected GPU refusal: {response}"
                );
            }
            no_requests()
        })();
        let _ = invoke(&["--no-start", "session.shutdown"], true);
        result?;
    }
    Ok(())
}

#[path = "support/farm_fixture.rs"]
mod farm_fixture;

/// P-CH-1: a frame stays owned during grace; after release it belongs
/// only to the new attempt. Check both status projections at each boundary.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn p_ch_1_lease_histories() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use ba_farm::{
        broker::Event,
        health::HealthStatus,
        home::testing::{Driver, Participant},
    };
    use farm_fixture::{COHORT, GENERATION, address, broker, peer, sequence};
    use std::time::Duration;
    #[derive(Clone, Copy, Debug)]
    enum Fault {
        Complete,
        Cancel,
        Restart,
        Timeout,
        ExpireGrace,
        Terminated,
    }
    fn check(d: &Driver, worker: Participant, expected: &[i32], state: Option<&str>) {
        let status = d.home.snapshot();
        for node in status["workers"].as_array().unwrap() {
            let empty = node["leased"].as_array().unwrap().is_empty();
            assert!(!empty || node["state"] != "rendering", "P-CH-1: {node}");
            if node["id"] == worker.id.to_string() {
                assert_eq!(node["leased"], serde_json::json!(expected));
                if let Some(state) = state {
                    assert_eq!(node["state"], state);
                }
            }
        }
        let roster = d.home.telemetry();
        let bytes = ba_farm::broker::telemetry::Encoder::default()
            .encode(&roster)
            .unwrap();
        let update = ba_ui_rpc::binary::farm::Update::decode(&bytes).unwrap();
        assert_eq!(
            update.encode().unwrap(),
            bytes,
            "P-CH-3: live roster mismatch"
        );
        for node in &roster.nodes {
            assert!(
                !node.leased_frames.is_empty() || node.state != "rendering",
                "P-CH-1: {node:?}"
            );
        }
        let remote = roster.nodes.iter().find(|n| n.id == *worker.id.as_bytes());
        assert_eq!(remote.map_or(&[][..], |n| &n.leased_frames[..]), expected);
        if let Some(state) = state {
            assert_eq!(remote.unwrap().state, state);
        }
    }
    for fault in [
        Fault::Complete,
        Fault::Cancel,
        Fault::Restart,
        Fault::Timeout,
        Fault::ExpireGrace,
        Fault::Terminated,
    ] {
        let dir = tempfile::tempdir()?;
        let mut d = broker(dir.path());
        let mut lane = peer(0, COHORT);
        let invite = d
            .home
            .host(lane.id, GENERATION, address(d.home.id()))?
            .context("missing invite")?;
        ensure!(d.connect(&mut lane, Some(&invite.encode()))?);
        check(&d, lane, &[], Some("idle"));
        let mut run = d
            .home
            .start(sequence((1..=8).collect()), GENERATION, b"BLENDER scene")?
            .context("job")?;
        let offer = d.offer(lane)?.context("offer")?;
        d.fetch(&offer)?;
        let lease = d.take(&offer)?.context("lease")?;
        let unit = lease.units[0];
        check(&d, lane, &[unit.frame], Some("rendering"));
        let png =
            ba_imaging::encode_png_rgba8(8, 8, &[128; 256], ba_imaging::PngChannels::Rgba).unwrap();
        // Finish the Home slice before advancing the deterministic clock
        // past the remote lease's deadline.
        let Event::Render {
            attempt,
            unit: local,
        } = run.next().await?
        else {
            anyhow::bail!("missing home unit")
        };
        run.rendered(attempt, local, png.clone(), 1).await?;
        match fault {
            Fault::Complete => {
                d.deliver(&offer, lease.attempt, unit, png.clone()).await?;
            }
            Fault::Cancel => {
                run.cancel();
                check(&d, lane, &[], None);
                assert!(d.deliver(&offer, lease.attempt, unit, png).await.is_err());
                continue;
            }
            Fault::Timeout => {
                d.advance(ba_farm::leases::LEASE_TTL + Duration::from_secs(1));
                assert!(d.expire(run.id())?.contains(&lane.owner));
            }
            Fault::Restart | Fault::ExpireGrace | Fault::Terminated => {
                assert!(d.disconnect_unclean(lane));
                check(&d, lane, &[unit.frame], Some("reconnecting"));
                match fault {
                    Fault::Restart => {
                        ensure!(d.connect_warming(&mut lane, None)?);
                        check(&d, lane, &[], Some("warming"));
                        d.credit(lane, true)?;
                        check(&d, lane, &[], Some("idle"));
                    }
                    Fault::ExpireGrace => {
                        d.advance(d.home.disconnect_grace() + Duration::from_secs(1));
                        assert_eq!(d.tick_grace(), [lane.id]);
                    }
                    _ => {
                        assert!(d.report_health(lane, HealthStatus::Terminated));
                    }
                }
            }
        }
        check(&d, lane, &[], None);
        if !matches!(fault, Fault::Complete) {
            assert!(
                d.deliver(&offer, lease.attempt, unit, png.clone())
                    .await
                    .is_err()
            );
        }
        // Complete the surviving job on Home, allowing out-of-order receipts.
        let drain = async {
            let mut verified = std::collections::BTreeSet::new();
            let mut retried = false;
            loop {
                match run.next().await? {
                    Event::Render { attempt, unit: u } => {
                        retried |= u.frame == unit.frame;
                        check(&d, lane, &[], None);
                        run.rendered(attempt, u, png.clone(), 1).await?;
                    }
                    Event::Verified { unit, .. } => assert!(verified.insert(unit.frame)),
                    Event::Complete => break,
                }
            }
            assert_eq!(retried, !matches!(fault, Fault::Complete), "{fault:?}");
            assert_eq!(verified.len(), 8);
            Ok::<_, anyhow::Error>(())
        };
        tokio::time::timeout(Duration::from_secs(5), drain).await??;
        drop(run);
        check(&d, lane, &[], None);
        assert_eq!(d.home.telemetry().jobs[0].in_flight, 0);
    }
    Ok::<(), anyhow::Error>(())
}
