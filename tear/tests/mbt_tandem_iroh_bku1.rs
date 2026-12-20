//! Tear forwards to the isolated transport graph. The cold-agent driver
//! uses the same commit/validation path as the reproducible model test.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn tandem_iroh_bku1() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .args([
                "test",
                "--locked",
                "--release",
                "--manifest-path",
                "../crates/ba-core/remote/Cargo.toml",
                "--test",
                "mbt_tandem_iroh_bku1",
                "--",
                "--nocapture"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
#[path = "../../crates/ba-scene-graph/tests/common/mod.rs"]
mod common;

#[cfg(feature = "standalone-mbt")]
mod tandem {
    use super::common::{fixture, id};
    use ba_core::{ActorRole, CommitRequest, CoreBroker, Edit, Session};
    use ba_scene_graph::{Affine, IDENTITY, Snapshot};
    use ba_ui_rpc::live::{Call, Event};
    use serde_json::json;
    use std::{
        sync::Arc,
        time::{Duration, Instant},
    };

    fn scene() -> Snapshot {
        let mut s = fixture();
        s.color.view = s.resources.string("AgX").unwrap();
        s.cameras.get_mut(&id(3)).unwrap().fstop = 0.;
        s.materials
            .insert(id(2), ba_scene_graph::MaterialGraph::principled([0.8; 3]));
        for (n, name) in [
            (1, "Hero_Phone"),
            (2, "Backdrop"),
            (3, "Camera"),
            (4, "KeyLight"),
        ] {
            s.entities.get_mut(&id(n)).unwrap().name = s.resources.string(name).unwrap();
        }
        s.build().unwrap()
    }
    fn at(x: f32) -> Affine {
        let mut t = IDENTITY;
        t[3] = x;
        t
    }
    fn transform(n: u32, x: f32) -> Edit {
        Edit::UpdateTransform {
            id: id(n),
            transform: at(x),
        }
    }
    fn request(base_revision: u64, actor: &str, ops: Vec<Edit>) -> CommitRequest {
        CommitRequest {
            base_revision,
            actor_id: actor.into(),
            ops,
        }
    }

    fn drag(s: &Session, frames: u32, paced: bool, collision: bool) {
        let start = Instant::now();
        for i in 1..=frames {
            if paced {
                let deadline = start + Duration::from_secs_f64(i as f64 / 60.);
                std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
            }
            let x = i as f32;
            let r = s
                .commit_as(
                    request(
                        s.head().revision(),
                        "ui",
                        vec![
                            transform(4, x),
                            Edit::SetLens {
                                id: id(3),
                                lens: 50. + x,
                            },
                            if collision {
                                Edit::SetMaterial {
                                    id: id(1),
                                    material: id(2 - i % 2),
                                }
                            } else {
                                transform(1, -x)
                            },
                        ],
                    ),
                    ActorRole::Ui,
                )
                .unwrap();
            assert!(r.external_edits.is_empty());
        }
    }

    // The cold model chooses the geometry layout, finish, lighting and staging.
    // The action vocabulary is common across all three conditions.
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Build {
        parts: Vec<[f32; 3]>,
        color: [f32; 3],
    }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Finish {
        energy: f32,
        camera_x: f32,
        roughness: f32,
    }

    fn run(mode: &str, build: Build, finish: Option<Finish>, paced: bool) -> (usize, usize) {
        assert!(matches!(mode, "A" | "B" | "C"));
        assert!((3..=16).contains(&build.parts.len()));
        let broker = CoreBroker::start([("studio".into(), scene())]).unwrap();
        let session = broker.session("studio").unwrap();
        let agent = broker.agent("studio").unwrap();
        let mut turns = 0;
        let mut bytes = 0;
        let mut issue = |base, ops| {
            turns += 1;
            let call = Call::Commit(json!(request(base, "agent", ops)));
            let response = agent.live(turns, call).unwrap().recv().unwrap();
            let Event::Committed(receipt) = response else {
                panic!("edit failed: {response:?}")
            };
            let wire = serde_json::to_string(&receipt).unwrap();
            println!("wire:{wire}");
            bytes += wire.len();
            let plain = json!({"revision":receipt["revision"],"root":receipt["root"]});
            if mode == "A" || turns == 1 {
                assert_eq!(wire, plain.to_string());
            } else {
                let added = wire.len() - plain.to_string().len();
                println!("handoff={added} bytes");
                assert!(added < 120);
                assert_eq!(
                    receipt["external_edits"],
                    json!([{
                        "rev":121,"actor":"ui","changed":["Camera.lens",if mode=="C" {"Hero_Phone.material"}else{"Hero_Phone.transform"},"KeyLight.transform"]
                    }])
                );
            }
            receipt["revision"].as_u64().unwrap()
        };
        let mut ops = vec![Edit::AddMaterial {
            id: id(42),
            color: build.color,
        }];
        for (i, p) in build.parts.iter().enumerate() {
            let mut t = at(p[0]);
            t[0] = 0.06;
            t[5] = 0.06;
            t[10] = 0.015;
            t[7] = p[1];
            t[11] = p[2];
            ops.push(Edit::AddEntity {
                id: id(10 + i as u32),
                geometry: id(1),
                transform: t,
            });
        }
        let base = issue(0, ops);
        // The interactive harness starts the independent writer before it
        // waits for the model. A bounded replay can instead provide Finish
        // up front. Both paths use the exact Build receipt as the edit base.
        let mut watch = broker
            .client("studio", false)
            .unwrap()
            .live(98, Call::Subscribe)
            .unwrap();
        assert!(matches!(watch.recv().unwrap(), Event::Ready { .. }));
        let mut idle = Some(watch);
        let deltas = if mode != "A" {
            let mut watch = idle.take().unwrap();
            Some(std::thread::spawn(move || {
                for expected in 2..=121 {
                    let Event::RevisionDelta(delta) = watch.recv().unwrap() else {
                        panic!("drag delta")
                    };
                    assert_eq!(delta["revision"], expected);
                    assert_eq!(delta["parent"], expected - 1);
                }
                watch
            }))
        } else {
            None
        };
        let other = session.clone();
        let collision = mode == "C";
        let writer =
            (mode != "A").then(|| std::thread::spawn(move || drag(&other, 120, paced, collision)));
        let f = finish.unwrap_or_else(|| {
            use std::io::Write;
            std::io::stdout().flush().unwrap();
            let mut line = String::new();
            std::io::stdin().read_line(&mut line).unwrap();
            serde_json::from_str(&line).unwrap()
        });
        assert!(f.energy > 0. && (0.0..=1.).contains(&f.roughness));
        let ops = vec![
            Edit::SetMaterial {
                id: id(1),
                material: id(42),
            },
            Edit::SetAttribute {
                id: id(1),
                name: "roughness".into(),
                value: f.roughness,
            },
            Edit::SetEnergy {
                id: id(4),
                energy: f.energy,
            },
            transform(3, f.camera_x),
        ];

        let mut watch = if let Some(deltas) = deltas {
            deltas.join().unwrap()
        } else {
            idle.unwrap()
        };
        let rev = issue(base, ops);
        if let Some(writer) = writer {
            writer.join().unwrap();
        }
        let Event::RevisionDelta(delta) = watch.recv().unwrap() else {
            panic!("expected delta")
        };
        assert_eq!(delta["revision"], rev);
        let head = session.head();
        if mode == "C" {
            assert_eq!(
                watch.recv().unwrap(),
                Event::UiFieldSuperseded {
                    revision: rev,
                    entity: id(1),
                    field: "material".into(),
                    by_actor: "agent".into(),
                    previous_value: json!(id(2))
                }
            );
        }
        assert_eq!(
            head.entity(id(4)).unwrap().transform[3],
            if mode == "A" { 0. } else { 120. }
        );
        assert_eq!(
            head.entity(id(1)).unwrap().transform[3],
            if mode == "B" { -120. } else { 0. }
        );
        assert_eq!(
            head.camera(id(3)).unwrap().lens_mm,
            if mode == "A" { 50. } else { 170. }
        );
        assert_eq!(head.entity(id(3)).unwrap().transform[3], f.camera_x);
        assert_eq!(head.light(id(4)).unwrap().energy, f.energy);
        assert_eq!(head.material_binding(id(1)), Some(id(42)));
        assert_eq!(head.attribute_value(id(1), "roughness"), Some(f.roughness));
        assert_eq!(
            ba_core::scene::entities(&head).count(),
            build.parts.len() + 4
        );
        for (i, p) in build.parts.iter().enumerate() {
            let t = head.entity(id(10 + i as u32)).unwrap().transform;
            assert_eq!([t[3], t[7], t[11]], *p);
        }
        println!("mode={mode} turns={turns} bytes={bytes} revision={rev} validated=true");
        (turns as usize, bytes)
    }

    #[test]
    fn deterministic_tandem() {
        let mut turns = vec![];
        for mode in ["A", "B", "C"] {
            let build = Build {
                parts: vec![[0., 1., 2.], [3., 4., 5.], [6., 7., 8.]],
                color: [0.2, 0.4, 0.7],
            };
            let finish = Finish {
                energy: 470.,
                camera_x: 2.,
                roughness: 0.4,
            };
            turns.push(run(mode, build, Some(finish), false).0);
        }
        assert_eq!(turns, [2, 2, 2]);
    }

    #[test]
    #[ignore = "supply BAKU_MODE, BAKU_BUILD, optionally BAKU_FINISH from a cold agent"]
    fn cold_agent() {
        let build = serde_json::from_str(&std::env::var("BAKU_BUILD").unwrap()).unwrap();
        let finish = std::env::var("BAKU_FINISH")
            .ok()
            .map(|s| serde_json::from_str(&s).unwrap());
        run(&std::env::var("BAKU_MODE").unwrap(), build, finish, true);
    }

    #[test]
    fn reservations_semantic_rebase_and_races() {
        let s = Arc::new(Session::new(scene()));
        let guard = s.agent_batch([(id(1), "transform".into())]);
        let e = s
            .commit_as(
                request(0, "ext", vec![transform(1, 6.)]),
                ActorRole::Extension,
            )
            .unwrap_err();
        assert_eq!(e.conflicting_entities, [id(1)]);
        assert!(s.info("studio").active_actors.is_empty());
        let attr = |name: &str, value| Edit::SetAttribute {
            id: id(1),
            name: name.into(),
            value,
        };
        let key = |frame| Edit::SetKeyframe {
            id: id(1),
            frame,
            transform: at(frame as f32),
        };
        let mat = |i| Edit::AddMaterial {
            id: id(i),
            color: [0.5; 3],
        };
        s.commit_as(
            request(0, "ext", vec![attr("a", 1.), key(1), mat(20)]),
            ActorRole::Extension,
        )
        .unwrap();
        s.commit_as(
            request(
                0,
                "a",
                vec![attr("b", 2.), key(60), mat(21), transform(1, 3.)],
            ),
            ActorRole::Agent,
        )
        .unwrap();
        drop(guard);
        let h = s.head();
        assert_eq!(h.keyframe(id(1), 1), Some(at(1.)));
        assert_eq!(h.keyframe(id(1), 60), Some(at(60.)));
        assert_eq!(h.attribute_value(id(1), "a"), Some(1.));
        assert_eq!(h.attribute_value(id(1), "b"), Some(2.));
        assert!(h.material(id(20)).is_some() && h.material(id(21)).is_some());
        for i in 1..=500 {
            let base = s.head().revision();
            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                let other = scope.spawn(|| {
                    barrier.wait();
                    s.commit_as(
                        request(base, "ext", vec![transform(1, i as f32)]),
                        ActorRole::Extension,
                    )
                    .unwrap();
                });
                barrier.wait();
                s.commit_as(
                    request(base, "a", vec![attr("b", i as f32)]),
                    ActorRole::Agent,
                )
                .unwrap();
                other.join().unwrap();
            });
            let h = s.head();
            assert_eq!(h.entity(id(1)).unwrap().transform, at(i as f32));
            assert_eq!(h.attribute_value(id(1), "b"), Some(i as f32));
        }
    }

    use anyhow::Result;
    use ba_core_iroh::{RemoteClient, SlabCache};
    use iroh::{Endpoint, EndpointAddr, RelayMode, SecretKey, TransportAddr, endpoint::presets};

    async fn loopback(key: SecretKey) -> Result<Endpoint> {
        Ok(Endpoint::builder(presets::Minimal)
            .secret_key(key)
            .relay_mode(RelayMode::Disabled)
            .clear_ip_transports()
            .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))?
            .bind()
            .await?)
    }

    fn preview() -> ba_core::cycles_live::LiveFrame {
        let (width, height) = (320, 180);
        let mut rgba8 = Vec::new();
        let mut state = 7_u32;
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let grain = (state >> 28) as u8;
                let v = (x * 140 / width + y * 60 / height) as u8 + grain;
                rgba8.extend([v, v + 5, v + 20, 255]);
            }
        }
        ba_core::cycles_live::LiveFrame {
            revision: 0,
            samples_done: 4,
            width,
            height,
            rgba8,
            linear: vec![],
            elapsed_ms: 10.,
        }
    }

    async fn exercise(client: &RemoteClient) -> Result<()> {
        let Event::Sessions(info) = client.call(Call::ListSessions).await? else {
            panic!("sessions")
        };
        assert_eq!(info.len(), 1);
        assert_eq!(info[0].name, "studio");
        assert_eq!(info[0].entity_count, 4);
        assert_eq!(info[0].revision, 0);
        let real = std::env::var_os("BAKU_W4_CYCLES").is_some();
        assert_eq!(info[0].cycles_active, real);
        let err = client
            .call(Call::Slabs { revision: 999 })
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "unknown revision");
        let mut frames = client.subscribe(Call::Viewport).await?;
        let Event::ViewportFrame {
            revision,
            samples,
            width,
            height,
            png,
            converged,
        } = frames.next().await?
        else {
            panic!("frame")
        };
        assert_eq!(
            (revision, samples, width, height, converged),
            (0, 4, 320, 180, real)
        );
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() < 150_000);
        drop(frames);

        let mut cache = SlabCache::new();
        let initial = cache.fetch(client, 0).await?;
        assert_eq!(initial.root, scene().root());
        assert!(initial.downloaded > 0);
        assert_eq!(cache.fetch(client, 0).await?.downloaded, 0);

        let mut updates = client.subscribe(Call::Subscribe).await?;
        assert_eq!(updates.next().await?, Event::Ready { revision: 0 });
        let mut latencies = vec![];
        for i in 0..40 {
            let mutation = Call::Commit(json!(request(
                i,
                "untrusted",
                vec![transform(1, (i + 1) as f32)]
            )));
            let start = Instant::now();
            let (reply, delta) = tokio::join!(client.call(mutation), async {
                let event = updates.next().await?;
                Ok::<_, anyhow::Error>((start.elapsed(), event))
            });
            assert!(matches!(reply?, Event::Committed(_)));
            let (latency, Event::RevisionDelta(delta)) = delta? else {
                panic!("delta")
            };
            assert_eq!(delta["actor"], "peer");
            assert_eq!(delta["revision"], i + 1);
            assert_eq!(delta["parent"], i);
            latencies.push(latency);
        }
        latencies.sort();
        println!(
            "Ed25519 QUIC ListSessions OK; 40 edits send-to-delta p50={:?} p95={:?}; 4 spp PNG={} B",
            latencies[19],
            latencies[37],
            png.len()
        );
        assert!(latencies[37] < Duration::from_millis(5));
        let latest = cache.fetch(client, 40).await?;
        assert_eq!(latest.downloaded, 4);
        assert_ne!(latest.root, initial.root);
        assert_eq!(latest.view()?.entity(id(1)).unwrap().transform, at(40.));
        let Event::RevisionDelta(delta) = updates.next().await? else {
            panic!("agent delta")
        };
        assert_eq!(delta["revision"], 41);
        assert_eq!(
            updates.next().await?,
            Event::UiFieldSuperseded {
                revision: 41,
                entity: id(1),
                field: "transform".into(),
                by_actor: "host".into(),
                previous_value: json!(at(40.))
            }
        );
        assert!(
            client
                .call(Call::Commit(json!(request(
                    40,
                    "host",
                    vec![transform(1, 72.)]
                ))))
                .await
                .is_ok_and(|v| matches!(v, Event::Conflict(_)))
        );
        Ok(())
    }
    #[test]
    fn permissions_and_exact_undo() {
        let broker = CoreBroker::start([("one".into(), scene()), ("two".into(), scene())]).unwrap();
        let session = broker.session("one").unwrap();
        let read = broker.client("one", false).unwrap();
        let editor = broker.client("one", true).unwrap();
        let actor = broker.agent("one").unwrap();
        assert!(
            read.uri()
                .starts_with(if cfg!(windows) { "pipe://" } else { "unix://" })
        );
        let Event::Sessions(info) = read.live(1, Call::ListSessions).unwrap().recv().unwrap()
        else {
            panic!("list")
        };
        assert_eq!(info, [session.info("one")]);
        assert!(
            read.live(
                2,
                Call::Commit(json!(request(0, "agent", vec![transform(1, 99.)])))
            )
            .and_then(|mut s| s.recv())
            .is_err()
        );
        let mut watch = read.live(3, Call::Subscribe).unwrap();
        assert_eq!(watch.recv().unwrap(), Event::Ready { revision: 0 });
        let _ = actor
            .call(
                4,
                &ba_ui_rpc::binary::Call::Snapshot {
                    session: "one".into(),
                },
            )
            .unwrap();
        // SAFETY: this process owns the local publisher and its credentials.
        let pinned = unsafe { actor.pin(0) }.unwrap();
        assert_eq!(pinned.root(), session.head().root());
        drop(pinned);
        let mut ui = editor.writer().unwrap();
        let mut agent = actor.writer().unwrap();
        ui.commit(&request(0, "ext", vec![transform(1, 42.)]))
            .unwrap()
            .unwrap();
        // A later disjoint write must not steal ownership of transform.
        session
            .commit_as(
                request(
                    1,
                    "other",
                    vec![Edit::SetVisibility {
                        id: id(1),
                        visibility: 1,
                    }],
                ),
                ActorRole::Agent,
            )
            .unwrap();
        let receipt = agent
            .commit(&request(0, "a", vec![transform(1, 99.)]))
            .unwrap()
            .unwrap();
        assert_eq!(receipt.external_edits.len(), 2);
        for rev in 1..=3 {
            let Event::RevisionDelta(d) = watch.recv().unwrap() else {
                panic!("delta")
            };
            assert_eq!(d["revision"], rev);
        }
        let Event::UiFieldSuperseded {
            revision,
            entity,
            field,
            by_actor,
            previous_value,
        } = watch.recv().unwrap()
        else {
            panic!("missing undo")
        };
        assert_eq!(
            (revision, entity, field.as_str(), by_actor.as_str()),
            (3, id(1), "transform", "a")
        );
        assert_eq!(previous_value, json!(at(42.)));
        assert_eq!(session.head().entity(id(1)).unwrap().transform, at(99.));
        assert!(
            ui.commit(&request(2, "ext", vec![transform(1, 3.)]))
                .unwrap()
                .is_err()
        );
        assert!(
            agent
                .commit(&request(2, "second", vec![transform(1, 4.)]))
                .unwrap()
                .is_err()
        );
        ui.commit(&request(
            revision,
            "ext",
            vec![Edit::UpdateTransform {
                id: entity,
                transform: serde_json::from_value(previous_value).unwrap(),
            }],
        ))
        .unwrap()
        .unwrap();
        let restored = session.head().entity(entity).unwrap();
        assert_eq!(restored.transform, at(42.));
        assert_eq!(restored.visibility, 1);
        let next = agent
            .commit(&request(4, "a", vec![transform(4, 9.)]))
            .unwrap()
            .unwrap();
        assert_eq!(next.external_edits.len(), 1);
        assert_eq!(next.external_edits[0].rev, 4);
        let solo = agent
            .commit(&request(5, "a", vec![transform(4, 10.)]))
            .unwrap()
            .unwrap();
        assert!(solo.external_edits.is_empty());
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cross_process() -> Result<()> {
        use ba_core_iroh::{Grant, RemoteServer, Right, peer};
        const CHILD: &str = "BAKU_TEST_QUIC_CHILD";
        if let Ok(data) = std::env::var(CHILD) {
            let (uri, socket, key, token, watch): (
                String,
                std::net::SocketAddr,
                [u8; 32],
                Vec<u8>,
                Vec<u8>,
            ) = serde_json::from_str(&data)?;
            let addr = EndpointAddr::from_parts(peer(&uri)?, [TransportAddr::Ip(socket)]);
            let endpoint = loopback(SecretKey::from_bytes(&key)).await?;
            let observer =
                RemoteClient::connect(endpoint.clone(), addr.clone(), "studio".into(), watch)
                    .await?;
            assert!(
                observer
                    .call(Call::Commit(json!(request(
                        0,
                        "agent",
                        vec![transform(1, 6.)]
                    ))))
                    .await
                    .is_err()
            );
            // Reaching the per-peer watch budget must not starve unary calls.
            let mut held = vec![];
            for _ in 0..32 {
                let mut watch = observer.subscribe(Call::Subscribe).await?;
                assert_eq!(watch.next().await?, Event::Ready { revision: 0 });
                held.push(watch);
            }
            let mut excess = observer.subscribe(Call::Subscribe).await?;
            assert_eq!(
                excess.next().await.unwrap_err().to_string(),
                "peer subscription limit"
            );
            assert!(matches!(
                observer.call(Call::ListSessions).await?,
                Event::Sessions(_)
            ));
            drop(held);
            drop(excess);
            drop(observer);
            let client =
                RemoteClient::connect(endpoint.clone(), addr, "studio".into(), token).await?;
            tokio::time::timeout(Duration::from_secs(45), exercise(&client)).await??;
            client.close().await;
            return Ok(());
        }
        let broker = CoreBroker::start([("studio".into(), scene())])?;
        let session = broker.session("studio").unwrap();
        let endpoint = loopback(SecretKey::generate()).await?;
        let key = SecretKey::generate();
        let issue = |rights: &[Right]| {
            Grant::issue(
                endpoint.secret_key(),
                key.public(),
                "studio",
                "peer",
                ActorRole::Ui,
                rights,
                Duration::from_secs(90),
            )
        };
        let token = issue(&[Right::Watch, Right::Edit])?;
        let observer = issue(&[Right::Watch])?;
        let socket = endpoint
            .bound_sockets()
            .into_iter()
            .find(|s| s.ip().is_loopback())
            .unwrap();
        let data = serde_json::to_string(&(
            format!("iroh://{}", endpoint.id()),
            socket,
            key.to_bytes(),
            token,
            observer,
        ))?;
        let server = RemoteServer::start(endpoint, [("studio".into(), session.clone())])?;

        let renderer = if let Some(path) = std::env::var_os("BAKU_W4_CYCLES") {
            let live = session.start_cycles(ba_core::cycles_live::LiveConfig::new(
                path.into(),
                320,
                180,
                vec![1, 4],
            ))?;
            let first = live.recv_timeout(Duration::from_secs(30))?;
            assert_eq!(first.samples_done, 1);
            let second = live.recv_timeout(Duration::from_secs(30))?;
            assert_eq!(second.samples_done, 4);
            println!("Cycles CPU milestones: 1,4 spp");
            Some(live)
        } else {
            session.publish_frame(&preview(), false)?;
            None
        };
        let mut changes = session.store().subscribe("host");
        let host = session.clone();
        let tandem = tokio::spawn(async move {
            changes.recv().await;
            if let Some(renderer) = renderer {
                renderer.stop();
            }
            while changes.cursor() < 40 {
                changes.recv().await;
            }
            host.commit_as(
                request(39, "host", vec![transform(1, -5.)]),
                ActorRole::Agent,
            )
        });
        let status = tokio::task::spawn_blocking(move || {
            std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "tandem::cross_process", "--nocapture"])
                .env(CHILD, data)
                .status()
        })
        .await??;
        server.shutdown().await?;
        assert!(status.success());
        let receipt = tandem.await??;
        assert_eq!(receipt.external_edits.len(), 1);
        assert_eq!(session.head().revision(), 41);
        assert_eq!(session.head().entity(id(1)).unwrap().transform, at(-5.));
        assert_eq!(session.live_allocations(), (0, 0));
        assert_eq!(Arc::strong_count(&session), 2);
        Ok(())
    }
    #[test]
    fn role_scoped_receipts_use_final_display_name() {
        let s = Session::new(scene());
        let write = |role, ops| s.commit_as(request(s.head().revision(), "same", ops), role);
        write(ActorRole::Agent, vec![transform(1, 2.)]).unwrap();
        for name in ["K", "Ke", "Key"] {
            write(
                ActorRole::Ui,
                vec![Edit::SetName {
                    id: id(4),
                    name: name.into(),
                }],
            )
            .unwrap();
        }
        let receipt = write(ActorRole::Agent, vec![transform(1, 3.)]).unwrap();
        assert_eq!(
            json!(receipt.external_edits),
            json!([{"rev":4,"actor":"same","changed":["Key.name"]}])
        );
        assert!(
            write(
                ActorRole::Ui,
                vec![Edit::SetName {
                    id: id(4),
                    name: String::new()
                }]
            )
            .is_err()
        );
    }
    #[test]
    fn removal_reservations_and_same_field_cas_races() {
        let s = Session::new(scene());
        let removing = s.agent_batch([(id(2), "removed".into())]);
        assert!(
            s.commit_as(request(0, "ui", vec![transform(2, 8.)]), ActorRole::Ui)
                .is_err()
        );
        drop(removing);
        let material = s.agent_batch([(id(2), "material_add".into())]);
        s.commit_as(
            request(0, "ui", vec![Edit::RemoveEntity { id: id(2) }]),
            ActorRole::Ui,
        )
        .unwrap();
        drop(material);
        let mut sub = s.store().subscribe("reader");
        for n in 1..=120 {
            let base = s.head().revision();
            let barrier = std::sync::Barrier::new(2);
            let ui = std::thread::scope(|scope| {
                let writer = scope.spawn(|| {
                    barrier.wait();
                    s.commit_as(
                        request(base, "ui", vec![transform(1, n as f32)]),
                        ActorRole::Ui,
                    )
                });
                barrier.wait();
                s.commit_as(
                    request(base, "a", vec![transform(1, -(n as f32))]),
                    ActorRole::Agent,
                )
                .unwrap();
                writer.join().unwrap()
            });
            let mut delta = sub.try_recv().unwrap();
            if ui.is_ok() {
                assert_eq!(delta.actor_role, ActorRole::Ui);
                delta = sub.try_recv().unwrap();
                assert_eq!(
                    s.events(&delta)[1],
                    Event::UiFieldSuperseded {
                        revision: base + 2,
                        entity: id(1),
                        field: "transform".into(),
                        by_actor: "a".into(),
                        previous_value: json!(at(n as f32))
                    }
                );
            } else {
                assert!(delta.superseded.is_empty());
            }
            assert_eq!(delta.actor_role, ActorRole::Agent);
            assert_eq!(s.head().entity(id(1)).unwrap().transform, at(-(n as f32)));
        }
    }
}
