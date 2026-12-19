//! Forward the isolated Tear workspace to the native-only dependency graph.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn core_mvcc_live() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--test",
                "mbt_core_mvcc_live",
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
mod live {
    use super::common::{fixture, id};
    use ba_core::{Client, CommitRequest, CoreBroker, Edit, Session, ipc::Writer, session::Cause};
    use ba_scene_graph::{IDENTITY, Snapshot};
    use ba_ui_rpc::binary::{Call, Frame, Response};
    use std::{
        io::{BufRead, BufReader, Read, Write},
        process::{Child, Command, Stdio},
        sync::Barrier,
        thread,
        time::{Duration, Instant},
    };

    fn start() -> CoreBroker {
        let mut scene = fixture();
        scene.color.view = scene.resources.string("AgX").unwrap();
        scene.render.width = 128;
        scene.render.height = 128;
        scene.render.samples = 2;
        scene.cameras.get_mut(&id(3)).unwrap().fstop = 0.;
        let scene = scene.build().unwrap();
        CoreBroker::start([("live".into(), scene.clone()), ("other".into(), scene)]).unwrap()
    }

    fn transform(n: u32, x: u32) -> Edit {
        let mut transform = IDENTITY;
        transform[3] = x as f32;
        Edit::UpdateTransform {
            id: id(n),
            transform,
        }
    }

    fn request(base_revision: u64, actor: &str, ops: Vec<Edit>) -> CommitRequest {
        CommitRequest {
            base_revision,
            actor_id: actor.into(),
            ops,
        }
    }

    #[test]
    fn auth_and_legacy_bku1() {
        let broker = start();
        let control = broker.client("live", true).unwrap();
        let mut wrong = control.clone();
        wrong.session = "other".into();
        assert!(wrong.writer().is_err());
        let watch = broker.client("live", false).unwrap();
        assert!(watch.writer().is_err());
        let renderer = broker.renderer("live").unwrap();
        assert!(renderer.writer().is_err());
        // SAFETY: all endpoints here were created by our own trusted broker.
        assert!(unsafe { watch.pin(0) }.is_err());
        let set = Call::SetFrame {
            session: "live".into(),
            frame: 42,
        };
        assert!(watch.call(1, &set).is_err());
        assert!(matches!(
            control.call(2, &set).unwrap().response,
            Response::SetFrame {
                frame: 42,
                revision: 1
            }
        ));
        let snapshot = Call::Snapshot {
            session: "live".into(),
        };
        assert!(
            matches!(watch.call(3,&snapshot).unwrap().response,Response::Scene{delta} if delta.frame==42 && delta.revision==1)
        );
        let pack = Call::PlaybackPack {
            session: "live".into(),
            frame_start: Some(2),
            frame_end: Some(4),
            include_skin: None,
        };
        assert!(
            matches!(watch.call(4,&pack).unwrap().response,Response::PlaybackPack{pack} if pack.frames==3 && pack.revision==1)
        );
        assert!(
            matches!(watch.call(5,&Call::Watch{session:"live".into(),interval_ms:16}).unwrap().response,Response::Scene{delta} if delta.revision==1)
        );
        assert_eq!(broker.session("other").unwrap().head().revision(), 0);
    }

    // Re-exec the test binary to exercise actual OS ownership, including a
    // kill that bypasses all Rust destructors. No secrets in argv or env.
    #[test]
    fn renderer() {
        if std::env::var_os("BA_CORE_RENDER_CHILD").is_none() {
            return;
        }
        let mut input = std::io::stdin().lock();
        let mut line = String::new();
        input.read_line(&mut line).unwrap();
        let client: Client = serde_json::from_str(&line).unwrap();
        // SAFETY: private capability and endpoint from our supervising parent.
        let pin = unsafe { client.pin(50) }.unwrap();
        assert_eq!(pin.revision(), 50);
        line.clear();
        input.read_line(&mut line).unwrap();
        let hashes: Vec<ba_scene_graph::H> = serde_json::from_str(&line).unwrap();
        let fingerprint = || {
            let mut digest = blake3::Hasher::new();
            for hash in &hashes {
                digest.update(pin.bytes(*hash).unwrap());
            }
            digest.finalize()
        };
        let before = fingerprint();
        let now = Instant::now();
        println!("\nPINNED {before}");
        std::io::stdout().flush().unwrap();
        if let Some(path) = std::env::var_os("BA_CORE_CYCLES_WORKER") {
            let temp = tempfile::tempdir().unwrap();
            let png = temp.path().join("pinned.png");
            let mut worker = Command::new(path);
            worker.args(["--device", "CPU", "--out-png"]).arg(&png);
            let output = pin.run_cycles(worker).unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let info = String::from_utf8(output.stdout).unwrap();
            assert!(info.contains(&blake3::Hash::from_bytes(pin.root()).to_hex().to_string()));
            assert!(info.contains("\"revision\":50"));
            let bytes = std::fs::read(png).unwrap();
            assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
            eprintln!(
                "standalone Cycles CPU revision 50: {} PNG bytes",
                bytes.len()
            );
        }
        input.read_exact(&mut [0]).unwrap();
        thread::sleep(Duration::from_millis(150).saturating_sub(now.elapsed()));
        assert_eq!(fingerprint(), before);
        assert_eq!(pin.entity(id(5)).unwrap().transform[3], 50.);
        drop(pin);
    }

    fn spawn_renderer(client: &Client, snapshot: &Snapshot, render: bool) -> Child {
        let mut command = Command::new(std::env::current_exe().unwrap());
        if !render {
            command.env_remove("BA_CORE_CYCLES_WORKER");
        }
        let mut child = command
            .args(["--exact", "live::renderer", "--nocapture"])
            .env("BA_CORE_RENDER_CHILD", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let input = child.stdin.as_mut().unwrap();
        writeln!(input, "{}", serde_json::to_string(client).unwrap()).unwrap();
        let mut digest = blake3::Hasher::new();
        let mut hashes = vec![];
        for s in snapshot.slabs() {
            hashes.push(s.entry.hash);
            digest.update(s.bytes());
        }
        writeln!(input, "{}", serde_json::to_string(&hashes).unwrap()).unwrap();
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let line = output
            .by_ref()
            .lines()
            .map(Result::unwrap)
            .find(|l| l.starts_with("PINNED "))
            .unwrap();
        assert_eq!(line, format!("PINNED {}", digest.finalize()));
        child.stdout = Some(output.into_inner());
        child
    }

    fn reclaimed(session: &Session) {
        let limit = Instant::now() + Duration::from_secs(3);
        while session.live_allocations() != (0, 0) && Instant::now() < limit {
            thread::yield_now()
        }
        assert_eq!(session.live_allocations(), (0, 0));
    }

    fn issue(writer: &mut Writer, base: u64, actor: &str, op: Edit) -> (u64, Instant) {
        let req = request(base, actor, vec![op]);
        let start = Instant::now();
        let receipt = writer.commit(&req).unwrap().unwrap();
        (receipt.revision, start)
    }

    fn model(n: u32) -> Edit {
        match n {
            1 => Edit::AddEntity {
                id: id(5),
                geometry: id(1),
                transform: IDENTITY,
            },
            n if n % 10 == 9 => Edit::ReplaceMesh {
                id: id(5),
                geometry: id(if n % 20 == 9 { 2 } else { 1 }),
            },
            _ => transform(5, n),
        }
    }

    fn verify(frame: Frame, revision: u64, actor: &str) {
        let Response::Scene { delta } = frame.response else {
            panic!("not a scene frame")
        };
        assert_eq!(delta.revision, revision);
        assert_eq!(delta.objects.len(), 1);
        assert_eq!(frame.meshes.len(), frame.buffers.len());
        for (mesh, bytes) in frame.meshes.iter().zip(frame.buffers) {
            assert_eq!(mesh.hash, *blake3::hash(&bytes).as_bytes());
            assert_eq!(delta.objects[0].hash, Some(mesh.hash));
        }
        if actor == "extension" {
            assert!(frame.meshes.is_empty())
        }
    }

    #[test]
    fn four_actors() {
        let broker = start();
        let session = broker.session("live").unwrap();
        let control = broker.client("live", true).unwrap();
        let watch = broker.client("live", false).unwrap();
        let (initial, mut watcher) = watch.watch().unwrap();
        assert!(matches!(initial.response,Response::Scene{delta} if delta.revision==0));
        let mut agent = control.writer().unwrap();
        let mut extension = control.writer().unwrap();
        let (mut starts, arrivals, mut watcher) = {
            let observed = session.clone();
            let reader = thread::spawn(move || {
                let mut arrivals = vec![];
                let mut ui_edits = 0;
                let mut agent_edits = 0;
                for rev in 1..=300 {
                    let (change, frame) = watcher.next_delta().unwrap();
                    arrivals.push(Instant::now());
                    assert_eq!((change.parent_revision, change.revision), (rev - 1, rev));
                    assert_eq!(change.root, observed.pin(rev).unwrap().root());
                    let entity = if change.actor_id == "agent" {
                        agent_edits += 1;
                        assert_eq!(
                            frame.meshes.len(),
                            usize::from(agent_edits == 1 || agent_edits % 10 == 9)
                        );
                        id(5)
                    } else {
                        assert_eq!(change.actor_id, "extension");
                        ui_edits += 1;
                        id(3 + ui_edits % 2)
                    };
                    if rev == 1 {
                        assert_eq!(change.added_entities, [entity])
                    } else {
                        assert_eq!(change.modified_entities, [entity])
                    }
                    assert!(change.removed_entities.is_empty());
                    verify(frame, rev, &change.actor_id);
                }
                (arrivals, watcher)
            });
            let mut starts = vec![];
            for n in 1..=50 {
                starts.push(issue(&mut agent, n - 1, "agent", model(n as u32)));
            }
            let mut renderer = spawn_renderer(
                &broker.renderer("live").unwrap(),
                &session.pin(50).unwrap(),
                true,
            );
            assert_eq!(session.live_allocations(), (1, 1));
            let barrier = Barrier::new(2);
            thread::scope(|race| {
                let ui = race.spawn(|| {
                    barrier.wait();
                    // Each camera or light edit starts from its own last receipt.
                    // The intervening other edit guarantees all 100 bases are stale.
                    let mut bases = [0, 0];
                    let mut times = vec![];
                    for n in 1..=100 {
                        let base = &mut bases[(n % 2) as usize];
                        let item =
                            issue(&mut extension, *base, "extension", transform(3 + n % 2, n));
                        assert!(item.0 > *base + 1);
                        *base = item.0;
                        times.push(item);
                    }
                    times
                });
                barrier.wait();
                let mut base = 50;
                for n in 51..=200 {
                    let item = issue(&mut agent, base, "agent", model(n));
                    base = item.0;
                    starts.push(item);
                }
                starts.extend(ui.join().unwrap());
            });
            assert_eq!(session.head().revision(), 300);
            assert_eq!(session.live_allocations(), (1, 1));
            renderer.stdin.take().unwrap().write_all(b"!").unwrap();
            assert!(renderer.wait().unwrap().success());
            reclaimed(&session);
            let (arrivals, watcher) = reader.join().unwrap();
            (starts, arrivals, watcher)
        };

        starts.sort_by_key(|x| x.0);
        let mut latencies = vec![];
        for (i, ((revision, start), arrival)) in starts.into_iter().zip(arrivals).enumerate() {
            assert_eq!(revision, i as u64 + 1);
            latencies.push(arrival.duration_since(start));
        }
        latencies.sort();
        let p95 = latencies[284];
        println!(
            "agent=200/200 extension=100/100 frames=300 send-to-decode p50={:?} p95={p95:?}",
            latencies[149]
        );
        let head = session.head();
        assert_eq!(head.entity(id(5)).unwrap().transform[3], 200.);
        assert_eq!(head.entity(id(3)).unwrap().transform[3], 100.);
        assert_eq!(head.entity(id(4)).unwrap().transform[3], 99.);
        let conflict = agent
            .commit(&request(
                50,
                "agent",
                vec![transform(1, 999), transform(3, 999)],
            ))
            .unwrap()
            .unwrap_err();
        assert_eq!(conflict.cause, Cause::StaleBase);
        assert_eq!(conflict.conflicting_entities, [id(3)]);
        assert_eq!(head.root(), session.head().root());
        assert_eq!(session.head().revision(), 300);
        let mut killed = spawn_renderer(
            &broker.renderer("live").unwrap(),
            &session.pin(50).unwrap(),
            false,
        );
        assert_eq!(session.live_allocations(), (1, 1));
        killed.kill().unwrap();
        assert!(!killed.wait().unwrap().success());
        reclaimed(&session);
        let rev = issue(&mut agent, 300, "agent", Edit::RemoveEntity { id: id(5) }).0;
        let (change, frame) = watcher.next_delta().unwrap();
        assert_eq!(change.removed_entities, [id(5)]);
        assert!(
            matches!(frame.response,Response::Scene{delta} if delta.revision==rev && delta.removed.len()==1 && delta.objects.is_empty())
        );
        if !cfg!(debug_assertions) {
            assert!(p95 < Duration::from_millis(2), "p95={p95:?}")
        }
    }

    #[test]
    fn atomic_races_and_independent_pins() {
        let broker = start();
        let client = broker.client("live", true).unwrap();
        let session = broker.session("live").unwrap();
        // SAFETY: both clients are attached to our private in-process publisher.
        let (a, b) = unsafe { (client.pin(0).unwrap(), client.pin(0).unwrap()) };
        let head = session.head();
        let mut left = client.writer().unwrap();
        let mut right = client.writer().unwrap();
        let barrier = Barrier::new(2);
        thread::scope(|scope| {
            let race = |writer: &mut Writer, actor: &str, side: u32| {
                let mut wins = vec![];
                for rev in 0..500 {
                    let x = rev as u32 + 1;
                    let req = request(
                        rev,
                        actor,
                        vec![transform(1, side * 1000 + x), transform(side, x)],
                    );
                    barrier.wait();
                    match writer.commit(&req).unwrap() {
                        Ok(receipt) => {
                            assert_eq!(receipt.revision, rev + 1);
                            wins.push(rev + 1);
                        }
                        Err(e) => {
                            assert_eq!(e.cause, Cause::StaleBase);
                            assert_eq!(e.conflicting_entities, [id(1)]);
                        }
                    }
                }
                wins
            };
            let other = scope.spawn(move || race(&mut right, "right", 3));
            let left = race(&mut left, "left", 2);
            let right = other.join().unwrap();
            assert_eq!(left.len() + right.len(), 500);
            for (side, wins) in [(2, left), (3, right)] {
                for rev in wins {
                    let post = session.pin(rev).unwrap();
                    assert_eq!(
                        post.entity(id(1)).unwrap().transform[3],
                        (side * 1000 + rev as u32) as f32
                    );
                    assert_eq!(post.entity(id(side)).unwrap().transform[3], rev as f32);
                    let loser = id(5 - side);
                    assert_eq!(
                        post.entity(loser),
                        session.pin(rev - 1).unwrap().entity(loser)
                    );
                }
            }
        });
        assert_eq!(session.head().revision(), 500);
        assert_eq!(session.live_allocations(), (2, 2));
        for s in head.slabs() {
            assert_eq!(a.bytes(s.entry.hash), Some(s.bytes()));
            assert_eq!(b.bytes(s.entry.hash), Some(s.bytes()));
        }
        drop((a, b));
        reclaimed(&session);
    }
    #[test]
    fn supervised_broker() {
        let mut process = Command::new(env!("CARGO_BIN_EXE_ba-core"))
            .args(["author", "separate"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut bootstrap = String::new();
        BufReader::new(process.stdout.take().unwrap())
            .read_line(&mut bootstrap)
            .unwrap();
        let clients: Vec<(Client, Client, Client)> = serde_json::from_str(&bootstrap).unwrap();
        let mut writer = clients[0].0.writer().unwrap();
        let (_, mut watch) = clients[0].1.watch().unwrap();
        assert_eq!(
            issue(
                &mut writer,
                0,
                "test",
                Edit::AddEntity {
                    id: id(1),
                    geometry: [0; 16],
                    transform: IDENTITY
                }
            )
            .0,
            1
        );
        let (change, _) = watch.next_delta().unwrap();
        assert_eq!(change.added_entities, [id(1)]);
        // SAFETY: endpoint received directly from our spawned coordinator.
        let pin = unsafe { clients[0].2.pin(1) }.unwrap();
        assert_eq!(pin.root(), change.root);
        // SAFETY: same trusted coordinator, but a different document.
        assert!(unsafe { clients[1].2.pin(1) }.is_err());
        drop(process.stdin.take());
        assert!(process.wait().unwrap().success());
        // The local OS reference is sufficient even after publisher exit.
        assert_eq!(pin.entity(id(1)).unwrap().transform, IDENTITY);
    }
    #[test]
    fn projected_corner_seams_and_affine() {
        use ba_scene_graph::{Entity, MaterialGraph, Mesh, Scene};
        let mut scene = Scene::default();
        scene
            .materials
            .insert(id(1), MaterialGraph::principled([0.8; 3]));
        scene.meshes.insert(
            id(1),
            Mesh {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                indices: vec![[0, 1, 2], [0, 3, 1]],
                corner_normals: true,
                normals: [[0., 0., 1.], [0., 1., 0.]]
                    .into_iter()
                    .flat_map(|n| [n; 3])
                    .collect(),
                uv: vec![[0., 0.]; 6],
                slots: vec![id(1)],
                tri_material: vec![0; 2],
                tri_flags: vec![15, 6],
                ..Default::default()
            },
        );
        let mut entity = Entity::new(id(2));
        entity.geometry = id(1);
        entity.transform = [0., -1., 0., 2., 1., 0., 0., 3., 0., 0., 1., 4.];
        scene.entities.insert(id(2), entity);
        let broker = CoreBroker::start([("live".into(), scene.build().unwrap())]).unwrap();
        let (frame, mut watch) = broker.client("live", false).unwrap().watch().unwrap();
        let Response::Scene { delta } = frame.response else {
            panic!()
        };
        assert_eq!(
            delta.objects[0].matrix,
            Some([
                0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 1., 0., 2., 3., 4., 1.
            ])
        );
        let data = &frame.buffers[0];
        let word = |offset: usize| u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
        let vertices = word(0) as usize;
        assert_eq!((vertices, word(4)), (6, 2));
        assert_eq!(data.len(), 8 + 24 * vertices + 26);
        assert_eq!(&data[data.len() - 2..], &[7, 3]);
        for i in 0..6 {
            let vertex = word(8 + 24 * vertices + 4 * i) as usize;
            let index = 8 + vertices * 12 + vertex * 12;
            let n = [0, 4, 8].map(|k| f32::from_bits(word(index + k)));
            assert_eq!(n, if i < 3 { [0., 0., 1.] } else { [0., 1., 0.] });
        }
        let mut writer = broker.client("live", true).unwrap().writer().unwrap();
        issue(&mut writer, 0, "move", transform(2, 22));
        let (_, moved) = watch.next_delta().unwrap();
        assert!(moved.buffers.is_empty());
        let Response::Scene { delta } = moved.response else {
            panic!()
        };
        assert_eq!(delta.objects[0].matrix.unwrap()[12], 22.);
    }
    #[test]
    fn duplicate_target_is_atomic() {
        let broker = start();
        let session = broker.session("live").unwrap();
        let old = session.head();
        let mut writer = broker.client("live", true).unwrap().writer().unwrap();
        let edit = request(
            0,
            "test",
            vec![
                transform(1, 10),
                Edit::ReplaceMesh {
                    id: id(1),
                    geometry: id(2),
                },
            ],
        );
        let e = writer.commit(&edit).unwrap().unwrap_err();
        assert!(matches!(e.cause, Cause::Invalid(_)));
        assert_eq!(session.head().revision(), 0);
        assert_eq!(session.head().root(), old.root());
    }
    #[test]
    fn native_dependency_tree() {
        let tree = Command::new(env!("CARGO"))
            .args(["tree", "--locked", "-p", "ba-core", "--target", "all"])
            .output()
            .unwrap();
        assert!(
            tree.status.success(),
            "{}",
            String::from_utf8_lossy(&tree.stderr)
        );
        let text = String::from_utf8(tree.stdout).unwrap();
        assert!(!text.contains("blender-sys") && !text.contains("libbaku"));
    }
}
