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

    fn expected_geometry(rev: u64) -> [u8; 16] {
        if rev == 0 {
            [0; 16]
        } else if rev % 16 < 8 {
            id(1)
        } else {
            id(2)
        }
    }

    fn expected_transform(rev: u64) -> (f32, f32, f32) {
        (rev as f32, (rev * 2) as f32, (rev * 3) as f32)
    }

    fn check_pinned_lease(pin: &ba_scene_graph::lease::ReadLease, session: &Session, rev: u64) {
        assert_eq!(pin.revision(), rev);
        let (x1, x2, x3) = expected_transform(rev);
        let e1 = pin.entity(id(1)).expect("entity 1 in pinned lease");
        let e2 = pin.entity(id(2)).expect("entity 2 in pinned lease");
        let e3 = pin.entity(id(3)).expect("entity 3 in pinned lease");
        let e4 = pin.entity(id(4)).expect("entity 4 in pinned lease");
        assert_eq!(e1.transform[3], x1);
        assert_eq!(e2.transform[3], x2);
        assert_eq!(e3.transform[3], x3);
        assert_eq!(e4.geometry, expected_geometry(rev));
        assert_eq!(e1.geometry, id(1));
        assert_eq!(e2.geometry, id(2));
        let snapshot = session.pin(rev).expect("snapshot retained");
        assert_eq!(snapshot.revision(), rev);
        assert_eq!(snapshot.root(), pin.root());
        assert_eq!(snapshot.entity(id(1)).unwrap(), e1);
        assert_eq!(snapshot.entity(id(2)).unwrap(), e2);
        assert_eq!(snapshot.entity(id(3)).unwrap(), e3);
        assert_eq!(snapshot.entity(id(4)).unwrap(), e4);
        for slab in snapshot.slabs() {
            let mapped = pin.bytes(slab.entry.hash).expect("slab in lease");
            assert_eq!(mapped, slab.bytes());
            assert_eq!(
                *blake3::hash(mapped).as_bytes(),
                *blake3::hash(slab.bytes()).as_bytes()
            );
        }
        assert!(pin.mesh_view(id(1)).is_some());
        assert!(pin.mesh_view(id(2)).is_some());
    }

    #[test]
    fn pinned_snapshots_across_concurrent_commits_and_rollbacks() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let broker = start();
        let session = broker.session("live").unwrap();
        let client = broker.client("live", true).unwrap();
        let mut seed = client.writer().unwrap();
        for rev in 1..=6u64 {
            let ops = vec![
                transform(1, rev as u32),
                transform(2, (rev * 2) as u32),
                transform(3, (rev * 3) as u32),
                Edit::ReplaceMesh {
                    id: id(4),
                    geometry: expected_geometry(rev),
                },
            ];
            let receipt = seed
                .commit(&request(rev - 1, "seed", ops))
                .unwrap()
                .unwrap();
            assert_eq!(receipt.revision, rev);
        }
        drop(seed);
        assert_eq!(session.head().revision(), 6);

        let reader_count = 4usize;
        let held_revs = [0u64, 2, 4, 6];
        let final_rev = 60u64;
        let done = AtomicBool::new(false);
        let barrier = Barrier::new(reader_count + 1);
        let held = Barrier::new(reader_count + 1);
        let pinned_total = reader_count * held_revs.len();
        thread::scope(|scope| {
            let mut readers = Vec::new();
            for reader_index in 0..reader_count {
                let session = session.clone();
                let client = client.clone();
                let done = &done;
                let barrier = &barrier;
                let held = &held;
                readers.push(scope.spawn(move || {
                    barrier.wait();
                    let mut pins = Vec::with_capacity(held_revs.len());
                    for &rev in &held_revs {
                        // SAFETY: control client is from our private in-process broker.
                        pins.push(unsafe { client.pin(rev) }.unwrap());
                    }
                    held.wait();
                    for (index, pin) in pins.iter().enumerate() {
                        check_pinned_lease(pin, &session, held_revs[index]);
                    }
                    while !done.load(Ordering::Acquire) {
                        for (index, pin) in pins.iter().enumerate() {
                            check_pinned_lease(pin, &session, held_revs[index]);
                        }
                        thread::sleep(Duration::from_micros(50));
                    }
                    for (index, pin) in pins.iter().enumerate() {
                        check_pinned_lease(pin, &session, held_revs[index]);
                    }
                    drop(pins);
                    let mut checked = 0usize;
                    for step in 0..8usize {
                        let max = session.head().revision();
                        let rev = (step as u64 * 7 + reader_index as u64) % (max + 1);
                        // SAFETY: control client is from our private in-process broker.
                        let pin = unsafe { client.pin(rev) }.unwrap();
                        check_pinned_lease(&pin, &session, rev);
                        checked += 1;
                    }
                    checked
                }));
            }
            barrier.wait();
            held.wait();
            assert_eq!(session.live_allocations(), (pinned_total, pinned_total));
            let mut writer = client.writer().unwrap();
            for rev in 7..=final_rev {
                let ops = vec![
                    transform(1, rev as u32),
                    transform(2, (rev * 2) as u32),
                    transform(3, (rev * 3) as u32),
                    Edit::ReplaceMesh {
                        id: id(4),
                        geometry: expected_geometry(rev),
                    },
                ];
                let receipt = writer
                    .commit(&request(rev - 1, "writer", ops))
                    .unwrap()
                    .unwrap();
                assert_eq!(receipt.revision, rev);
                if rev % 6 == 0 {
                    let rollback = writer
                        .commit(&request(
                            rev,
                            "rollback",
                            vec![
                                transform(1, 99_999),
                                Edit::ReplaceMesh {
                                    id: id(2),
                                    geometry: id(999),
                                },
                            ],
                        ))
                        .unwrap()
                        .unwrap_err();
                    assert!(matches!(rollback.cause, Cause::Invalid(_)));
                    assert_eq!(rollback.head_revision, rev);
                    let stale = writer
                        .commit(&request(0, "stale", vec![transform(1, 77_777)]))
                        .unwrap()
                        .unwrap_err();
                    assert_eq!(stale.cause, Cause::StaleBase);
                    assert_eq!(stale.head_revision, rev);
                    assert_eq!(session.head().revision(), rev);
                    let (x1, x2, x3) = expected_transform(rev);
                    let head = session.head();
                    assert_eq!(head.entity(id(1)).unwrap().transform[3], x1);
                    assert_eq!(head.entity(id(2)).unwrap().transform[3], x2);
                    assert_eq!(head.entity(id(3)).unwrap().transform[3], x3);
                    assert_eq!(head.entity(id(4)).unwrap().geometry, expected_geometry(rev));
                }
            }
            assert_eq!(session.head().revision(), final_rev);
            done.store(true, Ordering::Release);
            let checked: Vec<usize> = readers
                .into_iter()
                .map(|reader| reader.join().unwrap())
                .collect();
            assert_eq!(checked, vec![8; reader_count]);
        });

        let head = session.head();
        assert_eq!(head.revision(), final_rev);
        let (x1, x2, x3) = expected_transform(final_rev);
        assert_eq!(head.entity(id(1)).unwrap().transform[3], x1);
        assert_eq!(head.entity(id(2)).unwrap().transform[3], x2);
        assert_eq!(head.entity(id(3)).unwrap().transform[3], x3);
        assert_eq!(
            head.entity(id(4)).unwrap().geometry,
            expected_geometry(final_rev)
        );
        for rev in [0u64, 1, 6, 7, 30, 59, 60] {
            let snapshot = session.pin(rev).unwrap();
            assert_eq!(snapshot.revision(), rev);
            let (x1, x2, x3) = expected_transform(rev);
            assert_eq!(snapshot.entity(id(1)).unwrap().transform[3], x1);
            assert_eq!(snapshot.entity(id(2)).unwrap().transform[3], x2);
            assert_eq!(snapshot.entity(id(3)).unwrap().transform[3], x3);
            assert_eq!(
                snapshot.entity(id(4)).unwrap().geometry,
                expected_geometry(rev)
            );
        }
        assert!(session.pin(final_rev + 1).is_none());
        // SAFETY: control client is from our private in-process broker.
        assert!(unsafe { client.pin(final_rev + 1) }.is_err());
        // SAFETY: control client is from our private in-process broker.
        assert!(unsafe { client.pin(u64::MAX) }.is_err());
        reclaimed(&session);
        assert_eq!(session.live_allocations(), (0, 0));
    }

    #[test]
    fn interleaved_undo_redo_pins_and_lease_gc() {
        use ba_scene_graph::{
            CommitRequest as GraphCommitRequest, ConflictCause, H, SceneOp,
            SceneStore as GraphStore,
            lease::{Alignment, Epoch},
        };
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let scene = fixture().build().unwrap();
        let store = GraphStore::new(scene);
        assert_eq!(store.head().revision(), 0);
        let initial_commits = 24u64;
        let mut values: Vec<u32> = vec![0];
        let mut roots: Vec<H> = vec![store.head().root()];
        for rev in 1..=initial_commits {
            let mut entity = store.head().entity(id(1)).expect("entity 1");
            entity.transform[3] = rev as f32;
            let receipt = store
                .commit(GraphCommitRequest {
                    base_revision: rev - 1,
                    actor_id: "committer".into(),
                    ops: vec![SceneOp::Put(Box::new(entity))],
                })
                .unwrap();
            assert_eq!(receipt.revision, rev);
            values.push(rev as u32);
            roots.push(receipt.root);
        }
        let mut sub = store.subscribe("mvcc-undo-cursor");
        let reader_count = 3usize;
        let reader_values = Arc::new(values.clone());
        let reader_roots = Arc::new(roots.clone());
        let done = AtomicBool::new(false);
        let barrier = Barrier::new(reader_count + 1);

        thread::scope(|scope| {
            let mut readers = Vec::new();
            for reader_index in 0..reader_count {
                let store = store.clone();
                let reader_values = Arc::clone(&reader_values);
                let reader_roots = Arc::clone(&reader_roots);
                let done = &done;
                let barrier = &barrier;
                readers.push(scope.spawn(move || {
                    barrier.wait();
                    let mut verified = 0usize;
                    for round in 0..200usize {
                        if done.load(Ordering::Acquire) && verified >= 4 {
                            break;
                        }
                        let rev = ((round as u64 * 5 + reader_index as u64 * 3)
                            % (initial_commits + 1)) as usize;
                        let snapshot = store.pin(rev as u64).expect("history retained");
                        assert_eq!(snapshot.revision(), rev as u64);
                        assert_eq!(snapshot.root(), reader_roots[rev]);
                        assert_eq!(
                            snapshot.entity(id(1)).unwrap().transform[3],
                            reader_values[rev] as f32
                        );
                        let epoch = Epoch::default();
                        let guard = epoch.lease(&snapshot, Alignment::Cpu).unwrap();
                        assert_eq!((epoch.live_leases(), epoch.live_regions()), (1, 1));
                        let mapped = guard.map().unwrap();
                        assert_eq!(mapped.revision(), snapshot.revision());
                        assert_eq!(mapped.root(), snapshot.root());
                        assert_eq!(
                            mapped.entity(id(1)).unwrap().transform[3],
                            reader_values[rev] as f32
                        );
                        let mut fingerprint = blake3::Hasher::new();
                        for slab in snapshot.slabs() {
                            let bytes = mapped.bytes(slab.entry.hash).unwrap();
                            assert_eq!(bytes, slab.bytes());
                            fingerprint.update(bytes);
                        }
                        let before = fingerprint.finalize();
                        let observed = store.head().revision();
                        while !done.load(Ordering::Acquire)
                            && store.head().revision() <= observed + 1
                        {
                            thread::yield_now();
                        }
                        assert_eq!(snapshot.root(), reader_roots[rev]);
                        assert_eq!(
                            snapshot.entity(id(1)).unwrap().transform[3],
                            reader_values[rev] as f32
                        );
                        assert_eq!(mapped.root(), reader_roots[rev]);
                        assert_eq!(
                            mapped.entity(id(1)).unwrap().transform[3],
                            reader_values[rev] as f32
                        );
                        let mut after = blake3::Hasher::new();
                        for slab in snapshot.slabs() {
                            after.update(mapped.bytes(slab.entry.hash).unwrap());
                        }
                        assert_eq!(after.finalize(), before);
                        drop(mapped);
                        assert_eq!((epoch.live_leases(), epoch.live_regions()), (1, 1));
                        drop(guard);
                        assert_eq!((epoch.live_leases(), epoch.live_regions()), (0, 0));
                        verified += 1;
                    }
                    assert!(verified >= 4, "reader verified only {verified} pins");
                    verified
                }));
            }
            barrier.wait();
            let mut next_revision = initial_commits + 1;
            let mut checkout_log = std::collections::BTreeMap::new();
            for step in 0..40usize {
                match step % 3 {
                    0 => {
                        let span = values.len() as u64 - 1;
                        let mut target = ((step as u64 * 7 + 1) % span) as usize;
                        if values[target] == *values.last().unwrap() {
                            target = (target + 1) % span as usize;
                        }
                        let checked = store.checkout_revision(target as u64).unwrap();
                        assert_eq!(checked.revision(), next_revision);
                        assert_eq!(checked.root(), roots[target]);
                        assert_eq!(
                            checked.entity(id(1)).unwrap().transform[3],
                            values[target] as f32
                        );
                        assert_eq!(store.head().revision(), next_revision);
                        assert_eq!(store.head().root(), roots[target]);
                        values.push(values[target]);
                        roots.push(roots[target]);
                        checkout_log.insert(next_revision, target as u64);
                        let mut stale_entity = checked.entity(id(1)).unwrap();
                        stale_entity.transform[3] = 12_345.0;
                        let stale_base = next_revision - 1;
                        let err = store
                            .commit(GraphCommitRequest {
                                base_revision: stale_base,
                                actor_id: "stale".into(),
                                ops: vec![SceneOp::Put(Box::new(stale_entity))],
                            })
                            .unwrap_err();
                        assert_eq!(err.cause, ConflictCause::StaleBase);
                        assert_eq!(store.head().revision(), next_revision);
                        assert_eq!(store.head().root(), roots[target]);
                        next_revision += 1;
                    }
                    1 => {
                        let span = values.len() as u64 - 1;
                        let target = ((step as u64 * 11 + 3) % span) as usize;
                        let checked = store.checkout_revision(target as u64).unwrap();
                        assert_eq!(checked.revision(), next_revision);
                        assert_eq!(checked.root(), roots[target]);
                        assert_eq!(
                            checked.entity(id(1)).unwrap().transform[3],
                            values[target] as f32
                        );
                        assert_eq!(store.head().revision(), next_revision);
                        assert_eq!(store.head().root(), roots[target]);
                        values.push(values[target]);
                        roots.push(roots[target]);
                        checkout_log.insert(next_revision, target as u64);
                        assert!(store.checkout_revision(next_revision + 100).is_err());
                        assert_eq!(store.head().revision(), next_revision);
                        next_revision += 1;
                    }
                    _ => {
                        let mut entity = store.head().entity(id(1)).unwrap();
                        let value = 1000 + step as u32;
                        entity.transform[3] = value as f32;
                        let receipt = store
                            .commit(GraphCommitRequest {
                                base_revision: next_revision - 1,
                                actor_id: "redo".into(),
                                ops: vec![SceneOp::Put(Box::new(entity))],
                            })
                            .unwrap();
                        assert_eq!(receipt.revision, next_revision);
                        values.push(value);
                        roots.push(receipt.root);
                        assert_eq!(
                            store.head().entity(id(1)).unwrap().transform[3],
                            value as f32
                        );
                        next_revision += 1;
                    }
                }
            }
            done.store(true, Ordering::Release);
            for reader in readers {
                assert!(reader.join().unwrap() >= 4);
            }
            assert_eq!(store.head().revision(), next_revision - 1);
            assert_eq!(store.head().root(), *roots.last().unwrap());
            assert_eq!(
                store.head().entity(id(1)).unwrap().transform[3],
                *values.last().unwrap() as f32
            );
            let mut expected_rev = initial_commits + 1;
            let mut delta_count = 0usize;
            while let Some(delta) = sub.try_recv() {
                assert_eq!(delta.revision, expected_rev);
                assert_eq!(delta.parent_revision, expected_rev - 1);
                assert_eq!(delta.root, roots[expected_rev as usize]);
                if let Some(target) = checkout_log.get(&expected_rev) {
                    assert_eq!(delta.checkout_from, Some(*target));
                    assert!(delta.added_entities.is_empty());
                    assert!(delta.modified_entities.is_empty());
                    assert!(delta.removed_entities.is_empty());
                    assert!(delta.changed_slabs.is_empty());
                } else {
                    assert_eq!(delta.checkout_from, None);
                    assert_eq!(delta.modified_entities, vec![id(1)]);
                }
                expected_rev += 1;
                delta_count += 1;
            }
            assert_eq!(delta_count, 40);
            assert_eq!(expected_rev, next_revision);
            for rev in 0..next_revision {
                let snapshot = store.pin(rev).expect("retained revision");
                assert_eq!(snapshot.revision(), rev);
                assert_eq!(snapshot.root(), roots[rev as usize]);
                assert_eq!(
                    snapshot.entity(id(1)).unwrap().transform[3],
                    values[rev as usize] as f32
                );
            }
            assert!(store.pin(next_revision).is_none());
            assert!(store.checkout_revision(next_revision).is_err());
        });

        let epoch = Epoch::default();
        let pinned = store.pin(0).unwrap();
        let head = store.head();
        assert_ne!(pinned.revision(), head.revision());
        let slab = pinned.slabs().next().unwrap().entry.hash;
        let slab_bytes = pinned.slabs().next().unwrap().bytes().to_vec();
        let guard = epoch.lease(&pinned, Alignment::Cpu).unwrap();
        assert_eq!((epoch.live_leases(), epoch.live_regions()), (1, 1));
        let cloned = guard.clone();
        assert_eq!(epoch.live_leases(), 2);
        assert_eq!(epoch.live_regions(), 1);
        drop(cloned);
        assert_eq!(epoch.live_leases(), 1);
        let mapped = guard.map().unwrap();
        assert_eq!(mapped.revision(), 0);
        assert_eq!(mapped.root(), pinned.root());
        assert_eq!(mapped.entity(id(1)).unwrap().transform[3], 0.0);
        drop(pinned);
        drop(guard);
        assert_eq!((epoch.live_leases(), epoch.live_regions()), (0, 1));
        let bytes = mapped.bytes(slab).unwrap();
        assert_eq!(bytes, slab_bytes.as_slice());
        assert_eq!(
            *blake3::hash(bytes).as_bytes(),
            *blake3::hash(&slab_bytes).as_bytes()
        );
        assert_eq!(mapped.entity(id(1)).unwrap().transform[3], 0.0);
        assert_eq!(store.pin(0).unwrap().root(), mapped.root());
        drop(mapped);
        assert_eq!((epoch.live_leases(), epoch.live_regions()), (0, 0));
    }
}
