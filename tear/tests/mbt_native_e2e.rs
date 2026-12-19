//! Run in ba-core's native-only dependency graph, even via the Tear workspace.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn native_e2e() {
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
                "mbt_native_e2e",
                "--",
                "--nocapture"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod native {
    use anyhow::{Context, Result, ensure};
    use ba_blend::{Blend, Compression, writer};
    use ba_core::{
        CoreBroker, SceneStore,
        blend_bridge::{load_blend_to_store, save_store_to_blend},
        cycles_live::LiveConfig,
        geonodes_bridge::{evaluate_graph, evaluate_stack},
        scene,
    };
    use ba_geonodes_gpu::{self as geo, Engine, Modifier, Node, NodeGraph};
    use ba_scene_graph::{self as graph, Scene, shader::Value};
    use std::{
        env, fs,
        path::{Path, PathBuf},
        time::{Duration, Instant},
    };

    fn triangle(path: &Path) -> Result<()> {
        let fixture = writer::Scene {
            materials: vec![writer::Shader::default()],
            meshes: vec![writer::MeshObject {
                name: "Tri".into(),
                geometry: writer::Geometry {
                    positions: vec![[-0.9, -0.6, 0.], [0.9, -0.6, 0.], [0., 0.8, 0.]],
                    face_offsets: vec![0, 3],
                    corner_verts: vec![0, 1, 2],
                    uvs: vec![[0., 0.], [1., 0.], [0.5, 1.]],
                    material_indices: vec![0],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        };
        fs::write(path, fixture.encode(Compression::Raw)?)?;
        Ok(())
    }

    #[test]
    fn historical_and_mutated_exports() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("initial.blend");
        triangle(&path)?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let mut sub = store.subscribe("history");
        let loaded = load_blend_to_store(&path, &mut store)?;
        let id = loaded.sidecar.object_id("Tri").unwrap();
        let material = loaded.sidecar.material_id("Material").unwrap();
        let first = store.head();
        let mut edits = scene::rebuild(&first)?;
        edits.entities.get_mut(&id).unwrap().transform[3] = 0.25;
        let mesh = edits.entities[&id].geometry;
        edits.meshes.get_mut(&mesh).unwrap().positions[1][2] = 0.5;
        let bsdf = edits
            .materials
            .get_mut(&material)
            .unwrap()
            .nodes
            .values_mut()
            .find(|node| node.ty == "principled_bsdf")
            .unwrap();
        bsdf.params
            .insert("base_color", Value::F3([0.125, 0.25, 0.5]));
        bsdf.params.insert("roughness", Value::F32(0.375));
        let noise = edits
            .materials
            .get_mut(&material)
            .unwrap()
            .nodes
            .values_mut()
            .find(|node| node.ty == "noise_texture")
            .context("missing linked noise")?;
        noise.params.insert("scale", Value::F32(7.5));
        let changed = store.publish(first.revision(), "edit", edits.build()?)?;
        assert!(
            store
                .publish(first.revision(), "late", Scene::default().build()?)
                .is_err()
        );
        let unchanged = tmp.path().join("old.blend");
        save_store_to_blend(&store, loaded.revision, &loaded.sidecar, &unchanged)?;
        assert_eq!(fs::read(path)?, fs::read(unchanged)?);
        for (label, sidecar) in [("patched", Some(&loaded.sidecar)), ("fresh", None)] {
            let path = tmp.path().join(format!("{label}.blend"));
            save_store_to_blend(&store, changed.revision, sidecar, &path)?;
            let bytes = fs::read(path)?;
            let parsed = Blend::parse(&bytes)?;
            let mat = parsed.materials().next().unwrap();
            assert_eq!(mat.bsdf().unwrap().roughness, 0.375);
            assert_eq!(
                mat.node_tree()
                    .unwrap()
                    .node_by_idname("ShaderNodeTexNoise")
                    .unwrap()
                    .noise()
                    .unwrap()
                    .scale,
                7.5
            );
            assert_eq!(
                parsed.objects().find(|o| o.name == "Tri").unwrap().loc,
                [0.25, 0., 0.]
            );
            assert_eq!(parsed.meshes().next().unwrap()?.positions[1][2], 0.5);
            assert_eq!(
                parsed.materials().next().unwrap().base_color,
                [0.125, 0.25, 0.5, 1.]
            );
        }
        assert_eq!(sub.try_recv().unwrap().revision, loaded.revision);
        assert_eq!(sub.try_recv().unwrap().modified_entities, vec![id]);
        assert!(sub.try_recv().is_none());
        assert_eq!(store.pin(loaded.revision).unwrap().root(), first.root());
        Ok(())
    }

    const SIZE: u32 = 256;
    // At density 24 and seed 7 the closest pair is 0.04365 m apart in
    // L-infinity. Avoid coplanar shadow hits between overlapping cubes.
    const SIDE: f32 = 0.04;

    fn scatter(mesh: geo::Mesh) -> NodeGraph {
        NodeGraph {
            nodes: vec![
                Node::Input(mesh),
                Node::DistributePointsOnFaces {
                    input: 0,
                    settings: geo::DistributePoints {
                        count: 30,
                        seed: 7,
                        min_distance: 0.,
                    },
                },
                Node::MeshPrimitive(geo::MeshPrimitive::Cube {
                    size: geo::Vec3::splat(SIDE),
                }),
                Node::InstanceOnPoints {
                    points: 1,
                    prototype: 2,
                    transform: geo::Mat4::IDENTITY,
                },
                Node::RealizeInstances { input: 3 },
                Node::SetShadeSmooth {
                    input: 4,
                    smooth: false,
                },
            ],
            output: 5,
        }
    }

    fn compare(rgba: &[u8], path: &Path) -> Result<()> {
        let oracle = image::open(path)?.to_rgba8();
        ensure!(
            oracle.dimensions() == (SIZE, SIZE) && rgba.len() == oracle.len(),
            "wrong oracle dimensions"
        );
        let error = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(oracle.pixels())
            .map(|(a, b)| {
                (0..3)
                    .map(|c| (f64::from(a[c]) - f64::from(b[c])).powi(2))
                    .sum::<f64>()
            })
            .sum::<f64>();
        ensure!(
            rgba.as_chunks::<4>()
                .0
                .iter()
                .zip(oracle.pixels())
                .all(|(a, b)| a[3] == b[3]),
            "alpha mismatch"
        );
        ensure!(
            oracle.pixels().any(|p| p != oracle.get_pixel(0, 0)),
            "blank oracle"
        );
        let psnr = 10. * (255_f64.powi(2) * f64::from(SIZE).powi(2) * 3. / error).log10();
        eprintln!("AgX RGB PSNR: {psnr:.3} dB");
        ensure!(psnr >= 60., "render parity regression");
        Ok(())
    }

    fn run(input: &Path, out: &Path, real: bool) -> Result<()> {
        let start = Instant::now();
        let mut store = SceneStore::new(Scene::default().build()?);
        let loaded = load_blend_to_store(input, &mut store)?;
        assert_eq!(loaded.sidecar.blend().header().version, 503);
        let id = loaded
            .sidecar
            .object_id("Tri")
            .context("fixture must contain Tri")?;
        let first = store.head();
        let geometry = first.entity(id).unwrap().geometry;
        assert_eq!(first.mesh(geometry).unwrap().vertices, 3);
        let broker = CoreBroker::start_stores([("native".into(), store.clone())])?;
        let (_, mut watch) = broker.client("native", false).unwrap().watch()?;
        let engine = if real { Engine::gpu()? } else { Engine::cpu() };
        let renderer = if real {
            let binary =
                PathBuf::from(env::var_os("BA_CORE_CYCLES_WORKER").context("missing worker")?);
            let session = broker.session("native").unwrap();
            Some(session.start_cycles(LiveConfig::new(binary, SIZE, SIZE, vec![1, 2, 4]))?)
        } else {
            None
        };
        let stack = [
            Modifier::Subsurf(geo::Subsurf {
                levels: 1,
                simple: true,
            }),
            Modifier::Displace(geo::Displace {
                direction: geo::Direction::Z,
                strength: 0.1,
                midlevel: 0.,
                texture: geo::Texture::Height {
                    size: [1, 1],
                    pixels: vec![1.],
                },
            }),
        ];
        let displaced = evaluate_stack(&store, loaded.revision, id, &engine, &stack)?;
        let (change, frame) = watch.next_delta()?;
        assert_eq!(change.root, displaced.root);
        assert_eq!(change.modified_entities, vec![id]);
        assert_eq!(frame.meshes.len(), 1);
        let middle = store.head();
        let view = middle
            .mesh_view(middle.entity(id).unwrap().geometry)
            .unwrap();
        assert_eq!(view.indices.len(), 6);
        assert!(
            (0..view.positions.len()).all(|i| (view.position(i).unwrap()[2] - 0.1).abs() < 1e-6)
        );
        let result = ba_core::geonodes_bridge::try_evaluate_graph(
            &store,
            displaced.revision,
            id,
            &engine,
            |mesh| {
                let input = mesh.resident(&engine)?;
                let batch = geo::scatter_density(&engine, &input, 24., 7, 30)?;
                batch.check_count(&engine)?;
                Ok(NodeGraph {
                    nodes: vec![
                        Node::Input(batch.points),
                        Node::MeshPrimitive(geo::MeshPrimitive::Cube {
                            size: geo::Vec3::splat(SIDE),
                        }),
                        Node::InstanceOnPoints {
                            points: 0,
                            prototype: 1,
                            transform: geo::Mat4::IDENTITY,
                        },
                        Node::RealizeInstances { input: 2 },
                        Node::SetShadeSmooth {
                            input: 3,
                            smooth: false,
                        },
                    ],
                    output: 4,
                })
            },
        )?;
        let (change, frame) = watch.next_delta()?;
        assert_eq!(
            (change.revision, change.parent_revision),
            (result.revision, displaced.revision)
        );
        assert_eq!(change.root, result.root);
        assert_eq!(frame.meshes.len(), 1);
        let result = if real {
            // Also exercise same-ID material edits and transform writeback.
            let mut edited = scene::rebuild(&store.head())?;
            let mat = loaded
                .sidecar
                .material_id("OracleMat")
                .context("missing OracleMat")?;
            let bsdf = edited
                .materials
                .get_mut(&mat)
                .unwrap()
                .nodes
                .values_mut()
                .find(|n| n.ty == "principled_bsdf")
                .context("missing BSDF")?;
            bsdf.params
                .insert("base_color", Value::F3([0.5, 0.25, 0.125]));
            edited.entities.get_mut(&id).unwrap().transform[3] = 0.125;
            let next = edited.build()?;
            let send = Instant::now();
            let receipt = store.publish(result.revision, "material+pose", next)?;
            let (change, frame) = watch.next_delta()?;
            let latency = send.elapsed();
            eprintln!("publish through BKU1 decode: {latency:?}");
            assert_eq!(change.root, receipt.root);
            assert!(frame.meshes.is_empty());
            ensure!(latency < Duration::from_millis(1), "BKU1 latency gate");
            receipt
        } else {
            result
        };
        let final_scene = store.head();
        let mesh = final_scene
            .mesh_view(final_scene.entity(id).unwrap().geometry)
            .unwrap();
        assert_eq!(
            (mesh.positions.len(), mesh.indices.len()),
            (30 * 8, 30 * 12)
        );
        assert_eq!(
            store
                .pin(loaded.revision)
                .unwrap()
                .mesh(geometry)
                .unwrap()
                .vertices,
            3
        );
        let mut display = None;
        if let Some(renderer) = renderer.as_ref() {
            let mut samples = vec![];
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                let frame =
                    renderer.recv_timeout(deadline.saturating_duration_since(Instant::now()))?;
                if frame.revision < result.revision {
                    continue;
                }
                assert_eq!(
                    (frame.revision, frame.width, frame.height),
                    (result.revision, SIZE, SIZE)
                );
                assert_eq!(frame.rgba8.len(), (SIZE * SIZE * 4) as usize);
                samples.push(frame.samples_done);
                if frame.samples_done == 4 {
                    eprintln!(
                        "revision={} samples={samples:?} worker={:.2} ms",
                        frame.revision, frame.elapsed_ms
                    );
                    display = Some(frame.rgba8);
                    break;
                }
            }
            assert!(samples.len() >= 2 && samples.windows(2).all(|x| x[0] < x[1]));
        }
        save_store_to_blend(&store, result.revision, &loaded.sidecar, out)?;
        eprintln!(
            "adapter={} native wall={:?}",
            engine.adapter_name(),
            start.elapsed()
        );
        drop(renderer);
        drop(broker);
        let bytes = fs::read(out)?;
        let parsed = Blend::parse(&bytes)?;
        let exported = parsed.meshes().next().unwrap()?;
        assert_eq!(exported.face_count(), mesh.indices.len());
        assert_eq!(exported.positions.len(), mesh.positions.len());
        for (i, pos) in exported.positions.iter().enumerate() {
            assert_eq!(*pos, mesh.position(i).unwrap());
        }
        if let Some(rgba) = display {
            let expected = serde_json::json!({
                "positions": (0..mesh.positions.len()).flat_map(|i|mesh.position(i).unwrap()).collect::<Vec<_>>(),
                "triangles": (0..mesh.indices.len()).flat_map(|i|mesh.triangle(i).unwrap()).collect::<Vec<_>>(),
                "translation": [0.125,0.,0.], "material":[0.5,0.25,0.125,1.]
            });
            fs::write(out.with_extension("json"), serde_json::to_vec(&expected)?)?;
            save_store_to_blend(
                &store,
                result.revision,
                None,
                out.with_extension("fresh.blend"),
            )?;
            image::save_buffer(
                out.with_extension("png"),
                &rgba,
                SIZE,
                SIZE,
                image::ColorType::Rgba8,
            )?;
            if let Some(oracle) = env::var_os("BA_NATIVE_ORACLE") {
                compare(&rgba, Path::new(&oracle))?;
            }
        }
        Ok(())
    }

    #[test]
    fn in_process_native_roundtrip() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("fixture.blend");
        triangle(&path)?;
        run(&path, &tmp.path().join("edited.blend"), false)
    }

    #[test]
    #[ignore = "requires real 5.3 fixture, GPU and packaged --serve worker; see tear/PROPERTIES.md"]
    fn metal_or_vulkan_live() -> Result<()> {
        let input = env::var_os("BA_NATIVE_INPUT").context("BA_NATIVE_INPUT")?;
        let out = env::var_os("BA_NATIVE_OUTPUT").context("BA_NATIVE_OUTPUT")?;
        run(Path::new(&input), Path::new(&out), true)
    }

    #[test]
    #[ignore = "compare saved --serve display against an independent dev-76 render"]
    fn oracle_psnr() -> Result<()> {
        let native = PathBuf::from(env::var_os("BA_NATIVE_OUTPUT").context("BA_NATIVE_OUTPUT")?);
        let oracle = env::var_os("BA_NATIVE_ORACLE").context("BA_NATIVE_ORACLE")?;
        compare(
            &image::open(native.with_extension("png"))?.to_rgba8(),
            Path::new(&oracle),
        )
    }

    #[test]
    fn epoch_race_and_tombstones() -> Result<()> {
        let mut scene = Scene::default();
        let id = [11; 16];
        scene.entities.insert(id, graph::Entity::new(id));
        let store = SceneStore::new(scene.build()?);
        let mut slow = store.subscribe("slow");
        let mut fast = store.subscribe("fast");
        for i in 0..12 {
            let base = store.head();
            let writes = std::thread::scope(|scope| {
                let publish =
                    scope.spawn(|| store.publish(base.revision(), "evaluate", (*base).clone()));
                let edit = store.commit(graph::CommitRequest {
                    base_revision: base.revision(),
                    actor_id: "edit".into(),
                    ops: vec![base.entity(id).unwrap().into()],
                });
                usize::from(edit.is_ok()) + usize::from(publish.join().unwrap().is_ok())
            });
            assert_eq!(writes, 1);
            assert_eq!(fast.try_recv().unwrap().revision, i + 1);
        }
        store.commit(graph::CommitRequest {
            base_revision: 12,
            actor_id: "delete".into(),
            ops: vec![graph::SceneOp::Delete(id)],
        })?;
        store.publish(13, "replace", Scene::default().build()?)?;
        let reuse = store.commit(graph::CommitRequest {
            base_revision: 14,
            actor_id: "reuse".into(),
            ops: vec![graph::Entity::new(id).into()],
        });
        assert_eq!(
            reuse.unwrap_err().cause,
            graph::ConflictCause::DeletedIdReuse
        );
        for i in 1..=14 {
            let d = slow.try_recv().unwrap();
            assert_eq!((d.revision, d.root), (i, store.pin(i).unwrap().root()));
        }
        Ok(())
    }

    #[test]
    fn graph_outputs_are_bound_and_stale_evaluations_fail() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("triangle.blend");
        triangle(&path)?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let loaded = load_blend_to_store(&path, &mut store)?;
        let id = loaded.sidecar.object_id("Tri").unwrap();
        let mut sub = store.subscribe("instances");
        let engine = Engine::cpu();
        let base = loaded.revision;
        let result = evaluate_graph(&store, base, id, &engine, |mesh| {
            let mut graph = scatter(mesh);
            graph.output = 3;
            graph
        })?;
        let change = sub.try_recv().unwrap();
        let snapshot = store.pin(result.revision).unwrap();
        assert_eq!(change.added_entities.len(), 30);
        let prototype = snapshot.entity(change.added_entities[0]).unwrap().geometry;
        assert_eq!(snapshot.mesh(prototype).unwrap().triangles, 12);
        assert!(change.added_entities.iter().all(|&id| {
            let actor = snapshot.entity(id).unwrap();
            actor.geometry == prototype && actor.transform[11].abs() < 1e-6
        }));
        assert!(evaluate_graph(&store, base, id, &engine, scatter).is_err());
        assert!(sub.try_recv().is_none());
        Ok(())
    }

    #[test]
    fn armature_modes_and_host_planned_stacks() -> Result<()> {
        for dual_quaternion in [true, false] {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join("triangle.blend");
            triangle(&path)?;
            let mut store = SceneStore::new(Scene::default().build()?);
            let loaded = load_blend_to_store(&path, &mut store)?;
            let id = loaded.sidecar.object_id("Tri").unwrap();
            let stack = [
                Modifier::Armature(geo::Armature {
                    bones: vec![geo::Mat4::from_translation(geo::Vec3::Z)],
                    weights: vec![vec![(0, 1.)]; 3],
                    dual_quaternion,
                }),
                Modifier::Array(geo::Array {
                    count: 2,
                    constant: geo::Vec3::X * 2.,
                    relative: geo::Vec3::ZERO,
                    object: geo::Mat4::IDENTITY,
                    merge: Some(0.001),
                }),
            ];
            let engine = Engine::cpu();
            evaluate_stack(&store, loaded.revision, id, &engine, &stack)?;
            let head = store.head();
            let view = head.mesh_view(head.entity(id).unwrap().geometry).unwrap();
            assert_eq!((view.positions.len(), view.indices.len()), (6, 2));
            for i in 0..view.positions.len() {
                assert!((view.position(i).unwrap()[2] - 1.).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "requires packaged worker; executes a real forced-kill/restart"]
    fn recover_after_kill() -> Result<()> {
        use std::{os::unix::fs::PermissionsExt, process::Command};
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("triangle.blend");
        triangle(&path)?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let loaded = load_blend_to_store(&path, &mut store)?;
        let log = tmp.path().join("pid");
        let launcher = tmp.path().join("worker");
        fs::write(
            &launcher,
            concat!(
                "#!/bin/sh\n",
                "echo $$ >> \"$(dirname \"$0\")/pid\"\n",
                "exec \"$BA_CORE_CYCLES_WORKER\" \"$@\"\n"
            ),
        )?;
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o700))?;
        let renderer = ba_core::cycles_live::LiveRenderer::start(
            &store,
            LiveConfig::new(launcher, 64, 64, vec![1]),
        )?;
        let timeout = Duration::from_secs(30);
        let frame = renderer.recv_timeout(timeout)?;
        assert_eq!(frame.revision, loaded.revision);
        let pid = fs::read_to_string(&log)?.trim().parse::<u32>()?;
        assert!(
            Command::new("kill")
                .args(["-KILL", &pid.to_string()])
                .status()?
                .success()
        );
        let mut edit = store
            .head()
            .entity(loaded.sidecar.object_id("Tri").unwrap())
            .unwrap();
        edit.transform[3] = 0.5;
        let receipt = store.commit(graph::CommitRequest {
            base_revision: loaded.revision,
            actor_id: "recover".into(),
            ops: vec![edit.into()],
        })?;
        let next = renderer.recv_timeout(timeout)?;
        assert_eq!(next.revision, receipt.revision);
        assert_ne!(frame.rgba8, next.rgba8);
        let id = loaded.sidecar.object_id("Tri").unwrap();
        let geometry = store.head().entity(id).unwrap().geometry;
        let deleted = store.commit(graph::CommitRequest {
            base_revision: receipt.revision,
            actor_id: "remove last instance".into(),
            ops: vec![
                graph::SceneOp::Delete(id),
                graph::Entity::new([91; 16]).into(),
            ],
        })?;
        let empty = renderer.recv_timeout(timeout)?;
        assert_eq!(empty.revision, deleted.revision);
        assert_ne!(empty.rgba8, next.rgba8);
        assert!(store.head().mesh(geometry).is_some());
        assert!(store.head().entity([91; 16]).is_some());
        drop(renderer);
        let pids = fs::read_to_string(log)?;
        let children = pids.lines().collect::<Vec<_>>();
        assert_eq!(children.len(), 2);
        assert_ne!(children[0], children[1]);
        Ok(())
    }
    #[test]
    fn reload_scopes_ids_and_resets_the_playhead() -> Result<()> {
        use ba_ui_rpc::binary::{Call, Response};
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("triangle.blend");
        triangle(&path)?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let broker = CoreBroker::start_stores([("live".into(), store.clone())])?;
        let client = broker.client("live", true).unwrap();
        let first = load_blend_to_store(&path, &mut store)?;
        let id = first.sidecar.object_id("Tri").unwrap();
        store.commit(graph::CommitRequest {
            base_revision: first.revision,
            actor_id: "delete".into(),
            ops: vec![graph::SceneOp::Delete(id)],
        })?;
        client.call(
            1,
            &Call::SetFrame {
                session: "live".into(),
                frame: 73,
            },
        )?;
        let (_, mut watcher) = client.watch()?;
        let second = load_blend_to_store(&path, &mut store)?;
        assert_ne!(id, second.sidecar.object_id("Tri").unwrap());
        let (change, frame) = watcher.next_delta()?;
        assert_eq!(change.revision, second.revision);
        let Response::Scene { delta } = frame.response else {
            panic!("expected BKU1 scene")
        };
        assert_eq!(delta.frame, store.head().root_record().frame);
        assert_ne!(delta.sections & 2, 0);
        assert!(delta.camera.is_some());
        let mut scene = scene::rebuild(&store.head())?;
        scene.frame = 48;
        scene.fps = [30, 1];
        store.publish(second.revision, "timing", scene.build()?)?;
        let (_, frame) = watcher.next_delta()?;
        let Response::Scene { delta } = frame.response else {
            panic!("expected BKU1 scene")
        };
        assert_eq!(
            (delta.start, delta.frame, delta.end, delta.fps),
            (48, 48, 48, 30.)
        );
        let out = tmp.path().join("do-not-overwrite.blend");
        fs::write(&out, b"existing")?;
        assert!(
            save_store_to_blend(&store, store.head().revision(), &second.sidecar, &out).is_err()
        );
        assert_eq!(fs::read(&out)?, b"existing");
        Ok(())
    }

    #[test]
    fn fresh_names_hidden_and_override_slots() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("triangle.blend");
        triangle(&path)?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let loaded = load_blend_to_store(&path, &mut store)?;
        let id = loaded.sidecar.object_id("Tri").unwrap();
        let mut scene = scene::rebuild(&store.head())?;
        let override_id = [19; 16];
        scene.materials.insert(
            override_id,
            graph::MaterialGraph::principled([0.25, 0.5, 0.75]),
        );
        let e = scene.entities.get_mut(&id).unwrap();
        e.visibility = 0;
        let mut copy = e.clone();
        copy.visibility = 63;
        copy.override_slots = scene.resources.raw(1, override_id.to_vec())?;
        for (i, name) in [
            "Light".into(),
            "Camera".into(),
            "Camera".into(),
            "雪".repeat(80),
        ]
        .iter()
        .enumerate()
        {
            copy.id = [i as u8 + 40; 16];
            copy.name = scene.resources.string(name)?;
            scene.entities.insert(copy.id, copy.clone());
        }
        let rev = store
            .publish(loaded.revision, "fresh", scene.build()?)?
            .revision;
        let out = tmp.path().join("fresh.blend");
        save_store_to_blend(&store, rev, None, &out)?;
        let bytes = fs::read(out)?;
        let blend = Blend::parse(&bytes)?;
        let objects = blend
            .objects()
            .filter(|o| o.object_type == 1)
            .collect::<Vec<_>>();
        assert_eq!(objects.len(), 4);
        for object in objects {
            let mesh = blend
                .meshes()
                .map(|m| m.unwrap())
                .find(|m| m.old == object.data)
                .unwrap();
            let address = object.material_slots[mesh.material_indices[0] as usize].material;
            let mat = blend.materials().find(|m| m.old == address).unwrap();
            assert_eq!(mat.base_color, [0.25, 0.5, 0.75, 1.]);
        }
        Ok(())
    }
    #[test]
    fn parent_edit_preserves_zero_scale_child_and_dangling_settings_are_rejected() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("hierarchy.blend");
        triangle(&path)?;
        let bytes = fs::read(&path)?;
        let mut file = Blend::parse(&bytes)?;
        let child = file.objects().find(|o| o.name == "Tri").unwrap().old;
        let parent = file.objects().find(|o| o.name == "Light").unwrap().old;
        let offset = file.get(child).unwrap().field("parent").unwrap().offset();
        file.data_mut(child)?[offset..offset + 8].copy_from_slice(&parent.to_le_bytes());
        file.set_scale(child, [0., 1., 1.])?;
        fs::write(&path, file.as_bytes())?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let loaded = load_blend_to_store(&path, &mut store)?;
        for name in ["Light", "Camera"] {
            let binding = loaded.sidecar.object_id(name).unwrap();
            assert!(
                store
                    .commit(graph::CommitRequest {
                        base_revision: loaded.revision,
                        actor_id: "remove bound actor".into(),
                        ops: vec![graph::SceneOp::Delete(binding)],
                    })
                    .is_err()
            );
        }
        let mut light = store
            .head()
            .entity(loaded.sidecar.object_id("Light").unwrap())
            .unwrap();
        light.transform[3] += 2.;
        let moved = store.commit(graph::CommitRequest {
            base_revision: loaded.revision,
            actor_id: "move".into(),
            ops: vec![light.into()],
        })?;
        let saved = tmp.path().join("saved.blend");
        save_store_to_blend(&store, moved.revision, &loaded.sidecar, &saved)?;
        let actual = fs::read(saved)?;
        let edited = Blend::parse(&actual)?;
        assert_eq!(
            edited.objects().find(|o| o.name == "Tri").unwrap().scale,
            [0., 1., 1.]
        );
        assert_eq!(edited.data(child), file.data(child));
        Ok(())
    }
}
