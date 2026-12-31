use super::*;

#[test]
fn checkpoint_preserves_compressed_stream_and_handle_lifetimes() -> Result<()> {
    let raw = ResetSpec {
        factory: true,
        ..Default::default()
    }
    .encode()?;
    let compressed = Blend::parse(&raw)?.to_bytes(Compression::Zstd)?;
    let mut engine = NativeEngine::from_bytes(&compressed)?;
    let before = engine.checkpoint();
    assert_eq!(engine.exact_save(), compressed);
    let cube = engine.find(Kind::Object, "Cube")?;
    let mut table = HandleTable::default();
    let encoded = table.encode(&engine, cube)?;
    assert_eq!(table.decode(&engine, encoded)?, cube);
    assert!(table.decode(&engine, encoded + 1.).is_err());
    engine.frame_set(23)?;
    assert!(engine.diff(&before).authored_changed);
    assert_eq!(engine.snapshot().root_record().frame, 23);
    engine.restore(&before)?;
    assert_eq!(engine.exact_save(), compressed);
    assert_eq!(engine.snapshot().root(), before.snapshot().root());
    assert_eq!(table.decode(&engine, encoded)?, cube);
    engine.reset(ResetSpec {
        factory: true,
        ..Default::default()
    })?;
    assert_eq!(
        table.decode(&engine, encoded).unwrap_err().kind,
        RNA_REMOVED
    );
    Ok(())
}

#[test]
fn transaction_publishes_only_the_final_state() -> Result<()> {
    let mut engine = NativeEngine::new()?;
    let mut sub = engine.subscribe("test");
    let before = engine.checkpoint();
    let err = engine
        .transaction(|staged| {
            staged.frame_set(20)?;
            staged.frame_set(30)?;
            staged.frame_set(i32::MAX)
        })
        .unwrap_err();
    assert_eq!(err.kind, RNA_RANGE);
    assert!(sub.try_recv().is_none());
    assert!(!engine.diff(&before).authored_changed);
    engine.transaction(|staged| {
        staged.frame_set(20)?;
        staged.frame_set(30)
    })?;
    assert_eq!(sub.try_recv().unwrap().root, engine.snapshot().root());
    assert!(sub.try_recv().is_none());
    assert_eq!(engine.frame(), 30);
    Ok(())
}

#[test]
fn t07_nested_transaction_rollback_keeps_the_store_in_step() -> Result<()> {
    let mut engine = NativeEngine::new()?;
    let before = engine.checkpoint();
    let root = before.snapshot().root();
    let rollback = engine.transaction(|outer| {
        outer.transaction(|inner| inner.frame_set(20))?;
        Err::<(), _>(ShimError::invalid("rollback"))
    });
    assert!(rollback.is_err());
    assert_eq!(engine.snapshot().root(), root);
    assert_eq!(engine.store.head().root(), root);
    assert_eq!(engine.frame(), before.snapshot().root_record().frame);
    assert_eq!(engine.exact_save(), before.exact_save());
    Ok(())
}

#[test]
fn nested_transaction_rollback_with_live_subscriber_keeps_the_store_in_step() -> Result<()> {
    let mut engine = NativeEngine::new()?;
    let mut sub = engine.subscribe("test");
    let before = engine.checkpoint();
    let root = before.snapshot().root();
    let rollback = engine.transaction(|outer| {
        outer.transaction(|inner| inner.frame_set(20))?;
        Err::<(), _>(ShimError::invalid("rollback"))
    });
    assert!(rollback.is_err());
    assert!(sub.try_recv().is_none());
    assert_eq!(engine.snapshot().root(), root);
    assert_eq!(engine.store.head().root(), root);
    assert_eq!(engine.frame(), before.snapshot().root_record().frame);
    assert_eq!(engine.exact_save(), before.exact_save());
    engine.frame_set(25)?;
    assert_eq!(engine.frame(), 25);
    assert_eq!(engine.snapshot().root_record().frame, 25);
    Ok(())
}

#[test]
fn rejected_open_and_save_do_not_change_session_identity() -> Result<()> {
    let mut engine = NativeEngine::new()?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("scene.blend");
    engine.save(&path)?;
    let before = engine.checkpoint();
    let bad = dir.path().join("bad.blend");
    std::fs::write(&bad, b"BLENDER")?;
    assert!(engine.file_open(&bad).is_err());
    assert!(
        engine
            .file_save(dir.path().join("absent/scene.blend"), false, false)
            .is_err()
    );
    assert_eq!(engine.file_path(), path.to_string_lossy());
    assert_eq!(engine.exact_save(), before.exact_save());
    assert_eq!(engine.snapshot().root(), before.snapshot().root());
    Ok(())
}

fn factory() -> Result<NativeEngine> {
    NativeEngine::from_bytes(
        &ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?,
    )
}

#[test]
fn exact_copy_of_a_compressed_document_is_a_raw_stream() -> Result<()> {
    let raw = ResetSpec::default().encode()?;
    let compressed = Blend::parse(&raw)?.to_bytes(Compression::Zstd)?;
    let mut engine = NativeEngine::from_bytes(&compressed)?;
    assert_eq!(engine.file_save_exact_bytes("copy.blend")?, raw);
    assert_eq!(engine.file_save_exact_against("copy.blend", &[])?, raw);
    let dir = tempfile::tempdir()?;
    engine.file_save_exact(dir.path().join("copy.blend"))?;
    assert_eq!(std::fs::read(dir.path().join("copy.blend"))?, raw);
    engine.save(dir.path().join("same.blend"))?;
    assert_eq!(std::fs::read(dir.path().join("same.blend"))?, compressed);
    Ok(())
}

#[test]
fn active_object_is_independent_of_selection() -> Result<()> {
    let mut engine = factory()?;
    let cube = engine.find(Kind::Object, "Cube")?;
    let camera = engine.find(Kind::Object, "Camera")?;
    engine.select(&[camera], Some(cube))?;
    assert_eq!(engine.selected_objects()?, vec![camera]);
    assert_eq!(engine.active_object(), Some(cube));
    engine.select(&[], Some(cube))?;
    assert!(engine.selected_objects()?.is_empty());
    Ok(())
}

#[test]
fn empty_reset_leaves_no_viewport_camera_pointer() -> Result<()> {
    let bytes = ResetSpec::default().encode()?;
    let file = Blend::parse(&bytes)?;
    let mut views = 0;
    for screen in file.ids("SN") {
        for area in screen.list("areabase") {
            for space in area.list("spacedata").filter(|s| s.ty() == "View3D") {
                views += 1;
                assert_eq!(space.ptr("camera"), 0);
            }
        }
    }
    assert_eq!(views, 1);
    Ok(())
}

#[test]
fn restore_copy_keeps_the_document_directory() -> Result<()> {
    let home = tempfile::tempdir()?;
    let scratch = tempfile::tempdir()?;
    let mut engine = factory()?;
    let path = home.path().join("scene.blend");
    engine.save(&path)?;
    let copy = scratch.path().join("rollback.blend");
    engine.file_save_exact(&copy)?;
    let cube = engine.find(Kind::Object, "Cube")?;
    engine.set_vec(cube, "location", &[4., 0., 0.])?;
    assert_eq!(engine.file_open_copy(&copy)?, 3);
    assert_eq!(engine.file_path(), path.to_string_lossy());
    assert_eq!(engine.exact_save(), std::fs::read(&copy)?);
    // No evaluation temporaries may remain next to the copy.
    assert_eq!(std::fs::read_dir(scratch.path())?.count(), 1);
    Ok(())
}

#[test]
fn a_division_by_zero_driver_does_not_abort_a_seek() -> Result<()> {
    let mut engine = factory()?;
    let cube = engine.find(Kind::Object, "Cube")?;
    engine.set_vec(cube, "location", &[3., 0., 0.])?;
    let curve = engine.driver_add(cube, "location", 0)?[0];
    engine.driver_set_expression(curve, "1 / frame")?;
    // ba-anim evaluates a failed simple expression to zero, as Blender does.
    engine.frame_set(0)?;
    assert_eq!(engine.evaluated_mesh_named("Cube")?.transform[3], 0.);
    engine.frame_set(4)?;
    assert_eq!(engine.evaluated_mesh_named("Cube")?.transform[3], 0.25);
    NativeEngine::from_bytes(engine.exact_save())?;
    Ok(())
}

#[test]
fn camera_and_light_actions_reach_the_graph() -> Result<()> {
    let mut engine = factory()?;
    let camera = engine.find(Kind::Camera, "Camera")?;
    let light = engine.find(Kind::Light, "Light")?;
    for (frame, lens, energy) in [(1., 35., 10.), (11., 85., 30.)] {
        engine.set_f64(camera, "lens", lens)?;
        engine.keyframe_insert(camera, "lens", 0, Some(frame))?;
        engine.set_f64(light, "energy", energy)?;
        engine.keyframe_insert(light, "energy", 0, Some(frame))?;
    }
    let sample = |engine: &NativeEngine| {
        let graph = engine.snapshot();
        let root = graph.root_record();
        let camera = crate::scene::ids(&graph, root.cameras).next().unwrap();
        let light = crate::scene::ids(&graph, root.lights).next().unwrap();
        (
            graph.camera(camera).unwrap().lens_mm,
            graph.light(light).unwrap().energy,
        )
    };
    engine.frame_set(1)?;
    let first = sample(&engine);
    engine.frame_set(11)?;
    let last = sample(&engine);
    assert_eq!(first.0, 35.);
    assert_eq!(last.0, 85.);
    assert!(last.1 > first.1 * 2.9 && last.1 < first.1 * 3.1);
    // Sampling never bakes into the authored record.
    assert_eq!(engine.value(camera)?.float("lens"), 85.);
    Ok(())
}

#[test]
fn a_resident_stack_does_not_block_scene_edits() -> Result<()> {
    let mut engine = factory()?;
    let cube = engine.find(Kind::Object, "Cube")?;
    let hook = |mesh: &eval::GpuMesh, _: i32| -> Result<eval::GpuMeshOutput> {
        Ok(eval::GpuMeshOutput {
            positions: mesh
                .positions
                .iter()
                .map(|p| [p[0] + 1., p[1], p[2]])
                .collect(),
            normals: vec![],
            faces: mesh.faces.clone(),
            adapter: "test".into(),
        })
    };
    engine.set_gpu_stack(cube, Some(Arc::new(hook)))?;
    let moved = engine.evaluated_mesh_named("Cube")?.positions[0][0];
    engine.depsgraph_update()?;
    assert_eq!(engine.evaluated_mesh_named("Cube")?.positions[0][0], moved);
    let scene = engine.active_scene()?;
    let master = engine.ptr(scene, "master_collection")?.unwrap();
    engine.unlink_object(master, cube)?;
    assert!(engine.evaluated_mesh_named("Cube").is_err());
    engine.link_object(master, cube)?;
    assert_eq!(engine.evaluated_mesh_named("Cube")?.positions[0][0], moved);
    Ok(())
}

#[test]
fn a_changed_topology_keeps_a_uv_stream_and_drops_degenerate_faces() -> Result<()> {
    let source = ba_data_abi::scene_graph::Mesh {
        positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        indices: vec![[0, 1, 2]],
        uv: vec![[0.; 2]; 3],
        tri_material: vec![0],
        tri_flags: vec![0],
        slots: vec![[7; 16]],
        ..Default::default()
    };
    let output = eval::GpuMeshOutput {
        positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]],
        normals: vec![],
        faces: vec![vec![0, 1, 2], vec![1, 3, 2], vec![1, 1, 2]],
        adapter: String::new(),
    };
    let mesh = output.to_bsg(&source)?;
    assert_eq!(mesh.indices, vec![[0, 1, 2], [1, 3, 2]]);
    assert_eq!(mesh.uv.len(), 6);
    assert_eq!(mesh.tri_material.len(), 2);
    Ok(())
}

#[test]
fn sampled_light_and_camera_channels_stay_in_their_valid_range() -> Result<()> {
    let mut engine = factory()?;
    let light = engine.find(Kind::Light, "Light")?;
    let curve = engine.driver_add(light, "shadow_soft_size", 0)?[0];
    engine.driver_set_expression(curve, "frame - 5")?;
    engine.frame_set(1)?;
    engine.frame_set(9)?;
    let camera = engine.find(Kind::Camera, "Camera")?;
    let curve = engine.driver_add(camera, "lens", 0)?[0];
    engine.driver_set_expression(curve, "frame - 20")?;
    engine.frame_set(2)?;
    let graph = engine.snapshot();
    let id = crate::scene::ids(&graph, graph.root_record().cameras)
        .next()
        .unwrap();
    assert_eq!(graph.camera(id).unwrap().lens_mm, 1.);
    Ok(())
}

#[test]
fn a_restore_copy_supplies_the_path_of_a_session_without_one() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let recorded = dir.path().join("scene.blend");
    let mut file = Blend::from_reader(factory()?.exact_save(), 1 << 30)?;
    let (old, offset) = {
        let global = file.ids("GLOB").next().unwrap();
        (global.old(), global.field("filename").unwrap().offset())
    };
    let text = recorded.to_string_lossy();
    file.data_mut(old)?[offset..offset + text.len()].copy_from_slice(text.as_bytes());
    let copy = dir.path().join("copies");
    std::fs::create_dir(&copy)?;
    let copy = copy.join("rollback.blend");
    std::fs::write(&copy, file.as_bytes())?;
    let mut engine = NativeEngine::new()?;
    assert_eq!(engine.file_open_copy(&copy)?, 3);
    assert_eq!(engine.file_path(), text);
    Ok(())
}

#[test]
fn edits_survive_a_document_directory_that_cannot_hold_temporaries() -> Result<()> {
    let mut engine = factory()?;
    let dir = tempfile::tempdir()?;
    let gone = dir.path().join("missing").join("scene.blend");
    engine.file_set_filepath(Some(&gone.to_string_lossy()))?;
    engine.frame_set(12)?;
    assert_eq!(engine.snapshot().root_record().frame, 12);
    Ok(())
}

/// A triangle without UVs whose textured material is bound by its mesh slot
/// or by an entity override.
fn textured_triangle(overridden: bool) -> Result<ba_data_abi::scene_graph::Snapshot> {
    use ba_data_abi::scene_graph::{Entity, MaterialGraph, Mesh, Scene};
    let mut scene = Scene::default();
    let asset = scene
        .assets
        .intern_encoded(vec![std::borrow::Cow::Borrowed(&b"texture"[..])])
        .map_err(ShimError::value)?;
    let mut textured = MaterialGraph::principled([0.5; 3]);
    textured.nodes.insert(
        99,
        ba_data_abi::scene_graph::shader::Node {
            ty: "image_texture",
            params: [
                (
                    "alpha_type",
                    ba_data_abi::scene_graph::shader::Value::Enum("auto".into()),
                ),
                (
                    "colorspace",
                    ba_data_abi::scene_graph::shader::Value::Str("sRGB".into()),
                ),
                ("filename", ba_data_abi::scene_graph::shader::Value::Asset(asset)),
            ]
            .into(),
        },
    );
    let surface = textured
        .nodes
        .iter()
        .find(|(_, node)| node.ty == "principled_bsdf")
        .map(|(id, _)| *id)
        .unwrap();
    textured
        .nodes
        .get_mut(&surface)
        .unwrap()
        .params
        .remove("base_color");
    textured.links.push(ba_data_abi::scene_graph::shader::Link {
        src: 99,
        out: "color",
        dst: surface,
        inlet: "base_color",
    });
    scene.materials.insert([5; 16], textured);
    let mut entity = Entity::new([2; 16]);
    entity.geometry = [1; 16];
    if overridden {
        scene
            .materials
            .insert([6; 16], MaterialGraph::principled([0.5; 3]));
        entity.override_slots = scene
            .resources
            .raw(1, vec![5; 16])
            .map_err(ShimError::value)?;
    }
    scene.meshes.insert(
        [1; 16],
        Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            slots: vec![if overridden { [6; 16] } else { [5; 16] }],
            ..Default::default()
        },
    );
    scene.entities.insert([2; 16], entity);
    scene.build().map_err(ShimError::value)
}

#[test]
fn a_stack_on_a_mesh_with_a_textured_override_gets_a_uv_stream() -> Result<()> {
    let graph = textured_triangle(true)?;
    let grow = |mesh: &eval::GpuMesh, _: i32| -> Result<eval::GpuMeshOutput> {
        Ok(eval::GpuMeshOutput {
            positions: mesh.positions.clone(),
            normals: vec![],
            faces: vec![vec![0, 1, 2]],
            adapter: String::new(),
        })
    };
    let next = eval::evaluate_mesh_with_hook(&graph, [2; 16], &grow, 1)?;
    assert_eq!(next.mesh_view([1; 16]).unwrap().uv.unwrap().len(), 3);
    Ok(())
}

#[test]
fn a_stack_that_adds_faces_to_a_textured_mesh_gets_a_uv_stream() -> Result<()> {
    let graph = textured_triangle(false)?;
    let grow = |mesh: &eval::GpuMesh, _: i32| -> Result<eval::GpuMeshOutput> {
        Ok(eval::GpuMeshOutput {
            positions: mesh.positions.clone(),
            normals: vec![],
            faces: vec![vec![0, 1, 2]],
            adapter: String::new(),
        })
    };
    let next = eval::evaluate_mesh_with_hook(&graph, [2; 16], &grow, 1)?;
    assert_eq!(next.mesh_view([1; 16]).unwrap().uv.unwrap().len(), 3);
    let collapse = |mesh: &eval::GpuMesh, _: i32| -> Result<eval::GpuMeshOutput> {
        Ok(eval::GpuMeshOutput {
            positions: mesh.positions.clone(),
            normals: vec![],
            faces: vec![vec![0, 0, 1]],
            adapter: String::new(),
        })
    };
    assert!(eval::evaluate_mesh_with_hook(&next, [2; 16], &collapse, 1).is_err());
    Ok(())
}

#[test]
fn field_edits_preserve_live_handles_and_publish_only_valid_candidates() -> Result<()> {
    use std::sync::atomic::AtomicBool;
    let mut engine = factory()?;
    let cube = engine.find(Kind::Object, "Cube")?;
    let camera = engine.find(Kind::Object, "Camera")?;
    let cache = engine.create_modifier(cube, "MESH_CACHE", "Playback")?;
    let mut table = HandleTable::default();
    let token = table.encode(&engine, cache)?;
    engine.keyframe_insert(camera, "location", 0, Some(1.))?;
    engine.note_animated_write(camera, "location", 0);
    let notes = engine.animated_writes();
    assert!(!notes.is_empty());

    let reject = Arc::new(AtomicBool::new(false));
    let check = reject.clone();
    engine.set_gpu_stack(
        cube,
        Some(Arc::new(move |mesh: &eval::GpuMesh, _: i32| {
            if check.load(Ordering::Relaxed) {
                return Err(ShimError::invalid("rejected candidate"));
            }
            Ok(eval::GpuMeshOutput {
                positions: mesh
                    .positions
                    .iter()
                    .map(|p| [p[0] + 1., p[1], p[2]])
                    .collect(),
                faces: mesh.faces.clone(),
                normals: vec![],
                adapter: "test".into(),
            })
        })),
    )?;
    let generation = engine.file_generation();
    let moved = engine.evaluated_mesh_named("Cube")?.positions;
    let mut sub = engine.subscribe("fields");
    let batch = |engine: &NativeEngine| -> Result<FieldEdits> {
        let mut changes = engine.field_edits();
        let playback = engine.value(cache)?;
        changes.int(playback.field("type").unwrap(), 2)?;
        changes.text(playback.field("filepath").unwrap(), "//guides.pc2")?;
        Ok(changes)
    };
    let before = engine.checkpoint();
    let stale = batch(&engine)?;
    reject.store(true, Ordering::Relaxed);
    assert!(engine.apply_fields(batch(&engine)?).is_err());
    assert_eq!(engine.exact_save(), before.exact_save());
    assert_eq!(engine.snapshot().root(), before.snapshot().root());
    assert!(sub.try_recv().is_none());

    reject.store(false, Ordering::Relaxed);
    engine.transaction(|candidate| candidate.apply_fields(batch(candidate)?))?;
    assert_eq!(sub.try_recv().unwrap().root, engine.snapshot().root());
    assert!(sub.try_recv().is_none());
    assert_eq!(engine.file_generation(), generation);
    assert_eq!(table.decode(&engine, token)?, cache);
    assert_eq!(engine.value(cache)?.string("filepath"), "//guides.pc2");
    assert_eq!(engine.value(camera)?.id_name(), "Camera");
    assert_eq!(engine.animated_writes(), notes);
    assert_eq!(engine.evaluated_mesh_named("Cube")?.positions, moved);
    assert_eq!(engine.apply_fields(stale).unwrap_err().kind, RNA_REMOVED);
    let mut bad = engine.field_edits();
    assert!(
        bad.detach(engine.value(cube)?.field("data").unwrap())
            .is_err()
    );
    assert!(
        bad.int(engine.value(cube)?.field("id.us").unwrap(), 0)
            .is_err()
    );
    let other = NativeEngine::from_bytes(engine.exact_save())?;
    let foreign = other.find_modifier(other.find(Kind::Object, "Cube")?, "Playback")?;
    assert!(
        bad.int(other.value(foreign)?.field("type").unwrap(), 1)
            .is_err()
    );
    assert!(sub.try_recv().is_none());
    Ok(())
}

#[test]
fn lamp_spread_and_temperature_and_is_dirty_work() -> Result<()> {
    let mut engine = factory()?;
    let light = engine.create(Kind::Light, "Key")?;
    assert!(!engine.is_dirty());
    engine.defer_edit_no_flush(|engine| {
        engine.set_json(light, "spread", serde_json::json!(1.25))?;
        engine.set_json(light, "temperature", serde_json::json!(3200.0))?;
        engine.set_json(light, "use_temperature", serde_json::json!(true))?;
        assert!(engine.is_dirty());
        Ok(())
    })?;
    assert!(engine.is_dirty());
    assert_eq!(engine.get_json(light, "spread")?, serde_json::json!(1.25));
    assert_eq!(
        engine.get_json(light, "temperature")?,
        serde_json::json!(3200.0)
    );
    assert_eq!(
        engine.get_json(light, "use_temperature")?,
        serde_json::json!(true)
    );
    let data = engine
        .document()
        .lights()
        .find(|light| light.name == "Key")
        .ok_or_else(|| ShimError::missing("Key light"))?;
    assert!((data.area_spread - 1.25).abs() < 1e-6);
    assert!((data.temperature - 3200.0).abs() < 1e-3);
    assert!(data.use_temperature);
    engine.flush_deferred()?;
    assert!(!engine.is_dirty());
    Ok(())
}

#[test]
fn strip_fluid_trailer_accepts_basim001_v1_and_v2_with_actors() -> Result<()> {
    fn wrap_basim(blend: &[u8], payload: &[u8], version: u32, declared_blend_len: u64) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&version.to_le_bytes());
        body.extend_from_slice(&declared_blend_len.to_le_bytes());
        // Minimal trailing index bytes (e.g. empty/actor track counts).
        body.extend_from_slice(&[0u8; 16]);
        let mut out = Vec::with_capacity(blend.len() + payload.len() + body.len() + 12);
        out.extend_from_slice(blend);
        out.extend_from_slice(payload);
        out.extend_from_slice(&body);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BASIM001");
        out
    }

    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.blend");
    let mut engine = NativeEngine::init_default(false)?;
    engine.file_save(&base_path, false, false)?;
    let blend = std::fs::read(&base_path).unwrap();
    let actor_blob = b"FAKE_BAKED_ACTOR_EVAL_PAYLOAD";

    let v1 = wrap_basim(&blend, actor_blob, 1, blend.len() as u64);
    assert_eq!(super::strip_fluid_trailer(&v1), blend.as_slice());

    let v2 = wrap_basim(&blend, actor_blob, 2, blend.len() as u64);
    assert_eq!(super::strip_fluid_trailer(&v2), blend.as_slice());

    // Unknown version and out-of-bounds blend prefix are left untouched.
    let v3 = wrap_basim(&blend, actor_blob, 3, blend.len() as u64);
    assert_eq!(super::strip_fluid_trailer(&v3).len(), v3.len());
    let oob = wrap_basim(&blend, actor_blob, 2, (blend.len() + actor_blob.len() + 1) as u64);
    assert_eq!(super::strip_fluid_trailer(&oob).len(), oob.len());

    // Opening a real .blend carrying a BASIM001 v2 trailer must succeed
    // instead of failing in ba-blend with `invalid blend: bad end block`.
    let v2_path = dir.path().join("baked_actors.blend");
    std::fs::write(&v2_path, &v2).unwrap();
    let mut reopened = NativeEngine::init_default(false)?;
    reopened.file_open_copy(&v2_path)?;
    Ok(())
}
