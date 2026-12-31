//! P-OB-4..6: native SDNA authoring, evaluation and library closure.
//! Registered in ba-core as well as the isolated Tear workspace.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn native_authoring_properties() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "-p",
                "ba-core",
                "--test",
                "pbt_oblit_pr4"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod native {
    use ba_data_abi::blend::{
        Blend, Compression,
        linker::{self, Mode},
        writer,
    };
    use ba_core::dom::{
        Kind, NativeEngine, RNA_RANGE, RNA_READ_ONLY, RNA_REMOVED, RNA_VALUE, ResetSpec, Result,
        ShimError,
    };
    use std::sync::OnceLock;
    const TRIALS: usize = 1024;
    fn fixture() -> &'static [u8] {
        static DATA: OnceLock<Vec<u8>> = OnceLock::new();
        DATA.get_or_init(|| {
            ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap()
        })
    }
    fn cases(test: impl Fn(usize, u32) -> Result<()> + Sync) {
        std::thread::scope(|scope| {
            for lane in 0..2 {
                let f = &test;
                scope.spawn(move || {
                    for i in (lane..TRIALS).step_by(2) {
                        let mut r = (i as u32).wrapping_add(0x843b_5927);
                        r ^= r << 13;
                        r ^= r >> 17;
                        r ^= r << 5;
                        f(i, r).unwrap_or_else(|err| panic!("case {i}, seed {r}: {err}"));
                    }
                });
            }
        });
    }

    #[test]
    fn p_ob_4_lossless_edit_and_rollback() {
        cases(|i, r| {
            let mut engine = NativeEngine::from_bytes(fixture())?;
            assert_eq!(engine.exact_save(), fixture());
            let before = engine.checkpoint();
            let cube = engine.find(Kind::Object, "Cube")?;
            let xyz = [(r as i32) as f32 / 65536., (i + 1) as f32, -1.];
            engine.set_vec(cube, "location", &xyz)?;
            let saved = engine.exact_save();
            assert_ne!(saved, fixture());
            assert_eq!(saved.len(), fixture().len());
            let reopened = NativeEngine::from_bytes(saved)?;
            assert_eq!(reopened.exact_save(), saved);
            assert_eq!(
                reopened
                    .document()
                    .get(cube.old())
                    .unwrap()
                    .floats::<3>("loc"),
                xyz
            );
            let graph = reopened.snapshot();
            // Live engines preserve document_id/namespace across edits so incremental
            // Cycles sync stays warm; a fresh open derives its ID from saved bytes.
            assert_eq!(
                ba_core::scene::entities(&graph).count(),
                ba_core::scene::entities(&engine.snapshot()).count()
            );
            assert!(ba_core::scene::entities(&engine.snapshot()).any(|e| [
                e.transform[3],
                e.transform[7],
                e.transform[11]
            ] == xyz));
            let descriptor = graph.descriptor();
            let mut payload = Vec::new();
            let mut payload_len = 0u64;
            for slab in graph.slabs() {
                payload.extend_from_slice(slab.bytes());
                payload_len += slab.entry.byte_len;
            }
            let parsed = ba_data_abi::scene_graph::Snapshot::read_payloads(
                &descriptor,
                payload.as_slice(),
                payload_len,
            )
            .unwrap();
            assert_eq!(parsed.root(), graph.root());
            assert_eq!(parsed.descriptor(), descriptor);
            assert_eq!(
                ba_core::scene::rebuild(&graph)?.build().unwrap().root(),
                graph.root()
            );
            assert!(ba_core::scene::entities(&graph).any(|e| [
                e.transform[3],
                e.transform[7],
                e.transform[11]
            ] == xyz));
            assert!(engine.diff(&before).authored_changed);
            assert!(
                engine
                    .transaction(|staged| {
                        staged.frame_set(9)?;
                        Err::<(), _>(ShimError::value("abort"))
                    })
                    .is_err()
            );
            assert_eq!(engine.exact_save(), reopened.exact_save());
            engine.restore(&before)?;
            assert_eq!(engine.exact_save(), fixture());
            assert_eq!(engine.snapshot().root(), before.snapshot().root());
            Ok(())
        });
    }
    #[test]
    fn p_ob_5_handles_validation_and_frames() {
        cases(|i, r| {
            let mut engine = NativeEngine::from_bytes(fixture())?;
            let name = format!("Actor.{i}");
            let ob = engine.create_object(&name, None)?;
            let camera = engine.find(Kind::Camera, "Camera")?;
            let before = engine.checkpoint();
            assert_eq!(
                engine
                    .set_vec(ob, "location", &[f32::NAN, 0., 0.])
                    .unwrap_err()
                    .kind,
                RNA_VALUE
            );
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(
                    engine.set_f64(camera, "lens", bad).unwrap_err().kind,
                    RNA_VALUE
                );
            }
            assert_eq!(
                engine.set_f64(camera, "lens", -1.).unwrap_err().kind,
                RNA_RANGE
            );
            assert_eq!(
                engine.set_str(ob, "type", "MESH").unwrap_err().kind,
                RNA_READ_ONLY
            );
            assert_eq!(engine.exact_save(), before.exact_save());
            let frame = (r % 5001) as i32 - 2500;
            engine.set_vec(ob, "location", &[frame as f32, 2., 3.])?;
            assert_eq!(engine.resolve(&format!("D.objects[\"{name}\"]"))?, ob);
            engine.frame_set(frame)?;
            engine.depsgraph_update()?;
            let graph = engine.snapshot();
            assert_eq!(graph.root_record().frame, frame);
            assert!(
                ba_core::scene::entities(&graph).any(|e| e.transform[3] == frame as f32
                    && e.transform[7] == 2.
                    && e.transform[11] == 3.)
            );
            engine.remove(ob)?;
            assert_eq!(engine.value(ob).err().unwrap().kind, RNA_REMOVED);
            assert!(engine.find(Kind::Object, &name).is_err());
            assert_eq!(ba_core::scene::entities(&engine.snapshot()).count(), 3);
            Ok(())
        });
    }
    // Walk every pointer field of every newly copied typed block. A pointer
    // must stay inside the merged closure (or reference an existing linked
    // target), never fall back to an original source or unrelated target block.
    fn check_references(doc: &Blend<'_>, target: &Blend<'_>) {
        use std::collections::HashSet;
        let target_olds: HashSet<u64> = target.blocks().iter().map(|b| b.old).collect();
        let new_olds: HashSet<u64> = doc
            .blocks()
            .iter()
            .map(|b| b.old)
            .filter(|old| !target_olds.contains(old))
            .collect();
        assert!(!new_olds.is_empty());
        let linked_target = |ptr: u64| -> bool {
            if !target_olds.contains(&ptr) {
                return false;
            }
            let Some(block) = doc.block(ptr) else {
                return false;
            };
            if block.code == *b"LI\0\0" {
                return true;
            }
            let Some(value) = doc.get(ptr) else {
                return false;
            };
            let id = if value.ty() == "ID" {
                Some(value)
            } else {
                value.field("id")
            };
            id.is_some_and(|id| id.ty() == "ID" && id.ptr("lib") != 0)
        };
        fn walk(
            doc: &Blend<'_>,
            new_olds: &std::collections::HashSet<u64>,
            linked_target: &dyn Fn(u64) -> bool,
            ty: usize,
            data: &[u8],
        ) {
            let dna = doc.dna();
            for field in &dna.structure(ty).unwrap().fields {
                let payload = &data[field.offset..field.offset + field.size];
                if field.pointer {
                    for bytes in payload.chunks_exact(dna.pointer_size()) {
                        let ptr = dna.endian().u64(bytes.try_into().unwrap());
                        assert!(
                            ptr == 0 || new_olds.contains(&ptr) || linked_target(ptr),
                            "stale {} at {ptr:x}",
                            dna.field_name(field)
                        );
                    }
                } else if let Some(inner) = dna.find(dna.type_name(field.ty)) {
                    for child in payload.chunks_exact(dna.type_size(field.ty)) {
                        walk(doc, new_olds, linked_target, inner, child);
                    }
                }
            }
        }
        for b in doc
            .blocks()
            .iter()
            .filter(|b| b.sdna != 0 && !target_olds.contains(&b.old))
        {
            let width = doc.dna().structure(b.sdna).unwrap().size;
            for row in doc.payload(b).chunks_exact(width) {
                walk(doc, &new_olds, &linked_target, b.sdna, row);
            }
        }
    }
    #[test]
    fn p_ob_6_transitive_relocation_and_collisions() {
        let bytes = writer::Scene {
            materials: vec![writer::Shader::default()],
            meshes: vec![writer::MeshObject {
                name: "Triangle".into(),
                geometry: writer::Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                    edges: vec![[0, 1], [1, 2], [2, 0]],
                    face_offsets: vec![0, 3],
                    corner_verts: vec![0, 1, 2],
                    material_indices: vec![0],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode(Compression::Raw)
        .unwrap();
        let source = Blend::parse(&bytes).unwrap();
        let root = source
            .ids("OB")
            .find(|v| v.id_name() == "Triangle")
            .unwrap()
            .old();
        let target = Blend::parse(include_bytes!(
            "../../crates/ba-core/tests/fixtures/eval/eval.blend"
        ))
        .unwrap();
        assert!(target.ids("OB").all(|v| v.id_name() != "Triangle"));
        assert!(target.ids("ME").all(|v| v.id_name() != "Triangle"));
        assert!(target.block(root).is_none());
        let base_ob = target.ids("OB").count();
        let base_me = target.ids("ME").count();
        let base_ma = target.ids("MA").count();
        let base_ca = target.ids("CA").count();
        let base_la = target.ids("LA").count();
        let base_libraries = target.libraries().count();
        cases(|i, r| {
            let mut variant = Blend::parse(&bytes)?;
            let xyz = [i as f32, (r as i32) as f32 / 1024., 3.];
            variant.set_location(root, xyz)?;
            let mode = [Mode::Append, Mode::Link, Mode::Override][i % 3];
            let path = format!("//kit-{r}.blend");
            let merged = linker::merge(&target, &variant, &path, &[root, root], mode)?;
            assert_eq!(merged.roots[0], merged.roots[1]);
            let doc = Blend::parse(&merged.bytes)?;
            check_references(&doc, &target);
            let ob = doc.get(merged.roots[0]).unwrap();
            assert_eq!(ob.floats::<3>("loc"), xyz);
            assert_eq!(ob.id_name(), "Triangle");
            let mesh = ob.follow("data").unwrap();
            assert_ne!(mesh.old(), source.get(root).unwrap().ptr("data"));
            assert_eq!(doc.mesh(mesh.old())?.positions.len(), 3);
            let mat = doc.get(mesh.pointers("mat").next().unwrap()).unwrap();
            let tree = mat.follow("nodetree").unwrap();
            let nodes: std::collections::HashSet<_> = tree.list("nodes").map(|n| n.old()).collect();
            assert_eq!(nodes.len(), 5);
            for link in tree.list("links") {
                assert!(
                    nodes.contains(&link.ptr("fromnode")) && nodes.contains(&link.ptr("tonode"))
                );
                assert!(link.follow("fromsock").is_some() && link.follow("tosock").is_some());
            }
            assert_eq!(ob.ptr("id.lib") != 0, mode == Mode::Link);
            if mode == Mode::Override {
                assert_ne!(ob.ptr("id.override_library"), 0);
                let original = ob
                    .follow("id.override_library")
                    .unwrap()
                    .follow("reference")
                    .unwrap();
                assert_ne!(original.ptr("id.lib"), 0);
                let original_mesh = original.follow("data").unwrap();
                assert_eq!(original_mesh.old(), mesh.old());
                assert_ne!(mesh.ptr("id.lib"), 0);
            } else {
                assert_eq!(ob.ptr("id.override_library"), 0);
            }
            for id in [mesh, mat] {
                assert_eq!(id.ptr("id.lib") != 0, mode != Mode::Append);
                assert_eq!(id.ptr("id.override_library"), 0);
            }
            let ob_copies = if mode == Mode::Override { 2 } else { 1 };
            assert_eq!(doc.ids("OB").count(), base_ob + ob_copies);
            assert_eq!(doc.ids("ME").count(), base_me + 1);
            assert_eq!(doc.ids("MA").count(), base_ma + 1);
            match mode {
                Mode::Append => assert_eq!(doc.libraries().count(), base_libraries),
                Mode::Link | Mode::Override => {
                    assert_eq!(doc.libraries().count(), base_libraries + 1);
                    assert_eq!(doc.libraries().filter(|lib| lib.path == path).count(), 1)
                }
            }
            assert_eq!(doc.ids("CA").count(), base_ca);
            assert_eq!(doc.ids("LA").count(), base_la);
            if mode == Mode::Append {
                // A second copy collides with the first and gets a suffix.
                let again = linker::merge(&doc, &variant, &path, &[root], mode)?;
                let twice = Blend::parse(&again.bytes)?;
                check_references(&twice, &doc);
                assert_eq!(twice.get(again.roots[0]).unwrap().id_name(), "Triangle.001");
                for code in ["OB", "ME", "MA"] {
                    let mut names: Vec<_> = twice.ids(code).map(|v| v.id_name()).collect();
                    let total = names.len();
                    names.sort_unstable();
                    names.dedup();
                    assert_eq!(names.len(), total, "{code}");
                }
            }
            Ok(())
        });
    }
}
