//! P-PC-32..36. Run against the native ba-core library, including its
//! private modifier evaluator, without linking the host FFI test harness.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track7a() {
    assert!(
        std::process::Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--lib",
                "pbt_parity_track7a"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    use super::super::*;
    use crate::blend_bridge::animation;
    use ba_anim::{action, rig::Rig};
    use ba_data_abi::blend::Block;
    use ba_geonodes_gpu::{Array, Subsurf};
    use glam::Mat4;

    const SCENE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
    const HAIR: &[u8] = include_bytes!("../../blood/ba-blend/testdata/surfaces.blend");
    const INSTANCES: &[u8] = include_bytes!("../../blood/ba-blend/testdata/instances.blend");
    const CASES: usize = 1024;

    // Exercise the graph boundary with a real render-only mirror and
    // viewport-only Array. Check against independent copy multiplicities.
    #[test]
    fn pc32_stack_domains() -> Result<()> {
        let file = Blend::parse(SCENE)?;
        let obj = file
            .objects()
            .find(|o| o.name == "Copies")
            .context("copies")?;
        let mut mesh = file.mesh(obj.data)?;
        let mut settings = obj.modifiers[0].clone();
        settings.kind = "SUBSURF".into();
        for i in 0..CASES {
            let mut render = obj.clone();
            let copies = (i % 17 + 2) as u32;
            let viewport_copies = ((i / 17) % 11 + 2) as u32;
            render.modifiers[0].count = Some(copies);
            let other = render
                .modifiers
                .iter_mut()
                .find(|m| !m.show_render)
                .context("viewport array")?;
            other.count = Some(viewport_copies);
            let mut viewport = render.clone();
            animation::viewport_stack(&mut viewport);
            let mut budget = 100_000;
            let a = lower(&file, &mut mesh, &render, &[[1; 16]], None, &mut budget)?;
            let b = lower(&file, &mut mesh, &viewport, &[[1; 16]], None, &mut budget)?;
            assert_eq!(a.indices.len(), 2 * copies as usize);
            assert_eq!(b.indices.len(), (copies * viewport_copies) as usize);
            let levels = (i % 4) as u32;
            settings.levels = Some(levels);
            settings.render_levels = Some(4 - levels);
            settings.show_viewport = i & 4 == 0;
            viewport.modifiers = vec![settings.clone()];
            animation::viewport_stack(&mut viewport);
            let m = &viewport.modifiers[0];
            assert_eq!(m.show_render, i & 4 == 0 && levels != 0);
            assert_eq!(m.render_levels, Some(levels));
            // A one-face corner follows the cubic boundary subdivision
            // recurrence at the isolation depth, not the output level.
            let depth = 1 + (i % 6) as u32;
            let mut boundary = mesh.clone();
            boundary.positions[0][2] = i as f32 / 128.;
            let op = Modifier::Subsurf(Subsurf {
                levels: 1 + (i % 3) as u32,
                simple: false,
            });
            let result = evaluate(&boundary, &[Step::Subdivision(op, depth)], &mut budget)?;
            let [mut a, mut b, mut c] = [0, 1, 2].map(|idx| Vec3::from(boundary.positions[idx]));
            for _ in 0..depth {
                (a, b, c) = (a * 0.75 + (b + c) * 0.125, (a + b) * 0.5, (a + c) * 0.5);
            }
            assert!(a.abs_diff_eq(Vec3::from(result.positions[0]), 2e-6));
            if m.show_render {
                let op = Modifier::Subsurf(Subsurf {
                    levels: m.render_levels.unwrap(),
                    simple: true,
                });
                let sub = evaluate(&mesh, &[Step::Geometry(op, None)], &mut budget)?;
                assert_eq!(sub.face_count(), 3 * 4usize.pow(levels - 1));
            }
        }
        Ok(())
    }

    // Build a real ID placeholder and a Library BHead using the fixture's
    // SDNA. The rig is available only in the provider's file, not the root.
    fn linked_root(file: &Blend<'_>, name: &str) -> Result<Vec<u8>> {
        let mut bytes = file.header().encode()?;
        let dna = file.dna();
        let id = dna.find("ID").unwrap();
        let lib = dna.find("Library").unwrap();
        let mut library = vec![0; dna.structure(lib).unwrap().size];
        let mut object = vec![0; dna.structure(id).unwrap().size];
        let offset = dna.field(id, "name").unwrap().offset;
        library[offset..offset + 6].copy_from_slice(b"LIShot");
        let path = dna
            .field(lib, "filepath")
            .or_else(|| dna.field(lib, "name"))
            .unwrap()
            .offset;
        let value = b"//master.blend";
        library[path..path + value.len()].copy_from_slice(value);
        let label = format!("OB{name}");
        object[offset..offset + label.len()].copy_from_slice(label.as_bytes());
        let pointer = dna.field(id, "lib").unwrap().offset;
        object[pointer..pointer + 8].copy_from_slice(&100u64.to_le_bytes());
        for (code, old, sdna, data) in [
            (*b"LI\0\0", 100, lib, library),
            (*b"ID\0\0", 200, id, object),
        ] {
            let block = Block {
                code,
                old,
                sdna,
                count: 1,
                len: data.len(),
                start: 0,
            };
            bytes.extend(block.encode(file.header())?);
            bytes.extend(data);
        }
        for b in file
            .blocks()
            .iter()
            .filter(|b| matches!(&b.code, b"DNA1" | b"ENDB"))
        {
            bytes.extend(b.encode(file.header())?);
            bytes.extend(file.payload(b));
        }
        Ok(bytes)
    }

    #[test]
    fn pc33_linked_pose_nla_bendy_and_twist() -> Result<()> {
        let mut master = Blend::parse(SCENE)?;
        let root = linked_root(&master, "Rig")?;
        let root = Blend::parse(&root)?;
        let mut provider = std::collections::HashMap::from([(
            "master.blend".to_owned(),
            master.as_bytes().to_vec(),
        )]);
        let graph = ba_data_abi::blend::linked::LinkedGraph::resolve(
            &root,
            ba_data_abi::blend::linked::ResolveOptions::with_root("scene.blend"),
            &mut provider,
        )?;
        assert_eq!(graph.files.len(), 2, "{:?}", graph.root().libraries);
        let bone = master.armatures().next().unwrap().bone("Bone").unwrap().old;
        let segment = master
            .get(bone)
            .unwrap()
            .field("segments")
            .unwrap()
            .offset();
        let actions: Vec<_> = master.actions().collect();
        let mut nla =
            action::anim_data(master.ids("OB").find(|v| v.id_name() == "Rig").unwrap()).unwrap();
        nla.tracks = vec![ba_data_abi::blend::rig::NlaTrack {
            flags: 0,
            strips: vec![ba_data_abi::blend::rig::NlaStrip {
                action: nla.action,
                slot_handle: nla.slot_handle,
                start: 5.,
                end: 9.,
                actstart: 1.,
                actend: 3.,
                repeat: 1.,
                scale: 2.,
                influence: 1.,
                blend_mode: 0,
                extend_mode: 2,
                flags: 0,
                blend_in: 0.,
                blend_out: 0.,
            }],
        }];
        nla.action = 0;
        let mut twist = Blend::parse(HAIR)?;
        let owner = twist
            .ids("OB")
            .find(|v| v.id_name() == "Twist Rig")
            .unwrap();
        let channel = owner
            .follow("pose")
            .unwrap()
            .list("chanbase")
            .find(|v| v.string("name") == "control")
            .unwrap();
        let (owner, ptr, offset) = (
            owner.old(),
            channel.old(),
            channel.field("quat").unwrap().offset(),
        );
        let key = (r#"pose.bones["Bone"].location"#.to_owned(), 0);
        for i in 0..CASES {
            let t = (i as f32 + 0.5) / CASES as f32;
            let segments = 2 + (i % 8) as i16;
            master.data_mut(bone)?[segment..segment + 2].copy_from_slice(&segments.to_le_bytes());
            let values = action::evaluate(&nla, &actions, 5. + 4. * t, &Default::default())?;
            assert!((values[&key] - 2. * t).abs() < 1e-5);
            let files = [
                Blend::parse(root.as_bytes())?,
                Blend::parse(master.as_bytes())?,
            ];
            let linked = Rig::read_linked(&graph, &files, "Rig", &["Skin"])?;
            assert_eq!(linked.palette_rest().len(), segments as usize + 2);
            let time = 1. + values[&key];
            let sample = linked.evaluate(time)?;
            let direct = Rig::read(&master, "Rig", &["Skin"])?.evaluate(1. + 2. * t)?;
            assert_eq!(sample.bones, direct.bones);
            let angle = 5.8 * t - 2.9;
            let q = glam::Quat::from_rotation_y(angle);
            twist.patch_in(owner, ptr, offset, &[q.w, q.x, q.y, q.z])?;
            let rig = Rig::read(&twist, "Twist Rig", &[])?;
            let index = rig.pose().names()["follow"];
            let rest = Mat4::from_cols_array_2d(&rig.pose().armature().bones[index].rest);
            assert!(
                rig.evaluate(time)?.bones[index]
                    .abs_diff_eq(rest * Mat4::from_rotation_y(-0.375 * angle), 1e-5)
            );
        }
        Ok(())
    }

    #[test]
    fn pc34_layer_exclusion_and_hair_components() -> Result<()> {
        let instances = Blend::parse(INSTANCES)?;
        let mut members: Vec<_> = instances.objects().collect();
        let empty = members.iter().position(|o| o.name == "Instance").unwrap();
        let roots = std::collections::HashSet::from([members[empty].old]);
        let original = instances.collection_instances(&members, &roots)?[0].matrix;
        let x = members[empty].matrix_world[3][0];
        let mut file = Blend::parse(HAIR)?;
        let root = file
            .ids("SC")
            .next()
            .unwrap()
            .list("view_layers")
            .next()
            .unwrap()
            .list("layer_collections")
            .next()
            .unwrap();
        let field = root.field("flag").unwrap();
        let (old, at, len) = (root.old(), field.offset(), field.bytes().len());
        let emitter = file.objects().find(|o| o.name == "Emitter").unwrap();
        let mut plane = file.mesh(emitter.data)?;
        let settings = file
            .get(emitter.modifiers[0].old)
            .unwrap()
            .follow("psys")
            .unwrap()
            .follow("part")
            .unwrap();
        let (part, scale) = (
            settings.old(),
            settings.field("rad_scale").unwrap().offset(),
        );
        for i in 0..CASES {
            let delta = i as f32 / 128. - 4.;
            members[empty].matrix_world[3][0] = x + delta;
            let placed = instances.collection_instances(&members, &roots)?;
            assert_eq!(placed.len(), 1);
            assert!((placed[0].matrix[3][0] - original[3][0] - delta).abs() < 1e-5);
            let flags = ((i as u32 & 15) << 4).to_le_bytes();
            file.data_mut(old)?[at..at + len].copy_from_slice(&flags[..len]);
            let diameter = 0.01 + (i as f32) / 65536.;
            file.patch_f32(part, scale, &[diameter])?;
            let mut objects: Vec<_> = file.objects().collect();
            animation::sample(&file, &mut objects, 1.);
            let ob = objects.iter().find(|o| o.old == emitter.old).unwrap();
            assert_eq!(ob.visibility.hide_render, i & 1 != 0);
            let mut mesh_only = ob.clone();
            animation::viewport_stack(&mut mesh_only);
            let render = lower(&file, &mut plane, ob, &[[1; 16]], None, &mut 4096)?;
            let viewport = lower(&file, &mut plane, &mesh_only, &[[1; 16]], None, &mut 4096)?;
            assert_eq!(viewport.positions, plane.positions);
            assert_eq!(render.positions.len() - viewport.positions.len(), 54);
            let roots = &render.positions[viewport.positions.len()..];
            assert!((Vec3::from(roots[0]).distance(Vec3::from(roots[3])) - diameter).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn pc35_curve_and_glyph_scale_covariance() -> Result<()> {
        let mut file = Blend::parse(HAIR)?;
        let mut curve = Blend::parse(INSTANCES)?;
        let text = file.objects().find(|o| o.name == "Text").unwrap().data;
        let tube = curve.objects().find(|o| o.name == "Tube").unwrap().data;
        let at = file.get(text).unwrap().field("ext1").unwrap().offset();
        let radius = curve.get(tube).unwrap().field("ext2").unwrap().offset();
        let tube_object = curve.objects().find(|o| o.name == "Tube").unwrap().old;
        let path =
            ba_data_abi::blend::curves::DeformPath::read(&curve, tube_object).context("deformation path")?;
        assert!((path.length() - 2.).abs() < 1e-5);
        for i in 0..CASES {
            let t = i as f32 / 768. - 0.125;
            let (p, rotation, _) = path.sample(t).context("curve sample")?;
            assert!((p[2] - 2. * t).abs() < 1e-5 && rotation.iter().all(|x| x.is_finite()));
            let r = 0.02 + i as f32 / 4096.;
            file.patch_f32(text, at, &[r])?;
            curve.patch_f32(tube, radius, &[r])?;
            let glyph = ba_data_abi::blend::font::tessellate(&file, text).context("glyph")?;
            let path = ba_data_abi::blend::curves::tessellate(&curve, tube).context("curve")?;
            for (source, axis, span) in [(glyph, 2, 2. * r), (path, 0, 2. * r)] {
                let output = geometry::lower_owned(source, vec![[1; 16]])?;
                let (lo, hi) = output
                    .positions
                    .iter()
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), p| {
                        (a.min(p[axis]), b.max(p[axis]))
                    });
                assert!((hi - lo - span).abs() < 1e-5);
                assert!(output.normals.iter().flatten().all(|x| x.is_finite()));
                assert!(!output.indices.is_empty());
            }
        }
        Ok(())
    }

    // Batch all independent inputs in one dispatch so CI doesn't issue
    // thousands of tiny synchronous GPU readbacks.
    #[test]
    fn pc36_parallel_normals_and_device_array() -> Result<()> {
        let mut m = Mesh {
            face_offsets: vec![0],
            ..Default::default()
        };
        let mut topology = Topology::default();
        for i in 0..CASES {
            let x = i as f32 / 256.;
            let y = ((i * 67) % 127) as f32 / 32.;
            let v = m.positions.len() as i32;
            m.positions
                .extend([[x, y, 0.], [x + 1., y, 0.25], [x, y + 1., x]]);
            m.corner_verts.extend([v, v + 1, v + 2]);
            m.face_offsets.push(v + 3);
            topology.push(&[v as u32, v as u32 + 1, v as u32 + 2]);
        }
        let serial = geometry::face_normals(&m, 1);
        for workers in [2, 3, 8] {
            let parallel = geometry::face_normals(&m, workers);
            for (a, b) in serial.iter().zip(parallel) {
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
            }
        }
        let positions = m.positions.into_iter().map(Vec3::from).collect::<Vec<_>>();
        let evaluate = |e: &Engine| -> Result<_> {
            let cage = Cage::new(e, &positions, topology.clone(), &[])?;
            let op = Array {
                count: 4,
                constant: Vec3::new(0.25, -1., 0.5),
                relative: Vec3::ZERO,
                object: Mat4::IDENTITY,
                merge: None,
            };
            let out = op.apply(e, &cage)?;
            Ok((out.topology.indices.clone(), e.download(&out.positions)?))
        };
        let reference = evaluate(&Engine::cpu())?;
        let engine = Engine::auto();
        eprintln!("P-PC-36 adapter: {}", engine.adapter_name());
        if std::env::var_os("BA_REQUIRE_GPU").is_some() {
            assert!(engine.is_gpu());
        }
        let actual = evaluate(&engine)?;
        assert_eq!(actual, reference);
        for (i, point) in actual.1.iter().enumerate() {
            let offset = Vec3::new(0.25, -1., 0.5) * (i / positions.len()) as f32;
            assert_eq!(point.truncate(), positions[i % positions.len()] + offset);
        }
        Ok(())
    }
}
