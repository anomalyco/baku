//! Native library tests run inside the cage evaluator. The small 5.3 fixture
//! contains one triangular scatter emitter (unit area), a procedural grid and a level-one
//! Multires cube. cube293 contains the legacy cube ME, light, DATA and SDNA blocks.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track8a() {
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
                "pbt_parity_track8a"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    use super::super::*;
    use ba_blend::pose::{CHILD_OF, Constraint, DAMPED_TRACK};
    use ba_scene_graph::{Entity, MaterialGraph, Scene};
    use glam::Mat4;
    const TRIALS: usize = 1024;
    const DATA: &[u8] = include_bytes!("../../crates/ba-blend/tests/geometry.blend");
    const OLD: &[u8] = include_bytes!("../../crates/ba-blend/tests/cube293.blend");

    fn snapshot(mesh: RenderMesh) -> Result<Scene> {
        let mut scene = Scene::default();
        let mut entity = Entity::new([1; 16]);
        entity.geometry = [2; 16];
        for &slot in &mesh.slots {
            scene
                .materials
                .insert(slot, MaterialGraph::principled([0.5; 3]));
        }
        scene.meshes.insert(entity.geometry, mesh);
        scene.entities.insert(entity.id, entity);
        crate::scene::rebuild(&scene.build()?)
    }

    #[test]
    fn pc41_fillet_loop_domains() -> Result<()> {
        let file = Blend::parse(DATA)?;
        let mut cube = file.mesh(file.objects().find(|o| o.name == "Sculpt").unwrap().data)?;
        cube.material_indices = (0..6).collect();
        // Extruded L with a diagonal spoke meeting each reflex sector.
        let mut prism = Mesh {
            face_offsets: vec![0],
            ..Default::default()
        };
        for z in [0., 1.] {
            for (x, y) in [(0., 0.), (2., 0.), (2., 1.), (1., 1.), (1., 2.), (0., 2.)] {
                prism.positions.push([x, y, z]);
            }
        }
        let mut face = |indices: [i32; 4]| {
            prism.corner_verts.extend(indices);
            prism.face_offsets.push(prism.corner_verts.len() as i32);
        };
        for quad in [[3, 2, 1, 0], [5, 4, 3, 0], [6, 7, 8, 9], [6, 9, 10, 11]] {
            face(quad);
        }
        for j in 0..6 {
            let k = (j + 1) % 6;
            face([j, k, k + 6, j + 6]);
        }
        stack_geometry::edges(&mut prism)?;
        prism.uvs = prism
            .corner_verts
            .iter()
            .map(|&v| {
                let [x, y, z] = prism.positions[v as usize];
                [0.25 * x + 0.1 * z, 0.25 * y + 0.1 * z]
            })
            .collect();
        let mut plain = Mesh {
            positions: prism.positions.clone(),
            face_offsets: vec![0, 6, 12],
            corner_verts: vec![5, 4, 3, 2, 1, 0, 6, 7, 8, 9, 10, 11],
            ..Default::default()
        };
        plain
            .corner_verts
            .extend_from_slice(&prism.corner_verts[16..]);
        plain.face_offsets.extend((1..=6).map(|i| 12 + i * 4));
        stack_geometry::edges(&mut plain)?;
        plain.uvs = plain
            .corner_verts
            .iter()
            .map(|&v| {
                let [x, y, z] = plain.positions[v as usize];
                [0.25 * x + 0.1 * z, 0.25 * y + 0.1 * z]
            })
            .collect();
        for i in 0..TRIALS {
            let side = 1. + i as f32 / 512.;
            let offset = i as f32 / 2048.;
            // Continuous planar projection; all four corners of the
            // bounding rectangle occur, so it is the exact convex hull.
            cube.sharp_edge = vec![false; cube.edges.len()];
            cube.sharp_edge[i % 12] = true;
            cube.uvs = cube
                .corner_verts
                .iter()
                .map(|&v| {
                    let [x, y, _] = cube.positions[v as usize];
                    [offset + side * (x + 1.) / 4., offset + side * (y + 1.) / 4.]
                })
                .collect();
            let width = 0.005 + i as f32 / 4096.;
            let fan = arc_geometry::apply(
                if i % 2 == 0 { &prism } else { &plain },
                width,
                0.5,
                &BevelGeometryOptions::default(),
                None,
            )
            .context("reflex fan")?;
            assert_eq!(fan.positions.len(), 152);
            assert_eq!(fan.corner_verts.len(), fan.uvs.len());
            let mut fan_uv = std::collections::HashMap::new();
            let mut spread = 0f32;
            for (&id, &uv) in fan.corner_verts.iter().zip(fan.uvs.iter()) {
                if let Some(prev) = fan_uv.insert(id, uv) {
                    assert_eq!(uv, prev);
                }
                assert!(uv.iter().all(|c| (-1e-6..=0.600001).contains(c)));
                if Vec3::from(fan.positions[id as usize]).distance(Vec3::ONE) < 2. * width {
                    spread = spread.max(glam::Vec2::from(uv).distance(glam::Vec2::splat(0.35)));
                }
            }
            assert!(spread > 0.05 * width);
            let segments = 2 + i % 2;
            let op = ba_geonodes_gpu::Bevel::edges(width, segments as u32);
            let mesh = evaluate(
                &cube,
                &[Step::Profile {
                    op,
                    options: BevelGeometryOptions::default(),
                    angle: Some(0.5),
                    weights: None,
                    outer_arc: true,
                    material: Some(6),
                }],
                &mut 8192,
            )?;
            assert_eq!(mesh.uvs.len(), mesh.corner_verts.len());
            assert_eq!(mesh.positions.len(), if segments == 2 { 56 } else { 96 });
            assert_eq!(&mesh.material_indices[..6], &cube.material_indices);
            assert!(mesh.material_indices[6..].iter().all(|&x| x == 6));
            assert_eq!(mesh.sharp_edge.iter().filter(|&&x| x).count(), 2);
            let mut first = std::collections::HashMap::new();
            for (&id, &[u, v]) in mesh.corner_verts.iter().zip(mesh.uvs.iter()) {
                assert!(
                    u >= offset - 1e-6
                        && v >= offset - 1e-6
                        && u.max(v) <= offset + side * 0.5 + 1e-5
                );
                let p = glam::Vec2::new(u, v);
                if let Some(q) = first.insert(id, p) {
                    assert!(p.abs_diff_eq(q, 1e-5), "tear at {id}: {p} vs {q}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn pc42_scatter_snapshot() -> Result<()> {
        let mut file = Blend::parse(DATA)?;
        let mut objects: Vec<_> = file.objects().collect();
        surface_geometry::bind(&file, &mut objects);
        let emitter = objects.iter().find(|o| o.name == "Emitter").unwrap();
        let mut mesh = file.mesh(emitter.data)?;
        let grid = objects
            .iter()
            .find(|o| o.name == "Subdivided grid")
            .unwrap();
        let mut cage = file.mesh(grid.data)?;
        let group = file
            .get(grid.modifiers[0].old)
            .unwrap()
            .follow("node_group")
            .unwrap();
        let procedural = ba_blend::material::NodeTree::from_value(group);
        let move_node = procedural
            .nodes
            .iter()
            .find(|n| n.idname == "GeometryNodeSetPosition")
            .unwrap();
        let offset_socket = file
            .get(move_node.input("Offset").unwrap().old)
            .unwrap()
            .follow("default_value")
            .unwrap();
        let shift = (
            group.old(),
            offset_socket.old(),
            offset_socket.field("value").unwrap().offset(),
        );
        let group = file
            .get(emitter.modifiers[0].old)
            .unwrap()
            .follow("node_group")
            .unwrap();
        let tree = ba_blend::material::NodeTree::from_value(group);
        let dist = tree
            .nodes
            .iter()
            .find(|n| n.idname == "GeometryNodeDistributePointsOnFaces")
            .unwrap();
        let input = |name| {
            file.get(dist.input(name).unwrap().old)
                .unwrap()
                .follow("default_value")
                .unwrap()
        };
        let density = input("Density");
        let seed = input("Seed");
        let (addr, offset) = (density.old(), density.field("value").unwrap().offset());
        let (seed_addr, seed_offset) = (seed.old(), seed.field("value").unwrap().offset());
        let owner = group.old();
        for i in 0..TRIALS {
            let z = i as f32 / 128. - 4.;
            file.patch_in(shift.0, shift.1, shift.2, &[2., 3., z])?;
            let procedural =
                snapshot(lower(&file, &mut cage, grid, &[[3; 16]], None, &mut 10000)?)?;
            let generated = &procedural.meshes[&[2; 16]];
            assert_eq!(
                (generated.positions.len(), generated.indices.len()),
                (35, 48)
            );
            assert!(generated.positions.iter().all(|p| p[2] == z));
            let count = i % 17;
            file.patch_in(owner, addr, offset, &[count as f32])?;
            file.data_mut_in(owner, seed_addr)?[seed_offset..seed_offset + 4]
                .copy_from_slice(&(i as i32).to_le_bytes());
            let evaluated = lower(
                &file,
                &mut mesh,
                emitter,
                &[[3; 16], [5; 16], [4; 16]],
                None,
                &mut 10000,
            )?;
            let scene = snapshot(evaluated)?;
            let m = &scene.meshes[&[2; 16]];
            assert_eq!(m.indices.len(), 1 + 20 * count);
            assert_eq!(m.positions.len(), 3 + 12 * count);
            assert_eq!(
                m.tri_material.iter().filter(|&&x| x == 2).count(),
                20 * count
            );
            // The center of each symmetric instance stays inside the
            // source triangle after the authored +0.02 vertical offset.
            for ring in m.positions[3..].as_chunks::<12>().0 {
                let c = ring.iter().copied().map(Vec3::from).sum::<Vec3>() / 12.;
                assert!(
                    c.x >= -1e-5
                        && c.y >= -1e-5
                        && 0.5 * c.x + c.y <= 1.00001
                        && (c.z - 0.02).abs() < 1e-5
                );
            }
        }
        Ok(())
    }

    #[test]
    fn pc43_grid_and_legacy_sdna() -> Result<()> {
        let mut old = Blend::parse(OLD)?;
        let id = old.ids("ME").next().context("old cube")?.old();
        let key = old
            .lights()
            .find(|l| l.name == "Key_Area")
            .context("legacy area")?;
        let at = old.get(key.old).unwrap().field("energy").unwrap().offset();
        let point = old
            .lights()
            .find(|l| l.name == "Accent_Point")
            .context("legacy point")?;
        assert_eq!(point.radius, 0.35);
        assert!(point.use_soft_falloff);
        assert_ne!(point.mode & (1 << 21), 0);
        let block = old
            .blocks()
            .iter()
            .find(|b| b.sdna == old.dna().find("MVert").unwrap())
            .context("MVert")?;
        let stride = old.dna().structure(block.sdna).unwrap().size;
        let off = old.dna().field(block.sdna, "co").unwrap().offset;
        let data = block.old;
        let mut file = Blend::parse(DATA)?;
        let obj = file.objects().find(|o| o.name == "Sculpt").unwrap();
        let source = file.mesh(obj.data)?;
        let grids: Vec<_> = file
            .get(obj.data)
            .unwrap()
            .array("corner_data.layers")
            .chain(file.get(obj.data).unwrap().array("ldata.layers"))
            .find(|l| l.int("type") == 19)
            .context("CD_MDISPS")?
            .array("data")
            .map(|d| d.ptr("disps"))
            .collect();
        assert_eq!(grids.len(), 24);
        for i in 0..TRIALS {
            let scale = 0.25 + i as f32 / 256.;
            let v = i % 8;
            old.patch_in(id, data, off + stride * v, &[scale])?;
            old.patch_f32(key.old, at, &[scale])?;
            let lamp = old.lights().find(|l| l.old == key.old).unwrap();
            assert!((lamp.energy - scale * std::f32::consts::FRAC_PI_4).abs() < 1e-6);
            let mesh = old.mesh(id)?;
            assert_eq!(mesh.positions[v][0], scale);
            assert_eq!(mesh.corner_verts.len(), 24);
            assert_eq!(mesh.uvs.len(), 24);
            let mut scaled = source.clone();
            for p in &mut scaled.positions {
                *p = p.map(|x| x * scale);
            }
            // A constant normal displacement across every patch moves
            // each limit vertex outwards by the same distance, including
            // the shared corners and the face centers.
            let delta = scale / 64.;
            let grid = [0., 0., delta].repeat(4);
            for &addr in &grids {
                file.patch_in(obj.data, addr, 0, &grid)?;
            }
            let result = lower(&file, &mut scaled, &obj, &[[3; 16]], None, &mut 65536)?;
            for &addr in &grids {
                file.patch_in(obj.data, addr, 0, &[0.; 12])?;
            }
            let base = lower(&file, &mut scaled, &obj, &[[3; 16]], None, &mut 65536)?;
            assert_eq!(base.indices, result.indices);
            for (&p, &q) in result.positions.iter().zip(&base.positions) {
                let d = Vec3::from(p) - Vec3::from(q);
                assert!((d.length() - delta).abs() < 1e-5 && d.dot(q.into()) > 0.);
            }
            assert_eq!((result.positions.len(), result.indices.len()), (26, 48));
            let sum = result
                .positions
                .iter()
                .copied()
                .map(Vec3::from)
                .sum::<Vec3>();
            assert!(
                sum.length() < 1e-4
                    && result
                        .positions
                        .iter()
                        .flatten()
                        .all(|x| x.abs() <= scale + 1e-5)
            );
        }
        Ok(())
    }

    #[test]
    fn pc44_constraint_and_instance_membership() -> Result<()> {
        let instances = Blend::parse(include_bytes!(
            "../../crates/ba-blend/tests/instances.blend"
        ))?;
        let mut members: Vec<_> = instances.objects().collect();
        let empty = members.iter().position(|o| o.name == "Instance").unwrap();
        let roots = std::collections::HashSet::from([members[empty].old]);
        let particles = Blend::parse(include_bytes!("../../crates/ba-blend/tests/surfaces.blend"))?;
        let emitter = particles.objects().find(|o| o.name == "Emitter").unwrap();
        let mut plane = particles.mesh(emitter.data)?;
        for i in 0..TRIALS {
            let t = i as f32 / 1024.;
            let owner = Mat4::from_translation(Vec3::new(t, -t, 2.));
            let target = Mat4::from_translation(Vec3::new(2., 1., -t));
            let inv = Mat4::from_translation(Vec3::new(-1., 0., t));
            let c = Constraint {
                kind: CHILD_OF,
                data_flags: 0x1ff,
                inverse: inv.to_cols_array_2d(),
                influence: t,
                ..Default::default()
            };
            let pose = ba_anim::constraints::apply(&c, owner, Some(target))?;
            assert!(pose.abs_diff_eq(Mat4::from_translation(Vec3::new(2. * t, 0., 2.)), 2e-5));
            let track = Constraint {
                kind: DAMPED_TRACK,
                track_axis: 2,
                influence: 1.,
                ..Default::default()
            };
            let aligned = ba_anim::constraints::apply(&track, pose, Some(target))?;
            let aim = (target.w_axis - pose.w_axis).truncate().normalize();
            assert!(aligned.z_axis.truncate().dot(aim) > 0.99999);
            members[empty].hide_render = i & 1 != 0;
            members[empty].matrix_world = aligned.to_cols_array_2d();
            let placed = instances.collection_instances(&members, &roots)?;
            assert_eq!(placed.len(), usize::from(i & 1 == 0));
            let mut ob = emitter.clone();
            ob.modifiers[0].show_render = i & 2 == 0;
            let mesh = lower(&particles, &mut plane, &ob, &[[3; 16]], None, &mut 4096)?;
            assert_eq!(
                mesh.positions.len(),
                plane.positions.len() + if i & 2 == 0 { 54 } else { 0 }
            );
        }
        Ok(())
    }

    #[test]
    fn pc45_drawn_glb_bounds_counts_winding() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.glb");
        let mut scene = snapshot(RenderMesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            indices: vec![[0, 1, 2]],
            tri_flags: vec![0],
            tri_material: vec![0],
            slots: vec![[3; 16]],
            ..Default::default()
        })?;
        let mut second = Entity::new([4; 16]);
        second.geometry = [2; 16];
        scene.entities.insert(second.id, second);
        for i in 0..TRIALS {
            let scale = 0.25 + i as f32 / 512.;
            for (j, e) in scene.entities.values_mut().enumerate() {
                e.transform[0] = if (i + j) % 2 == 0 { scale } else { -scale };
                e.transform[3] = j as f32 * 4.;
            }
            crate::glb::write(&scene, &path)?;
            let bytes = std::fs::read(&path)?;
            let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
            assert_eq!(word(8) as usize, bytes.len());
            let end = 20 + word(12) as usize;
            let doc: serde_json::Value = serde_json::from_slice(&bytes[20..end])?;
            assert_eq!(doc["nodes"].as_array().unwrap().len(), 2);
            for j in 0..2 {
                let primitive = &doc["meshes"][j]["primitives"][0];
                let accessor =
                    |a: &serde_json::Value| &doc["accessors"][a.as_u64().unwrap() as usize];
                let offset = |a: &serde_json::Value| {
                    end+8+doc["bufferViews"][a["bufferView"].as_u64().unwrap() as usize]["byteOffset"].as_u64().unwrap() as usize
                };
                let positions = accessor(&primitive["attributes"]["POSITION"]);
                let indices = accessor(&primitive["indices"]);
                assert_eq!(positions["count"], 3);
                assert_eq!(indices["count"], 3);
                let origin = j as f32 * 4.;
                let dx = if (i + j) % 2 == 0 { scale } else { -scale };
                let read = |a: &serde_json::Value, k: usize| {
                    Vec3::from_array(std::array::from_fn(|axis| {
                        f32::from_bits(word(offset(a) + 12 * k + 4 * axis))
                    }))
                };
                let [a, b, c] =
                    [0, 1, 2].map(|k| read(positions, word(offset(indices) + 4 * k) as usize));
                assert_eq!((b - a).cross(c - a), Vec3::Y * scale);
                for (name, expected) in [
                    ("min", [origin + dx.min(0.), 0., -1.]),
                    ("max", [origin + dx.max(0.), 0., 0.]),
                ] {
                    let actual: [f32; 3] = serde_json::from_value(positions[name].clone())?;
                    assert_eq!(actual, expected);
                }
            }
        }
        Ok(())
    }
}
