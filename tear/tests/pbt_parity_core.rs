//! Forward Tear to the native graph, so the import properties don't depend on a Blender runtime.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_core() {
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
                "pbt_parity_core"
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
mod parity {
    use anyhow::Result;
    use ba_blend::{Blend, Compression, writer};
    use ba_core::{SceneStore, blend_bridge::load_blend_to_store, scene};
    use ba_scene_graph::{Scene, shader::Value};
    use std::fs;

    const CASES: usize = 1024;
    struct Rng(u32);
    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) as f32 / 16777216.
        }
    }

    /// P-PC-1: one file, independent disjoint rings, unique loop UVs (including
    /// coincident positions). Signed boundary edges catch T-junctions and holes
    /// even when two wrong triangles would cancel in the total area.
    #[test]
    fn polygon_boundaries() -> anyhow::Result<()> {
        use ba_blend::{Compression, writer};
        use ba_core::{SceneStore, blend_bridge::load_blend_to_store, scene};
        use glam::DVec3;
        use std::collections::BTreeMap;

        let mut seed = 0x95ab_e129u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut geo = writer::Geometry::default();
        geo.face_offsets.push(0);
        for trial in 0..1024 {
            let size = 4. + (random() % 200) as f32;
            let inset = 1. + (random() % (size as u32 - 2)) as f32;
            let axis = (random() % 3) as usize;
            let z = (random() % 64) as f32;
            let mut ring = vec![
                [0., 0.],
                [2., 0.],
                [size, 0.],
                [size, size],
                [inset, size],
                [inset, 1.],
                [0., 1.],
            ];
            match trial % 5 {
                0 => ring.iter_mut().for_each(|p| p[1] = 0.),
                1 => ring.insert(3, ring[2]),
                2 => ring.truncate(4),
                3 => ring.push(ring[0]),
                _ => (),
            }
            let start = random() as usize % ring.len();
            ring.rotate_left(start);
            if random() & 1 == 0 {
                ring.reverse();
            }
            for [x, y] in ring {
                let mut p = [x, y, z];
                p.rotate_left(axis);
                let i = geo.positions.len();
                geo.positions.push(p);
                geo.uvs.push([i as f32, trial as f32]);
                geo.corner_verts.push(i as i32);
            }
            geo.face_offsets.push(geo.positions.len() as i32);
        }
        let spans = geo.face_offsets.clone();
        let source = writer::Scene {
            meshes: vec![writer::MeshObject {
                name: "Rings".into(),
                geometry: geo,
                ..Default::default()
            }],
            ..Default::default()
        };
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("rings.blend");
        std::fs::write(&path, source.encode(Compression::Raw)?)?;
        let mut store = SceneStore::new(ba_scene_graph::Scene::default().build()?);
        load_blend_to_store(path, &mut store)?;
        let scene = scene::rebuild(&store.head())?;
        let mesh = scene.meshes.values().next().unwrap();
        assert_eq!(mesh.positions, source.meshes[0].geometry.positions);
        let p = |i: usize| DVec3::from_array(mesh.positions[i].map(f64::from));
        let mut at = 0;
        for (face, span) in spans.windows(2).enumerate() {
            let (lo, hi) = (span[0] as usize, span[1] as usize);
            let mut edges = BTreeMap::new();
            let mut edge = |a: usize, b: usize| {
                *edges.entry((a.min(b), a.max(b))).or_insert(0i32) += if a < b { 1 } else { -1 };
            };
            let mut area = DVec3::ZERO;
            for a in lo..hi {
                let b = if a + 1 == hi { lo } else { a + 1 };
                area += p(a).cross(p(b));
                edge(b, a);
            }
            let mut filled = DVec3::ZERO;
            for _ in 2..hi - lo {
                let [a, b, c] = mesh.indices[at].map(|i| i as usize);
                for (corner, i) in [a, b, c].into_iter().enumerate() {
                    assert!((lo..hi).contains(&i));
                    assert_eq!(mesh.uv[3 * at + corner], [i as f32, face as f32]);
                }
                let n = (p(b) - p(a)).cross(p(c) - p(a));
                assert!(area.dot(n) >= 0., "wrong winding: {face}");
                filled += n;
                edge(a, b);
                edge(b, c);
                edge(c, a);
                at += 1;
            }
            assert_eq!(area, filled);
            assert!(edges.values().all(|&v| v == 0));
        }
        assert_eq!(at, mesh.indices.len());
        Ok(())
    }

    /// P-PC-2: independent material graphs through the SDNA reader and BSG1 validator.
    #[test]
    fn material_graphs() -> Result<()> {
        let mut r = Rng(0x6c75746a);
        let source = writer::Scene {
            materials: (0..CASES)
                .map(|i| writer::Shader {
                    name: format!("mat{i}"),
                    base_color: [i as f32 / CASES as f32, r.unit(), r.unit(), 1.],
                    metallic: r.unit(),
                    roughness: r.unit(),
                    bump_strength: r.unit(),
                    noise_scale: 1. + r.unit() * 20.,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("graphs.blend");
        fs::write(&path, source.encode(Compression::Raw)?)?;
        let load = || -> Result<_> {
            let mut store = SceneStore::new(Scene::default().build()?);
            load_blend_to_store(&path, &mut store)?;
            Ok(store.head())
        };
        let first = load()?;
        assert_eq!(first.root(), load()?.root());
        let scene = scene::rebuild(&first)?;
        assert_eq!(scene.materials.len(), CASES);
        let mut seen = vec![false; CASES];
        for graph in scene.materials.values() {
            let params = &graph.nodes[&1].params;
            let Value::F3(color) = params["base_color"] else {
                panic!("missing RGB")
            };
            let i = (color[0] * CASES as f32) as usize;
            assert!(!std::mem::replace(&mut seen[i], true));
            let intended = &source.materials[i];
            assert_eq!(color, intended.base_color[..3]);
            assert_eq!(params["metallic"], Value::F32(intended.metallic));
            assert_eq!(params["roughness"], Value::F32(intended.roughness));
            let noise = graph
                .nodes
                .values()
                .find(|n| n.ty == "noise_texture")
                .unwrap();
            assert_eq!(noise.params["scale"], Value::F32(intended.noise_scale));
            assert!(
                graph
                    .links
                    .iter()
                    .any(|l| l.dst == 1 && l.inlet == "normal" && graph.nodes[&l.src].ty == "bump")
            );
            let (bytes, strings) = graph.encode()?;
            assert_eq!(
                &ba_scene_graph::MaterialGraph::decode(&bytes, &strings)?,
                graph
            );
        }
        Ok(())
    }

    /// P-PC-3: independently vary exposure, radiant power, RGB and camera lens.
    #[test]
    fn projection_and_power() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("optics.blend");
        let bytes = writer::Scene::default().encode(Compression::Raw)?;
        let mut b = Blend::parse(&bytes)?;
        let cam = b.cameras().next().unwrap().old;
        let lamp = b.lights().next().unwrap().old;
        let mut r = Rng(0x72617973);
        for _ in 0..CASES {
            let lens = 10. + r.unit() * 190.;
            let energy = 1. + r.unit() * 999.;
            let rgb = [r.unit(), r.unit(), r.unit()];
            let exposure = 8. * r.unit() - 4.;
            for (id, key, value) in [
                (cam, "lens", lens),
                (lamp, "energy_new", energy),
                (lamp, "r", rgb[0]),
                (lamp, "g", rgb[1]),
                (lamp, "b", rgb[2]),
                (lamp, "exposure", exposure),
            ] {
                let offset = b.get(id).unwrap().field(key).unwrap().offset();
                b.patch_f32(id, offset, &[value])?;
            }
            fs::write(&path, b.as_bytes())?;
            let mut store = SceneStore::new(Scene::default().build()?);
            load_blend_to_store(&path, &mut store)?;
            let scene = scene::rebuild(&store.head())?;
            let camera = &scene.cameras[&scene.render.camera];
            assert_eq!(camera.projection, 1);
            assert_eq!(camera.fit, 0);
            assert!((camera.sensor_x_mm / (2. * camera.lens_mm) - 18. / lens).abs() < 1e-6);
            let light = scene.lights.values().next().unwrap();
            assert_eq!(light.rgb, rgb);
            let expected = f64::from(energy) * 2f64.powf(f64::from(exposure));
            assert!((f64::from(light.energy) / expected - 1.).abs() < 1e-6);
        }
        Ok(())
    }

    /// P-PC-4: point all objects at one real mesh datablock, as linked duplicates do.
    #[test]
    fn mirrored_instances() -> Result<()> {
        let mut r = Rng(0x6d657368);
        let mut source = writer::Scene {
            materials: vec![
                writer::Shader::default(),
                writer::Shader {
                    name: "Blue".into(),
                    base_color: [0., 0., 1., 1.],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        for i in 0..CASES {
            source.meshes.push(writer::MeshObject {
                name: format!("part{i}"),
                transform: writer::Transform {
                    location: [i as f32, 0., 0.],
                    scale: [-0.1 - r.unit(), 0.1 + r.unit(), 0.1 + r.unit()],
                    ..Default::default()
                },
                geometry: writer::Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                    corner_verts: vec![0, 1, 2, 0, 2, 3],
                    face_offsets: vec![0, 3, 6],
                    material_indices: vec![1, 0],
                    ..Default::default()
                },
            });
        }
        let bytes = source.encode(Compression::Raw)?;
        let mut b = Blend::parse(&bytes)?;
        let users: Vec<_> = b
            .objects()
            .filter(|o| o.kind == "MESH")
            .map(|o| (o.old, o.data))
            .collect();
        let offset = b.get(users[0].0).unwrap().field("data").unwrap().offset();
        for &(old, _) in &users[1..] {
            b.data_mut(old)?[offset..offset + 8].copy_from_slice(&users[0].1.to_le_bytes());
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("instances.blend");
        fs::write(&path, b.as_bytes())?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let loaded = load_blend_to_store(&path, &mut store)?;
        let scene = scene::rebuild(&store.head())?;
        assert_eq!(scene.meshes.len(), 1);
        let (&key, mesh) = scene.meshes.first_key_value().unwrap();
        assert_eq!(mesh.tri_material, [1, 0]);
        assert_eq!(mesh.slots[1], loaded.sidecar.material_id("Blue").unwrap());
        let mut seen = vec![false; CASES];
        for e in scene.entities.values().filter(|e| e.geometry == key) {
            let i = e.transform[3] as usize;
            assert!(!std::mem::replace(&mut seen[i], true));
            assert_eq!(
                [e.transform[0], e.transform[5], e.transform[10]],
                source.meshes[i].transform.scale
            );
        }
        assert!(seen.into_iter().all(|v| v));
        Ok(())
    }

    /// P-PC-5: stale disjoint writes merge in one submission, with two real BKU1 deltas.
    #[test]
    fn tandem_over_bku1() -> Result<()> {
        use super::common::{fixture, id};
        use ba_core::{CommitRequest, CoreBroker, Edit};
        use ba_ui_rpc::binary::Response;
        let broker = CoreBroker::start([("parity".into(), fixture().build()?)])?;
        let session = broker.session("parity").unwrap();
        let client = broker.client("parity", true).unwrap();
        let mut writer = client.writer()?;
        let (_, mut watch) = client.watch()?;
        let mut rng = Rng(0x626b7531);
        for _ in 0..CASES {
            let pin = session.head();
            let base = pin.revision();
            let lens = 20. + rng.unit() * 100.;
            let energy = rng.unit() * 500.;
            let previous = pin.camera(id(3)).unwrap().lens_mm;
            for (actor, op) in [
                ("ui", Edit::SetLens { id: id(3), lens }),
                ("agent", Edit::SetEnergy { id: id(4), energy }),
            ] {
                let receipt = writer.commit(&CommitRequest {
                    base_revision: base,
                    actor_id: actor.into(),
                    ops: vec![op],
                })??;
                let (delta, frame) = watch.next_delta()?;
                assert_eq!(delta.revision, receipt.revision);
                assert_eq!(delta.parent_revision + 1, delta.revision);
                assert_eq!(delta.root, session.head().root());
                assert!(
                    matches!(frame.response,Response::Scene{delta:d} if d.revision==delta.revision)
                );
            }
            assert_eq!(session.head().revision(), base + 2);
            assert_eq!(pin.camera(id(3)).unwrap().lens_mm, previous);
            assert_eq!(session.head().camera(id(3)).unwrap().lens_mm, lens);
            assert_eq!(session.head().light(id(4)).unwrap().energy, energy);
        }
        Ok(())
    }
}
