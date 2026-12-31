//! P-PC-6..9. The fixture and its stock Blender generator live in
//! crates/ba-core/tests/fixtures/eval. No Blender installation is needed.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_eval_render() {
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
                "pbt_parity_eval_render"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod parity {
    use anyhow::Result;
    use ba_data_abi::blend::Blend;
    use ba_core::{
        SceneStore,
        blend_bridge::{BlendSidecar, load_blend_to_store},
        scene,
    };
    use ba_data_abi::scene_graph::{
        H, Mesh, Scene,
        shader::{Link, Value},
    };
    use std::fs;

    const SOURCE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
    const CASES: i32 = 1024;

    fn write(b: &mut Blend<'_>, id: u64, path: &str, bytes: &[u8]) -> Result<()> {
        let field = b.get(id).unwrap().field(path).unwrap();
        assert_eq!(field.bytes().len(), bytes.len());
        let start = field.offset();
        b.data_mut(id)?[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn import(b: &Blend<'_>) -> Result<(Scene, BlendSidecar, H)> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("case.blend");
        fs::write(&path, b.as_bytes())?;
        let mut store = SceneStore::new(Scene::default().build()?);
        let loaded = load_blend_to_store(path, &mut store)?;
        Ok((
            scene::rebuild(&store.head())?,
            loaded.sidecar,
            store.head().root(),
        ))
    }
    fn mesh<'a>(s: &'a Scene, sidecar: &BlendSidecar, name: &str) -> &'a Mesh {
        &s.meshes[&s.entities[&sidecar.object_id(name).unwrap()].geometry]
    }

    /// P-PC-6: shared cage; render-only Mirror follows Array, while
    /// a viewport-only second Array must not affect the render.
    #[test]
    fn render_stack_is_per_instance() -> Result<()> {
        let mut b = Blend::parse(SOURCE)?;
        let m = b.objects().find(|o| o.name == "Copies").unwrap().modifiers[0].old;
        for i in 0..CASES {
            let count = 2 + (i * 37 % 31);
            let step = (i as f32 - 512.) / 64.;
            write(&mut b, m, "count", &count.to_le_bytes())?;
            let offset = b.get(m).unwrap().field("offset").unwrap().offset();
            b.patch_f32(m, offset, &[step, 0., 0.])?;
            let (s, sidecar, root) = import(&b)?;
            let original = mesh(&s, &sidecar, "Original");
            let copies = mesh(&s, &sidecar, "Copies");
            assert_eq!(original.positions.len(), 3);
            assert_eq!(copies.positions.len(), 6 * count as usize);
            assert_eq!(copies.indices.len(), 2 * count as usize);
            for (j, triangle) in copies.indices.iter().enumerate() {
                let reflected = j >= count as usize;
                for (k, &v) in triangle.iter().enumerate() {
                    let [x, y, z] = original.positions[if reflected { (3 - k) % 3 } else { k }];
                    let x = x + step * (j % count as usize) as f32;
                    assert_eq!(
                        copies.positions[v as usize],
                        [if reflected { -x } else { x }, y, z]
                    );
                }
            }
            assert_eq!(root, import(&b)?.2);
        }
        Ok(())
    }

    /// P-PC-7: linear ActionSlot + Limit Location + relative shape, at
    /// subframes on both sides of the constraint's clamping boundary.
    #[test]
    fn saved_pose_and_shape() -> Result<()> {
        let mut b = Blend::parse(SOURCE)?;
        let sc = b.ids("SC").next().unwrap().old();
        for i in 0..CASES {
            let frame = 1 + i % 3;
            let sub = ((i * 29) % CASES) as f32 / CASES as f32;
            write(&mut b, sc, "r.cfra", &frame.to_le_bytes())?;
            write(&mut b, sc, "r.subframe", &sub.to_le_bytes())?;
            let (s, sidecar, _) = import(&b)?;
            let skin = mesh(&s, &sidecar, "Skin");
            let x = (frame as f32 + sub - 1.).min(1.25);
            let tip = s.entities[&sidecar.object_id("Tip").unwrap()].transform;
            assert!((tip[3] - x).abs() < 1e-5);
            assert_eq!([tip[7], tip[11]], [1., 0.]);
            assert_eq!(skin.positions.len(), 3);
            for (actual, expected) in
                skin.positions
                    .iter()
                    .zip([[x, 0., 0.5], [1. + x, 0., 0.5], [x, 1., 0.5]])
            {
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-5, "{actual:?} vs {expected:?}");
                }
            }
            assert!(!skin.normals.is_empty());
            assert!(skin.normals.iter().all(|v| *v == [0., 0., 1.]));
        }
        Ok(())
    }

    /// P-PC-8: shared Noise feeds two different Height sockets, including
    /// a color-to-scalar cast. Mutate only the DAG to create a back-edge.
    #[test]
    fn chained_bump_dag() -> Result<()> {
        let mut b = Blend::parse(SOURCE)?;
        let strength = {
            let tree = b
                .ids("MA")
                .find(|m| m.id_name() == "BumpMat")
                .unwrap()
                .follow("nodetree")
                .unwrap();
            tree.list("nodes")
                .find(|n| n.string("name") == "Bump1")
                .unwrap()
                .list("inputs")
                .find(|s| s.string("identifier") == "Strength")
                .unwrap()
                .follow("default_value")
                .unwrap()
                .old()
        };
        for i in 0..CASES {
            let v = (i * 71 % CASES) as f32 / CASES as f32;
            write(&mut b, strength, "value", &v.to_le_bytes())?;
            let (s, sidecar, _) = import(&b)?;
            let mut graph = s.materials[&sidecar.material_id("BumpMat").unwrap()].clone();
            let source = |dst, inlet| {
                graph
                    .links
                    .iter()
                    .find(|l| l.dst == dst && l.inlet == inlet)
                    .unwrap()
            };
            let outer = source(1, "normal").src;
            let inner = source(outer, "normal").src;
            assert_ne!(outer, inner);
            assert_eq!(graph.nodes[&inner].params["strength"], Value::F32(v));
            assert_eq!(source(inner, "height").src, source(outer, "height").src);
            assert_eq!(source(inner, "height").out, "fac");
            assert_eq!(source(outer, "height").out, "color");
            let bytes = graph.encode()?;
            graph.links.reverse();
            assert_eq!(bytes, graph.encode()?);
            graph.links.push(Link {
                src: outer,
                out: "normal",
                dst: inner,
                inlet: "normal",
            });
            assert!(graph.encode().is_err());
        }
        Ok(())
    }

    /// P-PC-9: round-trip lens inputs and reject invalid SDNA before publication.
    #[test]
    fn thin_lens_parameters() -> Result<()> {
        let mut b = Blend::parse(SOURCE)?;
        let cam = b.ids("CA").next().unwrap().old();
        for i in 0..CASES {
            let fstop = 0.5 + (i * 17 % 127) as f32 / 8.;
            let distance = 0.25 + i as f32;
            let ratio = 0.5 + i as f32 / CASES as f32;
            let rotation = i as f32 / 512. - 1.;
            let blades = if i % 15 == 0 { 0 } else { 2 + i % 15 };
            for (key, value) in [
                ("dof.aperture_fstop", fstop),
                ("dof.focus_distance", distance),
                ("dof.aperture_ratio", ratio),
                ("dof.aperture_rotation", rotation),
            ] {
                write(&mut b, cam, key, &value.to_le_bytes())?;
            }
            write(&mut b, cam, "dof.aperture_blades", &blades.to_le_bytes())?;
            let (s, _, _) = import(&b)?;
            let c = &s.cameras[&s.render.camera];
            assert_eq!(
                (
                    c.fstop,
                    c.focus_m,
                    c.aperture_ratio,
                    c.blade_rotation,
                    c.blades
                ),
                (fstop, distance, ratio, rotation, blades as u32)
            );
            let radius = c.lens_mm * 0.001 / (2. * c.fstop);
            assert!(radius.is_finite() && (radius - 0.025 / fstop).abs() < 1e-7);
        }
        for (name, bad) in [
            ("dof.focus_distance", -1f32),
            ("dof.aperture_fstop", 0.),
            ("dof.aperture_ratio", f32::INFINITY),
            ("dof.aperture_rotation", f32::NAN),
        ] {
            let mut bad_file = Blend::parse(SOURCE)?;
            write(&mut bad_file, cam, name, &bad.to_le_bytes())?;
            assert!(import(&bad_file).is_err(), "{name}");
        }
        for invalid in [-1i32, 1, 2, 17] {
            write(&mut b, cam, "dof.aperture_blades", &invalid.to_le_bytes())?;
            assert!(import(&b).is_err());
        }
        Ok(())
    }
}
