//! P-PC-14..17: saved-frame geometry properties. Also run by `ba-core` so
//! the standalone path exercises private evaluation without the host FFI.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track5a() {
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
                "pbt_parity_track5a"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod pc14 {
    use crate::blend_bridge::{lower, matrix};
    use ba_data_abi::blend::Blend;
    use glam::{Mat4, Vec3};

    /// P-PC-14. A straight circular profile along Z and a tetrahedron in
    /// an unlinked collection. The instance offset is (1,2,3); its single
    /// member is at (3,4,5). Vary data and transforms independently.
    #[test]
    fn tube_and_collection_world_bounds() -> anyhow::Result<()> {
        let mut file = Blend::parse(include_bytes!(
            "../../blood/ba-blend/testdata/instances.blend"
        ))?;
        let lookup = |name: &str| file.objects().find(|o| o.name == name).unwrap();
        let tube = lookup("Tube");
        let instance = lookup("Instance");
        let depth = file.get(tube.data).unwrap().field("ext2").unwrap().offset();
        let extrusion = file.get(tube.data).unwrap().field("ext1").unwrap().offset();
        let mut state = 0xc417_19a1u32;
        let mut unit = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 16_777_216.
        };
        for k in 0..1024 {
            let radius = 0.02 + unit() * 0.7;
            let delta = Vec3::new(unit(), unit(), unit()) * 8. - 4.;
            let scale = Vec3::new(
                if k & 1 == 0 { 1. } else { -1. } * (0.1 + unit()),
                0.2 + unit(),
                0.3 + unit(),
            );
            let extend = if k & 2 == 0 { 0. } else { 0.01 + unit() * 0.3 };
            file.patch_f32(tube.data, extrusion, &[extend])?;
            file.patch_f32(tube.data, depth, &[radius])?;
            file.set_location(instance.old, delta.to_array())?;
            file.set_scale(instance.old, scale.to_array())?;
            let scene = lower(&file, [1; 16], [2; 16], std::path::Path::new("."))?;
            let mut found = [false; 2];
            for entity in scene.entities.values() {
                let Some(mesh) = scene.meshes.get(&entity.geometry) else {
                    continue;
                };
                let transform = matrix(entity.transform);
                let world = |p: [f32; 3]| transform.transform_point3(p.into());
                let mut min = Vec3::splat(f32::INFINITY);
                let mut max = -min;
                for &p in &mesh.positions {
                    min = min.min(world(p));
                    max = max.max(world(p));
                }
                if mesh.positions.len() == 4 {
                    found[1] = true;
                    let o = delta + 2. * scale;
                    assert!(min.abs_diff_eq(o + scale.min(Vec3::ZERO), 2e-5));
                    assert!(max.abs_diff_eq(o + scale.max(Vec3::ZERO), 2e-5));
                    let mut volume = 0.;
                    for tri in &mesh.indices {
                        let [a, b, c] = tri.map(|i| world(mesh.positions[i as usize]) - o);
                        volume += a.dot(b.cross(c));
                    }
                    assert!((volume - scale.x * scale.y * scale.z).abs() < 2e-5);
                } else {
                    found[0] = true;
                    assert!(transform.abs_diff_eq(Mat4::IDENTITY, 1e-6));
                    assert!((min + max).abs_diff_eq(2. * Vec3::Z, 1e-5));
                    assert!((max.z - 2.).abs() < 1e-5);
                    assert!((max.x.min(max.y) - radius).abs() < 1e-5);
                    assert!((max.x.max(max.y) - radius - extend).abs() < 1e-5);
                    for tri in &mesh.indices {
                        let [a, b, c] = tri.map(|i| Vec3::from(mesh.positions[i as usize]));
                        let normal = (b - a).cross(c - a);
                        assert!(normal.dot(Vec3::new(a.x, a.y, 0.)) > 0.);
                    }
                }
            }
            assert_eq!(found, [true; 2]);
        }
        Ok(())
    }
}

#[cfg(feature = "standalone-mbt")]
mod pc16 {
    use crate::{SceneStore, blend_bridge::load_blend_to_store, scene};
    use anyhow::{Context, Result, ensure};
    use ba_anim::rig::Rig;
    use ba_data_abi::scene_graph::Scene;
    use glam::{Mat4, Vec3};
    use std::fs;

    const CASES: usize = 1024;
    const FIXTURE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 8) as f32 / 16777216.
        }
    }

    fn patch(file: &mut ba_data_abi::blend::Blend<'_>, old: u64, key: &str, bytes: &[u8]) -> Result<()> {
        let field = file
            .get(old)
            .context("block")?
            .field(key)
            .context("field")?;
        let start = field.offset();
        assert_eq!(bytes.len(), field.bytes().len());
        file.data_mut(old)?[start..start + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// P-PC-16: seeded 1024-case actual-rig property. Vary the saved
    /// frame/subframe, Lift shape weight, Limit Location maximum and B-Bone
    /// segment count/ease on the real rig fixture. Independently predict the
    /// bone-parented Tip, skinned/shaped vertices, B-Bone ring partitions and
    /// shape coefficients, and solve random two-bone IK chains against a
    /// closed-form pole-plane oracle.
    #[test]
    fn rig_bbone_ik_shape_constraints() -> Result<()> {
        let mut rng = Rng(0x16_5a_7e_31);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("pc16.blend");

        let mut b = ba_data_abi::blend::Blend::parse(FIXTURE)?;
        let sc = b.ids("SC").next().context("scene")?.old();
        let lift = b
            .ids("KE")
            .find_map(|k| k.list("block").find(|v| v.string("name") == "Lift"))
            .context("Lift key")?
            .old();
        let bone = b
            .armatures()
            .next()
            .context("armature")?
            .bone("Bone")
            .context("Bone")?
            .old;
        let rig_obj = b
            .ids("OB")
            .find(|o| o.id_name() == "Rig")
            .context("Rig object")?;
        let pose = rig_obj.follow("pose").context("pose")?;
        let channel = pose
            .list("chanbase")
            .find(|c| c.string("name") == "Bone")
            .context("Bone pose channel")?;
        let limit = channel
            .list("constraints")
            .next()
            .context("Limit Location")?
            .follow("data")
            .context("constraint data")?
            .old();

        for trial in 0..CASES {
            let frame = 1 + (rng.next() % 2) as i32;
            let sub = rng.unit();
            let curval = rng.unit();
            let max_x = 0.05 + 2.2 * rng.unit();
            let segments = 2 + (rng.next() % 7) as i16;
            let ease_in = 0.25 + 1.75 * rng.unit();
            let ease_out = 0.25 + 1.75 * rng.unit();

            patch(&mut b, sc, "r.cfra", &frame.to_le_bytes())?;
            patch(&mut b, sc, "r.subframe", &sub.to_le_bytes())?;
            patch(&mut b, lift, "curval", &curval.to_le_bytes())?;
            patch(&mut b, limit, "xmax", &max_x.to_le_bytes())?;
            patch(&mut b, bone, "segments", &segments.to_le_bytes())?;
            patch(&mut b, bone, "ease1", &ease_in.to_le_bytes())?;
            patch(&mut b, bone, "ease2", &ease_out.to_le_bytes())?;

            let time = frame as f32 + sub - 1.;
            let x = time.min(max_x);
            let shape = curval.clamp(0., 1.);

            // Direct Rig evaluation: shape coefficients and B-Bone rest rings.
            let file = ba_data_abi::blend::Blend::parse(b.as_bytes())?;
            let rig = Rig::read(&file, "Rig", &["Skin"])?;
            let n = segments as usize;
            ensure!(
                rig.palette_rest().len() == n + 2,
                "trial {trial}: expected {} B-Bone palette entries, got {}",
                n + 2,
                rig.palette_rest().len()
            );
            for ring in 0..=n {
                let p = rig.palette_rest()[1 + ring].w_axis.truncate();
                ensure!(
                    p.is_finite() && p.x.abs()<1e-6 && p.z.abs()<1e-6
                        // A cubic sampled on 32 equal time intervals has
                        // linear interpolation error at most max|y''|/(8*32²).
                        && (p.y - ring as f32 / n as f32).abs() < 6./(8.*32.*32.),
                    "trial {trial}: B-Bone rest ring {ring} displaced to {p:?}"
                );
            }
            let evaluated = rig.evaluate(time + 1.)?;
            ensure!(
                evaluated.world.is_finite() && evaluated.bones.iter().all(|m| m.is_finite()),
                "trial {trial}: non-finite rig transform"
            );
            ensure!(
                evaluated.skins.len() == 1
                    && evaluated.skins[0].coefficients.len() == 2
                    && (evaluated.skins[0].coefficients[1] - shape).abs() < 1e-5,
                "trial {trial}: shape coefficient mismatch"
            );

            // Integrated scene evaluation: skin, constraint, bone-parented Tip.
            fs::write(&path, b.as_bytes())?;
            let mut store = SceneStore::new(Scene::default().build()?);
            let loaded = load_blend_to_store(&path, &mut store)?;
            let rebuilt = scene::rebuild(&store.head())?;
            let tip =
                rebuilt.entities[&loaded.sidecar.object_id("Tip").context("Tip id")?].transform;
            ensure!(
                (tip[3] - x).abs() < 1e-4 && (tip[7] - 1.).abs() < 1e-4 && tip[11].abs() < 1e-4,
                "trial {trial}: Tip {tip:?} expected x={x}"
            );
            let skin = &rebuilt.meshes
                [&rebuilt.entities[&loaded.sidecar.object_id("Skin").context("Skin id")?].geometry];
            ensure!(
                skin.positions.len() == 3,
                "trial {trial}: skin vertex count"
            );
            let expected = [[x, 0., shape], [1. + x, 0., shape], [x, 1., shape]];
            for (p, e) in skin.positions.iter().zip(expected) {
                ensure!(
                    (p[0] - e[0]).abs() < 1e-4
                        && (p[1] - e[1]).abs() < 1e-4
                        && (p[2] - e[2]).abs() < 1e-4,
                    "trial {trial}: skin vertex {p:?} expected {e:?}"
                );
            }
            ensure!(
                skin.normals.iter().flatten().all(|v| v.is_finite()),
                "trial {trial}: non-finite skin normal"
            );

            // Independent IK oracle: random two-bone chain, reachable target
            // and a pole point with a closed-form law-of-cosines elbow.
            let p0 = Vec3::new(
                rng.unit() * 2. - 1.,
                rng.unit() * 2. - 1.,
                rng.unit() * 2. - 1.,
            );
            let l1 = 0.4 + 0.8 * rng.unit();
            let l2 = 0.4 + 0.8 * rng.unit();
            let raw = Vec3::new(
                rng.unit() * 2. - 1.,
                rng.unit() * 2. - 1.,
                rng.unit() * 2. - 1.,
            );
            let axis = raw.try_normalize().unwrap_or(Vec3::Y);
            let lo = (l1 - l2).abs() + 0.05;
            let hi = l1 + l2 - 0.05;
            let distance = lo + (hi - lo) * rng.unit();
            let target = p0 + axis * distance;
            let mut basis = Vec3::X;
            if axis.cross(basis).length() < 0.1 {
                basis = Vec3::Z;
            }
            let u = axis.cross(basis).normalize();
            let v = axis.cross(u).normalize();
            let angle = rng.unit() * std::f32::consts::TAU;
            let perp = (u * angle.cos() + v * angle.sin()).normalize();
            let pole = p0 + axis * (0.1 + 0.8 * rng.unit()) + perp * (0.2 + 1.2 * rng.unit());
            let along = (l1 * l1 - l2 * l2 + distance * distance) / (2. * distance);
            let height = (l1 * l1 - along * along).max(0.).sqrt();
            let elbow_oracle = p0 + axis * along + perp * height;

            let mut chain = [
                Mat4::from_translation(p0),
                Mat4::from_translation(p0 + Vec3::Y * l1),
            ];
            ba_anim::ik::solve(&mut chain, &[l1, l2], target, Some((pole, 0.0)), 64)?;
            ensure!(
                chain.iter().all(|m| m.is_finite()),
                "trial {trial}: non-finite IK matrix"
            );
            let root = chain[0].w_axis.truncate();
            let elbow = chain[1].w_axis.truncate();
            let y0 = chain[0].y_axis.truncate().normalize();
            let y1 = chain[1].y_axis.truncate().normalize();
            let tail = elbow + y1 * l2;
            ensure!(
                root.distance(p0) < 1e-4
                    && elbow.distance(elbow_oracle) < 2e-3
                    && tail.distance(target) < 2e-3,
                "trial {trial}: IK root {root:?} elbow {elbow:?} tail {tail:?} oracle {elbow_oracle:?}"
            );
            ensure!(
                y0.distance((elbow - root).normalize()) < 2e-3
                    && y1.distance((target - elbow).normalize()) < 2e-3
                    && ((elbow - root).length() - l1).abs() < 2e-3
                    && ((tail - elbow).length() - l2).abs() < 2e-3,
                "trial {trial}: IK bone directions/lengths drifted"
            );
        }
        Ok(())
    }
}

#[cfg(feature = "standalone-mbt")]
mod pc15 {
    use super::super::*;
    use ba_geonodes_gpu::{Bevel, Mirror};
    use glam::DVec3;
    use std::collections::HashMap;

    fn volume(m: &RenderMesh) -> f64 {
        let mut edges = HashMap::new();
        let mut volume = 0.;
        for tri in &m.indices {
            let [a, b, c] = tri.map(|v| DVec3::from_array(m.positions[v as usize].map(f64::from)));
            assert!((b - a).cross(c - a).length_squared() > 1e-20);
            volume += a.dot(b.cross(c)) / 6.;
            for j in 0..3 {
                let (a, b) = (tri[j], tri[(j + 1) % 3]);
                assert!(edges.insert((a, b), ()).is_none());
            }
        }
        assert!(!edges.is_empty() && edges.keys().all(|&(a, b)| edges.contains_key(&(b, a))));
        assert!(m.uv.is_empty() || m.uv.len() == 3 * m.indices.len());
        assert!(m.uv.iter().flatten().all(|x| x.is_finite()));
        volume
    }

    /// P-PC-15. Reflected cutters change orientation but remove the same volume.
    /// Mirroring a rimmed shell doubles its volume and keeps both components closed.
    #[test]
    fn stack_winding_and_volume() -> Result<()> {
        let mut file = Blend::parse(include_bytes!(
            "../../crates/ba-core/tests/fixtures/eval/track4.blend"
        ))?;
        let owner = file.objects().find(|o| o.name == "Hollow").unwrap();
        let cutter = file.get(owner.modifiers[0].old).unwrap().ptr("object");
        let original = file.objects().find(|o| o.old == cutter).unwrap().scale;
        let cube = file.mesh(owner.data)?;
        let cylinder = file.objects().find(|o| o.name == "Rim").unwrap();
        let rim = file.mesh(cylinder.data)?;
        for k in 0..1024 {
            let t = (k as f32 + 0.5) / 1024.;
            let thickness = 0.05 + 0.75 * t;
            let sheet = Mesh {
                positions: vec![[1., 0., 0.], [2., 0., 0.], [2., 1., 0.], [1., 1., 0.]],
                corner_verts: vec![0, 1, 2, 3],
                face_offsets: vec![0, 4],
                uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]].into(),
                ..Default::default()
            };
            let flip = k & 1 != 0;
            let stack = [
                Step::Shell {
                    op: Solidify {
                        thickness: if k & 2 == 0 { thickness } else { -thickness },
                        offset: 2. * t - 1.,
                        rim: true,
                    },
                    even: true,
                    flip,
                },
                Step::Geometry(
                    Modifier::Mirror(Mirror {
                        axes: [true, false, false],
                        bisect: false,
                        merge: None,
                    }),
                    None,
                ),
            ];
            let shell = finish(&sheet, &stack, &[[1; 16]], &mut 1024)?;
            assert_eq!(shell.indices.len(), 24);
            let sign = if flip { -1. } else { 1. };
            assert!((volume(&shell) - sign * 2. * f64::from(thickness)).abs() < 1e-5);
            assert!(finish(&sheet, &stack, &[[1; 16]], &mut 4).is_err());

            let factor = 0.4 + 0.6 * t;
            file.set_scale(
                cutter,
                [sign as f32 * factor * original[0], original[1], original[2]],
            )?;
            let mut budget = 1_000_000;
            let operand = boolean::decode(&file, &owner, &owner.modifiers[0], &mut budget)?;
            let hollow = finish(&cube, &[Step::Boolean(operand)], &[[1; 16]], &mut budget)?;
            assert!((volume(&hollow) - (8. - 0.125 * f64::from(factor))).abs() < 1e-5);

            let width = 0.01 + 0.06 * t;
            let bevel = Step::Geometry(Modifier::Bevel(Bevel::edges(width, 3)), Some(0.5));
            let grid = grid_bevel::apply(&cube, width, 2 + k % 2, 0.5).unwrap();
            let grid = geometry::lower(&grid, vec![[1; 16]])?;
            assert_eq!(grid.positions.len(), if k % 2 == 0 { 56 } else { 96 });
            assert!((7.9..8.).contains(&volume(&grid)));
            let rounded = finish(&rim, &[bevel], &[[1; 16]], &mut budget)?;
            assert!(volume(&rounded) > 6.);
            assert!(
                rounded
                    .positions
                    .iter()
                    .any(|p| (p[2] - (1. - width)).abs() < 1e-5)
            );
        }
        Ok(())
    }
}

#[cfg(feature = "standalone-mbt")]
mod pc17 {
    use ba_data_abi::scene_graph::{Entity, MaterialGraph, Mesh, Scene};
    use glam::Vec3;

    /// P-PC-17. Independently decode the GLB and consume each expected
    /// oriented triangle once. The mesh has a UV seam on exactly one corner.
    #[test]
    fn drawn_counts_bounds_and_orientation() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("frame.glb");
        let mut source = Scene::default();
        source
            .materials
            .insert([1; 16], MaterialGraph::principled([0.5; 3]));
        let positions = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let faces = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        let mut uv = vec![[0., 0.]; 12];
        uv[0] = [1., 1.];
        source.meshes.insert(
            [2; 16],
            Mesh {
                positions: positions.clone(),
                indices: faces.clone(),
                uv,
                slots: vec![[1; 16]],
                tri_material: vec![0; 4],
                tri_flags: vec![1; 4],
                normals: vec![[0., 0., 1.]; 4],
                ..Default::default()
            },
        );
        let mut entity = Entity::new([3; 16]);
        entity.geometry = [2; 16];
        for k in 0..1024 {
            let t = (k as f32 + 1.) / 1024.;
            let x = if k & 1 == 0 { 1. + t } else { -1. - t };
            let y = 2. - t;
            let z = 0.25 + t;
            entity.transform = [x, t, 0., 2., 0., y, 0., -1., 0., 0., z, 3.];
            source.entities.insert(entity.id, entity.clone());
            source = crate::scene::rebuild(&source.build()?)?;
            crate::glb::write(&source, &path)?;
            let bytes = std::fs::read(&path)?;
            let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
            assert_eq!(&bytes[..4], b"glTF");
            assert_eq!(word(8), bytes.len());
            let json_end = 20 + word(12);
            let doc: serde_json::Value = serde_json::from_slice(&bytes[20..json_end])?;
            assert_eq!(doc["scenes"][0]["nodes"].as_array().unwrap().len(), 1);
            assert_eq!(doc["meshes"].as_array().unwrap().len(), 1);
            let primitive = &doc["meshes"][0]["primitives"][0];
            let accessor =
                |id: &serde_json::Value| &doc["accessors"][id.as_u64().unwrap() as usize];
            let offset = |a: &serde_json::Value| {
                json_end
                    + 8
                    + doc["bufferViews"][a["bufferView"].as_u64().unwrap() as usize]["byteOffset"]
                        .as_u64()
                        .unwrap_or(0) as usize
                    + a["byteOffset"].as_u64().unwrap_or(0) as usize
            };
            let p = accessor(&primitive["attributes"]["POSITION"]);
            let indices = accessor(&primitive["indices"]);
            assert_eq!(p["count"], 5);
            assert_eq!(indices["count"], 12);
            assert_eq!(indices["componentType"], 5125);
            let point = |j: usize| {
                let index = word(offset(indices) + 4 * j);
                assert!(index < 5);
                Vec3::from_array(std::array::from_fn(|axis| {
                    f32::from_bits(word(offset(p) + 12 * index + 4 * axis) as u32)
                }))
            };
            let expected = [
                Vec3::new(2., 3., 1.),
                Vec3::new(2. + x, 3., 1.),
                Vec3::new(2. + t, 3., 1. - y),
                Vec3::new(2., 3. + z, 1.),
            ];
            let mut remaining = faces.clone();
            for j in 0..4 {
                let mut tri = [0, 1, 2].map(|c| point(j * 3 + c));
                if x < 0. {
                    tri.swap(1, 2);
                }
                let at = remaining
                    .iter()
                    .position(|face| {
                        (0..3).any(|shift| {
                            (0..3).all(|i| {
                                tri[i].abs_diff_eq(expected[face[(i + shift) % 3] as usize], 1e-5)
                            })
                        })
                    })
                    .expect("missing oriented triangle");
                remaining.swap_remove(at);
            }
            for (field, value) in [
                ("min", expected.into_iter().reduce(Vec3::min).unwrap()),
                ("max", expected.into_iter().reduce(Vec3::max).unwrap()),
            ] {
                let actual: [f32; 3] = serde_json::from_value(p[field].clone())?;
                assert!(value.abs_diff_eq(actual.into(), 1e-5));
            }
        }
        Ok(())
    }
}
