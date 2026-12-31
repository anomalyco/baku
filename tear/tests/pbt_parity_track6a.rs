//! P-PC-22..26. Saved-frame modifier, rig, instance, non-mesh and GLB
//! properties. Included by ba-core's unit suite so private production
//! evaluation is exercised without exposing test hooks.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track6a() {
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
                "pbt_parity_track6a"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod pc22 {
    use super::super::*;
    use ba_geonodes_gpu::{Array, Bevel, Mirror, Modifier, Solidify};
    use glam::{DVec3, Vec3};
    use std::collections::HashMap;

    fn volume(m: &RenderMesh) -> f64 {
        let mut edges = HashMap::new();
        let mut volume = 0.;
        for tri in &m.indices {
            let [a, b, c] = tri.map(|v| DVec3::from_array(m.positions[v as usize].map(f64::from)));
            assert!((b - a).cross(c - a).length_squared() > 1e-18);
            volume += a.dot(b.cross(c)) / 6.;
            for j in 0..3 {
                let (a, b) = (tri[j], tri[(j + 1) % 3]);
                assert!(edges.insert((a, b), ()).is_none());
            }
        }
        assert!(!edges.is_empty());
        assert!(edges.keys().all(|&(a, b)| edges.contains_key(&(b, a))));
        assert!(m.positions.iter().flatten().all(|v| v.is_finite()));
        assert!(m.normals.iter().flatten().all(|v| v.is_finite()));
        volume
    }

    fn cube() -> Mesh {
        Mesh {
            positions: vec![
                [1., 0., 0.],
                [2., 0., 0.],
                [2., 1., 0.],
                [1., 1., 0.],
                [1., 0., 1.],
                [2., 0., 1.],
                [2., 1., 1.],
                [1., 1., 1.],
            ],
            corner_verts: vec![
                0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
            ],
            face_offsets: vec![0, 4, 8, 12, 16, 20, 24],
            material_indices: vec![0; 6],
            ..Default::default()
        }
    }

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
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.unit()
        }
    }

    /// P-PC-22: 1024 seeded production stacks checked against independent
    /// bounds, manifold-edge pairing, winding and signed-volume oracles.
    #[test]
    fn modifier_stack_bounds_manifold_winding() -> Result<()> {
        let mut rng = Rng(0x22_6d_0d_11);
        let sheet = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            corner_verts: vec![0, 1, 2, 3],
            face_offsets: vec![0, 4],
            material_indices: vec![0],
            uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]].into(),
            ..Default::default()
        };
        let box_mesh = cube();
        let mut seen = [0usize; 3];
        for trial in 0..1024 {
            // A concave, six-sided sheet followed by Solidify + Bevel
            // exercises both ordinary and re-entrant three-way junctions.
            let mut prism = Mesh {
                positions: vec![
                    [-1., -1., 0.],
                    [1., -1., 0.],
                    [1., 0., 0.],
                    [0., 0., 0.],
                    [0., 1., 0.],
                    [-1., 1., 0.],
                ],
                edges: vec![[0, 5], [0, 1], [1, 2], [2, 3], [3, 4], [4, 5]],
                corner_verts: (0..6).collect(),
                face_offsets: vec![0, 6],
                sharp_face: vec![true],
                ..Default::default()
            };
            let scale = rng.range(0.5, 3.);
            for p in &mut prism.positions {
                p[0] *= scale;
                p[1] *= scale;
            }
            let segments = 2 + (trial as u32 & 1);
            let width = rng.range(0.01, 0.08) * scale;
            let ops = [
                Step::Shell {
                    op: Solidify {
                        thickness: 0.5 * scale,
                        offset: 0.,
                        rim: true,
                    },
                    even: true,
                    flip: false,
                },
                Step::Geometry(Modifier::Bevel(Bevel::edges(width, segments)), Some(0.5)),
            ];
            let solid = finish(&prism, &ops, &[[1; 16]], &mut 100_000)?;
            let vertices = if segments == 2 { 84 } else { 144 };
            assert_eq!(solid.positions.len(), vertices);
            assert_eq!(solid.indices.len(), 2 * vertices - 4);
            let v = volume(&solid);
            let full = 1.5 * f64::from(scale).powi(3);
            assert!(v > 0.9 * full && v < full);
            let extent = Vec3::new(scale, scale, 0.25 * scale);
            for p in &solid.positions {
                assert!(Vec3::from(*p).abs().cmple(extent + Vec3::splat(1e-5)).all());
            }
            let kind = trial % 3;
            seen[kind] += 1;
            match kind {
                0 => {
                    let count = 1 + (rng.next() % 4);
                    let offset = Vec3::new(
                        rng.range(2.1, 3.5),
                        rng.range(-1.5, 1.5),
                        rng.range(-1.5, 1.5),
                    );
                    let mirrored = trial % 2 == 0;
                    let stack = [
                        Step::Geometry(
                            Modifier::Array(Array {
                                count,
                                constant: offset,
                                relative: Vec3::ZERO,
                                object: glam::Mat4::IDENTITY,
                                merge: None,
                            }),
                            None,
                        ),
                        Step::Geometry(
                            Modifier::Mirror(Mirror {
                                axes: [mirrored, false, false],
                                bisect: false,
                                merge: None,
                            }),
                            None,
                        ),
                    ];
                    let mesh = finish(&box_mesh, &stack, &[[1; 16]], &mut 1_000_000)?;
                    let vol = volume(&mesh);
                    let copies = if mirrored { 2 } else { 1 };
                    assert!(
                        (vol - f64::from(count * copies)).abs() < 1e-5,
                        "trial {trial}: volume {vol}"
                    );
                    let mut min = Vec3::splat(f32::INFINITY);
                    let mut max = -min;
                    for j in 0..count {
                        let shift = offset * j as f32;
                        for sign in [-1., 1.] {
                            if sign < 0. && !mirrored {
                                continue;
                            }
                            for corner in [
                                Vec3::new(1., 0., 0.),
                                Vec3::new(2., 0., 0.),
                                Vec3::new(2., 1., 0.),
                                Vec3::new(1., 1., 0.),
                                Vec3::new(1., 0., 1.),
                                Vec3::new(2., 0., 1.),
                                Vec3::new(2., 1., 1.),
                                Vec3::new(1., 1., 1.),
                            ] {
                                let p = Vec3::new(
                                    sign * (corner.x + shift.x),
                                    corner.y + shift.y,
                                    corner.z + shift.z,
                                );
                                min = min.min(p);
                                max = max.max(p);
                            }
                        }
                    }
                    for p in &mesh.positions {
                        let p = Vec3::from(*p);
                        assert!(p.x >= min.x - 1e-4 && p.x <= max.x + 1e-4);
                        assert!(p.y >= min.y - 1e-4 && p.y <= max.y + 1e-4);
                        assert!(p.z >= min.z - 1e-4 && p.z <= max.z + 1e-4);
                    }
                    assert!(
                        min.abs_diff_eq(
                            Vec3::from(
                                mesh.positions
                                    .iter()
                                    .copied()
                                    .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])])
                                    .unwrap()
                            ),
                            1e-4
                        )
                    );
                }
                1 => {
                    let thickness = rng.range(0.05, 0.65);
                    let offset = rng.range(-1., 1.);
                    let flip = trial % 2 == 0;
                    let stack = [Step::Shell {
                        op: Solidify {
                            thickness,
                            offset,
                            rim: true,
                        },
                        even: true,
                        flip,
                    }];
                    let mesh = finish(&sheet, &stack, &[[1; 16]], &mut 1_000_000)?;
                    let sign = if flip { -1. } else { 1. };
                    let vol = volume(&mesh);
                    assert!(
                        (vol - sign * f64::from(thickness)).abs() < 1e-5,
                        "trial {trial}: shell {vol}"
                    );
                    let again = finish(&sheet, &stack, &[[1; 16]], &mut 1_000_000)?;
                    assert_eq!(mesh.positions, again.positions);
                    assert_eq!(mesh.indices, again.indices);
                    assert!(mesh.positions.iter().all(|p| p[0].abs() <= 1.5
                        && p[1].abs() <= 1.5
                        && p[2].abs() <= 2. * thickness + 1e-4));
                    assert!(finish(&sheet, &stack, &[[1; 16]], &mut 4).is_err());
                }
                _ => {
                    let width = rng.range(0.02, 0.14);
                    let segments = 1 + (rng.next() % 3);
                    let stack = [Step::Geometry(
                        Modifier::Bevel(Bevel::edges(width, segments)),
                        Some(0.5),
                    )];
                    let mesh = finish(&box_mesh, &stack, &[[1; 16]], &mut 1_000_000)?;
                    let vol = volume(&mesh);
                    assert!(vol > 0.5 && vol < 1., "trial {trial}: bevel volume {vol}");
                    assert!(mesh.positions.iter().all(|p| p[0] >= 1. - width - 1e-4
                        && p[0] <= 2. + width + 1e-4
                        && p[1] >= -width - 1e-4
                        && p[1] <= 1. + width + 1e-4
                        && p[2] >= -width - 1e-4
                        && p[2] <= 1. + width + 1e-4));
                    let again = finish(&box_mesh, &stack, &[[1; 16]], &mut 1_000_000)?;
                    assert_eq!(mesh.positions, again.positions);
                    assert_eq!(mesh.indices, again.indices);
                }
            }
        }
        assert_eq!(seen, [342, 341, 341]);
        Ok(())
    }
}

#[cfg(feature = "standalone-mbt")]
mod pc23 {
    use super::super::*;
    use crate::{SceneStore, blend_bridge::load_blend_to_store, scene};
    use anyhow::{Context, ensure};
    use ba_anim::rig::Rig;
    use ba_data_abi::scene_graph::Scene;
    use glam::{Mat4, Vec3};
    use std::fs;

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

    /// P-PC-23: 1024 seeded frame/rig/B-Bone/shape/constraint/IK cases.
    #[test]
    fn rig_bbone_ik_constraint_space_and_keys() -> Result<()> {
        let mut rng = Rng(0x23_7a_9c_41);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("pc23.blend");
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
        let channel = rig_obj
            .follow("pose")
            .context("pose")?
            .list("chanbase")
            .find(|c| c.string("name") == "Bone")
            .context("Bone channel")?;
        let limit = channel
            .list("constraints")
            .next()
            .context("Limit Location")?
            .follow("data")
            .context("constraint data")?
            .old();
        // Reuse the file's real slotted action (linear X: 0 to 2 over
        // frames 1..3), retimed by two repetitions of a scaled NLA clip.
        let actions: Vec<_> = b.actions().collect();
        let mut nla = ba_anim::action::anim_data(rig_obj).context("rig animation")?;
        let key = (r#"pose.bones["Bone"].location"#.to_string(), 0);
        nla.tracks = vec![ba_data_abi::blend::rig::NlaTrack {
            flags: 0,
            strips: vec![ba_data_abi::blend::rig::NlaStrip {
                action: nla.action,
                slot_handle: nla.slot_handle,
                start: 10.,
                end: 14.,
                actstart: 1.,
                actend: 3.,
                repeat: 2.,
                scale: 1.,
                influence: 1.,
                blend_mode: 0,
                extend_mode: 2,
                flags: 0,
                blend_in: 0.,
                blend_out: 0.,
            }],
        }];
        nla.action = 0;
        let mut twist_file =
            Blend::parse(include_bytes!("../../blood/ba-blend/testdata/surfaces.blend"))?;
        let owner = twist_file
            .ids("OB")
            .find(|o| o.id_name() == "Twist Rig")
            .context("twist rig")?;
        let control = owner
            .follow("pose")
            .context("twist pose")?
            .list("chanbase")
            .find(|c| c.string("name") == "control")
            .context("control")?;
        let (owner_id, channel_id, quat) = (
            owner.old(),
            control.old(),
            control.field("quat").context("quaternion")?.offset(),
        );
        for trial in 0..1024 {
            let scale = 0.4 + 2. * rng.unit();
            let phase = 0.01 + 1.98 * rng.unit();
            let reverse = trial % 2 == 1;
            let clip = &mut nla.tracks[0].strips[0];
            clip.scale = scale;
            clip.end = 10. + 4. * scale;
            clip.flags = if reverse { 1 << 11 } else { 0 };
            let time = 10. + (phase + if trial & 2 == 0 { 0. } else { 2. }) * scale;
            let channels = ba_anim::action::evaluate(&nla, &actions, time, &Default::default())?;
            let expected = if reverse { 2. - phase } else { phase };
            ensure!(
                (channels[&key] - expected).abs() < 1e-5,
                "trial {trial}: NLA time mapping"
            );
            // Swing about X preceding a signed axial twist. The driver
            // reads swing/twist Y, so independent swing cannot change it.
            let twist = 6. * rng.unit() - 3.;
            let swing = 3. * rng.unit() - 1.5;
            let mut q = glam::Quat::from_rotation_x(swing) * glam::Quat::from_rotation_y(twist);
            if trial % 2 == 0 {
                q = -q;
            }
            twist_file.patch_in(owner_id, channel_id, quat, &[q.w, q.x, q.y, q.z])?;
            let twist_rig = Rig::read(&twist_file, "Twist Rig", &[])?;
            let driven = twist_rig.pose().names()["follow"];
            let rest = Mat4::from_cols_array_2d(&twist_rig.pose().armature().bones[driven].rest);
            let actual = twist_rig.evaluate(1.)?.bones[driven];
            assert!(
                actual.abs_diff_eq(rest * Mat4::from_rotation_y(-0.375 * twist), 1e-5),
                "trial {trial}: signed twist {twist}"
            );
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
            let file = ba_data_abi::blend::Blend::parse(b.as_bytes())?;
            let rig = Rig::read(&file, "Rig", &["Skin"])?;
            let n = segments as usize;
            ensure!(
                rig.palette_rest().len() == n + 2,
                "trial {trial}: B-Bone palette size"
            );
            let mut last = -1f32;
            for ring in 0..=n {
                let m = rig.palette_rest()[1 + ring];
                ensure!(m.is_finite(), "trial {trial}: non-finite B-Bone matrix");
                let p = m.w_axis.truncate();
                ensure!(
                    p.is_finite() && p.x.abs() < 2e-5 && p.z.abs() < 2e-5,
                    "trial {trial}: B-Bone ring off axis {p:?}"
                );
                ensure!(
                    p.y >= -1e-4 && p.y <= 1. + 1e-4 && p.y + 1e-4 >= last,
                    "trial {trial}: B-Bone ring order"
                );
                last = p.y;
            }
            ensure!(
                rig.palette_rest()[1].w_axis.y.abs() < 1e-4
                    && (rig.palette_rest()[1 + n].w_axis.y - 1.).abs() < 1e-4,
                "trial {trial}: B-Bone endpoints"
            );
            let evaluated = rig.evaluate(time + 1.)?;
            ensure!(
                evaluated.world.is_finite() && evaluated.bones.iter().all(|m| m.is_finite()),
                "trial {trial}: non-finite rig"
            );
            ensure!(
                evaluated.skins.len() == 1
                    && (evaluated.skins[0].coefficients[1] - shape).abs() < 1e-5,
                "trial {trial}: shape coefficient"
            );
            fs::write(&path, b.as_bytes())?;
            let mut store = SceneStore::new(Scene::default().build()?);
            let loaded = load_blend_to_store(&path, &mut store)?;
            let rebuilt = scene::rebuild(&store.head())?;
            let tip =
                rebuilt.entities[&loaded.sidecar.object_id("Tip").context("Tip id")?].transform;
            ensure!(
                (tip[3] - x).abs() < 1e-4 && (tip[7] - 1.).abs() < 1e-4 && tip[11].abs() < 1e-4,
                "trial {trial}: Tip {tip:?} x={x}"
            );
            let skin = &rebuilt.meshes
                [&rebuilt.entities[&loaded.sidecar.object_id("Skin").context("Skin id")?].geometry];
            ensure!(skin.positions.len() == 3, "trial {trial}: skin count");
            let expected = [[x, 0., shape], [1. + x, 0., shape], [x, 1., shape]];
            for (p, e) in skin.positions.iter().zip(expected) {
                ensure!(
                    (p[0] - e[0]).abs() < 1e-4
                        && (p[1] - e[1]).abs() < 1e-4
                        && (p[2] - e[2]).abs() < 1e-4,
                    "trial {trial}: skin {p:?} vs {e:?}"
                );
            }
            ensure!(
                skin.normals.iter().flatten().all(|v| v.is_finite()),
                "trial {trial}: skin normal"
            );
            // Independent IK oracle: random reachable chain and pole plane.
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
                "trial {trial}: non-finite IK"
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
                "trial {trial}: IK oracle"
            );
            ensure!(
                y0.distance((elbow - root).normalize()) < 2e-3
                    && y1.distance((target - elbow).normalize()) < 2e-3,
                "trial {trial}: IK direction"
            );
            ensure!(
                ((elbow - root).length() - l1).abs() < 2e-3
                    && ((tail - elbow).length() - l2).abs() < 2e-3,
                "trial {trial}: IK length"
            );
        }
        Ok(())
    }
}

#[cfg(feature = "standalone-mbt")]
mod pc24 {
    use super::super::*;
    use anyhow::Context;
    use ba_data_abi::blend::scene::InstanceLimits;
    use glam::Mat4;

    /// P-PC-24: 1024 seeded collection instance offsets and signed scales,
    /// checked against independent row-vector composition and determinism.
    #[test]
    fn collection_instance_offset_hierarchy_determinism() -> Result<()> {
        let mut file = Blend::parse(include_bytes!(
            "../../blood/ba-blend/testdata/instances.blend"
        ))?;
        let instance = file.objects().find(|o| o.name == "Instance").unwrap();
        let local = file.objects().find(|o| o.name == "Local").unwrap();
        let coll = file.collections().next().context("collection")?;
        let field = file
            .get(coll.old)
            .unwrap()
            .field("instance_offset")
            .or_else(|| file.get(coll.old).unwrap().field("dupli_ofs"))
            .context("offset field")?;
        let offset_at = field.offset();
        let mut rng = 0x24_1f_3a_77u32;
        let mut unit = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng >> 8) as f32 / 16777216.
        };
        for trial in 0..1024 {
            let off = [unit() * 4. - 2., unit() * 4. - 2., unit() * 4. - 2.];
            let eloc = [unit() * 6. - 3., unit() * 6. - 3., unit() * 6. - 3.];
            let sloc = [unit() * 6. - 3., unit() * 6. - 3., unit() * 6. - 3.];
            let s = |u: f32, sign: bool| if sign { -1. } else { 1. } * (0.2 + u * 1.5);
            let escale = [
                s(unit(), trial & 1 != 0),
                s(unit(), trial & 2 != 0),
                s(unit(), trial & 4 != 0),
            ];
            let sscale = [
                s(unit(), trial & 8 != 0),
                s(unit(), trial & 16 != 0),
                s(unit(), trial & 32 != 0),
            ];
            let bytes: Vec<u8> = off.iter().flat_map(|v| v.to_le_bytes()).collect();
            file.data_mut(coll.old)?[offset_at..offset_at + 12].copy_from_slice(&bytes);
            file.set_location(instance.old, eloc)?;
            file.set_scale(instance.old, escale)?;
            file.set_location(local.old, sloc)?;
            file.set_scale(local.old, sscale)?;
            let objects: Vec<_> = file.objects().collect();
            let roots: std::collections::HashSet<u64> = [instance.old].into_iter().collect();
            let limits = InstanceLimits {
                max_instances: 256,
                max_depth: 4,
                max_work: 4096,
            };
            let a = file.collection_instances_with(
                &objects,
                &roots,
                ba_data_abi::blend::scene::InstanceMode::Render,
                limits,
            )?;
            let b = file.collection_instances_with(
                &objects,
                &roots,
                ba_data_abi::blend::scene::InstanceMode::Render,
                limits,
            )?;
            assert_eq!(a.len(), 1);
            assert_eq!(a[0].path, b[0].path);
            assert_eq!(a[0].matrix, b[0].matrix);
            assert_eq!(&a[0].path, &[instance.old, coll.old, local.old]);
            let expected_origin = [
                (sloc[0] - off[0]) * escale[0] + eloc[0],
                (sloc[1] - off[1]) * escale[1] + eloc[1],
                (sloc[2] - off[2]) * escale[2] + eloc[2],
            ];
            for axis in 0..3 {
                assert!(
                    (a[0].matrix[3][axis] - expected_origin[axis]).abs() < 1e-4,
                    "trial {trial}: origin {axis}"
                );
                assert!(
                    (a[0].matrix[axis][axis] - sscale[axis] * escale[axis]).abs() < 1e-4,
                    "trial {trial}: scale {axis}"
                );
            }
            assert!(a[0].matrix.iter().flatten().all(|v| v.is_finite()));
            let s1 =
                crate::blend_bridge::lower(&file, [1; 16], [2; 16], std::path::Path::new("."))?;
            let s2 =
                crate::blend_bridge::lower(&file, [1; 16], [2; 16], std::path::Path::new("."))?;
            assert_eq!(s1.entities.len(), s2.entities.len());
            assert_eq!(s1.meshes.len(), s2.meshes.len());
            let id = crate::blend_bridge::key([2; 16], b"OB", instance.old);
            assert_eq!(s1.entities[&id].transform, s2.entities[&id].transform);
            let geom = s1.entities[&id].geometry;
            assert_eq!(s1.meshes[&geom].positions, s2.meshes[&geom].positions);
            let world = Mat4::from_cols_array(&[
                a[0].matrix[0][0],
                a[0].matrix[0][1],
                a[0].matrix[0][2],
                0.,
                a[0].matrix[1][0],
                a[0].matrix[1][1],
                a[0].matrix[1][2],
                0.,
                a[0].matrix[2][0],
                a[0].matrix[2][1],
                a[0].matrix[2][2],
                0.,
                a[0].matrix[3][0],
                a[0].matrix[3][1],
                a[0].matrix[3][2],
                1.,
            ]);
            let origin = world.transform_point3(glam::Vec3::ZERO);
            assert!(origin.is_finite());
            assert_eq!(s1.meshes[&geom].positions.len(), 4);
        }
        Ok(())
    }
}

#[cfg(feature = "standalone-mbt")]
mod pc25 {
    use anyhow::{Context, Result, ensure};
    use ba_data_abi::blend::{Blend, mesh::Mesh};
    use glam::Vec3;
    fn bounds(mesh: &Mesh) -> (Vec3, Vec3) {
        assert!(!mesh.positions.is_empty() && mesh.face_count() > 0);
        assert!(mesh.normals.iter().flatten().all(|x| x.is_finite()));
        mesh.positions.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(a, b), &p| {
                let p = Vec3::from(p);
                assert!(p.is_finite());
                (a.min(p), b.max(p))
            },
        )
    }

    /// A Blender 5.3 poly strand, a single metaball and an extruded
    /// single-glyph custom TrueType outline packed into the same file.
    /// Patch the authored fields, then test all four generators each trial.
    #[test]
    fn hair_curves_text_metaball_finite_bounded() -> Result<()> {
        let mut file = Blend::parse(include_bytes!("../../blood/ba-blend/testdata/surfaces.blend"))?;
        let mut curve = Blend::parse(include_bytes!(
            "../../blood/ba-blend/testdata/instances.blend"
        ))?;
        let tube = curve
            .objects()
            .find(|o| o.name == "Tube")
            .context("tube")?
            .data;
        let depth = curve.get(tube).unwrap().field("ext2").unwrap().offset();
        let data = |name: &str| file.objects().find(|o| o.name == name).unwrap().data;
        let (hair, text, ball) = (data("Hair"), data("Text"), data("Blob"));
        let emitter = file
            .objects()
            .find(|o| o.name == "Emitter")
            .context("emitter")?;
        let plane = file.mesh(emitter.data)?;
        let modifier = emitter.modifiers[0].old;
        let settings = file
            .get(modifier)
            .unwrap()
            .follow("psys")
            .unwrap()
            .follow("part")
            .unwrap();
        let (part, scale) = (
            settings.old(),
            settings.field("rad_scale").unwrap().offset(),
        );
        let radius_data = file
            .get(hair)
            .unwrap()
            .field("geometry.attribute_storage")
            .context("storage")?
            .array("dna_attributes")
            .find(|a| a.string("name") == "radius")
            .context("radius")?
            .follow("data")
            .context("radius array")?
            .ptr("data");
        let text_size = file.get(text).unwrap().field("fsize").unwrap().offset();
        let text_depth = file.get(text).unwrap().field("ext1").unwrap().offset();
        let element = file
            .get(ball)
            .unwrap()
            .list("elems")
            .next()
            .context("ball")?;
        let (elem, rad) = (element.old(), element.field("rad").unwrap().offset());
        let mut rng = 0x25ab_4d93u32;
        let mut unit = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng >> 8) as f32 / 16_777_216.
        };
        for trial in 0..1024 {
            let radii = [
                0.02 + unit() * 0.13,
                0.01 + unit() * 0.07,
                0.005 + unit() * 0.025,
            ];
            file.patch_in(hair, radius_data, 0, &radii)?;
            let strands = ba_data_abi::blend::strands::tessellate(&file, hair).context("hair")?;
            assert_eq!(strands.positions.len(), 18);
            for (i, ring) in strands.positions.as_chunks::<6>().0.iter().enumerate() {
                for &p in ring {
                    let d = Vec3::from(p) - Vec3::Z * i as f32;
                    ensure!(
                        d.z.abs() < 1e-6 && (d.length() - radii[i]).abs() < 1e-6,
                        "trial {trial}: strand radius/tangent"
                    );
                }
            }
            let diameter = 0.01 + 0.04 * unit();
            file.patch_f32(part, scale, &[diameter])?;
            let parents =
                ba_data_abi::blend::strands::particle_paths(file.get(modifier).unwrap(), &plane, &mut 10000)
                    .context("parent hairs")?;
            assert_eq!(parents.positions.len(), 54);
            for strand in parents.positions.as_chunks::<18>().0 {
                let root = Vec3::from(strand[0]).lerp(Vec3::from(strand[3]), 0.5);
                for (i, ring) in strand.as_chunks::<6>().0.iter().enumerate() {
                    let center = root + Vec3::Z * (i as f32 * 0.25);
                    let r = diameter * 0.5 * (1. - 0.35 * i as f32);
                    for p in ring {
                        assert!((Vec3::from(*p).distance(center) - r).abs() < 1e-5);
                    }
                }
            }
            let tube_radius = 0.02 + unit() * 0.45;
            curve.patch_f32(tube, depth, &[tube_radius])?;
            let (a, b) = bounds(&ba_data_abi::blend::curves::tessellate(&curve, tube).context("curve")?);
            assert!(
                (b.z - 2.).abs() < 1e-5 && a.z.abs() < 1e-5 && (b.x - tube_radius).abs() < 1e-5
            );
            let size = 0.4 + unit() * 1.5;
            let extrude = 0.04 + unit() * 0.15;
            file.patch_f32(text, text_size, &[size])?;
            file.patch_f32(text, text_depth, &[extrude])?;
            let (a, b) = bounds(&ba_data_abi::blend::font::tessellate(&file, text).context("text")?);
            assert!(
                (b.z - a.z - 2. * extrude).abs() < 1e-5
                    && (b.y - a.y) > 0.4 * size
                    && (b.y - a.y) < 1.5 * size
            );
            let r = 0.8 + unit() * 0.5;
            file.patch_in(ball, elem, rad, &[r])?;
            let blob = ba_data_abi::blend::metaballs::tessellate(&file, ball).context("metaball")?;
            let (a, b) = bounds(&blob);
            let extent = r * (1. - (0.5f32 / 2.).cbrt()).sqrt();
            assert!(
                a.abs_diff_eq(Vec3::splat(-extent), 0.1) && b.abs_diff_eq(Vec3::splat(extent), 0.1)
            );
        }
        Ok(())
    }
}

#[cfg(feature = "standalone-mbt")]
mod pc26 {
    use crate::glb;
    use crate::scene;
    use anyhow::Result;
    use ba_data_abi::scene_graph::{Entity, MaterialGraph, Mesh, Scene};
    use glam::Vec3;

    fn id(n: u32) -> [u8; 16] {
        let mut out = [0; 16];
        out[..4].copy_from_slice(&n.to_le_bytes());
        out
    }

    /// P-PC-26: 1024 seeded scene-to-GLB exports, independently decoded for
    /// counts, world bounds, front-face orientation and material binding.
    #[test]
    fn scene_glb_counts_bounds_orientation_material() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("scene.glb");
        let mut rng = 0x26_91_ab_55u32;
        let mut unit = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng >> 8) as f32 / 16777216.
        };
        let positions = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let faces = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        for trial in 0..1024 {
            let color = [unit(), unit(), unit()];
            let mat_id = id(1);
            let mesh_id = id(2);
            let entity_id = id(3);
            let mut source = Scene::default();
            source
                .materials
                .insert(mat_id, MaterialGraph::principled(color));
            source.meshes.insert(
                mesh_id,
                Mesh {
                    positions: positions.clone(),
                    indices: faces.clone(),
                    normals: vec![[0., 0., 1.]; 4],
                    uv: vec![[unit(), unit()]; 12],
                    slots: vec![mat_id],
                    tri_material: vec![0; 4],
                    tri_flags: vec![1; 4],
                    ..Default::default()
                },
            );
            let sx = if trial & 1 == 0 {
                0.4 + unit()
            } else {
                -(0.4 + unit())
            };
            let sy = 0.4 + unit();
            let sz = 0.4 + unit();
            let tx = unit() * 4. - 2.;
            let ty = unit() * 4. - 2.;
            let tz = unit() * 4. - 2.;
            let transform = [sx, 0., 0., tx, 0., sy, 0., ty, 0., 0., sz, tz];
            let mut entity = Entity::new(entity_id);
            entity.geometry = mesh_id;
            entity.transform = transform;
            let name = format!("trial{trial}");
            entity.name = source.resources.string(&name)?;
            source.entities.insert(entity_id, entity);
            let scene = scene::rebuild(&source.build()?)?;
            glb::write(&scene, &path)?;
            let bytes = std::fs::read(&path)?;
            let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
            assert_eq!(&bytes[..4], b"glTF");
            assert_eq!(word(8), bytes.len());
            let json_end = 20 + word(12);
            let doc: serde_json::Value = serde_json::from_slice(&bytes[20..json_end])?;
            assert_eq!(
                doc["scenes"][0]["nodes"].as_array().unwrap().len(),
                1,
                "trial {trial}: node count"
            );
            assert_eq!(doc["meshes"].as_array().unwrap().len(), 1);
            assert_eq!(
                doc["materials"].as_array().unwrap().len(),
                1,
                "trial {trial}: material count"
            );
            let primitive = &doc["meshes"][0]["primitives"][0];
            assert_eq!(
                primitive["material"].as_u64(),
                Some(0),
                "trial {trial}: material index"
            );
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
            let idx = accessor(&primitive["indices"]);
            assert_eq!(
                idx["count"].as_u64(),
                Some(12),
                "trial {trial}: index count"
            );
            assert_eq!(idx["componentType"].as_u64(), Some(5125));
            let point = |j: usize| {
                let index = word(offset(idx) + 4 * j);
                assert!(index < p["count"].as_u64().unwrap() as usize);
                Vec3::from_array(std::array::from_fn(|axis| {
                    f32::from_bits(word(offset(p) + 12 * index + 4 * axis) as u32)
                }))
            };
            let world = |p: [f32; 3]| Vec3::new(sx * p[0] + tx, sz * p[2] + tz, -(sy * p[1] + ty));
            let expected: Vec<Vec3> = positions.iter().map(|&p| world(p)).collect();
            let mut remaining = faces.clone();
            for j in 0..4 {
                let mut tri = [0, 1, 2].map(|c| point(j * 3 + c));
                if sx * sy * sz < 0. {
                    tri.swap(1, 2);
                }
                let at = remaining.iter().position(|face| {
                    (0..3).any(|shift| {
                        (0..3).all(|i| {
                            tri[i].abs_diff_eq(expected[face[(i + shift) % 3] as usize], 2e-4)
                        })
                    })
                });
                let at = at
                    .unwrap_or_else(|| panic!("trial {trial}: missing oriented triangle {tri:?}"));
                remaining.swap_remove(at);
            }
            let min = expected.iter().copied().reduce(Vec3::min).unwrap();
            let max = expected.iter().copied().reduce(Vec3::max).unwrap();
            for (field, value) in [("min", min), ("max", max)] {
                let actual: [f32; 3] = serde_json::from_value(p[field].clone())?;
                assert!(
                    value.abs_diff_eq(actual.into(), 2e-4),
                    "trial {trial}: bounds {field} {actual:?} vs {value:?}"
                );
            }
        }
        Ok(())
    }
}
