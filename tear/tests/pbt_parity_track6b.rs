//! P-PC-27..31. Run inside ba-core to exercise the importer without
//! exporting private bridge helpers or requiring Blender at test time.
#![allow(unexpected_cfgs)]

#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track6b() {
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
                "pbt_parity_track6b"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    use super::super::*;
    use crate::blend_bridge::{camera_light, image as images};
    use ba_data_abi::scene_graph::{Entity, IDENTITY, Mesh, Motion};
    use glam::{Mat4, Vec2, Vec3};
    use std::borrow::Cow;

    const N: usize = 1024;
    const SOURCE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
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
    fn patch_field(file: &mut Blend<'_>, old: u64, key: &str, bytes: &[u8]) -> Result<()> {
        let f = file.get(old).context("ID")?.field(key).context("field")?;
        let range = f.offset()..f.offset() + f.bytes().len();
        let dst = &mut file.data_mut(old)?[range];
        dst.fill(0);
        dst[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    // A nested group feeds Surface at the same time as a second DAG feeds
    // Volume. Check both links, not just the existence of a valid fallback.
    #[test]
    fn p_pc_27_group_surface_volume_hair_and_curves() -> Result<()> {
        let mut file = Blend::parse(SOURCE)?;
        let m = file.materials().find(|m| m.name == "Grouped").unwrap();
        let mut tree = m.node_tree().unwrap().clone();
        let group = tree.node("Group.001").unwrap().clone();
        let default = file
            .get(group.inputs[0].old)
            .unwrap()
            .follow("default_value")
            .unwrap()
            .old();
        let output = tree
            .node_by_idname("ShaderNodeOutputMaterial")
            .unwrap()
            .clone();
        patch_field(&mut file, output.old, "idname", b"NodeGroupOutput")?;
        let outer = tree.nodes.iter_mut().find(|n| n.old == group.old).unwrap();
        outer.id = tree.old;
        outer.outputs[0].identifier = "Surface".into();
        let mut volume = group.clone();
        volume.old = u64::MAX / 3;
        volume.flag = 0;
        volume.inputs.truncate(1);
        volume.inputs[0].name = "Density".into();
        volume.inputs[0].identifier = "Density".into();
        volume.inputs[0].linked = false;
        let mut link = tree.links[0].clone();
        link.from_node = volume.old;
        link.from_socket = volume.outputs[0].old;
        link.to_node = output.old;
        link.to_socket = output.input("Volume").context("volume socket")?.old;
        tree.links.push(link);
        let mut input = volume.inputs[0].clone();
        input.name = "Color".into();
        input.identifier = "Color".into();
        input.type_code = SOCK_RGBA;
        input.default = SocketValue::Color([0.2, 0.3, 0.5, 1.]);
        input.old = u64::MAX / 4;
        input.linked = true;
        let mut rgb = group.clone();
        rgb.old = u64::MAX / 5;
        rgb.idname = "ShaderNodeRGB".into();
        rgb.flag = 0;
        rgb.outputs[0].type_code = SOCK_RGBA;
        let mut color_link = tree.links[0].clone();
        color_link.from_node = rgb.old;
        color_link.from_socket = rgb.outputs[0].old;
        color_link.to_node = volume.old;
        color_link.to_socket = input.old;
        volume.inputs.push(input);
        tree.links.push(color_link);
        let mut rng = Rng(0x6b27_0001);
        for i in 0..N {
            let roughness = rng.unit();
            let density = 10. * rng.unit();
            patch_field(&mut file, default, "value", &roughness.to_le_bytes())?;
            volume.idname = [
                "ShaderNodeVolumeAbsorption",
                "ShaderNodeVolumeScatter",
                "ShaderNodeVolumePrincipled",
            ][i % 3]
                .into();
            volume.custom1 = (i % 5) as i16;
            volume.inputs[0].default = SocketValue::Float(density);
            let tint = [rng.unit(), rng.unit(), rng.unit(), 1.];
            rgb.outputs[0].default = SocketValue::Color(tint);
            tree.nodes.push(rgb.clone());
            tree.nodes.push(volume.clone());
            let mut scene = Scene::default();
            let mut g = graph(
                &file,
                &tree,
                &mut scene,
                Path::new("."),
                "ShaderNodeOutputMaterial",
            )?
            .context("lost DAG")?;
            tree.nodes.pop();
            tree.nodes.pop();
            let (raw, strings) = g.encode()?;
            let decoded = MaterialGraph::decode(&raw, &strings)?;
            assert_eq!(decoded.nodes[&1].params["roughness"], Value::F32(roughness));
            let root = g.links.iter().find(|l| l.dst == 0).unwrap().src;
            assert_eq!(g.nodes[&root].ty, "add_closure", "P-PC-27 {i}");
            let v = g
                .links
                .iter()
                .find(|l| l.dst == root && l.inlet == "closure2")
                .unwrap()
                .src;
            assert_eq!(g.nodes[&v].params["strength"], Value::F32(density));
            assert!(
                scene
                    .assets
                    .0
                    .values()
                    .any(|a| a.starts_with(b"BACL0001") && a[8] == 1 + (i % 3) as u8)
            );
            let marker = scene
                .assets
                .0
                .values()
                .find(|v| v.starts_with(b"BACL0001"))
                .unwrap();
            for (bytes, v) in marker[12..24].as_chunks::<4>().0.iter().zip(tint) {
                assert_eq!(
                    f32::from_le_bytes(*bytes),
                    v,
                    "P-PC-27 lost folded color {i}"
                );
            }
            let edge = g.links.iter_mut().find(|l| l.dst == root).unwrap();
            edge.src = root;
            edge.out = "closure";
            assert!(g.encode().is_err(), "P-PC-27 cycle {i}");
            let mut hair = volume.clone();
            hair.idname = "ShaderNodeBsdfHairPrincipled".into();
            hair.custom1 = (i % 3) as i16;
            let described = shader_closure::describe(&file, &hair).unwrap();
            assert!(described.closure.is_none());
            assert_eq!(described.node.ty, "principled_hair_bsdf");
            let modes = [
                "Direct coloring",
                "Melanin concentration",
                "Absorption coefficient",
            ];
            assert_eq!(
                described.node.params["parametrization"],
                Value::Enum(modes[i % 3].into())
            );
            let y = 0.1 + 0.8 * rng.unit();
            let curve = world_view::bake(
                &[(Vec2::ZERO, 2), (Vec2::new(0.5, y), 2), (Vec2::ONE, 2)],
                [0., 1.],
                true,
            )
            .unwrap();
            let t = rng.unit();
            assert!(
                (curve.eval(t * 0.5) - t * y).abs() < 2e-5,
                "P-PC-27 vector handles {i}"
            );
        }
        Ok(())
    }

    #[test]
    fn p_pc_28_sky_radiometry_and_ray_flags() -> Result<()> {
        let mut file = Blend::parse(SOURCE)?;
        let ob = file.ids("OB").find(|v| v.int("type") == 1).unwrap();
        let old = ob.old();
        let name = ob.id_name().to_owned();
        let field = if ob.field("visibility_flag").is_some() {
            "visibility_flag"
        } else {
            "restrictflag"
        };
        let bytes = ba_data_abi::blend::writer::Scene::default().encode(ba_data_abi::blend::Compression::Raw)?;
        let mut light = Blend::parse(&bytes)?.lights().next().unwrap();
        let mut rng = Rng(0x6b28_1234);
        for i in 0..N {
            let flags = rng.next() & 0x7f8;
            patch_field(&mut file, old, field, &flags.to_le_bytes())?;
            let object = file.objects().find(|o| o.old == old).unwrap();
            assert_eq!(crate::blend_bridge::visibility(&object), !(flags >> 3) & 63);
            let mut scene = Scene::default();
            light_settings::apply(&file, &mut scene);
            let ray = scene
                .assets
                .0
                .values()
                .filter(|b| b.starts_with(b"BALIT001"))
                .find_map(|b| {
                    b.windows(name.len())
                        .position(|v| v == name.as_bytes())
                        .map(|offset| b[offset + name.len()] & 3)
                })
                .unwrap_or_default();
            assert_eq!(u32::from(ray), flags >> 9, "P-PC-28 flags {i}");
            let params = [
                0.,
                0.,
                1.,
                1. + 9. * rng.unit(),
                rng.unit(),
                0.01,
                4. * rng.unit(),
                rng.unit(),
                rng.unit(),
                2500. * rng.unit(),
                1.,
                1.,
                1.,
            ];
            let sky = sky::asset(&mut scene, (i % 4) as i64, i % 2 == 1, params).unwrap();
            let Value::Asset(h) = sky.node.params["filename"] else {
                panic!()
            };
            let data = &scene.assets.0[&<[u8; 16]>::try_from(&h[..16])?];
            assert_eq!(data[8], (i % 4) as u8);
            assert_eq!(data[12], (i % 2) as u8);
            assert_eq!(f32::from_le_bytes(data[40..44].try_into()?), params[6]);
            let mut invalid = params;
            invalid[i % 13] = f32::NAN;
            assert!(sky::asset(&mut scene, 2, false, invalid).is_none());
            light.ty = ba_data_abi::blend::scene::LightType::Area;
            light.area_shape_id = 1;
            light.normalized = false;
            light.area_size_x = 0.1 + rng.unit();
            light.area_size_y = 0.1 + rng.unit();
            light.exposure = rng.unit() * 10. - 5.;
            light.energy = 100. * rng.unit();
            let tfm = Mat4::from_scale(Vec3::new(-2., 3., 1.));
            let power = light.energy
                * 2f32.powf(light.exposure)
                * light.area_size_x
                * light.area_size_y
                * 6.;
            assert!((camera_light::power(&light, tfm) - power).abs() <= 1e-5 * power.max(1.));
        }
        Ok(())
    }

    #[test]
    fn p_pc_29_transform_deformation_and_shutter() -> Result<()> {
        let mut rng = Rng(0x6b29_4321);
        for i in 0..N {
            let width = 0.001 + rng.unit() * 3.;
            let interval = world_settings::interval(true, width, (i % 3) as i64);
            let offsets = motion_samples::sample_offsets(interval, 1 + i % 3);
            assert_eq!(offsets.len(), [3, 5, 9][i % 3]);
            assert_eq!([offsets[0], *offsets.last().unwrap()], interval);
            assert!(offsets.windows(2).all(|w| w[0] < w[1]) && offsets.contains(&0.));
            let fps = 20. + rng.unit() * 40.;
            let mut scene = Scene::default();
            let mut transforms = Vec::new();
            let mut deforms = Vec::new();
            let mut times = Vec::new();
            let vel = 5. * rng.unit();
            let base = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
            for dt in offsets.iter().copied() {
                times.extend(crate::blend_bridge::geometry::color_bytes(dt / fps));
                let mut pose = IDENTITY;
                pose[3] = dt * vel;
                assert!(motion_samples::certifies(&IDENTITY, &pose));
                transforms.extend(
                    pose.into_iter()
                        .flat_map(crate::blend_bridge::geometry::color_bytes),
                );
                let mut positions = base;
                positions[2][2] = dt * vel;
                deforms.extend(
                    scene.resources.raw(
                        7,
                        positions
                            .into_iter()
                            .flatten()
                            .flat_map(crate::blend_bridge::geometry::color_bytes)
                            .collect(),
                    )?,
                );
            }
            let mut bad = IDENTITY;
            bad[0] = -1. - rng.unit();
            assert!(!motion_samples::certifies(&IDENTITY, &bad));
            let mut motion = Motion {
                n: offsets.len() as u32,
                mode: 1,
                open: interval[0] / fps,
                close: interval[1] / fps,
                times: scene.resources.raw(5, times)?,
                values: scene.resources.raw(10, transforms)?,
            };
            let mut entity = Entity::new([2; 16]);
            entity.geometry = [3; 16];
            entity.motion = scene.resources.motion(&motion)?;
            scene.entities.insert(entity.id, entity);
            motion.mode = 2;
            motion.values = scene.resources.raw(1, deforms)?;
            let deform = scene.resources.motion(&motion)?;
            scene.meshes.insert(
                [3; 16],
                Mesh {
                    positions: base.to_vec(),
                    indices: vec![[0, 1, 2]],
                    tri_flags: vec![0],
                    tri_material: vec![0],
                    slots: vec![[4; 16]],
                    deform,
                    ..Mesh::default()
                },
            );
            scene
                .materials
                .insert([4; 16], MaterialGraph::principled([0.5; 3]));
            scene.render.shutter = interval;
            let snapshot = scene.build()?;
            assert_eq!(snapshot.mesh([3; 16]).unwrap().deform, deform);
            let mut edited = crate::scene::rebuild(&snapshot)?;
            motion.n -= 1;
            edited.meshes.get_mut(&[3; 16]).unwrap().deform = edited.resources.motion(&motion)?;
            assert!(edited.build().is_err(), "P-PC-29 truncated samples {i}");
        }
        Ok(())
    }

    #[test]
    fn p_pc_30_display_alpha_and_tile_order() -> Result<()> {
        use image::ImageEncoder;
        let mut file = Blend::parse(SOURCE)?;
        let old = file.ids("SC").next().unwrap().old();
        let mut rng = Rng(0x6b30_4321);
        for i in 0..N {
            let (view, look) = [
                ("AgX", "AgX - Punchy"),
                ("Standard", "None"),
                ("Filmic", "High Contrast"),
            ][i % 3];
            let gamma = 0.2 + 4. * rng.unit();
            let ev = 12. * rng.unit() - 6.;
            patch_field(
                &mut file,
                old,
                "view_settings.view_transform",
                view.as_bytes(),
            )?;
            patch_field(&mut file, old, "view_settings.look", look.as_bytes())?;
            patch_field(&mut file, old, "view_settings.exposure", &ev.to_le_bytes())?;
            patch_field(&mut file, old, "view_settings.gamma", &gamma.to_le_bytes())?;
            let mut scene = Scene::default();
            world_settings::apply(&file, &mut scene)?;
            assert_eq!(scene.color.view, scene.resources.string(view)?);
            assert_eq!(
                scene.color.look,
                if look == "None" {
                    ba_data_abi::scene_graph::NULL
                } else {
                    scene.resources.string(look)?
                }
            );
            assert_eq!((scene.color.exposure, scene.color.gamma), (ev, gamma));
            let mut png = Vec::new();
            image::codecs::png::PngEncoder::new(&mut png).write_image(
                &rng.next().to_le_bytes(),
                1,
                1,
                image::ExtendedColorType::Rgba8,
            )?;
            let tile = 1002 + i64::from(rng.next() % 999);
            let data = images::tile_set(vec![tile, 1001], |_| Ok(Cow::Borrowed(&png)))?;
            assert_eq!(&data[..8], b"BAUDIM01");
            assert_eq!(u32::from_le_bytes(data[12..16].try_into()?), 1001);
            let off = 20 + png.len();
            assert_eq!(
                u32::from_le_bytes(data[off..off + 4].try_into()?),
                tile as u32
            );
            assert_eq!(&data[off + 8..], png);
            assert!(images::tile_set(vec![tile, tile], |_| Ok(Cow::Borrowed(&png))).is_err());
            let mode = (i % 4) as i64;
            let asset = images::with_alpha(Cow::Borrowed(&data), mode)?;
            assert_eq!(asset.starts_with(b"BAALPH01"), mode >= 2);
            let (space, label) = [
                ("Linear Rec.709", "Linear"),
                ("sRGB", "sRGB"),
                ("Raw", "Non-Color"),
            ][i % 3];
            let def = texture_definition(i % 2 == 0, [1; 32], space, Some(mode), None);
            assert_eq!(def.node.params["colorspace"], Value::Enum(label.into()));
            assert_eq!(
                def.node.params["alpha_type"],
                Value::Enum(["straight", "premul", "auto", "auto"][i % 4].into())
            );
        }
        Ok(())
    }

    #[test]
    fn p_pc_31_worker_staging_and_finite_depth() -> Result<()> {
        // This invokes 8 lanes × 128 trials against the actual worker helpers.
        use std::process::Command;
        let dir = tempfile::tempdir()?;
        let bin = dir
            .path()
            .join(format!("plate{}", std::env::consts::EXE_SUFFIX));
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../native/ba-cycles-worker/tests/plate_staging.cpp");
        let mut cmd = Command::new(std::env::var_os("CXX").unwrap_or_else(|| {
            if cfg!(target_env = "msvc") {
                "cl".into()
            } else {
                "c++".into()
            }
        }));
        cmd.current_dir(dir.path());
        if cfg!(target_env = "msvc") {
            cmd.args(["/EHsc", "/std:c++20"])
                .arg(format!("/Fe:{}", bin.display()))
                .arg(source);
        } else {
            cmd.args(["-std=c++20", "-pthread"])
                .arg(source)
                .arg("-o")
                .arg(&bin);
        }
        ensure!(cmd.status()?.success(), "P-PC-31 compile native assertions");
        ensure!(
            Command::new(bin).status()?.success(),
            "P-PC-31 worker invariants"
        );
        Ok(())
    }
}
