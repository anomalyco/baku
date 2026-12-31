//! P-PC-18..21. Included by ba-core's unit suite to exercise private lowering
//! without exposing test hooks in the public API.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track5b() {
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
                "pbt_parity_track5b"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    use super::super::*;
    use ba_data_abi::blend::scene::LightType;
    use glam::{Mat4, Vec3};
    const CASES: usize = 1024;
    const SOURCE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
    struct Rng(u32);
    impl Rng {
        fn sample(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) as f32 / 16777216.
        }
    }
    fn field(file: &mut Blend<'_>, old: u64, key: &str, bytes: &[u8]) -> Result<()> {
        let value = file
            .get(old)
            .context("block")?
            .field(key)
            .context("field")?;
        let (offset, len) = (value.offset(), value.bytes().len());
        let dst = &mut file.data_mut(old)?[offset..offset + len];
        dst.fill(0);
        dst[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    #[test]
    fn p_pc_18_nested_group_reroutes_and_mute() -> Result<()> {
        let mut file = Blend::parse(SOURCE)?;
        let m = file.materials().find(|m| m.name == "Grouped").unwrap();
        let mut tree = m.node_tree().unwrap().clone();
        let group = tree.node("Group.001").unwrap().clone();
        let input = file
            .get(group.inputs[0].old)
            .unwrap()
            .follow("default_value")
            .unwrap()
            .old();
        let output = tree
            .node_by_idname("ShaderNodeOutputMaterial")
            .unwrap()
            .clone();
        // Reuse the embedded tree as a second group, retaining the real
        // interface, inner reroute, and disconnected invalid group.
        field(&mut file, output.old, "idname", b"NodeGroupOutput")?;
        let outer = tree.nodes.iter_mut().find(|n| n.old == group.old).unwrap();
        outer.id = tree.old;
        outer.outputs[0].identifier = "Surface".into();
        let source = tree.links[0].clone();
        let mut rng = Rng(0x1800_5511);
        for i in 0..CASES {
            let rough = rng.sample();
            field(&mut file, input, "value", &rough.to_le_bytes())?;
            let mut case = tree.clone();
            for j in 0..(i % 8) {
                let mut pass = output.clone();
                pass.old = u64::MAX / 2 + j as u64;
                pass.idname = if j % 2 == 0 {
                    "NodeReroute"
                } else {
                    "ShaderNodeMixShader"
                }
                .into();
                pass.flag = 1 << 9;
                pass.outputs = group.outputs.clone();
                let last = case.links.last_mut().unwrap();
                last.to_node = pass.old;
                last.to_socket = pass.inputs[0].old;
                let mut next = source.clone();
                next.from_node = pass.old;
                next.from_socket = pass.outputs[0].old;
                case.nodes.push(pass);
                case.links.push(next);
            }
            let lower = || {
                graph(
                    &file,
                    &case,
                    &mut Scene::default(),
                    Path::new("."),
                    "ShaderNodeOutputMaterial",
                )
            };
            let g = lower()?.context("lost surface")?;
            assert_eq!(g.nodes.len(), 1);
            assert_eq!(g.links.len(), 1);
            assert_eq!(g.nodes[&1].params["roughness"], Value::F32(rough));
            assert_eq!(g.encode()?, lower()?.unwrap().encode()?);
        }
        Ok(())
    }

    #[test]
    fn p_pc_19_spectral_world_and_environment() -> Result<()> {
        let file = Blend::parse(SOURCE)?;
        let m = file
            .materials()
            .find(|m| m.name == "ImplicitEmission")
            .unwrap();
        let tree = m.node_tree().unwrap();
        let mut n = tree.node_by_idname("ShaderNodeRGB").unwrap().clone();
        let mut rng = Rng(0x1927_ac47);
        let mut scene = Scene::default();
        for i in 0..CASES {
            n.idname = if i % 2 == 0 {
                "ShaderNodeBlackbody"
            } else {
                "ShaderNodeWavelength"
            }
            .into();
            let input = if i % 2 == 0 {
                15000. * rng.sample()
            } else {
                370. + 430. * rng.sample()
            };
            let mut socket = n.outputs[0].clone();
            socket.default = SocketValue::Float(input);
            socket.linked = false;
            n.inputs = vec![socket];
            let color = describe(&file, &n, &mut scene, Path::new("."))?
                .unwrap()
                .node;
            let Value::F3(rgb) = color.params["value"] else {
                panic!()
            };
            assert!(rgb.iter().all(|v| v.is_finite() && *v >= 0.));
            if i % 2 == 0 && input < 800. {
                assert_eq!(rgb[1..], [0., 0.]);
            }
            if i % 2 == 1 && (500.0..540.).contains(&input) {
                assert!(rgb[1] > rgb[0] && rgb[1] > rgb[2]);
            }
            let mut params = [
                0.,
                0.,
                1.,
                1. + 9. * rng.sample(),
                rng.sample(),
                0.01,
                1.,
                rng.sample(),
                -rng.sample(),
                rng.sample() * 1000.,
                1.,
                1.,
                1.,
            ];
            let sky = sky::asset(&mut scene, (i % 4) as i64, i % 2 == 0, params).unwrap();
            let Value::Asset(key) = sky.node.params["filename"] else {
                panic!()
            };
            let bytes = &scene.assets.0[&<[u8; 16]>::try_from(&key[..16]).unwrap()];
            assert_eq!(&bytes[..8], b"BASKY001");
            assert_eq!(bytes[8], (i % 4) as u8);
            assert_eq!(bytes.len(), 68);
            for (a, b) in bytes[16..].as_chunks::<4>().0.iter().zip(params) {
                assert_eq!(f32::from_le_bytes(*a), b);
            }
            params[i % 13] = if i % 2 == 0 { f32::NAN } else { f32::INFINITY };
            assert!(sky::asset(&mut scene, 2, true, params).is_none());
            let env = texture_definition(
                true,
                [42; 32],
                "Linear Rec.709",
                None,
                Some(TextureSettings {
                    projection: (i & 1) as i64,
                    interpolation: (i % 3) as i64,
                    extension: 0,
                    blend: 0.,
                }),
            )
            .node;
            let mut g = MaterialGraph {
                nodes: BTreeMap::from([
                    (
                        1,
                        Node {
                            ty: "background_shader",
                            params: BTreeMap::from([("strength", Value::F32(5. * rng.sample()))]),
                        },
                    ),
                    (
                        2,
                        Node {
                            ty: "mix",
                            params: BTreeMap::from([
                                ("fac", Value::F32(rng.sample())),
                                ("mix_type", Value::Enum("mix".into())),
                            ]),
                        },
                    ),
                    (3, env),
                    (4, color),
                ]),
                links: vec![
                    Link {
                        src: 1,
                        out: "background",
                        dst: 0,
                        inlet: "surface",
                    },
                    Link {
                        src: 2,
                        out: "color",
                        dst: 1,
                        inlet: "color",
                    },
                    Link {
                        src: 3,
                        out: "color",
                        dst: 2,
                        inlet: "color1",
                    },
                    Link {
                        src: 4,
                        out: "color",
                        dst: 2,
                        inlet: "color2",
                    },
                ],
            };
            g.encode()?;
            g.nodes
                .get_mut(&3)
                .unwrap()
                .params
                .insert("projection", Value::Enum("mirrorball".into()));
            assert!(g.encode().is_err());
        }
        Ok(())
    }

    #[test]
    fn p_pc_20_display_and_texture_contract() -> Result<()> {
        let mut file = Blend::parse(SOURCE)?;
        let old = file.ids("SC").next().unwrap().old();
        let mut rng = Rng(0x2020_0123);
        for i in 0..CASES {
            let (view, look) = [
                (
                    "AgX",
                    if i % 8 == 0 {
                        "AgX - Greyscale"
                    } else {
                        "AgX - Punchy"
                    },
                ),
                ("Filmic", "High Contrast"),
                ("Standard", "None"),
                ("Khronos PBR Neutral", "None"),
            ][i % 4];
            let exposure = 20. * rng.sample() - 10.;
            let gamma = 0.1 + 4. * rng.sample();
            field(
                &mut file,
                old,
                "view_settings.view_transform",
                view.as_bytes(),
            )?;
            field(&mut file, old, "view_settings.look", look.as_bytes())?;
            field(
                &mut file,
                old,
                "view_settings.exposure",
                &exposure.to_le_bytes(),
            )?;
            field(&mut file, old, "view_settings.gamma", &gamma.to_le_bytes())?;
            let mut scene = Scene::default();
            world_settings::apply(&file, &mut scene)?;
            let profile = scene.provenance.clone();
            world_settings::apply(&file, &mut scene)?;
            assert_eq!(profile, scene.provenance);
            assert_eq!(scene.color.view, scene.resources.string(view)?);
            assert_eq!(
                scene.color.look,
                if look == "None" {
                    ba_data_abi::scene_graph::NULL
                } else {
                    scene.resources.string(look)?
                }
            );
            assert_eq!((scene.color.exposure, scene.color.gamma), (exposure, gamma));
            let (space, expected) = [
                ("Raw", "Non-Color"),
                ("Linear Rec.709", "Linear"),
                ("sRGB", "sRGB"),
                ("Non-Colour", "Non-Color"),
            ][(i / 4) % 4];
            let mode = (i / 16 % 4) as i64;
            let payload = [i as u8; 16];
            let tagged =
                crate::blend_bridge::image::with_alpha(std::borrow::Cow::Borrowed(&payload), mode)?;
            if mode >= 2 {
                assert_eq!(tagged[8], mode as u8);
                assert_eq!(&tagged[12..], payload);
            } else {
                assert_eq!(&tagged[..], payload);
            }
            let alpha = i / 16 % 2;
            let wrap = i / 32 % 4;
            let interp = i / 128 % 4;
            let def = texture_definition(
                false,
                [43; 32],
                space,
                Some(alpha as i64),
                Some(TextureSettings {
                    projection: 0,
                    extension: wrap as i64,
                    interpolation: interp as i64,
                    blend: rng.sample(),
                }),
            );
            for (key, value) in [
                ("colorspace", expected),
                ("alpha_type", ["straight", "premul"][alpha]),
                ("extension", ["periodic", "clamp", "black", "mirror"][wrap]),
                (
                    "interpolation",
                    ["linear", "closest", "cubic", "smart"][interp],
                ),
            ] {
                assert_eq!(def.node.params[key], Value::Enum(value.into()));
            }
        }
        Ok(())
    }

    #[test]
    fn p_pc_21_radiometry_and_exposure_interval() -> Result<()> {
        let bytes = ba_data_abi::blend::writer::Scene::default().encode(ba_data_abi::blend::Compression::Raw)?;
        let file = Blend::parse(&bytes)?;
        let mut l = file.lights().next().unwrap();
        let mut rng = Rng(0x21ff_0afe);
        for i in 0..CASES {
            let [x, y, r] = [rng.sample() + 0.1, rng.sample() + 0.1, rng.sample() + 0.1];
            l.ty = [
                LightType::Area,
                LightType::Spot,
                LightType::Sun,
                LightType::Point,
            ][i % 4];
            l.area_shape_id = [0, 1, 4, 5][i / 4 % 4];
            l.normalized = i / 16 % 2 == 0;
            l.area_size_x = x;
            l.area_size_y = y;
            l.radius = r;
            l.sun_angle = r;
            l.energy = 1000. * rng.sample();
            l.exposure = 8. * rng.sample() - 4.;
            let pose = Mat4::from_scale(Vec3::new(-2., 3., 1.));
            let light = crate::blend_bridge::light([1; 16], &l, pose);
            let pi = std::f32::consts::PI;
            let area = match l.ty {
                LightType::Area => {
                    6. * x
                        * if l.area_shape_id % 2 == 0 { x } else { y }
                        * if l.area_shape_id >= 4 { pi / 4. } else { 1. }
                }
                LightType::Sun => pi * (r / 2.).sin().powi(2),
                _ => 4. * pi * r * r,
            };
            let power = l.energy * 2f32.powf(l.exposure) * if l.normalized { 1. } else { area };
            assert!((light.energy - power).abs() < 1e-5 * power.max(1.));
            let strength = rng.sample() * 200.;
            let mut emission = MaterialGraph::principled([x, y, r]);
            let shader = emission.nodes.get_mut(&1).unwrap();
            shader.params.insert("emission_color", Value::F3([r, x, y]));
            shader
                .params
                .insert("emission_strength", Value::F32(strength));
            let mut scene = Scene::default();
            let id = [2; 16];
            scene.materials.insert(id, emission);
            let snapshot = scene.build()?;
            assert_eq!(
                snapshot.material(id).unwrap().nodes[&1].params["emission_strength"],
                Value::F32(strength)
            );
            let width = rng.sample() * 2.;
            let pos = (i % 3) as i64;
            let [a, b] = world_settings::interval(true, width, pos);
            assert!(a <= 0. && b >= 0.);
            assert_eq!(b - a, width);
            assert_eq!(a + b, [0., width, -width][pos as usize]);
            assert_eq!(world_settings::interval(false, width, pos), [0.; 2]);
        }
        Ok(())
    }
}
