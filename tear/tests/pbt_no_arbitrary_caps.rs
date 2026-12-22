//! The bridge half runs inside ba-core, so it exercises the actual private
//! image importer. Set BA_CYCLES_WORKER for the native validation and renders.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
use std::process::Command;

// An uncompressed HALF scanline image. Even a single channel here is 256 MiB.
fn panorama() -> Vec<u8> {
    let (width, height) = (16384u32, 8192u32);
    let mut data = vec![0x76, 0x2f, 0x31, 1, 2, 0, 0, 0];
    let mut attr = |name: &str, ty: &str, value: &[u8]| {
        data.extend(name.bytes().chain([0]).chain(ty.bytes()).chain([0]));
        data.extend((value.len() as u32).to_le_bytes());
        data.extend(value);
    };
    let mut channels = b"Y\0".to_vec();
    for n in [1u32, 0, 1, 1] {
        channels.extend(n.to_le_bytes());
    }
    channels.push(0);
    attr("channels", "chlist", &channels);
    attr("compression", "compression", &[0]);
    let window: Vec<_> = [0, 0, width - 1, height - 1]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    for name in ["dataWindow", "displayWindow"] {
        attr(name, "box2i", &window);
    }
    attr("lineOrder", "lineOrder", &[0]);
    attr("pixelAspectRatio", "float", &1f32.to_le_bytes());
    attr("screenWindowCenter", "v2f", &[0; 8]);
    attr("screenWindowWidth", "float", &1f32.to_le_bytes());
    data.push(0);
    let row = width * 2;
    let first = data.len() as u64 + 8 * u64::from(height);
    for y in 0..height {
        data.extend((first + u64::from(y) * u64::from(row + 8)).to_le_bytes());
    }
    for y in 0..height {
        data.extend(y.to_le_bytes());
        data.extend(row.to_le_bytes());
        data.resize(data.len() + row as usize, 0);
    }
    assert!(data.len() > 88 << 20);
    data
}

#[cfg(feature = "standalone-mbt")]
#[test]
fn bridge_preserves_full_size_exr() {
    use std::borrow::Cow;
    let data = panorama();
    assert_eq!(super::texture_exr::layout(&data), Some(16384 * 8192 * 2));
    assert!(matches!(
        super::normalized(Cow::Borrowed(&data)).unwrap(),
        Cow::Borrowed(_)
    ));
}

#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn bridge_and_compressed_blend() {
    assert!(
        Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "-p",
                "ba-core",
                "-p",
                "ba-blend",
                "--lib",
                "pbt_no_arbitrary_caps"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(not(feature = "standalone-mbt"))]
#[path = "support/cycles_fixture.rs"]
mod fixture;

#[cfg(not(feature = "standalone-mbt"))]
fn mesh(_: &str) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    (
        vec![-1., -1., 0., 1., -1., 0., 0., 1., 0.],
        vec![0, 1, 2],
        vec![0., 0., 1., 0., 0.5, 1.],
    )
}

#[cfg(not(feature = "standalone-mbt"))]
mod worker {
    use super::{
        Command,
        fixture::{
            self, Extended, Link, Node,
            Value::{self, *},
        },
    };
    use std::path::Path;

    fn node(id: u32, ty: &'static str, params: Vec<(&'static str, Value)>) -> Node {
        Node { id, ty, params }
    }

    fn link(src: u32, output: &'static str, dst: u32, input: &'static str) -> Link {
        Link {
            src,
            output,
            dst,
            input,
        }
    }

    fn scene() -> Extended {
        Extended {
            nodes: vec![node(1, "emission", vec![("strength", Float(1.))])],
            links: vec![link(1, "emission", 0, "surface")],
            dimensions: [64, 64],
            asset: None,
            volume_padding: 0,
            revision: 1,
            samples: 1,
        }
    }

    fn run(bin: &Path, scene: Extended, render: bool) {
        let dir = tempfile::tempdir().unwrap();
        fixture::extended(dir.path(), scene);
        let mut cmd = Command::new(bin);
        cmd.current_dir(dir.path())
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .args([
                "--scene",
                "scene.bsg",
                "--arena",
                "scene.bin",
                "--device",
                "CPU",
            ]);
        if render {
            cmd.args(["--out-png", "result.png"]);
        } else {
            cmd.arg("--validate");
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        if render {
            let image = image::open(dir.path().join("result.png"))
                .unwrap()
                .to_rgb8();
            assert_eq!(image.dimensions(), (64, 64));
            assert!(image.pixels().any(|p| p != image.get_pixel(0, 0)));
        }
    }

    #[test]
    fn invalid_single_tile_buffer_shapes() {
        let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
            return;
        };
        let bin = Path::new(&bin).canonicalize().unwrap();
        for (dimensions, oidn, reason) in [
            ([1_073_741_825, 1], false, "frame dimensions"),
            ([30_000, 24_000], true, "denoiser buffer offset overflow"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            fixture::extended(
                dir.path(),
                Extended {
                    dimensions,
                    ..scene()
                },
            );
            let mut cmd = Command::new(&bin);
            cmd.current_dir(dir.path())
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("DYLD_LIBRARY_PATH")
                .args([
                    "--scene",
                    "scene.bsg",
                    "--arena",
                    "scene.bin",
                    "--device",
                    "CPU",
                    "--validate",
                ]);
            if oidn {
                cmd.arg("--oidn");
            }
            let output = cmd.output().unwrap();
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(
                !output.status.success() && error.contains(reason),
                "{error}"
            );
        }
        // One GPU tile schedules this sample range in more work tiles than
        // Cycles can count. The CPU integrator has no such scheduler.
        let devices = std::env::var("BA_CYCLES_DEVICES").unwrap_or_default();
        let gpu = devices.split(',').find(|d| matches!(*d, "OPTIX" | "METAL"));
        for device in gpu.into_iter().chain(["CPU"]) {
            let dir = tempfile::tempdir().unwrap();
            fixture::extended(
                dir.path(),
                Extended {
                    dimensions: [1920, 1080],
                    samples: 1 << 24,
                    ..scene()
                },
            );
            let output = Command::new(&bin)
                .current_dir(dir.path())
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("DYLD_LIBRARY_PATH")
                .args(["--scene", "scene.bsg", "--arena", "scene.bin"])
                .args(["--device", device, "--validate"])
                .output()
                .unwrap();
            let error = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.success(),
                device == "CPU",
                "{device}: {error}"
            );
            assert!(
                device == "CPU" || error.contains("work tile count overflow"),
                "{error}"
            );
        }
    }

    fn displaced(method: &'static str, scale: f32, revision: u64) -> Extended {
        Extended {
            nodes: vec![
                node(1, "bsdf_toon", vec![("color", Float3([0.8, 0.2, 0.5]))]),
                node(
                    2,
                    "displacement",
                    vec![
                        ("height", Float(0.7)),
                        ("scale", Float(scale)),
                        ("displacement_method", Enum(method)),
                    ],
                ),
            ],
            links: vec![
                link(1, "BSDF", 0, "surface"),
                link(2, "displacement", 0, "displacement"),
            ],
            revision,
            samples: 4,
            ..scene()
        }
    }

    // Render each snapshot in order in one live worker and return the
    // display pixels of every frame.
    fn live_frames(bin: &Path, scenes: Vec<Extended>) -> Vec<Vec<u8>> {
        use std::io::{BufRead, BufReader, Write};
        let mut child = Command::new(bin)
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .args(["--serve", "stdio", "--device", "CPU"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut input = child.stdin.take().unwrap();
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let mut frames = Vec::new();
        for scene in scenes {
            let dir = tempfile::tempdir().unwrap();
            let (revision, samples) = (scene.revision, scene.samples);
            fixture::extended(dir.path(), scene);
            let job = serde_json::json!({
                "revision": revision, "width": 64, "height": 64,
                "bsg_path": dir.path().join("scene.bsg"),
                "arena_path": dir.path().join("scene.bin"),
                "denoise_start_sample": 0, "progressive_samples": [samples],
                "cancel_previous": true,
            });
            writeln!(input, "{job}").unwrap();
            let mut line = String::new();
            output.read_line(&mut line).unwrap();
            let frame: serde_json::Value = serde_json::from_str(&line).unwrap();
            assert!(
                frame["revision"] == revision && frame["samples_done"] == samples,
                "{line}"
            );
            let bytes = std::fs::read(frame["shm_path"].as_str().unwrap()).unwrap();
            frames.push(bytes[64..64 + 64 * 64 * 4].to_vec());
        }
        drop(input);
        assert!(child.wait().unwrap().success());
        frames
    }

    fn different_pixels(a: &[u8], b: &[u8]) -> usize {
        a.chunks(4)
            .zip(b.chunks(4))
            .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 8))
            .count()
    }

    #[test]
    fn resident_true_displacement_matches_a_fresh_worker() {
        let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
            return;
        };
        let bin = Path::new(&bin).canonicalize().unwrap();
        let steps = [("true", 5.), ("true", 2.5), ("both", 2.5), ("bump", 2.5)];
        let scenes = |range: std::ops::Range<usize>| {
            range
                .map(|i| displaced(steps[i].0, steps[i].1, i as u64 + 1))
                .collect::<Vec<_>>()
        };
        let resident = live_frames(&bin, scenes(0..steps.len()));
        // The displaced surface moves with its scale, so a shader edit that
        // displaced the previous result again would be visible.
        assert!(different_pixels(&resident[0], &resident[1]) > 64);
        assert!(different_pixels(&resident[2], &resident[3]) > 64);
        for (i, frame) in resident.iter().enumerate().skip(1) {
            let fresh = live_frames(&bin, scenes(i..i + 1));
            assert!(different_pixels(frame, &fresh[0]) <= 8, "step {i}");
        }
    }

    #[test]
    fn production_extents() {
        let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
            return;
        };
        let bin = Path::new(&bin).canonicalize().unwrap();
        let mut sky = scene();
        sky.asset = Some(super::panorama());
        sky.nodes.push(node(
            2,
            "environment_texture",
            vec![
                ("filename", Asset([0; 32])),
                ("colorspace", Enum("Linear")),
                ("alpha_type", Enum("auto")),
            ],
        ));
        sky.links.push(link(2, "color", 1, "color"));
        sky.dimensions = [8192, 4320];
        run(&bin, sky, false);

        // A complete three-step deformation stream, not a large length
        // attached to a tiny slab. An unmatched actor is valid metadata.
        let mut motion = b"BAMOT001".to_vec();
        for value in [1u32, 0, 3, (-1f32).to_bits(), 0, 1f32.to_bits(), 1, 1] {
            motion.extend(value.to_le_bytes());
        }
        motion.extend([b'x', 2, 1]);
        for v in [1f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.] {
            motion.extend(v.to_le_bytes());
        }
        let vertices = 1_048_577u32;
        motion.extend(vertices.to_le_bytes());
        motion.resize(motion.len() + vertices as usize * 3 * 3 * 4, 0);
        assert!(motion.len() > 32 << 20);
        run(
            &bin,
            Extended {
                asset: Some(motion),
                ..scene()
            },
            false,
        );
        run(
            &bin,
            Extended {
                volume_padding: 128 << 20,
                ..scene()
            },
            false,
        );
    }

    #[test]
    fn surface_sky_and_stock_nodes() {
        let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
            return;
        };
        let bin = Path::new(&bin).canonicalize().unwrap();
        let mut sky = scene();
        sky.nodes
            .push(node(2, "sky_texture", vec![("sky_type", Enum("preetham"))]));
        sky.links.push(link(2, "color", 1, "color"));
        run(&bin, sky, true);

        // The importer carries procedural sky settings through the
        // existing environment texture asset socket.
        let mut marker = b"BASKY001".to_vec();
        marker.extend([0; 8]);
        for v in [0f32, 0., 1., 2., 0.3, 0.01, 1., 0.5, 0., 0., 1., 1., 1.] {
            marker.extend(v.to_le_bytes());
        }
        let mut graph = scene();
        graph.asset = Some(marker);
        graph.nodes.push(node(
            2,
            "environment_texture",
            vec![
                ("filename", Asset([0; 32])),
                ("colorspace", Enum("Linear")),
                ("alpha_type", Enum("auto")),
            ],
        ));
        graph.links.push(link(2, "color", 1, "color"));
        run(&bin, graph, true);

        for (ty, outputs) in [
            (
                "hair_info",
                &[
                    "is_strand",
                    "intercept",
                    "length",
                    "thickness",
                    "tangent_normal",
                    "random",
                ][..],
            ),
            (
                "particle_info",
                &[
                    "index",
                    "random",
                    "age",
                    "lifetime",
                    "location",
                    "size",
                    "velocity",
                    "angular_velocity",
                ][..],
            ),
            ("light_falloff", &["quadratic", "linear", "constant"][..]),
        ] {
            for output in outputs {
                let mut graph = scene();
                let params = if ty == "light_falloff" {
                    vec![("strength", Float(2.)), ("smooth", Float(0.2))]
                } else {
                    vec![]
                };
                graph.nodes.push(node(2, ty, params));
                graph.links.push(link(2, output, 1, "color"));
                run(&bin, graph, true);
            }
        }
        for method in ["bump", "true", "both"] {
            let mut graph = scene();
            graph.nodes = vec![
                node(
                    1,
                    "bsdf_toon",
                    vec![
                        (
                            "component",
                            Enum(if method == "both" {
                                "glossy"
                            } else {
                                "diffuse"
                            }),
                        ),
                        ("color", Float3([0.8, 0.2, 0.5])),
                        ("size", Float(0.6)),
                        ("smooth", Float(0.1)),
                    ],
                ),
                node(
                    2,
                    "displacement",
                    vec![
                        ("height", Float(0.7)),
                        ("scale", Float(0.2)),
                        ("midlevel", Float(0.5)),
                        ("space", Enum("object")),
                        ("displacement_method", Enum(method)),
                    ],
                ),
            ];
            graph.links = vec![
                link(1, "BSDF", 0, "surface"),
                link(2, "displacement", 0, "displacement"),
            ];
            run(&bin, graph, true);
        }
    }

    #[test]
    fn deep_parent_hierarchy_and_large_string_table_validate() {
        use ba_scene_graph::{
            Entity, Error, Scene, Slab, Validated,
            shader::{Link as ShaderLink, MaterialGraph, Node as ShaderNode, Value as ShaderValue},
        };
        use std::collections::BTreeMap;

        fn id(n: u32) -> [u8; 16] {
            let mut id = [0; 16];
            id[..4].copy_from_slice(&n.to_le_bytes());
            id
        }

        let mut deep = Scene::default();
        for n in 1..=150u32 {
            let mut entity = Entity::new(id(n));
            if n > 1 {
                entity.parent = id(n - 1);
            }
            deep.entities.insert(entity.id, entity);
        }
        let snapshot = deep.build().expect("150-deep hierarchy");
        let descriptor = snapshot.descriptor();
        let validated = Validated::new(&descriptor, snapshot.slabs().map(Slab::bytes))
            .expect("validated 150-deep hierarchy");
        assert_eq!(validated.root(), snapshot.root());
        assert_eq!(validated.revision(), snapshot.revision());

        let mut cyclic = Scene::default();
        for (n, parent) in [(1u32, 2u32), (2, 3), (3, 1)] {
            let mut entity = Entity::new(id(n));
            entity.parent = id(parent);
            cyclic.entities.insert(entity.id, entity);
        }
        assert!(matches!(cyclic.build(), Err(Error::Depth)));

        const STRINGS: usize = 5000;
        const ATTRIBUTES: usize = 4988;
        const MATH: usize = ATTRIBUTES / 2;
        assert_eq!(ATTRIBUTES % 2, 0);
        let mut nodes = BTreeMap::new();
        for i in 0..ATTRIBUTES {
            nodes.insert(
                i as u32 + 1,
                ShaderNode {
                    ty: "attribute",
                    params: BTreeMap::from([(
                        "attribute",
                        ShaderValue::Str(format!("attribute_{i:04}")),
                    )]),
                },
            );
        }
        let first_math = ATTRIBUTES as u32 + 1;
        for i in 0..MATH {
            nodes.insert(
                first_math + i as u32,
                ShaderNode {
                    ty: "math",
                    params: BTreeMap::new(),
                },
            );
        }
        let background = first_math + MATH as u32;
        nodes.insert(
            background,
            ShaderNode {
                ty: "background_shader",
                params: BTreeMap::from([("strength", ShaderValue::F32(1.0))]),
            },
        );
        let mut links = Vec::new();
        for i in 0..MATH {
            let math = first_math + i as u32;
            if i > 0 {
                links.push(ShaderLink {
                    src: math - 1,
                    out: "value",
                    dst: math,
                    inlet: "value1",
                });
            }
            links.push(ShaderLink {
                src: (2 * i) as u32 + 1,
                out: "fac",
                dst: math,
                inlet: "value2",
            });
            links.push(ShaderLink {
                src: (2 * i + 1) as u32 + 1,
                out: "fac",
                dst: math,
                inlet: "value3",
            });
        }
        links.push(ShaderLink {
            src: background - 1,
            out: "value",
            dst: background,
            inlet: "color",
        });
        links.push(ShaderLink {
            src: background,
            out: "background",
            dst: 0,
            inlet: "surface",
        });
        let material = MaterialGraph { nodes, links };
        let (encoded, strings) = material.encode().expect("large material graph encodes");
        let count = u32::from_le_bytes(strings[..4].try_into().unwrap()) as usize;
        assert_eq!(count, STRINGS);
        let decoded = MaterialGraph::decode(&encoded, &strings).expect("large graph decodes");
        assert_eq!(decoded.nodes, material.nodes);
        let mut got_links = decoded.links.clone();
        let mut want_links = material.links.clone();
        got_links.sort_by_key(|l| (l.dst, l.inlet, l.src, l.out));
        want_links.sort_by_key(|l| (l.dst, l.inlet, l.src, l.out));
        assert_eq!(got_links, want_links);
    }

    #[test]
    fn live_config_accepts_8k_and_high_samples_without_arbitrary_caps() {
        use ba_commands::NativeEngine;
        use ba_core::SceneStore;
        use ba_core::cycles_live::{LiveConfig, LiveRenderer};
        use ba_core::dom::{Kind, ResetSpec};
        use serde_json::json;

        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        let scene_handle = engine.active_scene().unwrap();
        for (path, value) in [
            ("render.resolution_x", json!(8192)),
            ("render.resolution_y", json!(8192)),
            ("cycles.samples", json!(100_000)),
            ("render.dither_intensity", json!(5.0_f64)),
            ("cycles.film_exposure", json!(1_000_000_000.0_f64)),
            ("cycles.blur_glossy", json!(500.0_f64)),
            ("cycles.volume_max_steps", json!(100_000)),
            ("cycles.max_bounces", json!(2048)),
        ] {
            engine.set_json(scene_handle, path, value.clone()).unwrap();
            match path {
                "render.dither_intensity" | "cycles.film_exposure" | "cycles.blur_glossy" => {
                    assert_eq!(
                        engine.get_json(scene_handle, path).unwrap().as_f64(),
                        value.as_f64(),
                        "{path}"
                    );
                }
                _ => assert_eq!(
                    engine.get_json(scene_handle, path).unwrap(),
                    value,
                    "{path}"
                ),
            }
        }
        let cube = engine.find(Kind::Object, "Cube").unwrap();
        let array = engine.create_modifier(cube, "ARRAY", "Array").unwrap();
        engine.set_json(array, "count", json!(200_000)).unwrap();
        assert_eq!(engine.get_json(array, "count").unwrap(), json!(200_000));

        let store = SceneStore::new(ba_scene_graph::Scene::default().build().unwrap());
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("missing-ba-cycles-worker");
        let start_error = |width: u32, height: u32, samples: Vec<u32>| match LiveRenderer::start(
            &store,
            LiveConfig::new(missing.clone(), width, height, samples),
        ) {
            Ok(_) => panic!("unexpected live renderer start for {width}x{height}"),
            Err(error) => error.to_string(),
        };
        for (width, height, samples, expected) in [
            (0, 8, vec![1], "live dimensions must be 1..=65536"),
            (8, 0, vec![1], "live dimensions must be 1..=65536"),
            (65_537, 8, vec![1], "live dimensions must be 1..=65536"),
            (8, 65_537, vec![1], "live dimensions must be 1..=65536"),
            (
                65_536,
                65_536,
                vec![1],
                "exceeds the Cycles dimension product limit",
            ),
            (
                8,
                8,
                vec![],
                "live render needs at least one progressive sample milestone",
            ),
            (8, 8, vec![0, 1], "strictly increasing in 1..=16777216"),
            (8, 8, vec![4, 4], "strictly increasing in 1..=16777216"),
            (
                8,
                8,
                vec![16_777_217],
                "strictly increasing in 1..=16777216",
            ),
        ] {
            let error = start_error(width, height, samples);
            assert!(error.contains(expected), "{width}x{height}: {error}");
        }
        let error = start_error(8192, 8192, vec![100_000]);
        assert!(
            !error.contains("live dimensions")
                && !error.contains("live frame")
                && !error.contains("live render needs")
                && !error.contains("live sample milestones"),
            "{error}"
        );
    }

    #[test]
    fn worker_accepts_unrestricted_shaders_colorspaces_and_extents() {
        let Some(bin) = std::env::var_os("BA_CYCLES_WORKER") else {
            return;
        };
        let bin = Path::new(&bin).canonicalize().unwrap();
        let validate_dir = |dir: &Path| {
            let output = Command::new(&bin)
                .current_dir(dir)
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("DYLD_LIBRARY_PATH")
                .args([
                    "--scene",
                    "scene.bsg",
                    "--arena",
                    "scene.bin",
                    "--device",
                    "CPU",
                    "--validate",
                ])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        };
        fn tiny_png() -> Vec<u8> {
            use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
            let mut bytes = Vec::new();
            PngEncoder::new(&mut bytes)
                .write_image(&[255u8, 128, 0, 255], 1, 1, ExtendedColorType::Rgba8)
                .unwrap();
            bytes
        }

        let mut large = scene();
        large.dimensions = [8192, 4320];
        large.samples = 100_000;
        run(&bin, large, false);

        for output in ["pointiness", "random_per_island"] {
            let mut geometry = scene();
            geometry.nodes = vec![node(1, "geometry", vec![]), node(2, "emission", vec![])];
            geometry.links = vec![
                link(1, output, 2, "strength"),
                link(2, "emission", 0, "surface"),
            ];
            run(&bin, geometry, false);
        }

        let mut volume = scene();
        volume.links = vec![link(1, "emission", 0, "volume")];
        run(&bin, volume, false);

        let mut absorption = scene();
        absorption.nodes = vec![node(1, "absorption_volume", vec![])];
        absorption.links = vec![link(1, "volume", 0, "volume")];
        run(&bin, absorption, false);

        let mut holdout = scene();
        holdout.nodes = vec![node(1, "holdout", vec![])];
        holdout.links = vec![link(1, "holdout", 0, "surface")];
        run(&bin, holdout, false);

        let mut diffuse = scene();
        diffuse.nodes = vec![node(
            1,
            "diffuse_bsdf",
            vec![("color", Float3([0.8, 0.6, 0.4]))],
        )];
        diffuse.links = vec![link(1, "BSDF", 0, "surface")];
        run(&bin, diffuse, false);

        let mut noise = scene();
        noise.nodes = vec![
            node(
                1,
                "noise_texture",
                vec![("dimensions", Enum("1D")), ("scale", Float(4.))],
            ),
            node(2, "emission", vec![]),
        ];
        noise.links = vec![
            link(1, "fac", 2, "strength"),
            link(2, "emission", 0, "surface"),
        ];
        run(&bin, noise, false);

        let mut extreme_emission = scene();
        extreme_emission.nodes = vec![node(1, "emission", vec![("strength", Float(1e12))])];
        run(&bin, extreme_emission, false);

        let transform = tempfile::tempdir().unwrap();
        fixture::live(transform.path(), 1, 0., 1e12, 0., 0., 0);
        validate_dir(transform.path());

        let mut textured = scene();
        textured.asset = Some(tiny_png());
        textured.nodes = vec![
            node(
                1,
                "image_texture",
                vec![
                    ("filename", Asset([0; 32])),
                    ("colorspace", Enum("Linear Rec.709")),
                    ("alpha_type", Enum("auto")),
                ],
            ),
            node(2, "emission", vec![("strength", Float(1.))]),
        ];
        textured.links = vec![
            link(1, "color", 2, "color"),
            link(2, "emission", 0, "surface"),
        ];
        run(&bin, textured, false);
    }
}
