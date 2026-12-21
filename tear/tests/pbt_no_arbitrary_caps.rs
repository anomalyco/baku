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
#[allow(dead_code)]
#[path = "../../native/ba-cycles-worker/tests/fixture.rs"]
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
            ([30_000, 24_000], true, "denoiser component count overflow"),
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
}
