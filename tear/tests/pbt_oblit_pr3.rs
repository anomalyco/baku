//! P-OB-1..3. Standalone ba-core runner and optional live-session differential.
//! The Tear workspace supplies the live reference; the native workspace
//! always checks the complete frozen capture and live search transcript.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn live_schema_and_native_properties() {
    let mut command = std::process::Command::new(env!("CARGO"));
    // The snapshot includes platform-specific defaults (Metal, audio
    // devices). Only use a matching platform as the live reference.
    #[cfg(target_os = "macos")]
    let reference = live_reference();
    #[cfg(target_os = "macos")]
    command.env("BA_OB3_LIVE", reference.path());
    assert!(
        command
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-core",
                "--test",
                "pbt_oblit_pr3"
            ])
            .status()
            .unwrap()
            .success()
    );
}
#[cfg(all(not(feature = "standalone-mbt"), target_os = "macos"))]
fn live_reference() -> tempfile::NamedTempFile {
    use ba_commands::{HandlerRegistry, SessionState};
    use ba_protocol::BaConfig;
    use ba_spec::SpecRegistry;
    use blender_sys::BlenderEngine;
    use serde_json::{Value, json};
    let engine = BlenderEngine::init_default(false).unwrap();
    let registry = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("oblit-pr3");
    let mut config = BaConfig::default();
    let index: Value =
        serde_json::from_str(&engine.oracle_introspect_json(r#"{"op":"index"}"#).unwrap()).unwrap();
    assert_eq!(index["structs"].as_object().unwrap().len(), 4111);
    let mut describes = std::collections::BTreeMap::new();
    for (field, kind) in [
        ("structs", "struct"),
        ("operators", "operator"),
        ("nodes", "node"),
        ("modifiers", "modifier"),
        ("constraints", "constraint"),
    ] {
        let ids: Vec<_> = match index[field].as_array() {
            Some(list) => list.iter().map(|v| v.as_str().unwrap()).collect(),
            None => index[field]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect(),
        };
        for id in ids {
            let kind = if kind == "node" {
                index[field][id]["kind"].as_str().unwrap()
            } else {
                kind
            };
            let result = registry
                .dispatch(
                    "schema.describe",
                    &json!({"id":id,"kind":kind}),
                    &engine,
                    &mut state,
                    &mut config,
                    &specs,
                )
                .unwrap();
            describes.insert(format!("{kind}:{id}"), result);
        }
    }
    let file = tempfile::NamedTempFile::new().unwrap();
    serde_json::to_writer(&file, &json!({"describes":describes})).unwrap();
    file
}

#[cfg(feature = "standalone-mbt")]
mod native {
    use ba_core::{
        bmesh::{Face, Mesh},
        preview_raster::*,
        schema_oracle,
    };
    use glam::{Vec2, Vec3};
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, BTreeSet};
    const TRIALS: usize = 1024;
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

    #[test]
    fn p_ob_1_live_rna() {
        let oracle = schema_oracle::oracle();
        assert_eq!(oracle.struct_count(), 4111);
        let entries = oracle.entries().collect::<Vec<_>>();
        assert_eq!(entries.len(), 7124);
        // Hash the serialized *responses*, not a second parse of the
        // snapshot: this also detects lossy float defaults on the wire.
        let responses: BTreeMap<_, _> = entries.iter().copied().collect();
        assert_eq!(
            blake3::hash(&serde_json::to_vec(&responses).unwrap())
                .to_hex()
                .as_str(),
            "5ddd6fecd49ebaf9c06a93339ffabb2b3222d6ccbf28006be8bfb02003e36b7b"
        );
        if let Some(file) = std::env::var_os("BA_OB3_LIVE") {
            let live: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
            let expected = live["describes"].as_object().unwrap();
            assert!(expected.len() >= 7000);
            for (key, ref_value) in expected {
                let (kind, id) = key.split_once(':').unwrap();
                assert_eq!(oracle.lookup(kind, id), Some(ref_value), "{key}");
            }
        }
        let mut transcript = vec![];
        for (i, (key, expected)) in entries.into_iter().enumerate() {
            let (kind, id) = key.split_once(':').unwrap();
            let result = schema_oracle::describe(&json!({"kind":kind,"id":id})).unwrap();
            assert_eq!(&result, expected);
            if i % 4 == 0 {
                let q = &id[..id.len().min(3 + i % 6)];
                let params = json!({"query":q,"category":if i%12==0{kind}else{"all"},"limit":1+i%15,"headless_only":i%8==0});
                let result = schema_oracle::search(&params).unwrap();
                transcript.push((params, result));
            }
        }
        assert_eq!(transcript.len(), 1781);
        // Independently dispatched against dev-83 after warming its index.
        assert_eq!(
            blake3::hash(&serde_json::to_vec(&transcript).unwrap())
                .to_hex()
                .as_str(),
            "05724e6ef14fb06e21f2f01e20a64fd462aee7da638540b58c3286e9d0877dec"
        );
    }

    // Closed oriented prism, variable valence and aspect ratio. The bottom,
    // top and side charts deliberately disagree at shared positions.
    fn prism(n: usize, r: Vec3) -> Mesh {
        let mut mesh = Mesh::default();
        for z in [-1., 1.] {
            for i in 0..n {
                let a = std::f32::consts::TAU * i as f32 / n as f32;
                mesh.positions.push(Vec3::new(a.cos(), a.sin(), z) * r);
            }
        }
        mesh.faces.push(Face::new((0..n).rev()));
        mesh.faces.push(Face::new(n..2 * n));
        for i in 0..n {
            let j = (i + 1) % n;
            mesh.faces.push(Face::new([i, j, j + n, i + n]));
        }
        for (i, f) in mesh.faces.iter_mut().enumerate() {
            f.material = (i % 3) as u32;
            f.smooth = i % 2 == 0;
            for (j, c) in f.corners.iter_mut().enumerate() {
                c.uv = Vec2::new(i as f32, j as f32);
            }
        }
        mesh
    }

    fn closed(mesh: &Mesh) {
        mesh.validate().unwrap();
        let mut arcs = BTreeSet::new();
        let mut volume = 0.;
        let mut used = BTreeSet::new();
        for f in &mesh.faces {
            assert!(f.material < 3);
            let p = mesh.positions[f.corners[0].vertex];
            let mut normal = Vec3::ZERO;
            for (a, b) in f.pairs() {
                assert!(arcs.insert((a.vertex, b.vertex)), "duplicate half edge");
                used.insert(a.vertex);
                let cross = (mesh.positions[a.vertex] - p).cross(mesh.positions[b.vertex] - p);
                normal += cross;
                volume += p.dot(cross);
            }
            assert!(normal.length_squared() > 1e-14, "collapsed face {f:?}");
        }
        for &(a, b) in &arcs {
            assert!(arcs.contains(&(b, a)), "boundary {a} -> {b}");
        }
        assert!(volume > 0.);
        assert_eq!(used.len(), mesh.positions.len());
        assert_eq!(arcs.len(), 2 * mesh.edges.len());
        assert_eq!(
            mesh.positions.len() + mesh.faces.len(),
            mesh.edges.len() + 2
        );
    }

    #[test]
    fn p_ob_2_all_operations() {
        let mut rng = Rng(0x173911ea);
        let names = ba_spec::specs::mesh::op_names();
        assert_eq!(names.len(), 13);
        let mut counts = BTreeMap::new();
        for i in 0..TRIALS {
            let n = 3 + (rng.next() as usize % 7);
            let r = Vec3::new(1. + rng.unit(), 1. + rng.unit(), 1. + rng.unit());
            let base = prism(n, r);
            let ops = [
                json!({"op":"subdivide","cuts":1+i%3}),
                json!({"op":"extrude","selection":{"faces":[1]},"offset":[0,0,rng.unit()+0.1]}),
                json!({"op":"bevel","segments":1+i%3,"affect":if i%2==0{"VERTICES"}else{"EDGES"}}),
                json!({"op":"smooth","factor":0.1+rng.unit()*0.3}),
                json!({"op":"triangulate"}),
                json!({"op":"recalc_normals"}),
                json!({"op":"scale_verts","scale":1.125,"axis_mask":"xz"}),
                json!({"op":"transform","rotate_degrees":[10,i%360,15],"translate":[0,1,2]}),
                json!({"op":"noise_displace","seed":i,"strength":0.01}),
                json!({"op":"gaussian_deform","center":[0,0,0],"radius":2,"delta":0.1}),
                json!({"op":"merge_by_distance","distance":0.001}),
                json!({"op":"inset","selection":{"faces":[1]},"thickness":0.04,"depth":0.1,"individual":i%2==0}),
                json!({"op":"set_smooth_shading","smooth":true}),
            ];
            for op in ops {
                let mut input = base.clone();
                let name = op["op"].as_str().unwrap();
                match name {
                    "recalc_normals" => input.faces[i % (n + 2)].corners.reverse(),
                    "merge_by_distance" => {
                        input.positions.push(input.positions[0]);
                        input.faces[0].corners[n - 1].vertex = 2 * n;
                    }
                    _ => {}
                }
                let mesh = input.apply(std::slice::from_ref(&op)).unwrap();
                closed(&mesh);
                assert!(mesh.positions.iter().all(|p| p.abs().max_element() < 8.));
                match name {
                    "triangulate" => assert!(mesh.faces.iter().all(|f| f.corners.len() == 3)),
                    "set_smooth_shading" => assert!(mesh.faces.iter().all(|f| f.smooth)),
                    "recalc_normals" | "merge_by_distance" => assert_eq!(mesh.faces, base.faces),
                    "subdivide" | "extrude" | "bevel" | "inset" => {
                        assert!(mesh.faces.len() > base.faces.len())
                    }
                    _ => assert_ne!(mesh.positions, base.positions),
                }
                *counts.entry(name.to_owned()).or_insert(0) += 1;
            }
        }
        for name in names {
            assert_eq!(counts[&name], TRIALS);
        }
    }

    #[test]
    fn p_ob_3_depth_coverage_projection() {
        let mut rng = Rng(0x7cc11fa5);
        for i in 0..TRIALS {
            let d = 4. + rng.unit() * 3.;
            let size = 0.6 + rng.unit() * 0.5;
            let settings = Settings {
                width: 48 + i % 9,
                height: 41,
                preset: if i % 2 == 0 {
                    Preset::Workbench
                } else {
                    Preset::Wireframe
                },
                ssaa: i % 4 < 2,
                shading: [
                    Shading::Clay,
                    Shading::Flat,
                    Shading::Smooth,
                    Shading::Matcap,
                ][i / 8 % 4],
                ..Settings::default()
            };
            let camera = Camera {
                eye: Vec3::Z * d,
                projection: if i % 8 < 4 {
                    Projection::Perspective { vertical_fov: 1. }
                } else {
                    Projection::Orthographic { height: 5. }
                },
                ..Camera::default()
            };
            let mesh = prism(3 + (rng.next() % 9) as usize, Vec3::new(size, size, 0.5));
            let frame = render(&mesh, camera, settings).unwrap();
            assert_eq!(frame, render(&mesh, camera, settings).unwrap());
            let center = (frame.height / 2) * frame.width + frame.width / 2;
            assert!((frame.depth[center] - (d - 0.5)).abs() < 0.001);
            assert_ne!(frame.rgba[center], settings.background);
            assert!(frame.depth[0].is_infinite());
            let pixels = frame.depth.iter().filter(|d| d.is_finite()).count();
            assert!(pixels > 10 && pixels < frame.width * frame.height / 2);
            let point = camera
                .project(Vec3::new(size, 0., 0.5), frame.width, frame.height)
                .unwrap()
                .unwrap();
            let extent = if i % 8 < 4 {
                (d - 0.5) * 0.5f32.tan() * 2.
            } else {
                5.
            };
            assert!((point.x - (frame.width as f32 * 0.5 + size * 41. / extent)).abs() < 0.001);
            if settings.preset == Preset::Wireframe {
                let plain = render(
                    &mesh,
                    camera,
                    Settings {
                        preset: Preset::Workbench,
                        ..settings
                    },
                )
                .unwrap();
                assert_eq!(frame.depth, plain.depth);
                assert_ne!(frame.rgba, plain.rgba);
            }
        }
    }

    #[test]
    fn shared_bevel_arcs_and_acute_miters() {
        let cube = prism(4, Vec3::ONE);
        for segments in [2, 3, 5] {
            for profile in [0., 5. / 18., 0.5, 1.] {
                for selection in [
                    json!({"edges":[0]}),
                    json!({"edges":[0,1]}),
                    json!({"faces":[0]}),
                ] {
                    let out=cube.apply(&[json!({"op":"bevel","segments":segments,"profile":profile,"selection":selection})]).unwrap();
                    closed(&out);
                    let mut points = BTreeSet::new();
                    for p in &out.positions {
                        assert!(points.insert(p.to_array().map(f32::to_bits)));
                    }
                    if selection == json!({"edges":[0]}) && segments == 2 {
                        assert_eq!(
                            (out.positions.len(), out.edges.len(), out.faces.len()),
                            (12, 18, 8)
                        );
                    }
                }
            }
        }
        let triangle = prism(3, Vec3::ONE);
        for width in [0.5, 0.6, 1.5] {
            let out = triangle
                .apply(&[json!({"op":"bevel","offset":width,"clamp_overlap":true})])
                .unwrap();
            closed(&out);
            for (a, b) in triangle.faces[0].corners.iter().zip(&out.faces[0].corners) {
                let before = triangle.positions[a.vertex].truncate();
                let after = out.positions[b.vertex].truncate();
                assert!(before.dot(after) > 0.);
            }
        }
    }

    #[test]
    fn integral_numbers_defaults_and_weld_cleanup() {
        let cube = prism(4, Vec3::ONE);
        for op in ["subdivide", "bevel", "noise_displace"] {
            let (key, n) = match op {
                "subdivide" => ("cuts", 3),
                "bevel" => ("segments", 4),
                _ => ("seed", -93),
            };
            let expected = cube
                .apply(&[json!({"op":op,key:n,"selection":{"faces":[0]}})])
                .unwrap();
            assert_eq!(
                expected,
                cube.apply(&[json!({"op":op,key:n as f64,"selection":{"faces":[0.0]}})])
                    .unwrap()
            );
        }
        assert!(cube.apply(&[json!({"op":"subdivide","cuts":1.5})]).is_err());
        assert_eq!(
            cube.apply(&[json!({"op":"gaussian_deform","delta":1})])
                .unwrap(),
            cube.apply(&[json!({"op":"gaussian_deform","delta":1,"radius":0.5})])
                .unwrap()
        );
        let scaled = cube
            .apply(&[json!({"op":"extrude","selection":{"faces":[1]},"scale":0.5})])
            .unwrap();
        assert!(scaled.positions.iter().all(|v| v.z.abs() <= 1.));
        let strip = cube
            .apply(&[json!({"op":"extrude","selection":{"edges":[0]},"offset":[0,0,1]})])
            .unwrap();
        assert_eq!(strip.faces.len(), cube.faces.len() + 1);
        let mut mesh = Mesh {
            positions: vec![
                Vec3::ZERO,
                Vec3::X * 0.01,
                Vec3::Y,
                Vec3::Z,
                Vec3::ONE,
                Vec3::NEG_Y,
            ],
            faces: vec![Face::new([0, 1, 2])],
            edges: vec![[3, 4]],
        };
        mesh = mesh
            .apply(&[json!({"op":"merge_by_distance","distance":0.1})])
            .unwrap();
        assert!(mesh.faces.is_empty());
        assert_eq!(mesh.edges, [[0, 1]]);
        assert_eq!(mesh.positions, [Vec3::Z, Vec3::ONE, Vec3::NEG_Y]);
    }
}
