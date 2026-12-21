//! Native library tests run inside the cage evaluator. Every case builds
//! its own input and compares the native result with an independent model
//! of the Blender 5.3 rule it implements.
#![allow(unexpected_cfgs)]
#[cfg(not(feature = "standalone-mbt"))]
#[test]
fn parity_track11() {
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
                "pbt_parity_track11"
            ])
            .status()
            .unwrap()
            .success()
    );
}

#[cfg(feature = "standalone-mbt")]
mod cases {
    // P-PC-61: inputs formerly declined by invented count, depth and work
    // ceilings follow the general Blender behaviour instead.
    mod p_pc_61_no_caps {
        use super::super::super::*;
        use ba_geonodes_gpu::FieldExpr;
        use glam::Vec3;

        const TRIALS: usize = 1024;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn single_vertex(engine: &Engine, position: [f32; 3]) -> Result<ba_geonodes_gpu::Mesh> {
            ba_geonodes_gpu::Mesh::new(
                engine,
                &[Vec3::from_array(position)],
                Topology::default(),
                &[],
            )
        }

        #[test]
        fn p_pc_61_field_depth_and_nodes_follow_general_expressions() -> Result<()> {
            let engine = Engine::cpu();
            let mesh = single_vertex(&engine, [0.25, -0.5, 1.5])?;
            let (mut deep, mut wide, mut shallow, mut narrow) = (0, 0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let depth = if next().is_multiple_of(2) {
                    20 + (next() % 40) as usize
                } else {
                    65 + (next() % 80) as usize
                };
                let leaves = if next().is_multiple_of(2) {
                    60 + (next() % 150) as usize
                } else {
                    280 + (next() % 120) as usize
                };
                let mut chain = FieldExpr::Float(0.0);
                for _ in 0..depth {
                    chain = FieldExpr::Add(Box::new(chain), Box::new(FieldExpr::Float(1.0)));
                }
                let mut level: Vec<FieldExpr> =
                    (0..leaves).map(|_| FieldExpr::Float(1.0)).collect();
                while level.len() > 1 {
                    let mut upper = Vec::with_capacity(level.len().div_ceil(2));
                    let mut items = level.into_iter();
                    while let Some(a) = items.next() {
                        if let Some(b) = items.next() {
                            upper.push(FieldExpr::Add(Box::new(a), Box::new(b)));
                        } else {
                            upper.push(a);
                        }
                    }
                    level = upper;
                }
                let tree = level.pop().context("leaf tree")?;
                let offset = FieldExpr::Add(Box::new(chain), Box::new(tree));
                let moved = ba_geonodes_gpu::set_position(
                    &engine,
                    &mesh,
                    &FieldExpr::Position,
                    &offset,
                    &FieldExpr::Bool(true),
                )?;
                let out = engine.download(&moved.positions)?;
                let expected = depth as f32 + leaves as f32;
                let got = out[0];
                ensure!(
                    (got.x - (0.25 + expected)).abs() < 1e-4
                        && (got.y - (-0.5 + expected)).abs() < 1e-4
                        && (got.z - (1.5 + expected)).abs() < 1e-4,
                    "seed {seed}: got {got:?} expected offset {expected}"
                );
                let nodes = 2 * depth + 2 * leaves + 1;
                if depth > 64 {
                    deep += 1;
                } else {
                    shallow += 1;
                }
                if nodes > 512 {
                    wide += 1;
                } else {
                    narrow += 1;
                }
            }
            assert!(deep > 0 && shallow > 0 && wide > 0 && narrow > 0);
            Ok(())
        }

        fn ramp_model(t: f32, stops: &[(f32, Vec3)]) -> Vec3 {
            let mut k = 0usize;
            for (i, (position, _)) in stops.iter().enumerate() {
                if *position <= t {
                    k = i;
                }
            }
            if t < stops[0].0 {
                return stops[0].1;
            }
            if k + 1 >= stops.len() {
                return stops[k].1;
            }
            let (a, ca) = stops[k];
            let (b, cb) = stops[k + 1];
            let denom = b - a;
            let f = if denom.abs() > 1e-12 {
                ((t - a) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ca.lerp(cb, f)
        }

        #[test]
        fn p_pc_61_color_ramp_accepts_more_than_sixteen_stops() -> Result<()> {
            let engine = Engine::cpu();
            let (mut above, mut below) = (0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let count = if next().is_multiple_of(2) {
                    1 + (next() % 16) as usize
                } else {
                    17 + (next() % 16) as usize
                };
                let step = 0.9 / count as f32;
                let mut stops: Vec<(f32, Vec3)> = (0..count)
                    .map(|i| {
                        let position =
                            (i as f32 + 0.05 + 0.9 * ((next() % 1000) as f32 / 1000.0)) * step;
                        let color = Vec3::new(
                            (next() % 1001) as f32 / 1000.0,
                            (next() % 1001) as f32 / 1000.0,
                            (next() % 1001) as f32 / 1000.0,
                        );
                        (position, color)
                    })
                    .collect();
                stops.sort_by(|a, b| a.0.total_cmp(&b.0));
                let fac = -0.2 + 1.4 * ((next() % 1000) as f32 / 1000.0);
                let mesh = single_vertex(&engine, [fac, 0.0, 0.0])?;
                let ramp = FieldExpr::ColorRamp {
                    fac: Box::new(FieldExpr::Position),
                    stops: stops.clone(),
                };
                let moved = ba_geonodes_gpu::set_position(
                    &engine,
                    &mesh,
                    &FieldExpr::Position,
                    &ramp,
                    &FieldExpr::Bool(true),
                )?;
                let out = engine.download(&moved.positions)?;
                let expected = ramp_model(fac.clamp(0.0, 1.0), &stops);
                let got = out[0];
                ensure!(
                    (got.x - (fac + expected.x)).abs() < 1e-4
                        && (got.y - expected.y).abs() < 1e-4
                        && (got.z - expected.z).abs() < 1e-4,
                    "seed {seed}: got {got:?} expected {expected:?}"
                );
                if count > 16 {
                    above += 1;
                } else {
                    below += 1;
                }
            }
            assert!(above > 0 && below > 0);
            Ok(())
        }

        #[test]
        fn p_pc_61_preflight_accepts_uncapped_modifier_inputs() -> Result<()> {
            let engine = Engine::cpu();
            let (mut level_above, mut face_above, mut weld_above) = (0, 0, 0);
            for seed in 0..TRIALS {
                let mut next = rng(seed);
                let kind = next() % 3;
                let (n, expected_ok, op) = match kind {
                    0 => {
                        let level = next() % 16;
                        let n = if next().is_multiple_of(2) {
                            3 + (next() % 50) as usize
                        } else {
                            260 + (next() % 40) as usize
                        };
                        if (7..=11).contains(&level) {
                            level_above += 1;
                        }
                        if n > 256 {
                            face_above += 1;
                        }
                        (
                            n,
                            level <= 11,
                            Modifier::Subsurf(ba_geonodes_gpu::Subsurf {
                                levels: level,
                                simple: false,
                            }),
                        )
                    }
                    1 => {
                        let segments = 1 + (next() % 1000);
                        let n = if next().is_multiple_of(2) {
                            3 + (next() % 50) as usize
                        } else {
                            260 + (next() % 40) as usize
                        };
                        if n > 256 {
                            face_above += 1;
                        }
                        (
                            n,
                            true,
                            Modifier::Bevel(ba_geonodes_gpu::Bevel::edges(1.0, segments)),
                        )
                    }
                    _ => {
                        let (n, count) = if next().is_multiple_of(2) {
                            (8usize, 1_000_000u32)
                        } else {
                            (3 + (next() % 5) as usize, 1 + (next() % 1000))
                        };
                        if n.checked_mul(n)
                            .and_then(|work| work.checked_mul(count as usize - 1))
                            .is_some_and(|work| work > 32_000_000)
                        {
                            weld_above += 1;
                        }
                        (
                            n,
                            true,
                            Modifier::Array(ba_geonodes_gpu::Array {
                                count,
                                constant: Vec3::ZERO,
                                relative: Vec3::ZERO,
                                object: glam::Mat4::IDENTITY,
                                merge: Some(0.001),
                            }),
                        )
                    }
                };
                let positions: Vec<Vec3> = (0..n)
                    .map(|i| Vec3::new(i as f32, (i % 3) as f32, 0.0))
                    .collect();
                let mut topology = Topology::default();
                let face: Vec<u32> = (0..n as u32).collect();
                topology.push(&face);
                let cage = ba_geonodes_gpu::Mesh::new(&engine, &positions, topology, &[])?;
                let mut remaining = usize::MAX;
                let result = preflight(&op, &cage, &mut remaining);
                assert_eq!(result.is_ok(), expected_ok, "seed {seed} kind {kind}");
                if result.is_ok() {
                    assert!(remaining < usize::MAX);
                } else {
                    assert_eq!(remaining, usize::MAX);
                }
            }
            assert!(level_above > 0 && face_above > 0 && weld_above > 0);
            Ok(())
        }

        #[test]
        fn p_pc_61_overflow_header_counts_return_errors() -> Result<()> {
            use ba_blend::writer;
            let bytes = writer::Scene {
                materials: vec![writer::Shader::default()],
                meshes: vec![writer::MeshObject {
                    name: "Mesh".into(),
                    geometry: writer::Geometry {
                        positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                        face_offsets: vec![0, 3],
                        corner_verts: vec![0, 1, 2],
                        material_indices: vec![0],
                        ..Default::default()
                    },
                    ..Default::default()
                }],
                ..Default::default()
            }
            .encode(ba_blend::Compression::Raw)?;
            let base = Blend::parse(&bytes)?;
            let mesh = base.ids("ME").next().context("mesh")?;
            let mesh_old = mesh.old();
            let groups = [
                ["verts_num", "totvert"],
                ["edges_num", "totedge"],
                ["faces_num", "totpoly"],
                ["corners_num", "totloop"],
            ];
            let mut targets = Vec::new();
            for pair in groups {
                for name in pair {
                    if let Some(field) = mesh.field(name) {
                        targets.push((name, field.bytes().len()));
                        break;
                    }
                }
            }
            ensure!(!targets.is_empty(), "mesh header fields missing");
            for seed in 0..TRIALS {
                let (name, len) = targets[seed % targets.len()];
                let value = match len {
                    2 => 0x7fffu64,
                    4 => 0x7fff_ffffu64,
                    8 => 0x7fff_ffff_ffff_ffffu64,
                    _ => continue,
                };
                let field = mesh.field(name).context("mesh count field")?;
                let at = field.bytes().as_ptr() as usize - base.as_bytes().as_ptr() as usize;
                let mut patched = bytes.clone();
                patched[at..at + len].copy_from_slice(&value.to_le_bytes()[..len]);
                let file = Blend::parse(&patched)?;
                assert!(
                    file.mesh(mesh_old).is_err(),
                    "seed {seed} field {name} accepted an oversized header count"
                );
            }
            let engine = Engine::cpu();
            let bad = Topology {
                indices: vec![0, 1, 2],
                face_offsets: vec![0, u32::MAX],
            };
            assert!(
                ba_geonodes_gpu::Mesh::new(&engine, &[Vec3::ZERO], bad, &[]).is_err(),
                "topology offset beyond the index buffer must be rejected"
            );
            Ok(())
        }
    }
    // P-PC-64: material graphs lower displacement outputs, group roots and
    // newly mapped nodes by the Blender 5.3 rules, without invented graph
    // size limits and with the legacy node versioning applied on read.
    mod p_pc_64_material_graphs {
        use super::super::super::*;
        use crate::blend_bridge::groups::legacy_nodes::upgrade_tree;
        use crate::blend_bridge::surface;
        use anyhow::bail;
        use ba_blend::material::{Link, Node, NodeTree, Socket, SocketValue};
        use ba_scene_graph::Scene;
        use ba_scene_graph::shader::{MaterialGraph, Value};
        use std::path::Path;

        const TRIALS: usize = 1024;
        const SOURCE: &[u8] = include_bytes!("../../crates/ba-core/tests/fixtures/eval/eval.blend");
        const SOCK_SHADER: i32 = 3;

        fn rng(seed: usize) -> impl FnMut() -> u32 {
            let mut s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u32
            }
        }

        fn real(next: &mut impl FnMut() -> u32) -> f32 {
            (next() % 8192) as f32 / 1024. - 2.
        }

        fn triple(next: &mut impl FnMut() -> u32) -> [f32; 3] {
            std::array::from_fn(|_| real(next))
        }

        fn socket(old: u64, identifier: &str, input: bool, default: SocketValue) -> Socket {
            let type_code = match default {
                SocketValue::Float(_) => 0,
                SocketValue::Vector(_) => 1,
                SocketValue::Color(_) => 2,
                _ => 0,
            };
            Socket {
                old,
                identifier: identifier.into(),
                name: identifier.into(),
                idname: String::new(),
                type_code,
                flag: 0,
                in_out: if input { 1 } else { 2 },
                is_input: input,
                is_output: !input,
                linked: false,
                default,
            }
        }

        fn shader_socket(old: u64, identifier: &str, input: bool) -> Socket {
            let mut s = socket(old, identifier, input, SocketValue::Float(0.));
            s.type_code = SOCK_SHADER;
            s
        }

        fn node(
            old: u64,
            idname: &str,
            custom1: i16,
            inputs: Vec<Socket>,
            outputs: Vec<Socket>,
        ) -> Node {
            Node {
                old,
                name: format!("{idname}.{old}"),
                idname: idname.into(),
                label: String::new(),
                node_type: 0,
                identifier: 0,
                flag: 0,
                location: [0.; 2],
                width: 0.,
                height: 0.,
                custom1,
                custom2: 0,
                custom3: 0.,
                custom4: 0.,
                id: 0,
                inputs,
                outputs,
                principled: None,
                noise: None,
                wave: None,
                image: None,
                color_ramp: None,
                bump: None,
                mix: None,
                mapping: None,
                tex_coord: None,
            }
        }

        fn link(old: u64, from_node: u64, from_socket: u64, to_node: u64, to_socket: u64) -> Link {
            Link {
                old,
                from_node,
                to_node,
                from_socket,
                to_socket,
                from_node_name: String::new(),
                to_node_name: String::new(),
                from_socket_name: String::new(),
                to_socket_name: String::new(),
                from_socket_identifier: String::new(),
                to_socket_identifier: String::new(),
                flag: 0,
                multi_input_index: 0,
                muted: false,
            }
        }

        fn tree(nodes: Vec<Node>, links: Vec<Link>) -> NodeTree {
            NodeTree {
                old: 8,
                name: String::new(),
                idname: "ShaderNodeTree".into(),
                description: String::new(),
                tree_type: 0,
                owner_id: 0,
                nodes,
                links,
            }
        }

        fn output(old: u64) -> Node {
            let mut n = node(
                old,
                "ShaderNodeOutputMaterial",
                0,
                vec![
                    shader_socket(old * 10 + 1, "Surface", true),
                    shader_socket(old * 10 + 2, "Volume", true),
                    socket(
                        old * 10 + 3,
                        "Displacement",
                        true,
                        SocketValue::Vector([0.; 4]),
                    ),
                ],
                vec![],
            );
            n.flag = 1 << 6;
            n
        }

        fn diffuse(old: u64, color: [f32; 4]) -> Node {
            node(
                old,
                "ShaderNodeBsdfDiffuse",
                0,
                vec![
                    socket(old * 10 + 1, "Color", true, SocketValue::Color(color)),
                    socket(old * 10 + 2, "Roughness", true, SocketValue::Float(0.5)),
                    socket(old * 10 + 3, "Normal", true, SocketValue::Vector([0.; 4])),
                ],
                vec![shader_socket(old * 10 + 4, "BSDF", false)],
            )
        }

        fn mix(old: u64, fac: f32) -> Node {
            node(
                old,
                "ShaderNodeMixShader",
                0,
                vec![
                    socket(old * 10 + 1, "Fac", true, SocketValue::Float(fac)),
                    shader_socket(old * 10 + 2, "Shader", true),
                    shader_socket(old * 10 + 3, "Shader_001", true),
                ],
                vec![shader_socket(old * 10 + 4, "Shader", false)],
            )
        }

        fn find_node<'a>(
            graph: &'a MaterialGraph,
            ty: &str,
        ) -> Option<(u32, &'a ba_scene_graph::shader::Node)> {
            graph
                .nodes
                .iter()
                .find(|(_, n)| n.ty == ty)
                .map(|(&id, n)| (id, n))
        }

        fn f32_param(node: &ba_scene_graph::shader::Node, key: &str) -> Option<f32> {
            match node.params.get(key) {
                Some(Value::F32(v)) => Some(*v),
                _ => None,
            }
        }

        fn enum_param<'a>(node: &'a ba_scene_graph::shader::Node, key: &str) -> Option<&'a str> {
            match node.params.get(key) {
                Some(Value::Enum(v)) => Some(v.as_str()),
                _ => None,
            }
        }

        #[test]
        fn p_pc_64_displacement_outputs_follow_method_and_node() -> Result<()> {
            let file = Blend::parse(SOURCE)?;
            let methods = ["bump", "true", "both"];
            let mut modes = [0usize; 3];
            let mut wrapped = 0usize;
            for seed in 0..TRIALS {
                let mut next = rng(seed + 17 * TRIALS);
                let method = methods[(next() % 3) as usize];
                let mode = (next() % 3) as usize;
                modes[mode] += 1;
                let (h, m, s) = (real(&mut next), real(&mut next), real(&mut next));
                let mut nodes = vec![output(1), diffuse(2, [0.2, 0.3, 0.4, 1.])];
                let mut links = vec![link(1, 2, 24, 1, 11)];
                let expected_method = match method {
                    "true" => Some("true"),
                    "both" => Some("both"),
                    _ => Some("bump"),
                };
                match mode {
                    0 => {
                        let space = 1 + (next() % 2) as i16;
                        let linked = !next().is_multiple_of(2);
                        let mut height = socket(31, "Height", true, SocketValue::Float(h));
                        height.linked = linked;
                        if linked {
                            nodes.push(node(
                                4,
                                "ShaderNodeValue",
                                0,
                                vec![],
                                vec![socket(41, "Value", false, SocketValue::Float(h))],
                            ));
                            links.push(link(2, 4, 41, 3, 31));
                        }
                        nodes.push(node(
                            3,
                            "ShaderNodeDisplacement",
                            space,
                            vec![
                                height,
                                socket(32, "Midlevel", true, SocketValue::Float(m)),
                                socket(33, "Scale", true, SocketValue::Float(s)),
                                socket(34, "Normal", true, SocketValue::Vector([0.; 4])),
                            ],
                            vec![socket(
                                35,
                                "Displacement",
                                false,
                                SocketValue::Vector([0.; 4]),
                            )],
                        ));
                        links.push(link(3, 3, 35, 1, 13));
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            method,
                        )?
                        .context("material graph")?;
                        let (id, disp) =
                            find_node(&graph, "displacement").context("displacement node")?;
                        ensure!(f32_param(disp, "height") == Some(h));
                        ensure!(f32_param(disp, "midlevel") == Some(m));
                        ensure!(f32_param(disp, "scale") == Some(s));
                        ensure!(
                            enum_param(disp, "space")
                                == Some(if space == 1 { "object" } else { "world" })
                        );
                        let want = if method == "bump" {
                            None
                        } else {
                            expected_method
                        };
                        ensure!(enum_param(disp, "displacement_method") == want);
                        let out = graph
                            .links
                            .iter()
                            .find(|l| l.dst == 0 && l.inlet == "displacement")
                            .context("displacement output link")?;
                        ensure!(out.src == id && out.out == "displacement");
                        ensure!(
                            graph
                                .links
                                .iter()
                                .any(|l| l.dst == 0 && l.inlet == "surface")
                        );
                    }
                    1 => {
                        let space = (next() % 3) as i16;
                        let vector = triple(&mut next);
                        nodes.push(node(
                            3,
                            "ShaderNodeVectorDisplacement",
                            space,
                            vec![
                                socket(
                                    31,
                                    "Vector",
                                    true,
                                    SocketValue::Color([vector[0], vector[1], vector[2], 1.]),
                                ),
                                socket(32, "Midlevel", true, SocketValue::Float(m)),
                                socket(33, "Scale", true, SocketValue::Float(s)),
                            ],
                            vec![socket(
                                35,
                                "Displacement",
                                false,
                                SocketValue::Vector([0.; 4]),
                            )],
                        ));
                        links.push(link(3, 3, 35, 1, 13));
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            method,
                        )?
                        .context("material graph")?;
                        let (id, disp) =
                            find_node(&graph, "vector_displacement").context("vector node")?;
                        ensure!(f32_param(disp, "midlevel") == Some(m));
                        ensure!(f32_param(disp, "scale") == Some(s));
                        let space_name = match space {
                            0 => "tangent",
                            1 => "object",
                            _ => "world",
                        };
                        ensure!(enum_param(disp, "space") == Some(space_name));
                        ensure!(
                            matches!(disp.params.get("vector"), Some(Value::F3(v)) if (0..3).all(|i| (v[i] - vector[i]).abs() < 1e-6))
                        );
                        let want = if method == "bump" {
                            None
                        } else {
                            expected_method
                        };
                        ensure!(enum_param(disp, "displacement_method") == want);
                        let out = graph
                            .links
                            .iter()
                            .find(|l| l.dst == 0 && l.inlet == "displacement")
                            .context("displacement output link")?;
                        ensure!(out.src == id && out.out == "displacement");
                    }
                    _ => {
                        nodes.push(node(
                            3,
                            "ShaderNodeMath",
                            0,
                            vec![
                                socket(31, "Value", true, SocketValue::Float(h)),
                                socket(32, "Value_001", true, SocketValue::Float(m)),
                            ],
                            vec![socket(33, "Value", false, SocketValue::Float(0.))],
                        ));
                        links.push(link(3, 3, 33, 1, 13));
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            method,
                        )?
                        .context("material graph")?;
                        let out = graph
                            .links
                            .iter()
                            .find(|l| l.dst == 0 && l.inlet == "displacement")
                            .context("displacement output link")?;
                        if method == "bump" {
                            let source = graph.nodes.get(&out.src).context("source")?;
                            ensure!(source.ty == "math" && out.out == "value");
                            ensure!(find_node(&graph, "vector_displacement").is_none());
                        } else {
                            wrapped += 1;
                            let (wid, wrap) =
                                find_node(&graph, "vector_displacement").context("wrapper")?;
                            ensure!(out.src == wid && out.out == "displacement");
                            ensure!(enum_param(wrap, "space") == Some("world"));
                            ensure!(f32_param(wrap, "midlevel") == Some(0.));
                            ensure!(f32_param(wrap, "scale") == Some(1.));
                            ensure!(enum_param(wrap, "displacement_method") == expected_method);
                            let input = graph
                                .links
                                .iter()
                                .find(|l| l.dst == wid && l.inlet == "vector")
                                .context("wrapper input")?;
                            ensure!(graph.nodes[&input.src].ty == "math");
                        }
                    }
                }
            }
            ensure!(modes.iter().all(|&n| n > 250), "modes {modes:?}");
            ensure!(wrapped > 100);
            Ok(())
        }

        #[test]
        fn p_pc_64_group_roots_and_wide_graphs() -> Result<()> {
            let file = Blend::parse(SOURCE)?;
            let group = file
                .ids("NT")
                .find(|v| v.id_name() == "Surface")
                .context("group datablock")?;
            let group_old = group.old();
            let inner = NodeTree::from_value(group);
            let group_in = inner
                .nodes
                .iter()
                .find(|n| n.idname == "NodeGroupInput")
                .context("group input")?;
            let group_out = inner
                .nodes
                .iter()
                .find(|n| n.idname == "NodeGroupOutput")
                .context("group output")?;
            let mut grouped = 0usize;
            for seed in 0..TRIALS {
                let mut next = rng(seed + 23 * TRIALS);
                let out = output(1);
                let mut g = node(2, "ShaderNodeGroup", 0, vec![], vec![]);
                g.id = group_old;
                let mut fresh = 0x5000u64;
                for s in &group_in.outputs {
                    fresh += 1;
                    g.inputs
                        .push(socket(fresh, &s.identifier, true, s.default.clone()));
                }
                for s in group_out
                    .inputs
                    .iter()
                    .filter(|s| s.identifier != "__extend__")
                {
                    fresh += 1;
                    let mut o = socket(fresh, &s.identifier, false, s.default.clone());
                    o.type_code = s.type_code;
                    g.outputs.push(o);
                }
                let group_out_socket = g.outputs[0].old;
                let mut nodes = vec![out, g];
                let mut links = vec![link(1, 2, group_out_socket, 1, 11)];
                // Random reroutes on the active path between the group and output.
                let reroutes = (next() % 4) as usize;
                let mut prev_src = 2u64;
                let mut prev_sock = group_out_socket;
                for r in 0..reroutes {
                    let id = 20 + r as u64;
                    nodes.push(node(
                        id,
                        "NodeReroute",
                        0,
                        vec![socket(
                            id * 10 + 1,
                            "Input",
                            true,
                            SocketValue::Vector([0.; 4]),
                        )],
                        vec![socket(
                            id * 10 + 2,
                            "Output",
                            false,
                            SocketValue::Vector([0.; 4]),
                        )],
                    ));
                    links.push(link(10 + r as u64, prev_src, prev_sock, id, id * 10 + 1));
                    prev_src = id;
                    prev_sock = id * 10 + 2;
                }
                links[0] = link(1, prev_src, prev_sock, 1, 11);
                // Stale links with null endpoints and disconnected groups must not
                // invalidate the active group path.
                let stale = (next() % 4) as usize;
                for i in 0..stale {
                    let l = link(100 + i as u64, 0, 700 + i as u64, 2, 800 + i as u64);
                    links.push(l);
                }
                let bad = node(60, "ShaderNodeGroup", 0, vec![], vec![]);
                nodes.push(bad);
                if next().is_multiple_of(2) {
                    let mut muted = link(200, 0, 900, 0, 901);
                    muted.muted = true;
                    links.push(muted);
                }
                let mut scene = Scene::default();
                let graph = surface::graph_method(
                    &file,
                    &tree(nodes, links),
                    &mut scene,
                    Path::new("."),
                    "ShaderNodeOutputMaterial",
                    "bump",
                )?
                .context("group material graph")?;
                ensure!(graph.nodes.values().any(|n| n.ty == "principled_bsdf"));
                ensure!(graph.nodes.values().all(|n| n.ty != "group"));
                ensure!(
                    graph
                        .links
                        .iter()
                        .any(|l| l.dst == 0 && l.inlet == "surface")
                );
                grouped += 1;
            }
            ensure!(grouped == TRIALS);
            let mut wide = 0usize;
            for seed in 0..TRIALS {
                let mut next = rng(seed + 29 * TRIALS);
                let chain = 1 + (next() % 220) as usize;
                let mut nodes = vec![output(1)];
                let mut links = Vec::new();
                for i in 0..chain {
                    let id = 10 + i as u64;
                    nodes.push(node(
                        id,
                        "ShaderNodeMath",
                        0,
                        vec![
                            socket(
                                id * 10 + 1,
                                "Value",
                                true,
                                SocketValue::Float(real(&mut next)),
                            ),
                            socket(
                                id * 10 + 2,
                                "Value_001",
                                true,
                                SocketValue::Float(real(&mut next)),
                            ),
                        ],
                        vec![socket(id * 10 + 3, "Value", false, SocketValue::Float(0.))],
                    ));
                    if i > 0 {
                        let prev = id - 1;
                        links.push(link(1000 + i as u64, prev, prev * 10 + 3, id, id * 10 + 1));
                    }
                }
                let last = 10 + chain as u64 - 1;
                links.push(link(5000, last, last * 10 + 3, 1, 11));
                let mut scene = Scene::default();
                let graph = surface::graph_method(
                    &file,
                    &tree(nodes, links),
                    &mut scene,
                    Path::new("."),
                    "ShaderNodeOutputMaterial",
                    "bump",
                )?
                .context("wide graph")?;
                ensure!(graph.nodes.len() == chain + 1);
                ensure!(graph.links.len() == chain + 1);
                ensure!(graph.nodes.values().filter(|n| n.ty == "math").count() == chain);
                ensure!(graph.encode().is_ok());
                if chain > 128 {
                    wide += 1;
                }
            }
            ensure!(wide > 300, "wide graphs {wide}");
            Ok(())
        }

        #[test]
        fn p_pc_64_new_nodes_lower_with_independent_expectations() -> Result<()> {
            let file = Blend::parse(SOURCE)?;
            let mut counts = [0usize; 5];
            for seed in 0..TRIALS {
                let mut next = rng(seed + 31 * TRIALS);
                let scenario = (next() % 5) as usize;
                counts[scenario] += 1;
                let mut nodes = vec![output(1)];
                let links;
                match scenario {
                    0 => {
                        let component = (next() % 2) as i16;
                        let (size, smooth) = (real(&mut next), real(&mut next));
                        let dir = triple(&mut next);
                        let mut normal_node = node(
                            5,
                            "ShaderNodeNormal",
                            0,
                            vec![socket(51, "Normal", true, SocketValue::Vector([0.; 4]))],
                            vec![
                                socket(
                                    52,
                                    "Normal",
                                    false,
                                    SocketValue::Vector([dir[0], dir[1], dir[2], 0.]),
                                ),
                                socket(53, "Dot", false, SocketValue::Float(0.)),
                            ],
                        );
                        normal_node.outputs[0].default =
                            SocketValue::Vector([dir[0], dir[1], dir[2], 0.]);
                        let mut toon = node(
                            4,
                            "ShaderNodeBsdfToon",
                            component,
                            vec![
                                socket(41, "Color", true, SocketValue::Color([0.1, 0.2, 0.3, 1.])),
                                socket(42, "Size", true, SocketValue::Float(size)),
                                socket(43, "Smooth", true, SocketValue::Float(smooth)),
                                socket(44, "Normal", true, SocketValue::Vector([0.; 4])),
                            ],
                            vec![shader_socket(45, "BSDF", false)],
                        );
                        toon.inputs[3].linked = true;
                        nodes.push(diffuse(2, [0.5, 0.5, 0.5, 1.]));
                        nodes.push(mix(3, 0.25));
                        nodes.push(toon);
                        nodes.push(normal_node);
                        links = vec![
                            link(1, 2, 24, 3, 32),
                            link(2, 4, 45, 3, 33),
                            link(3, 3, 34, 1, 11),
                            link(4, 5, 52, 4, 44),
                        ];
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("toon graph")?;
                        let (toon_id, n) = find_node(&graph, "toon_bsdf").context("toon")?;
                        let want = if component == 0 { "diffuse" } else { "glossy" };
                        ensure!(enum_param(n, "component") == Some(want));
                        ensure!(f32_param(n, "size") == Some(size));
                        ensure!(f32_param(n, "smooth") == Some(smooth));
                        let (normal_id, normal) = find_node(&graph, "normal").context("normal")?;
                        let Value::F3(actual) =
                            normal.params.get("direction").context("direction")?
                        else {
                            bail!("direction type");
                        };
                        ensure!((0..3).all(|i| (actual[i] - dir[i]).abs() < 1e-6));
                        ensure!(graph.links.iter().any(|l| l.dst == toon_id
                            && l.inlet == "normal"
                            && l.src == normal_id
                            && l.out == "normal"));
                    }
                    1 => {
                        let dir = triple(&mut next);
                        let rough = real(&mut next);
                        let mut normal = node(
                            4,
                            "ShaderNodeNormal",
                            0,
                            vec![socket(41, "Normal", true, SocketValue::Vector([0.; 4]))],
                            vec![
                                socket(
                                    42,
                                    "Normal",
                                    false,
                                    SocketValue::Vector([dir[0], dir[1], dir[2], 0.]),
                                ),
                                socket(43, "Dot", false, SocketValue::Float(0.)),
                            ],
                        );
                        normal.outputs[0].default =
                            SocketValue::Vector([dir[0], dir[1], dir[2], 0.]);
                        let mut diff = diffuse(2, [0.5, 0.5, 0.5, 1.]);
                        diff.inputs[0].linked = true;
                        diff.inputs[1].default = SocketValue::Float(rough);
                        nodes.push(diff);
                        nodes.push(normal);
                        links = vec![link(1, 2, 24, 1, 11), link(2, 4, 43, 2, 21)];
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("normal graph")?;
                        let (nid, n) = find_node(&graph, "normal").context("normal node")?;
                        let Value::F3(actual) = n.params.get("direction").context("direction")?
                        else {
                            bail!("direction type");
                        };
                        ensure!((0..3).all(|i| (actual[i] - dir[i]).abs() < 1e-6));
                        ensure!(graph.links.iter().any(|l| l.src == nid && l.out == "dot"));
                    }
                    2 => {
                        let code = (next() % 8) as i16;
                        let color = [0.2, 0.4, 0.7, 1.];
                        let (scale, radius) = (real(&mut next).abs(), triple(&mut next));
                        let mut sss = node(
                            4,
                            "ShaderNodeSubsurfaceScattering",
                            code,
                            vec![
                                socket(41, "Color", true, SocketValue::Color(color)),
                                socket(42, "Scale", true, SocketValue::Float(scale)),
                                socket(
                                    43,
                                    "Radius",
                                    true,
                                    SocketValue::Vector([radius[0], radius[1], radius[2], 0.]),
                                ),
                                socket(44, "IOR", true, SocketValue::Float(1.4)),
                                socket(45, "Roughness", true, SocketValue::Float(0.5)),
                                socket(46, "Anisotropy", true, SocketValue::Float(0.1)),
                                socket(47, "Normal", true, SocketValue::Vector([0.; 4])),
                            ],
                            vec![shader_socket(48, "BSSRDF", false)],
                        );
                        sss.inputs[0].default = SocketValue::Color(color);
                        nodes.push(diffuse(2, [0.5, 0.5, 0.5, 1.]));
                        nodes.push(mix(3, 0.4));
                        nodes.push(sss);
                        links = vec![
                            link(1, 2, 24, 3, 32),
                            link(2, 4, 48, 3, 33),
                            link(3, 3, 34, 1, 11),
                        ];
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("sss graph")?;
                        let (sid, n) = find_node(&graph, "subsurface_scattering").context("sss")?;
                        let want = match code {
                            3 => "burley",
                            4 => "random_walk_legacy",
                            5 => "random_walk_skin",
                            _ => "random_walk",
                        };
                        ensure!(enum_param(n, "method") == Some(want));
                        ensure!(f32_param(n, "scale") == Some(scale));
                        ensure!(
                            graph
                                .links
                                .iter()
                                .any(|l| l.src == sid && l.out == "BSSRDF")
                        );
                    }
                    3 => {
                        let sheen = next().is_multiple_of(2);
                        let variant = (next() % 2) as i16;
                        let rough = real(&mut next);
                        let sigma = real(&mut next);
                        if sheen {
                            let mut n = node(
                                4,
                                "ShaderNodeBsdfSheen",
                                variant,
                                vec![
                                    socket(
                                        41,
                                        "Color",
                                        true,
                                        SocketValue::Color([0.7, 0.6, 0.5, 1.]),
                                    ),
                                    socket(42, "Roughness", true, SocketValue::Float(rough)),
                                    socket(43, "Normal", true, SocketValue::Vector([0.; 4])),
                                ],
                                vec![shader_socket(44, "BSDF", false)],
                            );
                            n.inputs[2].linked = true;
                            nodes.push(n);
                        } else {
                            let mut n = node(
                                4,
                                "ShaderNodeBsdfVelvet",
                                variant,
                                vec![
                                    socket(
                                        41,
                                        "Color",
                                        true,
                                        SocketValue::Color([0.7, 0.6, 0.5, 1.]),
                                    ),
                                    socket(42, "Sigma", true, SocketValue::Float(sigma)),
                                    socket(43, "Normal", true, SocketValue::Vector([0.; 4])),
                                ],
                                vec![shader_socket(44, "BSDF", false)],
                            );
                            n.inputs[2].linked = true;
                            nodes.push(n);
                        }
                        // A linked normal source for the sheen normal input.
                        nodes.push(node(
                            5,
                            "ShaderNodeNewGeometry",
                            0,
                            vec![],
                            vec![socket(
                                51,
                                "Normal",
                                false,
                                SocketValue::Vector([0., 0., 1., 0.]),
                            )],
                        ));
                        nodes.push(diffuse(2, [0.4, 0.4, 0.4, 1.]));
                        nodes.push(mix(3, 0.5));
                        links = vec![
                            link(1, 2, 24, 3, 32),
                            link(2, 4, 44, 3, 33),
                            link(3, 3, 34, 1, 11),
                            link(4, 5, 51, 4, 43),
                        ];
                        let mut upgraded = tree(nodes, links.clone());
                        ensure!(upgrade_tree((400, 11), &mut upgraded, |_| None).is_some());
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &upgraded,
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("sheen graph")?;
                        let (sid, n) = find_node(&graph, "sheen_bsdf").context("sheen")?;
                        let want_dist = if sheen && variant == 1 {
                            "microfiber"
                        } else {
                            "ashikhmin"
                        };
                        ensure!(enum_param(n, "distribution") == Some(want_dist));
                        let want_rough = if sheen { rough } else { sigma };
                        ensure!(f32_param(n, "roughness") == Some(want_rough));
                        ensure!(
                            graph
                                .links
                                .iter()
                                .any(|l| l.dst == sid && l.inlet == "normal")
                        );
                    }
                    _ => {
                        let outputs = [
                            ("Index", "index", 0),
                            ("Random", "random", 0),
                            ("Age", "age", 0),
                            ("Lifetime", "lifetime", 0),
                            ("Location", "location", 1),
                            ("Size", "size", 0),
                            ("Velocity", "velocity", 1),
                            ("Angular Velocity", "angular_velocity", 1),
                        ];
                        let pick = (next() % outputs.len() as u32) as usize;
                        let (ui, reg, vector) = outputs[pick];
                        let out_socket = socket(
                            42,
                            ui,
                            false,
                            if vector == 1 {
                                SocketValue::Vector([
                                    real(&mut next),
                                    real(&mut next),
                                    real(&mut next),
                                    0.,
                                ])
                            } else {
                                SocketValue::Float(real(&mut next))
                            },
                        );
                        let mut particle = node(4, "ShaderNodeParticleInfo", 0, vec![], vec![]);
                        let mut s = out_socket.clone();
                        s.old = 42;
                        particle.outputs.push(s);
                        let mut diff = diffuse(2, [0.5, 0.5, 0.5, 1.]);
                        diff.inputs[0].linked = true;
                        nodes.push(diff);
                        nodes.push(particle);
                        links = vec![link(1, 2, 24, 1, 11), link(2, 4, 42, 2, 21)];
                        let mut scene = Scene::default();
                        let graph = surface::graph_method(
                            &file,
                            &tree(nodes, links),
                            &mut scene,
                            Path::new("."),
                            "ShaderNodeOutputMaterial",
                            "bump",
                        )?
                        .context("particle graph")?;
                        let (pid, n) = find_node(&graph, "particle_info").context("particle")?;
                        ensure!(n.params.is_empty());
                        ensure!(graph.links.iter().any(|l| l.src == pid && l.out == reg));
                    }
                }
            }
            ensure!(counts.iter().all(|&n| n > 150), "counts {counts:?}");
            Ok(())
        }

        #[test]
        fn p_pc_64_legacy_versioning_rules() -> Result<()> {
            let mut counts = [0usize; 4];
            for seed in 0..TRIALS {
                let mut next = rng(seed + 37 * TRIALS);
                let kind = (next() % 4) as usize;
                counts[kind] += 1;
                match kind {
                    0 => {
                        let versions = [
                            (276u16, 0i64),
                            (279, 0),
                            (279, 2),
                            (279, 3),
                            (280, 0),
                            (280, 4),
                            (280, 5),
                            (281, 11),
                            (400, 11),
                            (503, 0),
                        ];
                        let version = versions[(next() % versions.len() as u32) as usize];
                        let mut out = output(1);
                        out.inputs.retain(|s| s.identifier != "Volume");
                        // Existing displacement node space conversion before 2.79.3.
                        let existing = !next().is_multiple_of(3);
                        let existing_space = (next() % 3) as i16;
                        let mut t;
                        if existing {
                            let mut disp = node(
                                3,
                                "ShaderNodeDisplacement",
                                existing_space,
                                vec![],
                                vec![socket(
                                    31,
                                    "Displacement",
                                    false,
                                    SocketValue::Vector([0.; 4]),
                                )],
                            );
                            disp.outputs[0].identifier = "Displacement".into();
                            t = tree(vec![out, disp], vec![link(1, 3, 31, 1, 13)]);
                        } else {
                            let mut source = node(
                                2,
                                "ShaderNodeMath",
                                0,
                                vec![],
                                vec![socket(21, "Value", false, SocketValue::Float(0.5))],
                            );
                            source.idname = if next().is_multiple_of(2) {
                                "ShaderNodeMath".into()
                            } else {
                                "ShaderNodeValue".into()
                            };
                            source.outputs[0].identifier = "Value".into();
                            t = tree(vec![out, source], vec![link(1, 2, 21, 1, 13)]);
                        }
                        let before = t
                            .nodes
                            .iter()
                            .find(|n| n.idname == "ShaderNodeDisplacement")
                            .map(|n| n.custom1);
                        ensure!(upgrade_tree(version, &mut t, |_| None).is_some());
                        let inserted =
                            version < (279, 2) || ((280, 0)..(280, 4)).contains(&version);
                        if existing {
                            let n = t
                                .nodes
                                .iter()
                                .find(|n| n.idname == "ShaderNodeDisplacement")
                                .context("existing displacement")?;
                            let want = if before == Some(2) {
                                2
                            } else if version < (279, 3) {
                                1
                            } else {
                                before.unwrap()
                            };
                            ensure!(n.custom1 == want, "space version {version:?}");
                            ensure!(
                                t.nodes
                                    .iter()
                                    .filter(|n| n.idname == "ShaderNodeDisplacement")
                                    .count()
                                    == 1
                            );
                        } else if inserted {
                            let n = t
                                .nodes
                                .iter()
                                .find(|n| n.idname == "ShaderNodeDisplacement")
                                .context("inserted displacement")?;
                            ensure!(n.custom1 == 1);
                            let mid = n
                                .inputs
                                .iter()
                                .find(|s| s.identifier == "Midlevel")
                                .context("mid")?;
                            let scale = n
                                .inputs
                                .iter()
                                .find(|s| s.identifier == "Scale")
                                .context("scale")?;
                            ensure!(matches!(mid.default, SocketValue::Float(v) if v == 0.));
                            ensure!(
                                matches!(scale.default, SocketValue::Float(v) if (v - 0.1).abs() < 1e-6)
                            );
                            let height = n
                                .inputs
                                .iter()
                                .find(|s| s.identifier == "Height")
                                .context("height")?;
                            let disp = n
                                .outputs
                                .iter()
                                .find(|s| s.identifier == "Displacement")
                                .context("out")?;
                            ensure!(t.links.iter().any(|l| l.from_node == 2
                                && l.to_node == n.old
                                && l.to_socket == height.old));
                            ensure!(t.links.iter().any(|l| l.from_node == n.old
                                && l.from_socket == disp.old
                                && l.to_node == 1
                                && l.to_socket == 13));
                        } else {
                            ensure!(t.nodes.iter().all(|n| n.idname != "ShaderNodeDisplacement"));
                            ensure!(
                                t.links.iter().any(|l| l.from_node == 2
                                    && l.to_node == 1
                                    && l.to_socket == 13)
                            );
                        }
                    }
                    1 => {
                        let versions = [
                            (276u16, 0i64),
                            (280, 5),
                            (281, 10),
                            (281, 11),
                            (400, 0),
                            (503, 0),
                        ];
                        let version = versions[(next() % versions.len() as u32) as usize];
                        let mut voronoi = node(
                            2,
                            "ShaderNodeTexVoronoi",
                            0,
                            vec![],
                            vec![
                                socket(21, "Color", false, SocketValue::Color([0.; 4])),
                                socket(22, "Fac", false, SocketValue::Float(0.)),
                            ],
                        );
                        voronoi.outputs[1].identifier = "Fac".into();
                        voronoi.outputs[1].name = "Fac".into();
                        let mut t = tree(vec![voronoi], vec![]);
                        ensure!(upgrade_tree(version, &mut t, |_| None).is_some());
                        let s = &t.nodes[0].outputs[1];
                        if version < (281, 11) {
                            ensure!(s.identifier == "Distance" && s.name == "Distance");
                        } else {
                            ensure!(s.identifier == "Fac" && s.name == "Fac");
                        }
                    }
                    2 => {
                        let versions = [(276u16, 0i64), (400, 11), (400, 12), (503, 0)];
                        let version = versions[(next() % versions.len() as u32) as usize];
                        let mode = (next() % 3) as i16;
                        let mut velvet = node(
                            2,
                            "ShaderNodeBsdfVelvet",
                            mode,
                            vec![
                                socket(21, "Color", true, SocketValue::Color([0.5, 0.5, 0.5, 1.])),
                                socket(22, "Sigma", true, SocketValue::Float(real(&mut next))),
                                socket(23, "Normal", true, SocketValue::Vector([0.; 4])),
                            ],
                            vec![shader_socket(24, "BSDF", false)],
                        );
                        velvet.outputs[0].identifier = "BSDF".into();
                        let mut t = tree(vec![velvet], vec![]);
                        ensure!(upgrade_tree(version, &mut t, |_| None).is_some());
                        let n = &t.nodes[0];
                        if version < (400, 12) {
                            ensure!(n.idname == "ShaderNodeBsdfSheen");
                            ensure!(n.custom1 == 0);
                            let s = n
                                .inputs
                                .iter()
                                .find(|s| s.identifier == "Roughness")
                                .context("roughness")?;
                            ensure!(s.name == "Roughness");
                        } else {
                            ensure!(n.idname == "ShaderNodeBsdfVelvet");
                            ensure!(n.custom1 == mode);
                            ensure!(n.inputs.iter().any(|s| s.identifier == "Sigma"));
                        }
                    }
                    _ => {
                        // A mapping node saved before 2.81.8 moves its transform to sockets.
                        let versions = [(276u16, 0i64), (281, 7), (281, 8), (503, 0)];
                        let version = versions[(next() % versions.len() as u32) as usize];
                        let loc = triple(&mut next);
                        let rot = [0., 0., 0.];
                        let scale = [1., 1., 1.];
                        let mapping = node(
                            2,
                            "ShaderNodeMapping",
                            0,
                            vec![
                                socket(21, "Vector", true, SocketValue::Vector([0.; 4])),
                                socket(22, "Location", true, SocketValue::Vector([0.; 4])),
                                socket(23, "Rotation", true, SocketValue::Vector([0.; 4])),
                                socket(24, "Scale", true, SocketValue::Vector([1., 1., 1., 0.])),
                            ],
                            vec![socket(25, "Vector", false, SocketValue::Vector([0.; 4]))],
                        );
                        let mut t = tree(vec![mapping], vec![]);
                        let legacy = crate::blend_bridge::groups::legacy_nodes::LegacyMapping {
                            kind: 0,
                            location: loc,
                            rotation: rot,
                            scale,
                            min: None,
                            max: None,
                        };
                        let before_nodes = t.nodes.len();
                        ensure!(
                            upgrade_tree(version, &mut t, |_| Some(
                                crate::blend_bridge::groups::legacy_nodes::LegacyMapping {
                                    ..legacy
                                }
                            ))
                            .is_some()
                        );
                        let n = &t.nodes[0];
                        let loc_socket = n
                            .inputs
                            .iter()
                            .find(|s| s.identifier == "Location")
                            .context("location")?;
                        let want = if version < (281, 8) { loc } else { [0.; 3] };
                        match loc_socket.default {
                            SocketValue::Vector(v)
                                if (0..3).all(|i| (v[i] - want[i]).abs() < 1e-6) => {}
                            _ => bail!("mapping location version"),
                        }
                        if version < (281, 8) {
                            ensure!(t.nodes.len() == before_nodes);
                        }
                    }
                }
            }
            ensure!(counts.iter().all(|&n| n > 150), "counts {counts:?}");
            Ok(())
        }
    }
}
