use ba_geonodes_gpu::*;

fn scatter() -> NodeGraph {
    NodeGraph {
        nodes: vec![
            Node::MeshPrimitive(MeshPrimitive::Grid {
                vertices: [11, 9],
                size: Vec2::new(3., 2.),
            }),
            Node::SetPosition {
                input: 0,
                position: FieldExpr::Position,
                offset: FieldExpr::Vector(Vec3::Z),
                selection: FieldExpr::Bool(true),
            },
            Node::DistributePointsOnFaces {
                input: 1,
                settings: DistributePoints {
                    count: 257,
                    seed: 42,
                    min_distance: 0.0,
                },
            },
            Node::MeshPrimitive(MeshPrimitive::Cube {
                size: Vec3::splat(0.02),
            }),
            Node::SetMaterial {
                input: 3,
                material: 7,
            },
            Node::InstanceOnPoints {
                points: 2,
                prototype: 4,
                transform: Mat4::IDENTITY,
            },
            Node::RealizeInstances { input: 5 },
            Node::SetShadeSmooth {
                input: 6,
                smooth: true,
            },
            Node::JoinGeometry(vec![7, 3]),
        ],
        output: 8,
    }
}

#[test]
fn scatter_realize_and_join() -> Result<()> {
    let graph = scatter();
    let plan = graph.compile()?;
    assert_eq!(plan.host_nodes().count(), 0);
    let cpu = Engine::cpu();
    let reference = plan.evaluate(&cpu)?;
    let mesh = reference.mesh()?;
    assert_eq!(mesh.vertex_count(), 258 * 8);
    assert_eq!(mesh.topology.face_count(), 258 * 6);
    assert!(
        mesh.positions.cpu()?[..257 * 8]
            .iter()
            .all(|v| (v.z - 1.).abs() < 0.011)
    );
    assert!(mesh.materials.cpu()?[..257 * 6].iter().all(|&id| id == 7));
    if let Ok(e) = Engine::gpu() {
        let value = plan.evaluate(&e)?;
        let out = value.mesh()?;
        assert!(out.positions.buffer().is_some());
        assert_eq!(e.download(&out.materials)?, mesh.materials.cpu()?);
        assert_eq!(e.download(&out.smooth)?, mesh.smooth.cpu()?);
        assert_eq!(e.download(&out.indices)?, mesh.indices.cpu()?);
        let delta = e
            .download(&out.positions)?
            .iter()
            .zip(mesh.positions.cpu()?)
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0., f32::max);
        assert!(delta < 1e-4, "{} scatter delta {delta}", e.adapter_name());
    }
    Ok(())
}

#[test]
fn compile_checks_links_and_releases_dead_branches() -> Result<()> {
    let mut graph = scatter();
    graph.nodes[1] = Node::SetMaterial {
        input: 2,
        material: 4,
    };
    assert!(graph.compile().is_err());
    graph.nodes[1] = Node::SetMaterial {
        input: 5,
        material: 4,
    };
    assert!(graph.compile().is_err());
    graph.nodes[1] = Node::SetMaterial {
        input: usize::MAX,
        material: 4,
    };
    assert!(graph.compile().is_err());
    graph.nodes[1] = Node::SetMaterial {
        input: 0,
        material: 4,
    };
    graph.nodes.push(Node::SubdivideMesh {
        input: 0,
        levels: u32::MAX,
    });
    graph.output = 5;
    assert!(matches!(
        graph.evaluate(&Engine::cpu())?,
        SocketValue::Instances(_)
    ));
    Ok(())
}

#[test]
fn host_planning_stops_at_coordinate_dependent_nodes() -> Result<()> {
    let mut graph = scatter();
    graph.nodes[1] = Node::MergeByDistance {
        input: 0,
        distance: 0.001,
    };
    assert_eq!(graph.compile()?.host_nodes().collect::<Vec<_>>(), [0, 1]);
    let e = Engine::auto();
    let value = graph.evaluate(&e)?;
    assert_eq!(value.mesh()?.positions.buffer().is_some(), e.is_gpu());
    Ok(())
}

#[test]
fn replay_updates_resident_branch_and_join() -> Result<()> {
    let Ok(e) = Engine::gpu() else { return Ok(()) };
    let base = MeshPrimitive::Cube { size: Vec3::ONE }.build(&e)?;
    let program = e.prepare(|gpu| {
        let a = transform(gpu, &base, Mat4::from_translation(Vec3::X))?;
        let b = transform(gpu, &base, Mat4::from_translation(Vec3::Y))?;
        join(gpu, &[a, b])
    })?;
    let first = e.download(&program.output().positions)?;
    let mut input = e.download(&base.positions)?;
    for p in &mut input {
        p.z += 1.;
    }
    e.update(&base.positions, &input)?;
    let second = e.download(&program.run()?.positions)?;
    for (a, b) in first.iter().zip(second) {
        assert_eq!(*a + Vec4::Z, b);
    }
    assert!(e.update(&base.positions, &input[..1]).is_err());
    assert!(e.prepare(|rec| rec.download(&base.positions)).is_err());
    Ok(())
}

#[test]
fn height_displacement_bilinear_center() -> Result<()> {
    for e in [Engine::cpu(), Engine::auto()] {
        let m = Mesh::new(&e, &[Vec3::ZERO], Topology::default(), &[Vec2::splat(0.5)])?;
        let op = Displace {
            texture: Texture::Height {
                size: [2, 2],
                pixels: vec![0., 1., 2., 3.],
            },
            direction: Direction::Y,
            strength: 2.,
            midlevel: 0.5,
        };
        let result = op.apply(&e, &m)?;
        assert_eq!(e.download(&result.positions)?, [Vec4::new(0., 2., 0., 1.)]);
    }
    Ok(())
}

#[test]
fn constant_field_safe_math() -> Result<()> {
    use FieldExpr::*;
    let e = Engine::auto();
    let input = MeshPrimitive::Grid {
        vertices: [2, 2],
        size: Vec2::ONE,
    }
    .build(&e)?;
    let zero = Divide(Box::new(Float(2.)), Box::new(Float(0.)));
    let m = set_position(&e, &input, &Position, &zero, &Bool(true))?;
    assert_eq!(e.download(&m.positions)?, e.download(&input.positions)?);
    let invalid = Noise3D {
        position: Box::new(Position),
        detail: 1,
        roughness: -1.,
    };
    assert!(set_position(&e, &input, &Position, &invalid, &Bool(true)).is_err());
    Ok(())
}
