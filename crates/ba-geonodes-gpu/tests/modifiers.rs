use ba_geonodes_gpu::*;
use std::collections::BTreeMap;

fn closed(m: &Mesh) -> Result<()> {
    m.validate()?;
    let mut edges = BTreeMap::new();
    for face in m.topology.faces() {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            assert_ne!(a, b);
            *edges.entry((a, b)).or_insert(0) += 1;
        }
    }
    for (&(a, b), &count) in &edges {
        assert_eq!(count, 1);
        assert_eq!(edges.get(&(b, a)), Some(&1));
    }
    Ok(())
}

fn parity(e: &Engine, a: &Mesh, b: &Mesh) -> Result<()> {
    assert_eq!(a.topology, b.topology);
    for (src, dst) in [(&a.positions, &b.positions), (&a.normals, &b.normals)] {
        let values = e.download(dst)?;
        assert_eq!(values.len(), src.len());
        for (i, (x, y)) in src.cpu()?.iter().zip(values).enumerate() {
            assert!((*x - y).abs().max_element() < 1e-4, "{i}: {x:?} vs {y:?}");
        }
    }
    assert_eq!(a.materials.cpu()?, e.download(&b.materials)?);
    assert_eq!(a.smooth.cpu()?, e.download(&b.smooth)?);
    for (x, y) in a.uvs.cpu()?.iter().zip(e.download(&b.uvs)?) {
        assert!((*x - y).abs().max_element() < 1e-4);
    }
    Ok(())
}

#[test]
fn closed_primitives_and_segmented_bevels() -> Result<()> {
    let cpu = Engine::cpu();
    for shape in [
        MeshPrimitive::Cylinder {
            vertices: 9,
            radius: 1.,
            depth: 1.,
        },
        MeshPrimitive::Cone {
            vertices: 9,
            radius_bottom: 1.,
            radius_top: 0.,
            depth: 2.,
        },
        MeshPrimitive::Torus {
            major_segments: 10,
            minor_segments: 7,
            major_radius: 1.,
            minor_radius: 0.25,
        },
        MeshPrimitive::IcoSphere {
            subdivisions: 3,
            radius: 1.,
        },
        MeshPrimitive::UVSphere {
            segments: 9,
            rings: 7,
            radius: 1.,
        },
    ] {
        closed(&shape.build(&cpu)?)?;
    }
    let cube = MeshPrimitive::Cube {
        size: Vec3::splat(2.),
    }
    .build(&cpu)?;
    let gpu = Engine::auto();
    let input = cube.resident(&gpu)?;
    for mode in [BevelMode::Edges, BevelMode::Vertices] {
        for segments in [1, 3, 5] {
            let bevel = Bevel {
                width: 0.1,
                mode,
                segments,
            };
            let a = bevel.apply(&cpu, &cube)?;
            let b = bevel.apply(&gpu, &input)?;
            closed(&a)?;
            parity(&gpu, &a, &b)?;
        }
    }
    Ok(())
}

#[test]
fn modifier_parity_and_animated_weights() -> Result<()> {
    let cpu = Engine::cpu();
    let gpu = Engine::auto();
    let cube = MeshPrimitive::Cube {
        size: Vec3::splat(2.),
    }
    .build(&cpu)?;
    let input = cube.resident(&gpu)?;
    let bones = vec![
        Mat4::from_translation(Vec3::new(0., 1., 2.)),
        Mat4::from_rotation_x(0.73),
    ];
    for modifier in [
        Modifier::Armature(Armature {
            bones: bones.clone(),
            weights: vec![vec![(0, 0.4), (1, 0.6)]; 8],
            dual_quaternion: true,
        }),
        Modifier::Armature(Armature {
            bones,
            weights: vec![vec![(0, 0.2), (1, 0.8)]; 8],
            dual_quaternion: false,
        }),
        Modifier::Array(Array {
            count: 4,
            constant: Vec3::Y,
            relative: Vec3::X,
            object: Mat4::from_rotation_z(0.15),
            merge: None,
        }),
        Modifier::Solidify(Solidify {
            thickness: 0.1,
            offset: 0.2,
            rim: true,
        }),
        Modifier::Mirror(Mirror {
            axes: [true, true, true],
            bisect: false,
            merge: None,
        }),
        Modifier::Subsurf(Subsurf {
            levels: 3,
            simple: false,
        }),
    ] {
        let a = modifier.apply(&cpu, &cube)?;
        let b = modifier.apply(&gpu, &input)?;
        closed(&a)?;
        parity(&gpu, &a, &b)?;
    }
    let m = join(&cpu, &[cube.clone(), cube])?;
    let welded = merge_by_distance(&gpu, &m.resident(&gpu)?, 0.001)?;
    assert_eq!(welded.vertex_count(), 8);
    parity(&gpu, &merge_by_distance(&cpu, &m, 0.001)?, &welded)
}

#[test]
fn cpu_gpu_fused_fields() -> Result<()> {
    use FieldExpr::*;
    let cpu = Engine::cpu();
    let gpu = Engine::auto();
    let grid = MeshPrimitive::Grid {
        vertices: [17, 13],
        size: Vec2::splat(2.),
    }
    .build(&cpu)?;
    let expr = ColorRamp {
        fac: Box::new(MapRange {
            value: Box::new(Noise3D {
                position: Box::new(Position),
                detail: 3,
                roughness: 0.55,
            }),
            from_min: Box::new(Float(0.)),
            from_max: Box::new(Float(1.)),
            to_min: Box::new(Float(0.1)),
            to_max: Box::new(Float(0.9)),
            clamp: true,
        }),
        stops: vec![(0., Vec3::ZERO), (0.5, Vec3::Z * 0.1), (1., Vec3::X * 0.2)],
    };
    let selection = Compare {
        a: Box::new(Index),
        b: Box::new(Float(15.)),
        op: CompareOp::Gt,
    };
    for offset in [
        expr,
        Multiply(
            Box::new(Voronoi3D {
                position: Box::new(Position),
            }),
            Box::new(Vector(Vec3::Z * 0.1)),
        ),
    ] {
        let a = set_position(&cpu, &grid, &Position, &offset, &selection)?;
        let b = set_position(&gpu, &grid.resident(&gpu)?, &Position, &offset, &selection)?;
        parity(&gpu, &a, &b)?;
    }
    Ok(())
}

#[test]
fn poisson_saturates_without_rejection_loop() -> Result<()> {
    let cpu = Engine::cpu();
    let gpu = Engine::auto();
    let grid = MeshPrimitive::Grid {
        vertices: [5, 5],
        size: Vec2::splat(2.),
    }
    .build(&cpu)?;
    for min_distance in [0.17, 4.] {
        let op = DistributePoints {
            count: 200,
            seed: 18,
            min_distance,
        };
        let a = op.apply(&cpu, &grid)?;
        let b = op.apply(&gpu, &grid.resident(&gpu)?)?;
        parity(&gpu, &a, &b)?;
        let p = a.positions.cpu()?;
        assert!(!p.is_empty());
        if min_distance > 3. {
            assert_eq!(p.len(), 1);
        }
        for (i, point) in p.iter().enumerate() {
            assert!(p[..i].iter().all(|q| point.distance(*q) >= min_distance));
        }
    }
    Ok(())
}

#[test]
fn lbs_normals_follow_the_transformed_plane() -> Result<()> {
    for e in [Engine::cpu(), Engine::auto()] {
        let plane = MeshPrimitive::Grid {
            vertices: [2, 2],
            size: Vec2::ONE,
        }
        .build(&e)?;
        let bone = Mat4::from_rotation_y(0.7) * Mat4::from_scale(Vec3::new(2., 3., 0.5));
        let skin = Armature {
            bones: vec![bone],
            weights: vec![vec![(0, 1.)]; 4],
            dual_quaternion: false,
        };
        let result = skin.apply(&e, &plane)?;
        let expected = bone
            .inverse()
            .transpose()
            .transform_vector3(Vec3::Z)
            .normalize();
        let normal = e.download(&result.normals)?[0].truncate();
        assert!(normal.distance(expected) < 1e-5, "{normal} vs {expected}");
    }
    Ok(())
}

#[test]
fn translation_preserves_scattered_normals() -> Result<()> {
    for e in [Engine::cpu(), Engine::auto()] {
        let grid = MeshPrimitive::Grid {
            vertices: [2, 2],
            size: Vec2::ONE,
        }
        .build(&e)?;
        let points = DistributePoints {
            count: 3,
            seed: 1,
            min_distance: 0.,
        }
        .apply(&e, &grid)?;
        let moved = transform(&e, &points, Mat4::from_translation(Vec3::X * 4.))?;
        assert_eq!(e.download(&moved.normals)?, e.download(&points.normals)?);
    }
    Ok(())
}

#[test]
fn guarded_fields_and_rounded_affine_inputs() -> Result<()> {
    use FieldExpr::*;
    for e in [Engine::cpu(), Engine::auto()] {
        let mesh = MeshPrimitive::Grid {
            vertices: [2, 2],
            size: Vec2::ONE,
        }
        .build(&e)?;
        let value = Clamp(
            Box::new(Float(0.5)),
            Box::new(Float(2.)),
            Box::new(Float(1.)),
        );
        let overflow = Multiply(Box::new(Float(2e20)), Box::new(Float(2e20)));
        let result = set_position(&e, &mesh, &value, &overflow, &Bool(true))?;
        assert!(
            e.download(&result.positions)?
                .iter()
                .all(|&p| p == Vec4::ONE)
        );
        let mut matrix = Mat4::from_scale(Vec3::new(1.7, 1., 1.)).inverse();
        matrix.w_axis.w = 0.99999994;
        let result = transform(&e, &mesh, matrix)?;
        assert!(e.download(&result.positions)?.iter().all(|p| p.w == 1.));
    }
    Ok(())
}

#[test]
fn welding_drops_collapsed_faces_but_keeps_loose_points() -> Result<()> {
    let e = Engine::cpu();
    let mut t = Topology::default();
    t.push(&[0, 1, 2]);
    let mesh = Mesh::new(&e, &[Vec3::ZERO, Vec3::X * 0.02, Vec3::Y], t, &[])?;
    let merged = Array {
        count: 2,
        constant: Vec3::X * 0.02,
        relative: Vec3::ZERO,
        object: Mat4::IDENTITY,
        merge: Some(0.03),
    }
    .apply(&e, &mesh)?;
    merged.validate()?;
    assert_eq!(merged.topology.face_count(), 0);
    let loose = Mesh::new(&e, &[Vec3::X], Topology::default(), &[])?;
    let reflected = Mirror {
        axes: [true, false, false],
        merge: Some(1e-4),
        bisect: false,
    }
    .apply(&e, &loose)?;
    assert_eq!(reflected.vertex_count(), 2);
    Ok(())
}

#[test]
fn reflected_array_and_mixed_residency() -> Result<()> {
    let cpu = Engine::cpu();
    let e = Engine::auto();
    let cube = MeshPrimitive::Cube { size: Vec3::ONE }.build(&cpu)?;
    let plane = MeshPrimitive::Grid {
        vertices: [2, 2],
        size: Vec2::ONE,
    }
    .build(&e)?;
    let array = Array {
        count: 2,
        object: Mat4::from_scale(Vec3::new(-1., 1., 1.)),
        relative: Vec3::ZERO,
        constant: Vec3::X,
        merge: None,
    };
    let reflected = array.apply(&e, &plane)?;
    assert!(e.download(&reflected.normals)?.iter().all(|v| v.z > 0.999));
    let tiny = MeshPrimitive::Grid {
        vertices: [2, 2],
        size: Vec2::splat(1e-11),
    }
    .build(&cpu)?;
    let op = DistributePoints {
        count: 8,
        seed: 0,
        min_distance: 0.,
    };
    let points = op.apply(&e, &tiny.resident(&e)?)?;
    parity(&e, &op.apply(&cpu, &tiny)?, &points)?;
    let batch = instance_on_points(&e, &points, &cube, Mat4::IDENTITY)?;
    assert_eq!(realize(&e, &batch)?.vertex_count(), 64);
    Ok(())
}

#[test]
fn cpu_plans_are_deterministic_and_weld_dense_inputs() -> Result<()> {
    let e = Engine::cpu();
    let cube = MeshPrimitive::Cube { size: Vec3::ONE }.build(&e)?;
    let ops = [
        Modifier::Array(Array {
            count: 8,
            constant: Vec3::X * 0.25,
            relative: Vec3::ZERO,
            object: Mat4::IDENTITY,
            merge: Some(0.75),
        }),
        Modifier::Mirror(Mirror {
            axes: [true, true, false],
            bisect: true,
            merge: Some(0.5),
        }),
        Modifier::Solidify(Solidify {
            thickness: 0.1,
            offset: 0.2,
            rim: true,
        }),
        Modifier::Subsurf(Subsurf {
            levels: 2,
            simple: false,
        }),
        Modifier::Bevel(Bevel::edges(0.05, 2)),
    ];
    for op in ops {
        let first = op.apply(&e, &cube)?;
        let second = op.apply(&e, &cube)?;
        assert_eq!(first.topology, second.topology);
        assert_eq!(
            e.download(&first.positions)?,
            e.download(&second.positions)?
        );
        assert_eq!(
            e.download(&first.materials)?,
            e.download(&second.materials)?
        );
        assert_eq!(e.download(&first.smooth)?, e.download(&second.smooth)?);
    }
    let n = 4096usize;
    let points = vec![Vec3::new(1.0, 2.0, 3.0); n];
    let mesh = Mesh::new(&e, &points, Topology::default(), &[])?;
    let welded = Array {
        count: 16,
        constant: Vec3::ZERO,
        relative: Vec3::ZERO,
        object: Mat4::IDENTITY,
        merge: Some(1.0),
    }
    .apply(&e, &mesh)?;
    assert_eq!(welded.vertex_count(), 1);
    Ok(())
}
#[test]
fn f_c24_armature_dqs_preserves_bone_scale() -> anyhow::Result<()> {
    let cpu = Engine::cpu();
    let mesh = Mesh::new(&cpu, &[Vec3::new(1.0, 0.0, 0.0)], Topology::default(), &[])?;
    let out = Armature {
        bones: vec![Mat4::from_scale(Vec3::splat(2.0))],
        weights: vec![vec![(0, 1.0)]],
        dual_quaternion: true,
    }
    .apply(&cpu, &mesh)?;
    let pos = cpu.download(&out.positions)?;
    assert!((pos[0].truncate() - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-4, "pos={pos:?}");
    Ok(())
}