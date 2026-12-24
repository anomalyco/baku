use ba_cloth_gpu::{PRESETS, Settings, Solver, Topology};

fn sheet() -> Topology {
    Topology::new(
        &[
            [0., 0., 0.02],
            [0.1, 0., 0.02],
            [0., 0.1, 0.02],
            [0.1, 0.1, 0.02],
        ],
        &[[0, 1, 2], [2, 1, 3]],
        &[],
        &[1., 1., 0., 0.],
        PRESETS[0],
    )
    .unwrap()
}

#[test]
fn reject_before_device() {
    assert!(
        Solver::new(
            sheet(),
            Settings {
                budget_mb: 0,
                ..Default::default()
            },
            &[],
            &[]
        )
        .err()
        .unwrap()
        .contains("budget")
    );
}

#[test]
#[ignore = "requires GPU"]
fn pins_contact_and_replay() {
    let run = || {
        let mut body = [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
        let mut solver = Solver::new(
            sheet(),
            Settings {
                iterations: 2,
                ..Default::default()
            },
            &body,
            &[[0, 1, 2]],
        )
        .unwrap();
        eprintln!("{}", solver.adapter());
        let mut log = vec![];
        for k in 1..=32 {
            let x = k as f32 * 0.001;
            for v in &mut body {
                v[2] = x * 0.25;
            }
            let mut goals = [[0.; 3]; 4];
            goals[0] = [x, 0., 0.02];
            goals[1] = [x + 0.1, 0., 0.02];
            let p = solver.advance(&goals, &body).unwrap();
            assert_eq!(p[..2], goals[..2]);
            for v in &p[2..] {
                assert!(v[2] >= body[0][2] + 0.00299 && v[2] < 0.2, "{p:?}");
            }
            log.extend(p);
        }
        log
    };
    assert_eq!(run(), run());
}
#[test]
#[ignore = "requires GPU"]
fn separate_disconnected_panels() {
    let p = [
        [0., 0., 0.],
        [0.1, 0., 0.],
        [0., 0.1, 0.],
        [0., 0., 0.001],
        [0.1, 0., 0.001],
        [0., 0.1, 0.001],
    ];
    let t = Topology::new(&p, &[[0, 1, 2], [3, 4, 5]], &[], &[0.; 6], PRESETS[1]).unwrap();
    let mut solver = Solver::new(
        t,
        Settings {
            gravity: [0.; 3],
            ..Default::default()
        },
        &[],
        &[],
    )
    .unwrap();
    let q = solver.advance(&p, &[]).unwrap();
    assert!(q[3][2] - q[0][2] >= 0.00599);
}
#[test]
#[ignore = "requires GPU"]
fn interior_contact_without_close_vertex() {
    let p = [
        [-0.008, -0.006, 0.],
        [0.008, -0.006, 0.],
        [0., 0.01, 0.],
        [0., 0., 0.001],
        [0.003, 0., 0.001],
        [0., 0.003, 0.001],
    ];
    let t = Topology::new(
        &p,
        &[[0, 1, 2], [3, 4, 5]],
        &[],
        &[1., 1., 1., 0., 0., 0.],
        PRESETS[0],
    )
    .unwrap();
    let mut solver = Solver::new(
        t,
        Settings {
            gravity: [0.; 3],
            ..Default::default()
        },
        &[],
        &[],
    )
    .unwrap();
    let q = solver.advance(&p, &[]).unwrap();
    assert!(q[3][2] >= 0.00599, "{q:?}");
}

#[test]
#[ignore = "requires GPU"]
fn constrained_seam_yields_only_when_requested() {
    let mut goals = [
        [0., 0., 0.02],
        [0.1, 0., 0.02],
        [0., 0.1, 0.02],
        [0.1, 0.1, 0.02],
    ];
    let floor = [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
    let mut solver = Solver::new(
        sheet(),
        Settings {
            relax_pins: true,
            ..Default::default()
        },
        &floor,
        &[[0, 1, 2]],
    )
    .unwrap();
    // A hard pair spanning 20cm cannot also respect its 10cm edge.
    goals[1][0] = 0.2;
    solver.enqueue(&goals, &floor).unwrap();
    solver.enqueue(&goals, &floor).unwrap();
    let samples = solver.drain().unwrap();
    assert_eq!(samples.len(), 2);
    assert_eq!(solver.transfers, 1);
    for q in samples {
        let edge = glam::Vec3::from(q[1]).distance(q[0].into());
        assert!(edge <= 0.105, "{q:?}");
    }
}

#[test]
#[ignore = "requires GPU"]
fn mixed_palette_and_evaluated_colliders() {
    use ba_cloth_gpu::BindVertex;
    use glam::{Mat4, Vec3};
    let floor = [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
    let mut body = floor.to_vec();
    body.extend(floor.map(|p| [p[0] + 3., p[1], 0.]));
    let solver =
        || Solver::new(sheet(), Settings::default(), &body, &[[0, 1, 2], [3, 4, 5]]).unwrap();
    let mut skinned = solver();
    let mut evaluated = solver();
    let binds = floor.map(|p| BindVertex::new(p, [0, 1, 0, 0], [0.75, 0.25, 0., 0.]));
    let identity = Mat4::IDENTITY.to_cols_array();
    skinned
        .bind_colliders(&binds, &[identity, identity])
        .unwrap();
    let targets = [
        [0., 0., 0.02],
        [0.1, 0., 0.02],
        [0., 0.1, 0.02],
        [0.1, 0.1, 0.02],
    ];
    let mut current = body.clone();
    for i in 1..=8 {
        let z = i as f32 * 0.001;
        for p in &mut current[..3] {
            p[2] = z;
        }
        let joint = Mat4::from_translation(Vec3::Z * (4. * z)).to_cols_array();
        skinned
            .enqueue_palette(&targets, &current[3..], &[identity, joint])
            .unwrap();
        evaluated.enqueue(&targets, &current).unwrap();
    }
    let a = skinned.drain().unwrap();
    let b = evaluated.drain().unwrap();
    assert_eq!(a.len(), 8);
    assert!(a[7][3][2] >= 0.01099);
    for (p, q) in a.iter().flatten().zip(b.iter().flatten()) {
        assert!(Vec3::from(*p).distance((*q).into()) < 1e-5, "{p:?} {q:?}");
    }
}

#[test]
#[ignore = "requires GPU"]
fn contact_repair_does_not_launch_a_free_sheet() {
    // With zero external force a position-only correction should do no work,
    // even when it is large compared to a substep of physical travel.
    let p = [[0., 0., 0.0001], [0.1, 0., 0.0001], [0., 0.1, 0.0001]];
    let wall = [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
    for relax_pins in [false, true] {
        let cloth = Topology::new(&p, &[[0, 1, 2]], &[], &[0.; 3], PRESETS[0]).unwrap();
        let mut solver = Solver::new(
            cloth,
            Settings {
                relax_pins,
                gravity: [0.; 3],
                ..Default::default()
            },
            &wall,
            &[[0, 1, 2]],
        )
        .unwrap();
        for _ in 0..3 {
            for v in solver.advance(&p, &wall).unwrap() {
                assert!((v[2] - 0.003).abs() < 2e-6, "unexpected lift {v:?}");
            }
        }
    }
}

#[test]
#[ignore = "requires GPU"]
fn sliding_repair_preserves_tangent_without_normal_launch() {
    let rest = [[0., 0., 0.0001], [0.1, 0., 0.0001], [0., 0.1, 0.0001]];
    let wall = [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
    let mut fabric = PRESETS[0];
    fabric.friction = 0.;
    let cloth = Topology::new(&rest, &[[0, 1, 2]], &[], &[0.; 3], fabric).unwrap();
    let mut solver = Solver::new(
        cloth,
        Settings {
            gravity: [4., 0., 0.],
            relax_pins: true,
            ..Default::default()
        },
        &wall,
        &[[0, 1, 2]],
    )
    .unwrap();
    let p = solver.advance(&rest, &wall).unwrap();
    for (q, start) in p.iter().zip(rest) {
        assert!((q[2] - 0.003).abs() < 2e-6, "normal launch: {q:?}");
        assert!(q[0] - start[0] > 0.002, "lost sliding motion: {q:?}");
    }
}

#[test]
#[ignore = "requires GPU"]
fn acute_ridge_repels_from_the_exterior_in_both_face_orders() {
    // The closest point lies on the shared vertical edge. Only one of
    // its two adjacent normals sees these exterior points as front-facing.
    let body = [
        [0., 0., -0.1],
        [0., 0., 0.1],
        [0.1, 0., 0.],
        [0.05, 0.04, 0.],
    ];
    let mut faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    let rest = [
        [-0.001, 0.0002, 0.],
        [-0.001, 0.0002, 0.01],
        [-0.001, 0.0003, 0.],
    ];
    for _ in 0..2 {
        let cloth = Topology::new(&rest, &[[0, 1, 2]], &[], &[0.; 3], PRESETS[0]).unwrap();
        let mut solver = Solver::new(
            cloth,
            Settings {
                gravity: [0.; 3],
                relax_pins: true,
                ..Default::default()
            },
            &body,
            &faces,
        )
        .unwrap();
        for p in solver.advance(&rest, &body).unwrap() {
            assert!(p[0] < -0.002, "incorrect side: {p:?}");
        }
        faces.swap(0, 1);
    }
}

#[test]
#[ignore = "requires GPU"]
fn resident_half_turn_visibility_and_late_fallback() {
    use ba_cloth_gpu::Collider;
    use ba_eval_gpu::{Mesh, Modifier, Pose};
    use glam::{Mat4, Vec3};
    let mesh = Mesh {
        positions: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
        edges: vec![[0, 1], [1, 2], [2, 0]],
        faces: vec![vec![0, 1, 2]],
    };
    let skin = Modifier::Armature {
        weights: vec![vec![(0, 1.)]; 3],
        poses: vec![vec![Mat4::IDENTITY]],
        rig_to_mesh: vec![],
        preserve_volume: true,
    };
    let mut source = Collider::new(3, Some((&mesh, &[skin])), 1 << 20).unwrap();
    let pose = |m| Pose {
        armatures: vec![(vec![m], Mat4::IDENTITY)],
        targets: vec![],
    };
    let world = Mat4::from_scale(Vec3::new(-1.5, 0.75, 1.));
    let turn = Mat4::from_rotation_z(std::f32::consts::PI);
    source.evaluate(pose(turn), world, true).unwrap();
    for (p, q) in source
        .read_positions()
        .unwrap()
        .into_iter()
        .zip(&mesh.positions)
    {
        assert!(Vec3::from(p).distance((world * turn).transform_point3((*q).into())) < 1e-6);
    }
    let mut reference = source.read_positions().unwrap();
    source.check_bind_pose(&reference, 1 << 20).unwrap();
    reference[1][2] += 0.000002;
    assert!(source.check_bind_pose(&reference, 1 << 20).is_err());
    let mut solver =
        Solver::new(sheet(), Settings::default(), &[[0.; 3]; 3], &[[0, 1, 2]]).unwrap();
    solver
        .bind_evaluated(std::slice::from_ref(&source))
        .unwrap();
    let goals = [[0., 0., 0.02], [0.1, 0., 0.02], [0.; 3], [0.; 3]];
    for _ in 0..6 {
        source.evaluate(pose(turn), world, true).unwrap();
        solver.enqueue(&goals, &[]).unwrap();
    }
    // The pose stops qualifying for DQ. The same solver must continue
    // with Blender's uploaded local points, keeping a moving contact.
    assert!(
        source
            .evaluate(pose(Mat4::from_scale(Vec3::splat(1.1))), world, true)
            .is_err()
    );
    let lifted = Mat4::from_translation(Vec3::Z * 0.002) * world;
    let fallback = mesh
        .positions
        .iter()
        .map(|&p| turn.transform_point3(p.into()).to_array())
        .collect::<Vec<_>>();
    source.upload(&fallback, lifted, true).unwrap();
    solver.enqueue(&goals, &[]).unwrap();
    for _ in 0..4 {
        source.upload(&[], Mat4::ZERO, false).unwrap();
        solver.enqueue(&goals, &[]).unwrap();
    }
    drop(source);
    let frames = solver.drain().unwrap();
    assert!(frames[5][2][2] >= 0.00299);
    assert!(frames[6][2][2] >= 0.00499);
    assert!(frames[10][2][2] < 0.);
}

#[test]
#[ignore = "requires GPU"]
fn late_medial_axis_rejects_before_advancing_motion() {
    use ba_cloth_gpu::Collider;
    use ba_eval_gpu::{Mesh, Modifier, Pose};
    use glam::{Mat4, Vec3};
    let plane = |z| [[-1., -1., z], [1., -1., z], [0., 1., z]];
    let mesh = Mesh {
        positions: vec![[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.]],
        faces: vec![vec![0, 1, 2]],
        edges: vec![[0, 1], [1, 2], [2, 0]],
    };
    let stack = [Modifier::Shrinkwrap {
        triangles: vec![plane(-0.01), plane(0.01)],
        offset: 0.,
    }];
    let mut body = Collider::new(3, Some((&mesh, &stack)), 1 << 20).unwrap();
    let pose = |dz| Pose {
        armatures: vec![],
        targets: vec![Mat4::from_translation(Vec3::Z * dz).into()],
    };
    body.evaluate(pose(0.002), Mat4::IDENTITY, true).unwrap();
    let initial = body.read_positions().unwrap();
    assert!((initial[0][2] + 0.008).abs() < 1e-6);
    // A single near-tie surrounded by clear poses rejects the whole batch.
    // The second sheet's inflated box is outside the strict nearest radius.
    let mut take = vec![pose(0.002); 130];
    take[126] = pose(5e-7);
    take[129] = pose(-0.002);
    assert!(
        body.admit_take(take, Mat4::IDENTITY, &initial, 1 << 20, || false)
            .unwrap_err()
            .contains("ambiguous SHRINKWRAP")
    );
    assert_eq!(body.read_positions().unwrap(), initial);
    // Only the later pose is ambiguous. A partial write would poison
    // the previous endpoint for the Blender upload on this same frame.
    let error = body.evaluate(pose(1e-7), Mat4::IDENTITY, true).unwrap_err();
    assert!(error.contains("ambiguous SHRINKWRAP"), "{error}");
    assert_eq!(body.read_positions().unwrap(), initial);
    body.evaluate(pose(-0.002), Mat4::IDENTITY, true).unwrap();
    assert!((body.read_positions().unwrap()[0][2] - 0.008).abs() < 1e-6);
}

#[test]
#[ignore = "requires GPU"]
fn shrinkwrap_large_translation_cancellation() {
    use ba_cloth_gpu::Collider;
    use ba_eval_gpu::{Mesh, Modifier, Pose};
    use glam::{Mat4, Vec3};
    let plane = |z| [[-1., -1., z], [1., -1., z], [0., 1., z]];
    let mesh = Mesh {
        positions: vec![
            [0., 0., 1024.0001],
            [0.1, 0., 1024.0001],
            [0., 0.1, 1024.0001],
        ],
        faces: vec![vec![0, 1, 2]],
        edges: vec![[0, 1], [1, 2], [2, 0]],
    };
    let stack = [Modifier::Shrinkwrap {
        triangles: vec![plane(-0.01), plane(0.01)],
        offset: 0.,
    }];
    let mut body = Collider::new(3, Some((&mesh, &stack)), 1 << 20).unwrap();
    let pose = Pose {
        armatures: vec![],
        targets: vec![Mat4::from_translation(Vec3::Z * 1024.).into()],
    };
    // The gap after subtraction is just one input ulp. Computing the
    // tolerance from that small residual alone would miss this ambiguity.
    assert!(
        body.evaluate(pose, Mat4::IDENTITY, true)
            .unwrap_err()
            .contains("ambiguous SHRINKWRAP")
    );
}

#[test]
#[ignore = "requires GPU"]
fn shrinkwrap_offset_and_cancelling_world_motion() {
    use ba_cloth_gpu::Collider;
    use ba_eval_gpu::{Mesh, Modifier, Pose, TargetSpace};
    use glam::{Mat4, Vec3};
    let mesh = Mesh {
        positions: vec![[0., 0., 0.], [0.125, 0., 0.], [-0.125, 0., 0.]],
        edges: vec![],
        faces: vec![],
    };
    let id = Mat4::IDENTITY;
    let pose = |space| Pose {
        armatures: vec![],
        targets: vec![space],
    };
    let translated = |z| pose(Mat4::from_translation(Vec3::Z * z).into());
    let plane = |z| [[-2., -2., z], [2., -2., z], [0., 2., z]];
    let ridge = |side| [[-1., 0., 0.], [1., 0., 0.], [0., side, -1.]];
    let make = |triangles, offset| {
        Collider::new(
            3,
            Some((&mesh, &[Modifier::Shrinkwrap { triangles, offset }])),
            1 << 20,
        )
        .unwrap()
    };
    for faces in [vec![plane(0.)], vec![ridge(1.), ridge(-1.)]] {
        // The sheets meet at the very same hit. Their normals disagree.
        // Even on one sheet, crossing epsilon can jump a whole offset.
        let mut body = make(faces, 0.02);
        let first = translated(-0.05);
        body.evaluate(first.clone(), id, true).unwrap();
        let expected = body.read_positions().unwrap();
        let take = vec![first.clone(), translated(-5e-7), first];
        assert!(
            body.admit_take(take, id, &expected, 1 << 20, || false)
                .unwrap_err()
                .contains("ambiguous")
        );
        assert_eq!(body.read_positions().unwrap(), expected);
    }
    // Parallel edges half a micron apart are outside the normal blend
    // at z=1mm, but their offset projections are ten microns apart.
    let edge = |y| [[-1., y, 0.], [1., y, 0.], [0., y, -1.]];
    let mut edges = make(vec![edge(-2.5e-7), edge(2.5e-7)], 0.02);
    assert!(
        edges
            .evaluate(translated(-0.001), id, true)
            .unwrap_err()
            .contains("ambiguous")
    );
    let mut body = make(vec![plane(-0.01), plane(0.010005)], 0.);
    let first = pose(TargetSpace::from_world(id, id));
    body.evaluate(first.clone(), id, true).unwrap();
    let expected = body.read_positions().unwrap();
    // Equal world translations cancel in both relative matrices. Only the
    // original operands reveal how much precision could have been lost.
    let world = Mat4::from_translation(Vec3::new(300., -500., 1024.)) * Mat4::from_rotation_z(0.5);
    let late = pose(TargetSpace::from_world(world, world));
    let take = vec![first.clone(), late, first.clone()];
    assert!(
        body.admit_take(take, id, &expected, 1 << 20, || false)
            .unwrap_err()
            .contains("ambiguous")
    );
    let take = vec![first.clone(); 130];
    assert!(
        body.admit_take(take, id, &expected, 1 << 20, || true)
            .unwrap_err()
            .contains("cancelled")
    );
    assert_eq!(body.read_positions().unwrap(), expected);
    body.admit_take(vec![first; 130], id, &expected, 1 << 20, || false)
        .unwrap();
}

#[test]
#[ignore = "requires GPU"]
fn damping_can_travel_with_the_targets() {
    let lag = |follow: f32| {
        let settings = Settings {
            gravity: [0.; 3],
            damping: 20.,
            follow,
            speed_limit: 50.,
            ..Default::default()
        };
        let mut solver = Solver::new(sheet(), settings, &[], &[]).unwrap();
        let mut x = 0.;
        let mut p = vec![];
        for k in 1..=48 {
            // Up to walking pace over a second, then steady.
            x += 1.3 / 24. * (k as f32 / 24.).min(1.);
            let goals = [[x, 0., 0.02], [x + 0.1, 0., 0.02], [x, 0.1, 0.02], [x + 0.1, 0.1, 0.02]];
            p = solver.advance(&goals, &[]).unwrap();
        }
        x - p[2][0]
    };
    let (air, body) = (lag(0.), lag(1.));
    assert!(air > 1e-4 && body.abs() < 0.1 * air, "{air} {body}");
    // Over targets that stand still there is nothing to travel with, and cloth
    // that still swings goes on swinging: the same to the last bit.
    let still = |follow: f32| {
        let settings = Settings { damping: 0.5, follow, ..Default::default() };
        let mut solver = Solver::new(sheet(), settings, &[], &[]).unwrap();
        let goals = [[0., 0., 0.02], [0.1, 0., 0.02], [0., 0.1, 0.02], [0.1, 0.1, 0.02]];
        for _ in 0..4 {
            solver.advance(&goals, &[]).unwrap();
        }
        if follow > 0. {
            solver.launch();
        }
        (0..4).map(|_| solver.advance(&goals, &[]).unwrap()).next_back().unwrap()
    };
    assert_eq!(still(0.), still(1.));
}
