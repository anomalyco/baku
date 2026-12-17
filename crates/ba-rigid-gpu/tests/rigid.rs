use ba_rigid_gpu::{Body, Settings, Shape, estimate_bytes, solve};
use glam::Vec3;

fn floor() -> Body {
    Body::new(
        Shape::Box {
            half: Vec3::new(20., 20., 0.01),
        },
        -Vec3::Z * 0.01,
        0.,
    )
}
fn ball(z: f32) -> Body {
    Body::new(Shape::Sphere { radius: 0.25 }, Vec3::Z * z, 1.)
}
#[test]
fn budget_and_limits() {
    let mut s = Settings::default();
    let objects = [ball(3.)];
    let bytes = estimate_bytes(&objects, s).unwrap();
    s.budget_bytes = bytes - 1;
    assert!(estimate_bytes(&objects, s).is_err());
    s.frames = u32::MAX;
    assert!(estimate_bytes(&objects, s).is_err());
}
#[test]
#[ignore = "requires a hardware GPU"]
fn trajectories() -> anyhow::Result<()> {
    let (d, q) = gpu();
    let s = Settings {
        frames: 25,
        ..Default::default()
    };
    let mut fast = ball(1.);
    fast.velocity = -Vec3::Z * 500.;
    fast.position.x = 2.;
    let mut bounce = ball(1.25);
    bounce.velocity = -Vec3::Z * 6.;
    bounce.restitution = 1.;
    let mut ground = floor();
    ground.restitution = 1.;
    let mut free = ball(10.);
    free.position.x = 4.;
    let bodies = [ground, fast, bounce, free];
    let rows = solve(&d, &q, &bodies, s)?;
    assert_eq!(rows, solve(&d, &q, &bodies, s)?);
    for (frame, row) in rows.iter().enumerate() {
        let t = frame as f32 / s.fps;
        assert!((row[3].position.z - (10. - 4.905 * t * t)).abs() < 0.0001);
        assert!(row[1].position.z >= 0.2499, "{:?}", row[1]);
    }
    let v = (rows[6][2].position.z - rows[5][2].position.z) * s.fps;
    assert!((v - 6.7).abs() < 0.2, "bounce {v}");
    Ok(())
}
#[test]
#[ignore = "requires a hardware GPU"]
fn mesh_and_hull() -> anyhow::Result<()> {
    let (d, q) = gpu();
    let mesh = Shape::Mesh {
        vertices: vec![
            Vec3::new(-10., -10., 0.),
            Vec3::new(10., -10., 0.),
            Vec3::new(0., 10., 0.),
        ],
        faces: vec![[0, 1, 2]],
    };
    let tetra = Shape::Hull {
        vertices: vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z],
        faces: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    };
    let objects = [
        Body::new(mesh, Vec3::ZERO, 0.),
        ball(1.),
        Body::new(tetra, Vec3::new(3., 0., 1.), 1.),
    ];
    let rows = solve(
        &d,
        &q,
        &objects,
        Settings {
            frames: 25,
            ..Default::default()
        },
    )?;
    assert!((rows[24][1].position.z - 0.25).abs() < 0.002);
    assert!(rows[24][2].position.z.abs() < 0.2, "{:?}", rows[24][2]);
    Ok(())
}

mod common;
use common::gpu;
#[test]
#[ignore = "requires a hardware GPU"]
fn ten_box_stack_and_incline() -> anyhow::Result<()> {
    let (d, q) = gpu();
    let mut bodies = vec![floor()];
    for i in 0..10 {
        bodies.push(Body::new(
            Shape::Box {
                half: Vec3::splat(0.25),
            },
            Vec3::Z * (0.25 + 0.5 * i as f32),
            1.0,
        ));
    }
    let rows = solve(&d, &q, &bodies, Settings::default())?;
    for row in rows {
        for (pose, body) in row.iter().zip(&bodies) {
            assert!(
                pose.position.distance(body.position) < 0.005,
                "stack displacement: {pose:?} vs {:?}",
                body.position
            );
            assert!(pose.rotation.abs_diff_eq(body.rotation, 1e-5));
        }
    }
    for (slope, slides) in [(0.3_f32, false), (0.7, true)] {
        let qrot = glam::Quat::from_rotation_y(slope.atan());
        let mut ramp = floor();
        ramp.position = qrot * ramp.position;
        ramp.rotation = qrot;
        let mut block = Body::new(
            Shape::Box {
                half: Vec3::new(0.6, 0.4, 0.1),
            },
            qrot * (Vec3::Z * 0.1),
            1.,
        );
        block.rotation = qrot;
        let rows = solve(
            &d,
            &q,
            &[ramp, block],
            Settings {
                frames: 25,
                ..Default::default()
            },
        )?;
        let local = qrot.inverse() * rows[24][1].position;
        eprintln!("tan(theta)={slope}, mu=0.5: {local:?}");
        assert!((local.z - 0.1).abs() < 0.005);
        if slides {
            assert!(local.x > 0.5);
        } else {
            assert!(local.x.abs() < 0.005);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a hardware GPU"]
fn corner_and_kinematic_contacts() -> anyhow::Result<()> {
    let (d, q) = gpu();
    let corner = Body::new(
        Shape::Box {
            half: Vec3::new(1., 1., 0.2),
        },
        Vec3::ZERO,
        0.,
    );
    // The capsule's centreline just clips the corner at (1,1,0).
    // The separating direction is an edge cross-axis, not the thin Z face.
    let mut cap = Body::new(
        Shape::Capsule {
            radius: 0.1,
            half_segment: 0.99 * 2f32.sqrt(),
        },
        Vec3::new(0.99, 0.99, 0.),
        1.,
    );
    cap.rotation = glam::Quat::from_rotation_arc(Vec3::Z, Vec3::new(1., -1., 0.).normalize());
    let mut lift = Body::new(
        Shape::Box {
            half: Vec3::new(0.5, 0.5, 0.05),
        },
        Vec3::new(-4., 0., -0.05),
        0.,
    );
    lift.keyframes = (0..13)
        .map(|i| ba_rigid_gpu::Pose {
            position: lift.position + Vec3::Z * (i as f32 / 24.),
            rotation: glam::Quat::IDENTITY,
        })
        .collect();
    let sphere = Body::new(Shape::Sphere { radius: 0.2 }, Vec3::new(-4., 0., 0.2), 1.);
    let rows = solve(
        &d,
        &q,
        &[corner, cap, lift, sphere],
        Settings {
            frames: 13,
            gravity: Vec3::ZERO,
            ..Default::default()
        },
    )?;
    let p = rows[1][1].position;
    let xy = 1. + 0.1 / 2f32.sqrt();
    assert!(
        p.distance(Vec3::new(xy, xy, 0.)) < 0.002,
        "corner contact {p:?}"
    );
    for frame in &rows {
        assert!((frame[3].position.z - frame[2].position.z - 0.25).abs() < 0.01);
    }
    Ok(())
}

#[test]
#[ignore = "requires a hardware GPU"]
fn momentum_and_wake() -> anyhow::Result<()> {
    let (device, queue) = gpu();
    let mut left = ball(1.);
    left.position.x = -0.75;
    left.velocity = Vec3::X;
    left.restitution = 1.;
    let mut right = ball(1.);
    right.position.x = 0.75;
    right.velocity = -Vec3::X;
    right.restitution = 1.;
    let poses = solve(
        &device,
        &queue,
        &[left, right],
        Settings {
            frames: 25,
            gravity: Vec3::ZERO,
            ..Default::default()
        },
    )?;
    for frame in &poses {
        assert!((frame[0].position.x + frame[1].position.x).abs() < 1e-5);
    }
    let a = 24. * (poses[24][0].position.x - poses[23][0].position.x);
    let b = 24. * (poses[24][1].position.x - poses[23][1].position.x);
    assert!(
        (a + 1.).abs() < 1e-4 && (b - 1.).abs() < 1e-4,
        "elastic velocities {a}, {b}"
    );
    let mut base = floor();
    base.keyframes = (0..49)
        .map(|i| ba_rigid_gpu::Pose {
            position: base.position - Vec3::Z * if i > 24 { 4. } else { 0. },
            rotation: glam::Quat::IDENTITY,
        })
        .collect();
    let cube = Body::new(
        Shape::Box {
            half: Vec3::splat(0.25),
        },
        Vec3::Z * 0.25,
        1.,
    );
    let poses = solve(
        &device,
        &queue,
        &[base, cube],
        Settings {
            frames: 49,
            ..Default::default()
        },
    )?;
    assert!((poses[24][1].position.z - 0.25).abs() < 1e-5);
    assert!(
        poses[48][1].position.z < -3.7,
        "lost support should wake the sleeping body"
    );
    Ok(())
}
