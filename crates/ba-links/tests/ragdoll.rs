use ba_links::{
    JOINT_CONE, JOINT_HINGE, LINK_BODY, LINK_WORLD, Links, LinksBody, LinksCollider, LinksJoint,
    LinksPair, LinksStep,
};
use glam::{Quat, Vec3};
use std::f32::consts::PI;

fn step_cfg(dt: f32, substeps: u32, gravity: [f32; 3]) -> LinksStep {
    LinksStep {
        struct_size: size_of::<LinksStep>() as u32,
        substeps,
        dt,
        gravity,
        ..Default::default()
    }
}

fn read_poses(sim: &Links) -> Vec<[f32; 7]> {
    let mut out = vec![[0.0f32; 7]; sim.body_count()];
    sim.read(None, None, Some(&mut out)).unwrap();
    out
}

#[test]
fn speed_moves_body_and_pose_resets_rest() {
    let com = [0.1, -0.2, 0.3];
    let body = LinksBody {
        mass: 2.0,
        com,
        inertia: [0.05, 0.05, 0.05, 0.0, 0.0, 0.0],
        collide: 0,
        damping: [0.0, 0.0],
        radius: 0.1,
        ..Default::default()
    };
    let mut sim = Links::new(&[], &[], &[body], &[], &[], &[], &[], &[]).unwrap();
    let q0 = Quat::from_rotation_y(0.35);
    sim.pose(&[], &[[0.2, -0.1, 0.0, q0.x, q0.y, q0.z, q0.w]])
        .unwrap();
    let v = Vec3::new(1.2, -0.7, 0.5);
    let w = Vec3::new(0.0, 0.8, 0.0);
    sim.speed(&[[v.x, v.y, v.z, w.x, w.y, w.z]]).unwrap();

    sim.step(
        &step_cfg(1.0, 16, [0.0, 0.0, 0.0]),
        &[],
        &[],
    )
    .unwrap();
    let p = read_poses(&sim)[0];
    let q1 = Quat::from_xyzw(p[3], p[4], p[5], p[6]);
    let angle = w.length();
    let q_exp = Quat::from_axis_angle(w / angle, angle) * q0;
    let com0 = Vec3::new(0.2, -0.1, 0.0) + q0 * Vec3::from_array(com);
    let com1 = com0 + v;
    let origin_exp = com1 - q_exp * Vec3::from_array(com);
    assert!(
        (Vec3::new(p[0], p[1], p[2]) - origin_exp).length() < 2e-4,
        "position {:?} expected {:?}",
        [p[0], p[1], p[2]],
        origin_exp
    );
    let dot = q1.dot(q_exp).abs().min(1.0);
    let err = 2.0 * dot.acos();
    assert!(err < 2e-4, "rotation error {err}");

    // pose() after speed() clears velocity to rest again.
    sim.pose(&[], &[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        .unwrap();
    sim.step(
        &step_cfg(1.0, 8, [0.0, 0.0, 0.0]),
        &[],
        &[],
    )
    .unwrap();
    let p = read_poses(&sim)[0];
    assert!((Vec3::new(p[0], p[1], p[2])).length() < 1e-5);
    let q = Quat::from_xyzw(p[3], p[4], p[5], p[6]);
    assert!(q.angle_between(Quat::IDENTITY).abs() < 1e-5);
}

#[test]
fn hinged_bodies_conserve_momentum() {
    let mk_body = || LinksBody {
        mass: 1.0,
        com: [0.0, 0.0, 0.0],
        inertia: [0.02, 0.02, 0.02, 0.0, 0.0, 0.0],
        collide: 0,
        damping: [0.0, 0.0],
        radius: 0.1,
        ..Default::default()
    };
    let joint = LinksJoint {
        kind: JOINT_HINGE,
        a_kind: LINK_BODY,
        a: 0,
        b_kind: LINK_BODY,
        b: 1,
        a_at: [0.5, 0.0, 0.0],
        b_at: [-0.5, 0.0, 0.0],
        a_axis: [0.0, 1.0, 0.0],
        b_axis: [0.0, 1.0, 0.0],
        ..Default::default()
    };
    let mut sim = Links::new(
        &[],
        &[],
        &[mk_body(), mk_body()],
        &[],
        &[joint],
        &[],
        &[],
        &[],
    )
    .unwrap();
    sim.pose(
        &[],
        &[
            [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
    )
    .unwrap();
    let v0 = [1.0f32, 0.2, 0.0];
    let v1 = [-0.5f32, 0.4, 0.0];
    sim.speed(&[
        [v0[0], v0[1], v0[2], 0.0, 1.5, 0.0],
        [v1[0], v1[1], v1[2], 0.0, -0.5, 0.0],
    ])
    .unwrap();
    let p_total = Vec3::new(v0[0] + v1[0], v0[1] + v1[1], v0[2] + v1[2]) * 1.0;
    let com0 = Vec3::new(0.0, 0.0, 0.0);
    let total_t = 1.0f32;
    let cfg = step_cfg(1.0 / 24.0, 12, [0.0, 0.0, 0.0]);
    for _ in 0..24 {
        sim.step(&cfg, &[], &[]).unwrap();
    }
    let poses = read_poses(&sim);
    let c0 = Vec3::new(poses[0][0], poses[0][1], poses[0][2]);
    let c1 = Vec3::new(poses[1][0], poses[1][1], poses[1][2]);
    // Both bodies have com at their origin.
    let com = (c0 + c1) * 0.5;
    let expected = com0 + p_total * (0.5 * total_t);
    assert!(
        (com - expected).length() < 5e-3,
        "total COM {:?} expected {:?}",
        com,
        expected
    );
}

#[test]
fn pair_balls_conserve_momentum() {
    let mk_ball = |m: f32| LinksBody {
        mass: m,
        com: [0.0, 0.0, 0.0],
        inertia: [0.4 * m * 0.01, 0.4 * m * 0.01, 0.4 * m * 0.01, 0.0, 0.0, 0.0],
        first_point: 0,
        point_count: 1,
        collide: 0,
        layer: 0,
        friction: [0.0, 0.0],
        damping: [0.0, 0.0],
        radius: 0.1,
        kinematic: 0,
    };
    let pair = LinksPair {
        a: 0,
        b: 1,
        friction: [0.0, 0.0],
    };
    let mut sim = Links::new(
        &[],
        &[],
        &[mk_ball(1.0), mk_ball(2.0)],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    sim.pose(
        &[],
        &[
            [-0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
    )
    .unwrap();
    sim.set_pairs(&[pair]).unwrap();
    sim.speed(&[
        [1.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    .unwrap();
    let t = 0.25f32;
    let cfg = step_cfg(1.0 / 24.0, 24, [0.0, 0.0, 0.0]);
    for _ in 0..6 {
        sim.step(&cfg, &[], &[]).unwrap();
    }
    let poses = read_poses(&sim);
    let com = Vec3::new(poses[0][0], poses[0][1], poses[0][2]) * 1.0
        + Vec3::new(poses[1][0], poses[1][1], poses[1][2]) * 2.0;
    let com = com / 3.0;
    let p_total = 1.0 * 1.5 + 2.0 * -0.5;
    let com0 = Vec3::new(0.05, 0.0, 0.0);
    let expected = com0 + Vec3::new(p_total / 3.0, 0.0, 0.0) * t;
    assert!(
        (com - expected).length() < 2e-3,
        "pair ball COM {:?} expected {:?}",
        com,
        expected
    );
    let d = (Vec3::new(poses[1][0], poses[1][1], poses[1][2])
        - Vec3::new(poses[0][0], poses[0][1], poses[0][2]))
        .length();
    assert!(d > 0.19, "balls tunneled, distance {d}");
}

fn plane_vertices() -> Vec<[f32; 3]> {
    vec![
        [-2.0, -2.0, 0.0],
        [2.0, -2.0, 0.0],
        [2.0, 2.0, 0.0],
        [-2.0, 2.0, 0.0],
    ]
}

fn plane_collider() -> LinksCollider {
    LinksCollider {
        first_vertex: 0,
        vertex_count: 4,
        first_triangle: 0,
        triangle_count: 2,
        group: 1,
        layer: 0,
        thickness: 0.001,
        friction: 0.6,
        depth: 0.03,
        face_groups: u32::MAX,
    }
}

#[test]
fn pair_rod_rests_across_rod_within_tenth_mm() {
    let lower = LinksBody {
        mass: 0.0,
        com: [0.0, 0.0, 0.0],
        inertia: [0.0; 6],
        first_point: 0,
        point_count: 2,
        collide: 0,
        layer: 0,
        friction: [0.5, 0.5],
        damping: [0.0, 0.0],
        radius: 0.05,
        kinematic: 1,
    };
    let upper = LinksBody {
        mass: 1.0,
        com: [0.0, 0.0, 0.0],
        inertia: [0.05, 0.05, 0.05, 0.0, 0.0, 0.0],
        first_point: 2,
        point_count: 2,
        collide: 0,
        layer: 0,
        friction: [0.5, 0.5],
        damping: [2.0, 2.0],
        radius: 0.05,
        kinematic: 0,
    };
    let pts = [
        [-0.5, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, -0.5, 0.0],
        [0.0, 0.5, 0.0],
    ];
    let pair = LinksPair {
        a: 0,
        b: 1,
        friction: [0.8, 0.8],
    };
    let mut sim = Links::new(
        &[],
        &[],
        &[lower, upper],
        &pts,
        &[],
        &[],
        &[],
        &[],
    )
    .unwrap();
    sim.set_pairs(&[pair]).unwrap();
    sim.pose(
        &[],
        &[
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0],
        ],
    )
    .unwrap();
    let cfg = step_cfg(1.0 / 24.0, 24, [0.0, 0.0, -9.81]);
    for _ in 0..72 {
        sim.step(&cfg, &[], &[]).unwrap();
    }
    let poses = read_poses(&sim);
    let z = poses[1][2] as f64;
    let gap = z - 0.1;
    assert!(
        gap.abs() < 1e-4,
        "upper rod center z {z} gap {gap} exceeds 0.1 mm"
    );
}

#[test]
fn pair_stack_of_three_lies_still() {
    let mk_ball = || LinksBody {
        mass: 1.0,
        com: [0.0, 0.0, 0.0],
        inertia: [0.004, 0.004, 0.004, 0.0, 0.0, 0.0],
        first_point: 0,
        point_count: 1,
        collide: 1,
        layer: 0,
        friction: [0.8, 0.8],
        damping: [2.0, 2.0],
        radius: 0.1,
        kinematic: 0,
    };
    let pts = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let pair01 = LinksPair {
        a: 0,
        b: 1,
        friction: [0.8, 0.8],
    };
    let pair12 = LinksPair {
        a: 1,
        b: 2,
        friction: [0.8, 0.8],
    };
    let col = plane_collider();
    let tris = [[0u32, 1, 2], [0, 2, 3]];
    let mut sim = Links::new(
        &[],
        &[],
        &[mk_ball(), mk_ball(), mk_ball()],
        &pts,
        &[],
        &[col],
        &tris,
        &[],
    )
    .unwrap();
    sim.set_pairs(&[pair01, pair12]).unwrap();
    sim.pose(
        &[],
        &[
            [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        ],
    )
    .unwrap();
    let verts = plane_vertices();
    let cfg = step_cfg(1.0 / 24.0, 24, [0.0, 0.0, -9.81]);
    for _ in 0..120 {
        sim.step(&cfg, &verts, &[]).unwrap();
    }
    let p0 = read_poses(&sim);
    for _ in 0..12 {
        sim.step(&cfg, &verts, &[]).unwrap();
    }
    let p1 = read_poses(&sim);
    let mut max_move = 0.0f32;
    for i in 0..3 {
        let a = Vec3::new(p0[i][0], p0[i][1], p0[i][2]);
        let b = Vec3::new(p1[i][0], p1[i][1], p1[i][2]);
        max_move = max_move.max((b - a).length());
    }
    assert!(max_move < 0.01, "stack still moving {max_move}");
    let zs = [p1[0][2], p1[1][2], p1[2][2]];
    let gaps = [
        zs[1] - zs[0] - 0.2,
        zs[2] - zs[1] - 0.2,
        zs[0] - 0.1,
    ];
    for g in gaps {
        assert!(g.abs() < 1e-3, "stack gap {g} too large, zs={zs:?}");
    }
    assert!(p1[0][0].abs() < 1e-3 && p1[1][0].abs() < 1e-3 && p1[2][0].abs() < 1e-3);
}

#[test]
fn zero_pairs_is_bit_identical() {
    let mk = |mut sim: Links, call_empty: bool| -> Vec<[f32; 7]> {
        if call_empty {
            sim.set_pairs(&[]).unwrap();
        }
        let verts = plane_vertices();
        let mut positions = Vec::new();
        let cfg = step_cfg(1.0 / 24.0, 12, [0.0, 0.0, -9.81]);
        for _ in 0..24 {
            sim.step(&cfg, &verts, &[]).unwrap();
            positions.extend(read_poses(&sim));
        }
        positions
    };
    let mk_sim = || {
        let body = LinksBody {
            mass: 1.0,
            com: [0.0, 0.0, 0.0],
            inertia: [0.004, 0.004, 0.004, 0.0, 0.0, 0.0],
            first_point: 0,
            point_count: 1,
            collide: 1,
            layer: 0,
            friction: [0.5, 0.5],
            damping: [0.1, 0.1],
            radius: 0.1,
            kinematic: 0,
        };
        let col = plane_collider();
        let tris = [[0u32, 1, 2], [0, 2, 3]];
        let mut sim = Links::new(
            &[],
            &[],
            &[body],
            &[[0.0, 0.0, 0.0]],
            &[],
            &[col],
            &tris,
            &[],
        )
        .unwrap();
        let q = Quat::from_rotation_z(0.1);
        sim.pose(
            &[],
            &[[0.05, 0.0, 0.5, q.x, q.y, q.z, q.w]],
        )
        .unwrap();
        sim
    };
    let a = mk(mk_sim(), false);
    let b = mk(mk_sim(), true);
    assert_eq!(a.len(), b.len());
    for (pa, pb) in a.iter().zip(&b) {
        assert_eq!(
            pa.map(f32::to_bits),
            pb.map(f32::to_bits),
            "zero-pair result changed"
        );
    }
}

fn cone_twist(q: Quat) -> f32 {
    let mut q = q.normalize();
    if q.w < 0.0 {
        q = -q;
    }
    let p = Vec3::new(q.x, q.y, q.z).dot(Vec3::Z);
    2.0 * p.atan2(q.w)
}

#[test]
fn cone_limits_hold_under_gravity_and_twist() {
    let body = LinksBody {
        mass: 1.0,
        com: [0.12, 0.0, 0.0],
        inertia: [0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
        collide: 0,
        damping: [0.2, 0.2],
        radius: 0.05,
        ..Default::default()
    };
    let max_swing = 0.35f32;
    let max_twist = 0.25f32;
    let joint = LinksJoint {
        kind: JOINT_CONE,
        a_kind: LINK_WORLD,
        a: u32::MAX,
        b_kind: LINK_BODY,
        b: 0,
        a_at: [0.0; 3],
        b_at: [0.0; 3],
        a_axis: [0.0, 0.0, 1.0],
        b_axis: [0.0, 0.0, 1.0],
        limit: [max_swing, max_twist],
        ..Default::default()
    };
    let mut sim = Links::new(&[], &[], &[body], &[], &[joint], &[], &[], &[]).unwrap();
    sim.pose(&[], &[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        .unwrap();
    sim.speed(&[[0.0, 0.0, 0.0, 0.0, 0.0, 6.0]])
        .unwrap();
    let cfg = step_cfg(1.0 / 24.0, 24, [0.0, 0.0, -9.81]);
    let mut max_seen_swing = 0.0f32;
    let mut max_seen_twist = 0.0f32;
    for _ in 0..48 {
        sim.step(&cfg, &[], &[]).unwrap();
        let p = read_poses(&sim)[0];
        let q = Quat::from_xyzw(p[3], p[4], p[5], p[6]).normalize();
        let ub = q * Vec3::Z;
        let swing = ub.z.clamp(-1.0, 1.0).acos();
        let twist = cone_twist(q).abs();
        max_seen_swing = max_seen_swing.max(swing);
        max_seen_twist = max_seen_twist.max(twist);
        assert!(
            swing <= max_swing + 0.03,
            "swing {swing} exceeded {max_swing}"
        );
        assert!(
            twist <= max_twist + 0.03,
            "twist {twist} exceeded {max_twist}"
        );
        assert!(p.iter().all(|v| v.is_finite()));
    }
    assert!(
        max_seen_swing > max_swing * 0.75,
        "swing never approached limit: {max_seen_swing}"
    );
    assert!(
        max_seen_twist > max_twist * 0.75,
        "twist never approached limit: {max_seen_twist}"
    );

    // 0 locks, PI frees.
    let mut locked_joint = joint;
    locked_joint.limit = [0.0, 0.0];
    let mut locked = Links::new(&[], &[], &[body], &[], &[locked_joint], &[], &[], &[]).unwrap();
    locked.pose(&[], &[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).unwrap();
    locked.speed(&[[0.0, 0.0, 0.0, 0.0, 0.0, 4.0]]).unwrap();
    for _ in 0..12 {
        locked.step(&cfg, &[], &[]).unwrap();
    }
    let p = read_poses(&locked)[0];
    let q = Quat::from_xyzw(p[3], p[4], p[5], p[6]).normalize();
    assert!(q.angle_between(Quat::IDENTITY).abs() < 0.05);

    let mut free_joint = joint;
    free_joint.limit = [PI, PI];
    let mut free = Links::new(&[], &[], &[body], &[], &[free_joint], &[], &[], &[]).unwrap();
    free.pose(&[], &[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).unwrap();
    let mut max_free_swing = 0.0f32;
    for _ in 0..24 {
        free.step(&cfg, &[], &[]).unwrap();
        let p = read_poses(&free)[0];
        let q = Quat::from_xyzw(p[3], p[4], p[5], p[6]).normalize();
        let swing = (q * Vec3::Z).z.clamp(-1.0, 1.0).acos();
        max_free_swing = max_free_swing.max(swing);
    }
    assert!(max_free_swing > 0.5, "free cone did not swing: {max_free_swing}");

    // Rest frames are defined by new(), not reset by pose(): a body posed 1 rad
    // past the 0.5 rad swing limit is pulled back to 0.5 rad from identity.
    let zero_body = LinksBody {
        mass: 1.0,
        com: [0.0; 3],
        inertia: [0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
        collide: 0,
        damping: [0.5, 0.5],
        radius: 0.05,
        ..Default::default()
    };
    let rest_joint = LinksJoint {
        kind: JOINT_CONE,
        a_kind: LINK_WORLD,
        a: u32::MAX,
        b_kind: LINK_BODY,
        b: 0,
        a_at: [0.0; 3],
        b_at: [0.0; 3],
        a_axis: [0.0, 0.0, 1.0],
        b_axis: [0.0, 0.0, 1.0],
        limit: [0.5, PI],
        ..Default::default()
    };
    let mut rest_sim =
        Links::new(&[], &[], &[zero_body], &[], &[rest_joint], &[], &[], &[]).unwrap();
    let q = Quat::from_rotation_y(1.0);
    rest_sim
        .pose(&[], &[[0.0, 0.0, 0.0, q.x, q.y, q.z, q.w]])
        .unwrap();
    let zero_cfg = step_cfg(1.0 / 24.0, 24, [0.0, 0.0, 0.0]);
    for _ in 0..36 {
        rest_sim.step(&zero_cfg, &[], &[]).unwrap();
    }
    let p = read_poses(&rest_sim)[0];
    let q = Quat::from_xyzw(p[3], p[4], p[5], p[6]).normalize();
    let swing = (q * Vec3::Z).z.clamp(-1.0, 1.0).acos();
    assert!(
        (swing - 0.5).abs() < 0.03,
        "cone rest frame was reset by pose: swing {swing}"
    );
}

fn push_capsule(
    body_points: &mut Vec<[f32; 3]>,
    bodies: &mut Vec<LinksBody>,
    a: [f32; 3],
    b: [f32; 3],
    radius: f32,
    mass: f32,
    damping: [f32; 2],
) -> usize {
    let center = [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ];
    let first = body_points.len() as u32;
    body_points.push([a[0] - center[0], a[1] - center[1], a[2] - center[2]]);
    body_points.push([b[0] - center[0], b[1] - center[1], b[2] - center[2]]);
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    let len2 = dx * dx + dy * dy + dz * dz;
    let i_val = (mass * (len2 / 12.0 + radius * radius / 4.0)).max(1e-4);
    bodies.push(LinksBody {
        mass,
        com: [0.0, 0.0, 0.0],
        inertia: [i_val, i_val, i_val, 0.0, 0.0, 0.0],
        first_point: first,
        point_count: 2,
        collide: 1,
        layer: 0,
        friction: [0.5, 0.4],
        damping,
        radius,
        kinematic: 0,
    });
    bodies.len() - 1
}

fn make_cone(anchor: [f32; 3], centers: &[[f32; 3]], a: usize, b: usize, axis: [f32; 3], limit: [f32; 2]) -> LinksJoint {
    LinksJoint {
        kind: JOINT_CONE,
        a_kind: LINK_BODY,
        a: a as u32,
        b_kind: LINK_BODY,
        b: b as u32,
        a_at: [
            anchor[0] - centers[a][0],
            anchor[1] - centers[a][1],
            anchor[2] - centers[a][2],
        ],
        b_at: [
            anchor[0] - centers[b][0],
            anchor[1] - centers[b][1],
            anchor[2] - centers[b][2],
        ],
        a_axis: axis,
        b_axis: axis,
        limit,
        ..Default::default()
    }
}

fn make_hinge(anchor: [f32; 3], centers: &[[f32; 3]], a: usize, b: usize, axis: [f32; 3], limit: [f32; 2]) -> LinksJoint {
    let mut j = make_cone(anchor, centers, a, b, axis, limit);
    j.kind = JOINT_HINGE;
    j
}

#[test]
fn articulated_15_body_falls_and_rests_on_ground() {
    let mut pts: Vec<[f32; 3]> = Vec::new();
    let mut bodies: Vec<LinksBody> = Vec::new();
    let mut centers: Vec<[f32; 3]> = Vec::new();
    let lift = 0.35f32;
    let mut add = |a: [f32; 3], b: [f32; 3], r: f32, m: f32| -> usize {
        let aa = [a[0], a[1], a[2] + lift];
        let bb = [b[0], b[1], b[2] + lift];
        let idx = push_capsule(&mut pts, &mut bodies, aa, bb, r, m, [1.5, 1.5]);
        let c = [
            0.5 * (aa[0] + bb[0]),
            0.5 * (aa[1] + bb[1]),
            0.5 * (aa[2] + bb[2]),
        ];
        centers.push(c);
        idx
    };
    // Peak coordinates before lift; joint anchors must include lift too.
    let p_at = |x: f32, y: f32, z: f32| [x, y, z + lift];
    let pelvis = add([0.0, 0.0, 0.90], [0.0, 0.0, 1.02], 0.06, 8.0);
    let torso = add([0.0, 0.0, 1.02], [0.0, 0.0, 1.36], 0.07, 12.0);
    let head = add([0.0, 0.0, 1.36], [0.0, 0.0, 1.56], 0.055, 4.0);
    let lu = add([-0.20, 0.0, 1.30], [-0.32, 0.0, 1.02], 0.04, 2.0);
    let lf = add([-0.32, 0.0, 1.02], [-0.36, 0.0, 0.76], 0.035, 1.5);
    let lh = add([-0.36, 0.0, 0.76], [-0.38, 0.0, 0.64], 0.03, 0.8);
    let ru = add([0.20, 0.0, 1.30], [0.32, 0.0, 1.02], 0.04, 2.0);
    let rf = add([0.32, 0.0, 1.02], [0.36, 0.0, 0.76], 0.035, 1.5);
    let rh = add([0.36, 0.0, 0.76], [0.38, 0.0, 0.64], 0.03, 0.8);
    let lt = add([-0.10, 0.0, 0.90], [-0.11, 0.0, 0.52], 0.05, 4.0);
    let ls = add([-0.11, 0.0, 0.52], [-0.12, 0.0, 0.14], 0.045, 3.0);
    let lfoot = add([-0.12, 0.0, 0.14], [-0.12, 0.12, 0.14], 0.04, 1.0);
    let rt = add([0.10, 0.0, 0.90], [0.11, 0.0, 0.52], 0.05, 4.0);
    let rs = add([0.11, 0.0, 0.52], [0.12, 0.0, 0.14], 0.045, 3.0);
    let rfoot = add([0.12, 0.0, 0.14], [0.12, 0.12, 0.14], 0.04, 1.0);
    assert_eq!(bodies.len(), 15);

    let mut joints = Vec::new();
    let axis_z = [0.0, 0.0, 1.0];
    let axis_x = [1.0, 0.0, 0.0];
    let axis_l_arm = [-0.12, 0.0, -0.28];
    let axis_r_arm = [0.12, 0.0, -0.28];
    let axis_l_leg = [-0.01, 0.0, -0.38];
    let axis_r_leg = [0.01, 0.0, -0.38];
    joints.push(make_cone(p_at(0.0, 0.0, 1.02), &centers, pelvis, torso, axis_z, [0.35, 0.6]));
    joints.push(make_cone(p_at(0.0, 0.0, 1.36), &centers, torso, head, axis_z, [0.5, 0.8]));
    joints.push(make_cone(p_at(-0.20, 0.0, 1.30), &centers, torso, lu, axis_l_arm, [0.7, 0.5]));
    joints.push(make_hinge(p_at(-0.32, 0.0, 1.02), &centers, lu, lf, axis_x, [-1.5, 0.2]));
    joints.push(make_hinge(p_at(-0.36, 0.0, 0.76), &centers, lf, lh, axis_x, [-0.6, 0.6]));
    joints.push(make_cone(p_at(0.20, 0.0, 1.30), &centers, torso, ru, axis_r_arm, [0.7, 0.5]));
    joints.push(make_hinge(p_at(0.32, 0.0, 1.02), &centers, ru, rf, axis_x, [-1.5, 0.2]));
    joints.push(make_hinge(p_at(0.36, 0.0, 0.76), &centers, rf, rh, axis_x, [-0.6, 0.6]));
    joints.push(make_cone(p_at(-0.10, 0.0, 0.90), &centers, pelvis, lt, axis_l_leg, [0.6, 0.4]));
    joints.push(make_hinge(p_at(-0.11, 0.0, 0.52), &centers, lt, ls, axis_x, [-2.0, 0.1]));
    joints.push(make_hinge(p_at(-0.12, 0.0, 0.14), &centers, ls, lfoot, axis_x, [-0.6, 0.6]));
    joints.push(make_cone(p_at(0.10, 0.0, 0.90), &centers, pelvis, rt, axis_r_leg, [0.6, 0.4]));
    joints.push(make_hinge(p_at(0.11, 0.0, 0.52), &centers, rt, rs, axis_x, [-2.0, 0.1]));
    joints.push(make_hinge(p_at(0.12, 0.0, 0.14), &centers, rs, rfoot, axis_x, [-0.6, 0.6]));

    let pairs: Vec<LinksPair> = [
        (lt, rt),
        (ls, rs),
        (lfoot, rfoot),
        (lu, torso),
        (ru, torso),
        (lf, lt),
        (rf, rt),
        (lu, ru),
    ]
    .iter()
    .map(|&(a, b)| LinksPair {
        a: a as u32,
        b: b as u32,
        friction: [0.5, 0.4],
    })
    .collect();

    let col = plane_collider();
    let tris = [[0u32, 1, 2], [0, 2, 3]];
    let mut sim = Links::new(&[], &[], &bodies, &pts, &joints, &[col], &tris, &[]).unwrap();
    sim.set_pairs(&pairs).unwrap();
    let poses: Vec<[f32; 7]> = centers
        .iter()
        .map(|c| [c[0], c[1], c[2], 0.0, 0.0, 0.0, 1.0])
        .collect();
    sim.pose(&[], &poses).unwrap();
    let mut speeds = vec![[0.0f32; 6]; 15];
    for s in &mut speeds {
        s[0] = 0.15;
    }
    sim.speed(&speeds).unwrap();

    let verts = plane_vertices();
    let cfg = step_cfg(1.0 / 24.0, 24, [0.0, 0.0, -9.81]);
    let mut max_speed = 0.0f32;
    for _ in 0..120 {
        let st = sim.step(&cfg, &verts, &[]).unwrap();
        max_speed = max_speed.max(st.speed);
        assert!(st.speed.is_finite() && st.penetration.is_finite() && st.stretch.is_finite());
        for p in read_poses(&sim) {
            assert!(p.iter().all(|v| v.is_finite()));
        }
    }
    assert!(max_speed < 30.0, "energy explosion, max speed {max_speed}");
    let final_poses = read_poses(&sim);
    let mut min_clearance = f32::INFINITY;
    for (bi, p) in final_poses.iter().enumerate() {
        let q = Quat::from_xyzw(p[3], p[4], p[5], p[6]).normalize();
        let origin = Vec3::new(p[0], p[1], p[2]);
        let b = &bodies[bi];
        let fp = b.first_point as usize;
        for k in 0..b.point_count as usize {
            let lp = Vec3::from_array(pts[fp + k]);
            let wp = origin + q * lp;
            min_clearance = min_clearance.min(wp.z - b.radius);
        }
        assert!(origin.z > -0.1 && origin.z < 3.0);
        assert!(origin.x.abs() < 5.0 && origin.y.abs() < 5.0);
    }
    assert!(
        min_clearance > -0.002,
        "penetration {} mm exceeds 2 mm",
        -min_clearance * 1000.0
    );
    let last = sim.step(&cfg, &verts, &[]).unwrap();
    assert!(last.penetration < 0.002, "stats penetration {}", last.penetration);
    assert!(
        min_clearance < 0.03,
        "articulated body did not reach the ground, clearance {min_clearance}"
    );
}
