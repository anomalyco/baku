use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, PRESETS, SoftSolver, skin},
};
use glam::Vec3;
const REST: [Point; 4] = [[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1]];
fn cage() -> Cage {
    Cage::explicit(REST.to_vec(), vec![[0, 1, 2, 3]])
}
fn ratio(p: &[Point]) -> f32 {
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| Vec3::from(p[i]));
    (b - a).cross(c - a).dot(d - a) * 1000.
}

#[test]
fn preflight() {
    let mut m = PRESETS[0];
    m.poisson_ratio = 0.;
    assert_eq!(m.lame().unwrap(), (0., m.youngs_modulus / 2.));
    // Near-incompressible solids are supported up to the singularity at 0.5.
    for ratio in [0.496, 0.5_f32.next_down()] {
        m.poisson_ratio = ratio;
        let (lambda, mu) = m.lame().unwrap();
        assert!(lambda.is_finite() && lambda > mu && mu > 0.);
    }
    for ratio in [-0.01, 0.5, 0.51, f32::NAN] {
        m.poisson_ratio = ratio;
        assert!(m.lame().is_err());
    }
    let s = Settings {
        budget_mb: 0,
        ..Default::default()
    };
    let build = |c| SoftSolver::new(c, &REST, &[0.; 4], PRESETS[0], s, &[], &[]);
    assert!(build(cage()).err().unwrap().contains("budget"));
    let mut c = cage();
    c.tets[0][0] = 4;
    assert!(build(c).err().unwrap().contains("index"));
    let mut c = cage();
    c.nodes[3] = c.nodes[0];
    assert!(build(c).err().unwrap().contains("degenerate"));
}

#[test]
#[ignore = "requires a GPU"]
fn inversion_and_collapse() {
    let settings = Settings {
        gravity: [0.; 3],
        iterations: 2,
        ..Default::default()
    };
    for z in [-0.1, 0., 0.1] {
        let mut pose = REST;
        pose[3][2] = z;
        let mut solver = SoftSolver::from_pose(
            cage(),
            &pose,
            &REST,
            &[1., 1., 1., 0.],
            PRESETS[3],
            settings,
            &[],
            &[],
        )
        .unwrap();
        println!("{} initial J {}", solver.adapter(), ratio(&pose));
        for _ in 0..10 {
            let p = solver.advance(&REST, &[]).unwrap();
            assert_eq!(&p[..3], &REST[..3]);
            assert!(ratio(&p) > 0.);
            pose.copy_from_slice(&p);
        }
        assert!((ratio(&pose) - 1.).abs() < 0.03);
    }
}
#[test]
#[ignore = "requires a GPU"]
fn moving_plane_replay() {
    let floor = |z| [[-1., -1., z], [1., -1., z], [0., 1., z]];
    let run = || {
        let mut solver = SoftSolver::new(
            cage(),
            &REST,
            &[0.; 4],
            PRESETS[1],
            Settings::default(),
            &floor(-0.1),
            &[[0, 1, 2]],
        )
        .unwrap();
        for frame in 0..12 {
            solver.enqueue(&REST, &floor(0.002 * frame as f32)).unwrap();
        }
        solver.drain().unwrap()
    };
    let frames = run();
    assert_eq!(frames, run());
    for (f, p) in frames.iter().enumerate() {
        assert!(
            p.iter().all(|v| v[2] >= 0.002 * f as f32 + 0.00299),
            "{f}: {p:?}"
        );
    }
}

#[test]
#[ignore = "requires a GPU"]
fn free_recovery_preserves_center_of_mass() {
    for pose in [REST.map(|[x, y, z]| [x, y, -z]), [[0.; 3]; 4]] {
        let mut solver = SoftSolver::from_pose(
            cage(),
            &pose,
            &REST,
            &[0.; 4],
            PRESETS[1],
            Settings {
                gravity: [0.; 3],
                iterations: 2,
                ..Default::default()
            },
            &[],
            &[],
        )
        .unwrap();
        let center = |p: &[Point]| p.iter().copied().map(Vec3::from).sum::<Vec3>() / 4.;
        for _ in 0..6 {
            let p = solver.advance(&REST, &[]).unwrap();
            assert!(center(&p).distance(center(&pose)) < 0.0001);
            assert!((ratio(&p) - 1.).abs() < 0.03);
        }
    }
}

// --- Hardened layer / skin tests -------------------------------------------

fn seat_layer(h: f32, cubic: f32, barrier: f32) -> ba_cloth_gpu::softbody::layer::Layer {
    ba_cloth_gpu::softbody::layer::Layer {
        material: [h, 750., 920., 0.32],
        envelope: [0., 0., cubic, 0.],
        reference: [0., 0., -9.81, 0.],
        support: [0., 0., 0., barrier],
    }
}

fn extreme_seat_history(fps: f32) -> Vec<[f32; 4]> {
    let dt = 1.0 / fps;
    let spike_frames = (0.5 * fps).ceil() as usize;
    let total = (6.0 * fps).ceil() as usize;
    let mut loads = vec![[0.0, 0.0, -9.81, 0.0]];
    for step in 1..=total {
        if step <= spike_frames {
            let strength = if step == 1 || step == spike_frames / 2 + 1 {
                1.0
            } else {
                0.35
            };
            loads.push([
                1500.0 * strength,
                -800.0 * strength,
                -8000.0 * strength,
                dt,
            ]);
        } else {
            loads.push([0.0, 0.0, -9.81, dt]);
        }
    }
    loads
}

#[test]
fn layer_extreme_seat_load_is_finite_bounded_and_rests() {
    let loads = extreme_seat_history(60.0);
    for h in [0.02f32, 0.03, 0.05] {
        for cubic in [1.5f32, 9.0] {
            let cell = seat_layer(h, cubic, f32::MAX);
            let out = ba_cloth_gpu::softbody::layer::solve_checked(&[cell], &loads, true)
                .expect("extreme seat history");
            let r = out[0];
            assert!(
                r.motion.iter().all(|v| v.is_finite())
                    && r.unload.iter().all(|v| v.is_finite())
                    && r.velocity.iter().all(|v| v.is_finite()),
                "h={h} cubic={cubic} nonfinite response {r:?}"
            );
            assert!(
                r.motion[2] >= -h * 1.02,
                "h={h} cubic={cubic} sag exceeded thickness: {}",
                r.motion[2]
            );
            assert!(
                r.motion[..3].iter().all(|v| v.abs() <= 8.0 * h),
                "h={h} cubic={cubic} unbounded motion {r:?}"
            );
            // The final calm samples return the layer to rest.
            assert!(
                r.motion[..3].iter().all(|v| v.abs() < 2e-4),
                "h={h} cubic={cubic} did not settle: {r:?}"
            );
            // Peak response during the extreme load also stays finite and bounded.
            let peak_len = loads.len().min(32);
            let peak_loads = &loads[..peak_len];
            let peak = ba_cloth_gpu::softbody::layer::solve_checked(&[cell], peak_loads, true)
                .expect("peak seat history");
            let p = peak[0];
            assert!(p.motion.iter().all(|v| v.is_finite()));
            assert!(p.motion[2] >= -h * 1.02, "peak sag exceeded thickness: {}", p.motion[2]);
            assert!(
                p.motion[..3].iter().all(|v| v.abs() <= 8.0 * h),
                "peak unbounded motion {p:?}"
            );
            assert!(
                r.velocity[..3].iter().all(|v| v.abs() < 2e-2),
                "h={h} cubic={cubic} residual velocity: {r:?}"
            );
        }
    }
}

#[test]
fn layer_extreme_single_frame_impulse_is_bounded_and_recovers() {
    let h = 0.03f32;
    let cell = seat_layer(h, 1.5, f32::MAX);
    let dt = 1.0 / 60.0;
    let mut loads = vec![[0.0, 0.0, -9.81, 0.0], [20000.0, -20000.0, -30000.0, dt]];
    for _ in 0..300 {
        loads.push([0.0, 0.0, -9.81, dt]);
    }
    let out = ba_cloth_gpu::softbody::layer::solve_checked(&[cell], &loads, true)
        .expect("extreme impulse");
    let r = out[0];
    assert!(r.motion.iter().all(|v| v.is_finite()));
    assert!(r.velocity.iter().all(|v| v.is_finite()));
    assert!(
        r.motion[2] >= -h * 1.02,
        "impulse sag exceeded thickness: {}",
        r.motion[2]
    );
    assert!(
        r.motion[..3].iter().all(|v| v.abs() <= 12.0 * h),
        "impulse unbounded motion {r:?}"
    );
    assert!(
        r.motion[..3].iter().all(|v| v.abs() < 2e-4),
        "impulse did not recover: {r:?}"
    );
    assert!(
        r.velocity[..3].iter().all(|v| v.abs() < 2e-2),
        "impulse residual velocity: {r:?}"
    );
}

#[test]
fn layer_negative_contact_limit_cannot_sag_through_thickness() {
    for h in [0.02f32, 0.03, 0.05] {
        for barrier in [-0.24f32, -1000.0] {
            let cell = seat_layer(h, 1.5, barrier);
            let loads = [
                [0.0, 0.0, -9.81, 0.0],
                [0.0, 0.0, -5000.0, 1.0 / 60.0],
                [0.0, 0.0, -5000.0, 1.0 / 60.0],
            ];
            let out = ba_cloth_gpu::softbody::layer::solve_checked(&[cell], &loads, true)
                .expect("bounded compression");
            let r = out[0];
            assert!(r.motion.iter().all(|v| v.is_finite()));
            assert!(
                r.motion[2] >= -h * 1.02,
                "h={h} barrier={barrier} sag={}",
                r.motion[2]
            );
            assert!(
                r.motion[2].abs() <= h * 1.05,
                "h={h} barrier={barrier} motion={}",
                r.motion[2]
            );
        }
    }
}

#[test]
fn layer_physical_time_invariance_across_frame_rates() {
    let cell = ba_cloth_gpu::softbody::layer::Layer {
        material: [0.096, 750., 960., 0.32],
        envelope: [0.8, 1.1, 1.5, 8.],
        reference: [0., 0., -9.81, 0.],
        support: [0., 0., 0., f32::MAX],
    };
    let mut final_responses = Vec::new();
    let load_at = |t: f32, dt: f32| {
        let phase = std::f32::consts::TAU * 0.5 * t;
        [
            12.0 * phase.sin(),
            4.0 * (0.75 * phase).cos() - 4.0,
            -9.81 - 6.0 * (0.75 * phase).sin(),
            dt,
        ]
    };
    for fps in [24u32, 25, 30, 60] {
        let dt = 1.0 / fps as f32;
        let mut loads = Vec::new();
        for k in 0..=fps {
            let t = k as f32 * dt;
            loads.push(load_at(t, if k == 0 { 0.0 } else { dt }));
        }
        let out = ba_cloth_gpu::softbody::layer::solve_checked(&[cell], &loads, true)
            .expect("fps solve");
        let r = out[0];
        assert!(r.motion.iter().all(|v| v.is_finite()));
        final_responses.push((fps, r));
    }
    let reference = final_responses.last().unwrap().1;
    for (fps, r) in &final_responses[..final_responses.len() - 1] {
        for axis in 0..3 {
            let diff = (r.motion[axis] - reference.motion[axis]).abs();
            assert!(
                diff < 2e-4,
                "fps={fps} axis={axis} diff={diff} vs60={:?} got={:?}",
                reference.motion,
                r.motion
            );
            assert!(
                (r.velocity[axis] - reference.velocity[axis]).abs() < 2e-2,
                "fps={fps} axis={axis} velocity mismatch"
            );
        }
    }
}

#[test]
fn layer_require_gpu_behavior_and_cpu_parity() {
    use ba_cloth_gpu::softbody::layer;
    let mut cells = Vec::new();
    for h in [0.02f32, 0.03, 0.05] {
        cells.push(seat_layer(h, 1.5, f32::MAX));
    }
    let stride = 48usize;
    let dt = 1.0 / 60.0;
    let mut loads = Vec::with_capacity(cells.len() * stride);
    for _ in cells.iter() {
        for k in 0..stride {
            let t = k as f32 * dt;
            loads.push([
                90.0 * t.sin(),
                -9.81 + 30.0 * (1.3 * t).cos(),
                -9.81 - 120.0 * (1.7 * t).sin(),
                if k == 0 { 0.0 } else { dt },
            ]);
        }
    }
    let cpu = layer::solve_checked_mode(&cells, &loads, layer::BA_SOFT_FORCE_CPU)
        .expect("forced CPU solve");
    assert_eq!(cpu.len(), cells.len());
    match layer::solve_checked_mode(&cells, &loads, layer::BA_SOFT_REQUIRE_GPU) {
        Ok(gpu) => {
            assert_eq!(gpu.len(), cpu.len());
            for (g, c) in gpu.iter().zip(&cpu) {
                for axis in 0..4 {
                    let m = (g.motion[axis] - c.motion[axis]).abs();
                    let u = (g.unload[axis] - c.unload[axis]).abs();
                    let v = (g.velocity[axis] - c.velocity[axis]).abs();
                    assert!(m < 2e-4, "motion diff {m} gpu={g:?} cpu={c:?}");
                    assert!(u < 2e-4, "unload diff {u} gpu={g:?} cpu={c:?}");
                    assert!(v < 2e-2, "velocity diff {v} gpu={g:?} cpu={c:?}");
                }
            }
        }
        Err(layer::LayerError::Runtime(msg)) => {
            assert!(!msg.is_empty(), "missing unavailable-GPU reason");
        }
        Err(other) => panic!("unexpected require_gpu error: {other:?}"),
    }
    // Extreme loads exercise the L-stable fallback on both backends.
    let extreme_cell = seat_layer(0.03, 9.0, f32::MAX);
    let extreme_loads = extreme_seat_history(60.0);
    let extreme_cpu = layer::solve_checked_mode(
        &[extreme_cell],
        &extreme_loads,
        layer::BA_SOFT_FORCE_CPU,
    )
    .expect("extreme CPU solve");
    if let Ok(extreme_gpu) = layer::solve_checked_mode(
        &[extreme_cell],
        &extreme_loads,
        layer::BA_SOFT_REQUIRE_GPU,
    ) {
        for axis in 0..3 {
            assert!(
                (extreme_gpu[0].motion[axis] - extreme_cpu[0].motion[axis]).abs() < 5e-4,
                "extreme motion mismatch gpu={:?} cpu={:?}",
                extreme_gpu[0],
                extreme_cpu[0]
            );
            assert!(
                (extreme_gpu[0].velocity[axis] - extreme_cpu[0].velocity[axis]).abs() < 5e-2,
                "extreme velocity mismatch gpu={:?} cpu={:?}",
                extreme_gpu[0],
                extreme_cpu[0]
            );
        }
    }
    let mut bad = cells[0];
    bad.material[1] = -1.0;
    assert!(matches!(
        layer::solve_checked_mode(&[bad], &[[0., -9.81, 0., 0.]], layer::BA_SOFT_REQUIRE_GPU),
        Err(layer::LayerError::InvalidInput(_))
    ));
    assert!(matches!(
        layer::solve_checked_mode(&cells, &loads, 99),
        Err(layer::LayerError::InvalidInput(_))
    ));
}

fn skin_constraint(delta: [f32; 3], plane: [f32; 4], region: u32, mobility: f32) -> skin::Constraint {
    skin::Constraint {
        delta: [delta[0], delta[1], delta[2], mobility],
        plane,
        region,
    }
}

#[test]
fn skin_degenerate_face_and_inverted_normal_stay_finite() {
    let mut points = [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.2, 0.0], [0.1, 0.0, 0.0]];
    let faces = [[0, 1, 2], [0, 1, 3]];
    let constraints = [
        skin_constraint([0.01, 0.0, 0.0], [0.0; 4], 1, 1.0),
        skin_constraint([0.01, 0.0, 0.0], [0.0; 4], 1, 1.0),
        skin_constraint([0.01, 0.0, 0.0], [0.0; 4], 1, 1.0),
        skin_constraint([0.01, 0.0, 0.0], [0.0; 4], 1, 0.5),
    ];
    skin::project_in_place(&mut points, &faces, &constraints, &[])
        .expect("degenerate face handled");
    assert!(points.iter().flatten().all(|v| v.is_finite()));

    // Flip one vertex across its rest plane: the current normal inverts.
    let mut points = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
    let faces = [[0, 1, 2]];
    let constraints = [
        skin_constraint([0.0, 0.0, 0.0], [0.0; 4], 1, 1.0),
        skin_constraint([-0.2, 0.0, 0.0], [0.0; 4], 1, 1.0),
        skin_constraint([0.0, 0.0, 0.0], [0.0; 4], 1, 1.0),
    ];
    skin::project_in_place(&mut points, &faces, &constraints, &[])
        .expect("inverted normal handled");
    assert!(points.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn skin_extreme_compression_capsule_and_plane_contacts_hold() {
    let mut points = [
        [0.0, 0.0, 0.0],
        [0.05, 0.0, 0.0],
        [0.0, 0.05, 0.0],
        [0.0, 0.0, 0.05],
    ];
    let faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let constraints = [
        skin_constraint([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], 1, 1.0),
        skin_constraint([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], 1, 1.0),
        skin_constraint([0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], 1, 1.0),
        skin_constraint([0.0, 0.0, -0.5], [0.0, 0.0, 1.0, 0.0], 1, 1.0),
    ];
    let capsules = [skin::Capsule {
        a: [0.02, 0.02, 0.0],
        radius: 0.01,
        b: [0.03, 0.03, 0.0],
        region: 1,
    }];
    skin::project_in_place(&mut points, &faces, &constraints, &capsules)
        .expect("extreme compression handled");
    assert!(points.iter().flatten().all(|v| v.is_finite()));
    for p in &points {
        assert!(p[2] >= -1e-4, "point below plane: {p:?}");
    }
    // The free apex must be pushed outside the capsule.
    let p = points[3];
    let a = capsules[0].a;
    let b = capsules[0].b;
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / 0.0002).clamp(0.0, 1.0);
    let o = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
    let dist = ((p[0] - o[0]).powi(2) + (p[1] - o[1]).powi(2) + (p[2] - o[2]).powi(2)).sqrt();
    assert!(dist >= 0.01 - 2e-4, "point inside capsule: {p:?} dist={dist}");
}

#[test]
fn skin_plane_normal_scale_edge_cases_stay_finite() {
    for normal in [1.0e-20f32, 1.0e20] {
        let mut points = [[-0.01, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]];
        let faces = [[0, 1, 2]];
        let constraints = [
            skin_constraint([0.0, 0.0, 0.0], [normal, 0.0, 0.0, 0.0], 1, 1.0),
            skin_constraint([0.0, 0.0, 0.0], [normal, 0.0, 0.0, 0.0], 1, 1.0),
            skin_constraint([0.0, 0.0, 0.0], [normal, 0.0, 0.0, 0.0], 1, 1.0),
        ];
        skin::project_in_place(&mut points, &faces, &constraints, &[])
            .expect("scaled plane normal handled");
        assert!(points.iter().flatten().all(|v| v.is_finite()));
        assert!(points[0][0] >= -1e-4, "normal={normal} p={:?}", points[0]);
    }
}
