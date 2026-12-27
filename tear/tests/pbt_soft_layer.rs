use ba_cloth_gpu::softbody::layer::{Layer, solve};
use tear_pbt::prelude::*;

fn sample() -> Layer {
    Layer {
        material: [0.096, 750., 960., 0.32],
        envelope: [0.8, 1.1, 1.5, 8.],
        reference: [0., -9.81, 0., 0.],
        support: [0., 0., 0., f32::MAX],
    }
}

#[test]
fn inverse_and_contact() {
    property(r#gen::f64_range(-18.0..=18.0), |_cx, z| {
        let mut c = sample();
        c.reference[2] = z as f32;
        let r = solve(
            &[c],
            &[[0., -9.81, z as f32, 0.], [0., -9.81, z as f32, 0.01]],
            true,
        )
        .unwrap()[0];
        prop_assert_eq!(r.motion, [0., 0., 0., 1.]);
        let r = solve(&[c], &[[0.; 4]], true).unwrap()[0];
        prop_assert_eq!(r.motion, r.unload);
        c.support[3] = -0.012;
        let r = solve(&[c], &[[0., 0., 20., 0.]], true).unwrap()[0];
        prop_assert!((r.motion[2] + 0.012).abs() < 1e-6);
        let stretch = 1. - r.unload[2] / c.material[0];
        let det = r.motion[3].powi(2) * r.velocity[3] / stretch;
        prop_assert!((det - 1.).abs() < 1e-5);
    })
    .property_id("P-LAYER-1")
    .title("Unloading and contact preserve the material-cell Jacobian")
    .seed(0x1a7e)
    .runs(128)
    .check();
}

#[test]
fn history_agrees_with_shader() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let cells = [sample(); 73];
    let history: Vec<_> = (0..cells.len() * 120)
        .map(|i| {
            let t = (i as f32) * 0.14;
            [
                4. * t.cos(),
                -9.81 + 8. * t.sin(),
                -2. * t.sin(),
                if i % 120 == 0 { 0. } else { 1. / 120. },
            ]
        })
        .collect();
    let cpu = solve(&cells, &history, true).unwrap();
    let gpu = solve(&cells, &history, false).unwrap();
    let replay = solve(&cells, &history, false).unwrap();
    for (a, b) in gpu.iter().zip(replay) {
        assert_eq!(a.motion, b.motion);
    }
    let mut max = 0f32;
    for (a, b) in cpu.iter().zip(&gpu) {
        for (x, y) in a.motion.iter().zip(b.motion) {
            max = max.max((x - y).abs());
        }
    }
    println!("max motion difference {max}");
    assert!(max < 1e-5);
}

#[test]
fn fibre_recruits_in_extension_and_keeps_anchors() {
    use ba_cloth_gpu::softbody::Reinforcement;
    use ba_ffi::{BaSoftRawInput, BaStatus, host::ba_host_api};
    let api = unsafe { &*ba_host_api() };
    let rest = [[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1]];
    let tet = [0, 1, 2, 3];
    let pins = [1., 1., 1., 0.];
    let solve = |force_cpu, modulus| {
        let layer = Reinforcement {
            fibres: [[1., 0., 1., modulus], [0.; 4]],
        };
        let input = BaSoftRawInput {
            struct_size: size_of::<BaSoftRawInput>() as u32,
            force_cpu,
            nodes: 4,
            tetrahedra: 1,
            frames: 1,
            collider_points: 0,
            collider_faces: 0,
            rest: rest.as_ptr(),
            initial: std::ptr::null(),
            pins: pins.as_ptr(),
            tets: &tet,
            reinforcement: &layer,
            goals: rest.as_ptr(),
            collider: std::ptr::null(),
            triangles: std::ptr::null(),
            gravity: [20., 0., 0.],
            fps: 24.,
            density: 960.,
            young: 2400.,
            poisson: 0.49,
            damping: 7.,
            friction: 0.,
            thickness: 0.002,
            substeps: 12,
            iterations: 4,
        };
        let mut out = [[0.; 3]; 4];
        assert_eq!(
            unsafe { (api.soft_step_raw)(&input, out.as_mut_ptr()) },
            BaStatus::Ok
        );
        assert_eq!(&out[..3], &rest[..3]);
        out[3]
    };
    let free = solve(1, 0.);
    let restrained = solve(1, 20000.);
    assert!(free[0] > 0. && restrained[0] < free[0]);
    let auto = solve(0, 20000.);
    for (x, y) in auto.into_iter().zip(restrained) {
        assert!((x - y).abs() < 1e-5);
    }
}

#[test]
fn compression_redistributes_volume_across_a_free_boundary() {
    use ba_cloth_gpu::softbody::skin::{Constraint, project};
    let points = [
        [-0.1, -0.1, 0.],
        [0.1, -0.1, 0.],
        [0.1, 0.1, 0.],
        [-0.1, 0.1, 0.],
        [-0.1, -0.1, 0.1],
        [0.1, -0.1, 0.1],
        [0.1, 0.1, 0.1],
        [-0.1, 0.1, 0.1],
    ];
    let faces = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let volume = |p: &[[f32; 3]]| {
        faces
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|j| glam::Vec3::from(p[j as usize]));
                a.dot(b.cross(c)) / 6.
            })
            .sum::<f32>()
    };
    property(r#gen::f64_range(0.064..=0.095), |_cx, height| {
        let height = height as f32;
        let mut binding = [Constraint {
            delta: [0., 0., 0., 1.],
            plane: [0., 0., -1., -height],
            region: 1,
        }; 8];
        for p in &mut binding[..4] {
            p.delta[3] = 0.;
        }
        let x = project(&points, &faces, &binding, &[]).unwrap();
        prop_assert_eq!(&x[..4], &points[..4]);
        prop_assert!(x[4..].iter().all(|v| v[2] <= height + 1e-6));
        prop_assert!(x[5][0] > points[5][0]);
        prop_assert!((volume(&x) / volume(&points) - 1.).abs() < 0.001);
    })
    .property_id("P-LAYER-2")
    .title("Compression moves free flanks without losing volume or moving the bonded face")
    .seed(0x1a7f)
    .runs(64)
    .check();
}

#[test]
fn damped_ringdown_and_minute_at_rest() {
    let c = sample();
    let mut loads = vec![[0., -9.81, 0., 0.]];
    loads.extend(std::iter::repeat_n([0., -9.81, 0., 1. / 120.], 60 * 120));
    let still = solve(&[c], &loads, true).unwrap()[0];
    assert_eq!(still.motion, [0., 0., 0., 1.]);
    assert_eq!(still.velocity, [0., 0., 0., 1.]);
    // Release a small normal extension. Measure frequency and damping by
    // successive peaks, independently of solver internals.
    loads[0][2] = 0.1;
    let trajectory: Vec<_> = (1..=241)
        .map(|i| solve(&[c], &loads[..i], true).unwrap()[0].motion[2])
        .collect();
    let peaks: Vec<_> = trajectory
        .windows(3)
        .enumerate()
        .filter(|(_, w)| w[1] > w[0] && w[1] >= w[2])
        .collect();
    let hz = 120. / (peaks[1].0 - peaks[0].0) as f32;
    let decrement = (peaks[0].1[1] / peaks[1].1[1]).ln();
    let zeta = decrement / decrement.hypot(std::f32::consts::TAU);
    println!("release: {hz:.3} Hz damped, damping ratio {zeta:.3}");
    assert!((2.2..4.5).contains(&hz));
    assert!((zeta - 0.32).abs() < 0.01);
    assert!(trajectory[120].abs() < trajectory[0] * 0.01);
}

#[test]
fn directional_recruitment_and_envelope_stiffening() {
    // Symmetric material is odd in shear. With an additional fibre family
    // only negative y changes; tangent compliance must fall with extension.
    let mut c = sample();
    c.reference = [0.; 4];
    let response = |p: Layer, a: f32| solve(&[p], &[[0., a, 0., 0.]], true).unwrap()[0].motion[1];
    let mut isotropic = c;
    isotropic.envelope[3] = 0.;
    for force in [0.1, 1., 4., 9.81, 20.] {
        assert_eq!(response(isotropic, force), -response(isotropic, -force));
        assert_eq!(response(c, force), response(isotropic, force));
        assert!(response(c, -force) > response(isotropic, -force));
    }
    let compliance =
        |p: Layer, force: f32| (response(p, force + 0.1) - response(p, force - 0.1)) / 0.2;
    assert!(compliance(c, -20.) < compliance(c, -5.));
    assert!(compliance(c, -5.) < compliance(c, 5.));
    assert!(compliance(c, 20.) < compliance(c, 5.));
    let mut no_shell = isotropic;
    no_shell.envelope[2] = 0.;
    assert!(compliance(isotropic, 20.) < compliance(no_shell, 20.));
}

#[test]
fn thick_and_thin_layers_follow_the_same_step() {
    // One smooth 100 ms impulse followed by one second of rest. Each
    // layer is independently sampled from the same history. Compare the
    // time of maximum strain to the input peak, and count resolved waves.
    let hz = 240;
    let mut history = vec![[0.; 4]];
    for tick in 1..=hz * 11 / 10 {
        let a = if tick < hz / 10 {
            6. * (std::f32::consts::PI * tick as f32 * 10. / hz as f32).sin()
        } else {
            0.
        };
        history.push([a, 0., 0., 1. / hz as f32]);
    }
    let trace = |depth| {
        let cell = Layer {
            material: [depth, 750., 920., 0.26],
            envelope: [0., 0., 1.5, 0.],
            reference: [0.; 4],
            ..sample()
        };
        (1..=history.len())
            .map(|i| solve(&[cell], &history[..i], true).unwrap()[0].motion[0])
            .collect::<Vec<_>>()
    };
    let mut prior = 0;
    for depth in [0.012, 0.028, 0.038, 0.056] {
        let signal = trace(depth);
        let (tick, peak) = signal
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.total_cmp(y))
            .unwrap();
        let swings = signal
            .windows(3)
            .filter(|w| w[1] > w[0] && w[1] > w[2] && w[1] > peak * 0.05)
            .count();
        let remaining = signal.last().unwrap().abs();
        println!(
            "depth {depth} m: peak {peak:.6} m, lag {:.4} s, {swings} resolved positive peaks, final {remaining:.6} m",
            (tick as f32 - 12.) / hz as f32
        );
        assert!(tick > hz / 20 && tick > prior);
        assert!((1..=3).contains(&swings));
        assert!(remaining < 0.0005);
        if depth == 0.012 {
            assert!(signal.iter().all(|x| x.abs() < 0.005));
        }
        prior = tick;
    }
}

#[test]
fn local_gravity_reversal_uses_one_unloaded_state() {
    let c = sample();
    let at = |a| solve(&[c], &[a], true).unwrap()[0];
    let upright = at([0., -9.81, 0., 0.]);
    let prone = at([0., 0., 9.81, 0.]);
    let supine = at([0., 0., -9.81, 0.]);
    let side = at([9.81, 0., 0., 0.]);
    let tilt = at([0., -9.81 * 0.5, 9.81 * 3f32.sqrt() * 0.5, 0.]);
    for r in [prone, supine, side, tilt] {
        assert_eq!(r.unload, upright.unload);
        assert!((r.motion[3] * r.motion[3] * r.velocity[3] - 1.).abs() < 1e-5);
        assert!(r.motion[1] > 0.);
    }
    assert_eq!(upright.motion, [0., 0., 0., 1.]);
    assert!(supine.motion[2] < 0. && supine.motion[3] > 1.);
    assert!(prone.motion[2] > 0. && prone.motion[3] < 1.);
    assert!(side.motion[0] > 0. && side.motion[2] == 0.);
    assert!(tilt.motion[1] < prone.motion[1] && tilt.motion[2] < prone.motion[2]);
    let excursion = prone.motion[2] - supine.motion[2];
    println!("normal gravity reversal {excursion:.6} m");
    assert!((0.040..0.128).contains(&excursion));
}

#[test]
fn opposed_contacts_and_capsule_are_stationary() {
    use ba_cloth_gpu::softbody::skin::{Capsule, Constraint, project};
    // Opposed surfaces start 36 mm across their common contact plane.
    let source = [
        [-0.018, 0., 0.],
        [0.018, 0., 0.],
        [0., 0.1, 0.],
        [0., 0.08, 0.],
    ];
    let mut c = [Constraint {
        delta: [0., 0., 0., 1.],
        plane: [0.; 4],
        region: 1,
    }; 4];
    c[0].plane = [1., 0., 0., 0.];
    c[1].plane = [-1., 0., 0., 0.];
    c[1].region = 2;
    c[2].region = 3;
    c[3].delta[3] = 0.;
    let cap = Capsule {
        a: [-0.1, 0.08, 0.],
        b: [0.1, 0.08, 0.],
        radius: 0.032,
        region: 3,
    };
    let x = project(&source, &[], &c, &[cap]).unwrap();
    assert!(x[0][0] >= x[1][0]);
    assert!((x[2][1] - 0.112).abs() < 1e-6);
    assert_eq!(x[3], source[3]);
    assert_eq!(project(&x, &[], &c, &[cap]).unwrap(), x);
}
#[test]
fn edge_cases_shear_pole_empty_skin_and_batched_step() {
    use ba_cloth_gpu::softbody::Reinforcement;
    use ba_ffi::{BaSoftRawInput, BaStatus, host::ba_host_api};

    // Tangential strain x == -1 is physically valid and must not divide by zero
    // in WGSL (where 1 + x == 0), nor overflow when support[3] == f32::MAX.
    let mut c = sample();
    c.envelope = [0., 0., 0., 0.];
    c.reference = [0.; 4];
    let g = c.material[1] / (c.material[2] * c.material[0] * c.material[0]);
    let unit_neg_shear = -g * c.material[0];
    let loads = [
        [unit_neg_shear, unit_neg_shear, 0., 0.],
        [unit_neg_shear * 1.5, -unit_neg_shear, -50., 1. / 120.],
    ];
    let cpu = solve(&[c], &loads, true).unwrap()[0];
    assert!(cpu.motion.iter().all(|v| v.is_finite()));
    if ba_fluid_gpu::gpu_context::gpu_available() {
        let gpu = solve(&[c], &loads, false).unwrap()[0];
        for (a, b) in cpu.motion.iter().zip(gpu.motion) {
            assert!((a - b).abs() < 1e-5, "cpu={a} gpu={b}");
        }
    }

    // Extreme effective depth causing g = mu / (rho * h^2) overflow or underflow
    // must be rejected cleanly instead of producing NaN or looping.
    for bad_h in [1e-25f32, 1e25f32] {
        let mut bad = sample();
        bad.material[0] = bad_h;
        assert!(solve(&[bad], &[[0.; 4]], true).is_err());
    }

    // Empty skin call with null pointers succeeds when there are no faces.
    let api = unsafe { &*ba_host_api() };
    assert_eq!(
        unsafe {
            (api.soft_skin_raw)(
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        },
        BaStatus::Ok
    );

    // Multi-frame ba_soft_step_raw crossing the 16-frame GPU capture window.
    let rest = [[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1]];
    let tet = [0, 1, 2, 3];
    let pins = [1., 1., 1., 0.];
    let frames = 20usize;
    let goals: Vec<[f32; 3]> = (0..frames).flat_map(|_| rest).collect();
    let layer = Reinforcement {
        fibres: [[1., 0., 1., 15000.], [0., 1., 1., 10000.]],
    };
    let run = |force_cpu| {
        let input = BaSoftRawInput {
            struct_size: size_of::<BaSoftRawInput>() as u32,
            force_cpu,
            nodes: 4,
            tetrahedra: 1,
            frames,
            collider_points: 0,
            collider_faces: 0,
            rest: rest.as_ptr(),
            initial: std::ptr::null(),
            pins: pins.as_ptr(),
            tets: &tet,
            reinforcement: &layer,
            goals: goals.as_ptr(),
            collider: std::ptr::null(),
            triangles: std::ptr::null(),
            gravity: [5., -3., -9.81],
            fps: 24.,
            density: 960.,
            young: 2400.,
            poisson: 0.49,
            damping: 7.,
            friction: 0.,
            thickness: 0.002,
            substeps: 12,
            iterations: 4,
        };
        let mut out = [[0.; 3]; 4];
        assert_eq!(
            unsafe { (api.soft_step_raw)(&input, out.as_mut_ptr()) },
            BaStatus::Ok
        );
        assert_eq!(&out[..3], &rest[..3]);
        out[3]
    };
    let cpu_tip = run(1);
    let auto_tip = run(0);
    for (a, b) in cpu_tip.into_iter().zip(auto_tip) {
        assert!((a - b).abs() < 1e-4, "cpu={a} auto={b}");
    }
}
