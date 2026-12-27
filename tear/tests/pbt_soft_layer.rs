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
