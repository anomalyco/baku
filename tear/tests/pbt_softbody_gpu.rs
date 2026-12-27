//! Signed volume, animated targets and contact on the production WGSL path.
use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, PRESETS, SoftSolver},
};
use glam::Vec3;
use tear_pbt::prelude::*;

fn determinant(p: &[Point], tet: [u32; 4]) -> f32 {
    let [a, b, c, d] = tet.map(|i| Vec3::from(p[i as usize]));
    (b - a).cross(c - a).dot(d - a)
}
const TET: [u32; 4] = [0, 1, 2, 3];
const REST: [Point; 4] = [[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.], [0., 0., 0.1]];

#[test]
fn signed_recovery_and_goal_motion() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _device = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(-1.0..=0.0), |_cx, j| {
        let mut pose = REST;
        pose[3][2] *= j as f32;
        let mut solver = SoftSolver::from_pose(
            Cage::explicit(REST.to_vec(), vec![TET]),
            &pose,
            &REST,
            &[1., 1., 1., 0.],
            PRESETS[3],
            Settings {
                iterations: 2,
                gravity: [0.; 3],
                ..Default::default()
            },
            &[],
            &[],
        )
        .unwrap();
        for i in 0..6 {
            let targets = REST.map(|[x, y, z]| [x + 0.001 * i as f32, y, z]);
            let p = solver.advance(&targets, &[]).unwrap();
            prop_assert_eq!(&p[..3], &targets[..3]);
            let ratio = determinant(&p, TET) / determinant(&REST, TET);
            prop_assert!(ratio > 0.);
            if i == 5 {
                prop_assert!((ratio - 1.).abs() < 0.03);
            }
        }
    })
    .property_id("P-SOFTBODY-1")
    .title("Negative signed volumes recover while three moving pins track exactly")
    .seed(0xb0d1)
    .slow_case_ms(Some(60000))
    .total_generation_timeout_ms(Some(180_000))
    .runs(24)
    .check();
}

#[test]
fn platen_compression() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _device = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    let nodes = [
        [0., 0., 0.],
        [0.1, 0., 0.],
        [0.1, 0.1, 0.],
        [0., 0.1, 0.],
        [0., 0., 0.1],
        [0.1, 0., 0.1],
        [0.1, 0.1, 0.1],
        [0., 0.1, 0.1],
    ];
    let faces = [
        [0, 1, 2],
        [0, 2, 3],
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
    let c = Cage::generate(&nodes, &faces, 2).unwrap();
    let rest = c.volume();
    property(r#gen::f64_range(0.02..=0.04), |_cx, depth| {
        let ceiling = |i| 0.103 - depth as f32 * i as f32 / 16.;
        let body = |z| {
            [
                [-1., -1., -0.003],
                [2., -1., -0.003],
                [-1., 2., -0.003],
                [-1., -1., z],
                [-1., 2., z],
                [2., -1., z],
            ]
        };
        let run = || {
            let mut solver = SoftSolver::new(
                Cage::explicit(c.nodes.clone(), c.tets.clone()),
                &c.nodes,
                &vec![0.; c.nodes.len()],
                PRESETS[1],
                Settings {
                    iterations: 6,
                    ..Default::default()
                },
                &body(ceiling(0)),
                &[[0, 1, 2], [3, 4, 5]],
            )
            .unwrap();
            for i in 1..=16 {
                solver.enqueue(&c.nodes, &body(ceiling(i))).unwrap();
            }
            solver.drain().unwrap()
        };
        let samples = run();
        prop_assert!(samples == run());
        for (frame, p) in samples.iter().enumerate() {
            prop_assert!(
                p.iter()
                    .all(|v| v[2] >= -0.00001 && v[2] <= ceiling(frame + 1) - 0.00299)
            );
            let mut volume = 0.;
            for &tet in &c.tets {
                let dv = determinant(p, tet) / 6.;
                prop_assert!(dv > 0.);
                volume += dv;
            }
            prop_assert!((volume / rest - 1.).abs() < 0.03);
        }
    })
    .property_id("P-SOFTBODY-2")
    .title("Muscle compressed 20–40%: positive tets, <3% volume loss, exact replay and contact")
    .seed(0xb0d2)
    // Each trial includes two cold solver builds and 32 real GPU frames.
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(360_000))
    .runs(12)
    .check();
}

#[test]
fn buffer_budget() {
    property(r#gen::f64_range(0.001..=100.), |_cx, scale| {
        let nodes = REST.map(|p| p.map(|x| x * scale as f32));
        let s = Settings {
            budget_mb: 0,
            ..Default::default()
        };
        let err = SoftSolver::new(
            Cage::explicit(nodes.to_vec(), vec![TET]),
            &nodes,
            &[0.; 4],
            PRESETS[2],
            s,
            &[],
            &[],
        )
        .err()
        .unwrap();
        prop_assert!(err.contains("budget"));
    })
    .property_id("P-SOFTBODY-3")
    .title("Zero GPU budget rejects even the smallest valid cage")
    .seed(0xb0d3)
    .check();
}

#[test]
fn keyed_playback_after_reopen() {
    use ba_core::dom::{Kind, NativeEngine};
    use ba_ffi::{
        BaStatus, ba_mesh_add_shape_key, ba_mesh_key_shape_key, ba_scene_add_mesh,
        with_engine_scene,
    };

    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    property(r#gen::f64_range(0.04..=0.25), |_cx, side| {
        let (before, after) = {
            let mut engine = NativeEngine::new().unwrap();
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("body.blend");
            engine.file_reset(64, 64, 1, 24).unwrap();
            // Use the native solver and key API directly. script.run was removed.
            let points = REST.map(|p| p.map(|x| x * side as f32 / 0.1));
            let faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
            let cage = Cage::generate(&points, &faces, 2).unwrap();
            let mut solver = SoftSolver::new(
                cage,
                &points,
                &[0.; 4],
                PRESETS[1],
                Settings {
                    iterations: 2,
                    ..Default::default()
                },
                &[],
                &[],
            )
            .unwrap();
            assert_ne!(solver.adapter(), "cpu");
            let samples: Vec<_> = (1..=6)
                .map(|_| solver.advance(&points, &[]).unwrap())
                .collect();
            with_engine_scene(&mut engine, |scene| {
                let mut id = 0;
                assert_eq!(
                    unsafe {
                        ba_scene_add_mesh(
                            scene,
                            c"Tet".as_ptr(),
                            points.as_ptr().cast(),
                            4,
                            faces.as_ptr().cast(),
                            4,
                            &mut id,
                        )
                    },
                    BaStatus::Ok
                );
                for (index, sample) in samples.iter().enumerate() {
                    let frame = index as u32 + 1;
                    let mut key = 0;
                    let name = std::ffi::CString::new(format!("Frame {frame}")).unwrap();
                    assert_eq!(
                        unsafe {
                            ba_mesh_add_shape_key(
                                scene,
                                id,
                                name.as_ptr(),
                                sample.as_ptr().cast(),
                                sample.len(),
                                &mut key,
                            )
                        },
                        BaStatus::Ok
                    );
                    for (f, v) in [(frame - 1, 0.), (frame, 1.), (frame + 1, 0.)] {
                        assert_eq!(ba_mesh_key_shape_key(scene, id, key, f, v), BaStatus::Ok);
                    }
                }
            });
            let probe = |engine: &mut NativeEngine| {
                let obj = engine.find(Kind::Object, "Tet").unwrap();
                [6, 1, 4, 2, 5, 3].map(|f| {
                    engine.frame_set(f).unwrap();
                    let positions = engine.require_polygon_mesh(obj).unwrap().positions;
                    for (x, y) in positions.iter().zip(&samples[f as usize - 1]) {
                        assert!(Vec3::from(*x).distance(Vec3::from(*y)) < 1e-5);
                    }
                    positions
                })
            };
            let before = probe(&mut engine);
            engine.file_save(&path, false, false).unwrap();
            engine.file_reset(64, 64, 1, 24).unwrap();
            engine.file_open(&path).unwrap();
            (before, probe(&mut engine))
        };
        prop_assert!(before[0] != before[1]);
        prop_assert_eq!(before, after);
    })
    .property_id("P-SOFTBODY-4")
    .title("Keyed GPU samples survive a file reset and nonsequential playback")
    .seed(0xb0d4)
    .runs(5)
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(180_000))
    .check();
}

fn cube_cage() -> (Vec<Point>, Vec<ba_cloth_gpu::Face>) {
    let nodes = [
        [0., 0., 0.],
        [0.1, 0., 0.],
        [0.1, 0.1, 0.],
        [0., 0.1, 0.],
        [0., 0., 0.1],
        [0.1, 0., 0.1],
        [0.1, 0.1, 0.1],
        [0., 0.1, 0.1],
    ];
    let faces = [
        [0, 1, 2],
        [0, 2, 3],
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
    (nodes.to_vec(), faces.to_vec())
}

fn platen_body(ceiling: f32) -> Vec<Point> {
    vec![
        [-1.0, -1.0, -0.003],
        [2.0, -1.0, -0.003],
        [-1.0, 2.0, -0.003],
        [-1.0, -1.0, ceiling],
        [-1.0, 2.0, ceiling],
        [2.0, -1.0, ceiling],
    ]
}

#[test]
fn high_speed_impact_keeps_positive_tets_and_volume() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _device = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    let (nodes, faces) = cube_cage();
    let cage = Cage::generate(&nodes, &faces, 1).unwrap();
    let rest_volume = cage.volume();
    let mut pins = vec![0.0f32; cage.nodes.len()];
    for (i, p) in cage.nodes.iter().enumerate() {
        if p[2] < 1e-6 {
            pins[i] = 1.0;
        }
    }
    let collider_faces = [[0, 1, 2], [3, 4, 5]];
    property(r#gen::f64_range(1.0..=6.0), |_cx, speed_f64| {
        for speed in [6.0f32, speed_f64 as f32] {
            let mut solver = SoftSolver::new(
                Cage::explicit(cage.nodes.clone(), cage.tets.clone()),
                &cage.nodes,
                &pins,
                PRESETS[1],
                Settings {
                    fps: 240.0,
                    substeps: 16,
                    iterations: 6,
                    gravity: [0.; 3],
                    ..Default::default()
                },
                &platen_body(0.102),
                &collider_faces,
            )
            .unwrap();
            // One frame of travel at exactly the requested speed into the top
            // face, followed by a held 2-23% compression while the cage settles.
            let held = 0.102 - speed / 240.0;
            for frame in 1..=12 {
                let last = solver.advance(&cage.nodes, &platen_body(held)).unwrap();
                for (i, p) in last.iter().enumerate() {
                    assert!(
                        p.iter().all(|v| v.is_finite()),
                        "speed {speed} frame {frame} node {i}: {p:?}"
                    );
                }
                for (i, p) in last.iter().enumerate() {
                    if pins[i] == 1.0 {
                        assert_eq!(*p, cage.nodes[i], "speed {speed} frame {frame} pin {i}");
                    } else {
                        assert!(
                            p[2] >= -0.004 && p[2] <= 0.16,
                            "speed {speed} frame {frame} node {i} escaped: {p:?}"
                        );
                    }
                }
                let mut volume = 0.0f64;
                for &tet in &cage.tets {
                    let dv = determinant(&last, tet) / 6.0;
                    assert!(
                        dv > 0.0,
                        "speed {speed} frame {frame} tet {tet:?} inverted: {dv}"
                    );
                    volume += f64::from(dv);
                }
                let rel = (volume / f64::from(rest_volume) - 1.0) as f32;
                assert!(
                    rel.abs() < 0.15,
                    "speed {speed} frame {frame} volume drift {rel}"
                );
            }
        }
    })
    .runs(2)
    .slow_case_ms(Some(90_000))
    .total_generation_timeout_ms(Some(180_000))
    .property_id("P-SOFTBODY-5")
    .title("High-speed platen impact keeps positive tetrahedra and near-rest volume")
    .seed(0xb0d5)
    .check();
}

#[test]
fn extreme_material_and_damping_boundaries() {
    use ba_cloth_gpu::softbody::Material;

    let base = PRESETS[3];
    for bad in [
        Material {
            poisson_ratio: 0.5,
            ..base
        },
        Material {
            poisson_ratio: -0.01,
            ..base
        },
        Material {
            youngs_modulus: 0.0,
            ..base
        },
        Material {
            youngs_modulus: 1e11,
            ..base
        },
        Material {
            density: 0.0,
            ..base
        },
        Material {
            damping: -0.1,
            ..base
        },
        Material {
            friction: 10.1,
            ..base
        },
        Material {
            youngs_modulus: f32::NAN,
            ..base
        },
    ] {
        assert!(bad.lame().is_err(), "invalid material accepted: {bad:?}");
    }
    let zero_poisson = Material {
        poisson_ratio: 0.0,
        youngs_modulus: 1e10,
        density: 0.001,
        damping: 1e4,
        friction: 10.0,
        ..base
    };
    let (lambda, mu) = zero_poisson.lame().unwrap();
    assert!(lambda.is_finite() && mu.is_finite());
    assert_eq!(lambda, 0.0);
    assert!(mu > 0.0);

    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _device = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(
        (r#gen::f64_range(7.0..=10.0), r#gen::f64_range(0.0..=5000.0)),
        |_cx, (log_young, damping_f64)| {
            let mut material = PRESETS[3];
            material.youngs_modulus = 10.0f32.powf(log_young as f32);
            material.poisson_ratio = 0.45;
            material.damping = damping_f64 as f32;
            let mut pose = REST.to_vec();
            pose[3][2] *= 0.8;
            let rest_det = determinant(&REST, TET);
            let mut solver = SoftSolver::from_pose(
                Cage::explicit(REST.to_vec(), vec![TET]),
                &pose,
                &REST,
                &[1., 1., 1., 0.],
                material,
                Settings {
                    iterations: 6,
                    gravity: [0.; 3],
                    ..Default::default()
                },
                &[],
                &[],
            )
            .unwrap();
            for _ in 0..8 {
                pose = solver.advance(&REST, &[]).unwrap();
                prop_assert!(pose.iter().flatten().all(|v| v.is_finite()));
                prop_assert_eq!(&pose[..3], &REST[..3]);
                let ratio = determinant(&pose, TET) / rest_det;
                prop_assert!(
                    ratio > 0.0 && ratio.is_finite(),
                    "extreme material inverted or diverged: ratio {ratio}, youngs {}, damping {}",
                    material.youngs_modulus,
                    material.damping
                );
            }
            let final_ratio = determinant(&pose, TET) / rest_det;
            prop_assert!(
                final_ratio > 0.5 && final_ratio < 1.5,
                "extreme material did not recover: ratio {final_ratio}, youngs {}, damping {}",
                material.youngs_modulus,
                material.damping
            );
        },
    )
    .runs(6)
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(180_000))
    .property_id("P-SOFTBODY-6")
    .title("Extreme valid Young modulus and damping boundaries stay finite and non-inverted")
    .seed(0xb0d6)
    .check();

    // Settings and cage boundaries fail closed with clean errors.
    let bad_settings = [
        Settings {
            substeps: 7,
            ..Default::default()
        },
        Settings {
            substeps: 21,
            ..Default::default()
        },
        Settings {
            iterations: 0,
            ..Default::default()
        },
        Settings {
            iterations: 9,
            ..Default::default()
        },
        Settings {
            fps: 0.5,
            ..Default::default()
        },
        Settings {
            thickness: 0.0,
            ..Default::default()
        },
        Settings {
            speed_limit: 0.0,
            ..Default::default()
        },
        Settings {
            wind: [f32::NAN, 0.0, 0.0],
            ..Default::default()
        },
    ];
    for settings in bad_settings {
        let err = SoftSolver::new(
            Cage::explicit(REST.to_vec(), vec![TET]),
            &REST,
            &[0.; 4],
            PRESETS[2],
            settings,
            &[],
            &[],
        )
        .err()
        .unwrap();
        assert!(
            err.contains("XPBD settings") || err.contains("soft-body"),
            "unexpected settings error: {err}"
        );
    }
    let mut degenerate_cage = Cage::explicit(REST.to_vec(), vec![TET]);
    degenerate_cage.nodes[3] = degenerate_cage.nodes[0];
    let err = SoftSolver::new(
        degenerate_cage,
        &REST,
        &[0.; 4],
        PRESETS[2],
        Settings::default(),
        &[],
        &[],
    )
    .err()
    .unwrap();
    assert!(err.contains("degenerate"), "{err}");
}

#[test]
fn layer_typed_errors_and_cpu_auto_parity() {
    use ba_cloth_gpu::softbody::layer::{Layer, LayerError, solve_checked};

    let cell = Layer {
        material: [0.02, 2.5e5, 900.0, 4.0],
        envelope: [0.3, 0.6, 1.2, 3.0],
        reference: [0.0, -9.81, 0.0, 0.0],
        support: [0.0, 0.0, 0.0, f32::MAX],
    };
    let mut loads = Vec::new();
    for i in 0..32 {
        loads.push([
            (i as f32 * 0.2).sin(),
            -9.81 + (i as f32 * 0.15).cos(),
            0.3,
            if i == 0 { 0.0 } else { 1.0 / 240.0 },
        ]);
    }
    let cpu = solve_checked(&[cell], &loads, true).expect("cpu solve");
    let auto = solve_checked(&[cell], &loads, false).expect("auto solve or fallback");
    assert_eq!(cpu.len(), auto.len());
    for (a, b) in cpu.iter().zip(&auto) {
        for k in 0..4 {
            assert!(
                (a.motion[k] - b.motion[k]).abs() < 1e-4,
                "cpu/auto motion mismatch index {k}: {} vs {}",
                a.motion[k],
                b.motion[k]
            );
            assert!((a.velocity[k] - b.velocity[k]).abs() < 1e-3);
        }
        assert!(a.unload[3].is_finite() && b.unload[3].is_finite());
    }
    for (bad_cells, bad_loads) in [
        (Vec::new(), vec![[0.0; 4]]),
        (vec![cell], Vec::new()),
        (
            vec![cell, cell],
            vec![[0.0; 4], [0.0, 0.0, 0.0, 0.01], [0.0; 4]],
        ),
        (
            vec![Layer {
                material: [0.02, -1.0, 900.0, 4.0],
                ..cell
            }],
            vec![[0.0; 4]],
        ),
        (
            vec![Layer {
                envelope: [f32::NAN, 0.0, 0.0, 0.0],
                ..cell
            }],
            vec![[0.0; 4]],
        ),
        (vec![cell], vec![[0.0, -9.81, 0.0, 0.01]]),
    ] {
        let err = solve_checked(&bad_cells, &bad_loads, false).unwrap_err();
        assert!(
            matches!(err, LayerError::InvalidInput(_)),
            "expected typed invalid-input error, got {err:?}"
        );
    }
    // Damping boundary: zero and extreme finite damping both remain stable.
    for zeta in [0.0f32, 1e5] {
        let extreme = Layer {
            material: [cell.material[0], cell.material[1], cell.material[2], zeta],
            ..cell
        };
        let out = solve_checked(&[extreme], &loads, true).expect("bounded damping");
        assert!(out[0].velocity.iter().all(|v| v.is_finite()));
        assert!(out[0].motion.iter().all(|v| v.is_finite()));
    }
}
