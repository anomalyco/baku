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
