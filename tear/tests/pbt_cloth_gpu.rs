//! Per-sample pin invariance and bounded mechanical motion on an accelerating
//! support. Uses a fixed seed and the actual compute shader.
use ba_cloth_gpu::{PRESETS, Settings, Solver, Topology};
use tear_pbt::prelude::*;

#[test]
fn cloth_moving_support() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _context = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(-0.015..=0.015), |_cx, dx| {
        let rest = [
            [0., 0., 0.04],
            [0.1, 0., 0.04],
            [0., 0.1, 0.04],
            [0.1, 0.1, 0.04],
        ];
        let topology = Topology::new(
            &rest,
            &[[0, 1, 2], [1, 3, 2]],
            &[],
            &[1., 1., 0., 0.],
            PRESETS[2],
        )
        .unwrap();
        let floor = [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
        let mut solver = Solver::new(topology, Settings::default(), &floor, &[[0, 1, 2]]).unwrap();
        let mut targets = rest;
        for k in 1..=6 {
            for i in 0..2 {
                targets[i][0] = rest[i][0] + dx as f32 * k as f32;
            }
            let frame = solver.advance(&targets, &floor).unwrap();
            for i in 0..2 {
                prop_assert_eq!(frame[i], targets[i]);
                let tip = frame[i + 2];
                prop_assert!(tip[2] >= 0.00299);
                let squared = (0..3)
                    .map(|axis| (tip[axis] - targets[i][axis]).powi(2))
                    .sum::<f32>();
                prop_assert!(squared < 0.017);
            }
        }
    })
    .property_id("P-CLOTH-GPU-1")
    .title("Moving pins are exact and the hem stays above the floor and within reach")
    .seed(0x1270_2B31)
    .check();
}

#[test]
fn cloth_layer_separation_and_determinism() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _context = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(0.0001..=0.0049), |_cx, gap| {
        let z = gap as f32;
        let rest = [
            [0., 0., 0.],
            [0.1, 0., 0.],
            [0., 0.1, 0.],
            [0., 0., z],
            [0.1, 0., z],
            [0., 0.1, z],
        ];
        let run = || {
            let topology =
                Topology::new(&rest, &[[0, 1, 2], [3, 4, 5]], &[], &[0.; 6], PRESETS[3]).unwrap();
            let mut solver = Solver::new(
                topology,
                Settings {
                    gravity: [0.; 3],
                    self_distance: 0.005,
                    ..Default::default()
                },
                &[],
                &[],
            )
            .unwrap();
            solver.advance(&rest, &[]).unwrap()
        };
        let samples = run();
        let replay = run();
        prop_assert_eq!(samples.as_slice(), replay.as_slice());
        for i in 0..3 {
            let separation = samples[i + 3][2] - samples[i][2];
            prop_assert!((0.00499..0.08).contains(&separation));
        }
    })
    .property_id("P-CLOTH-GPU-2")
    .title("Above and below a fold, non-neighbor vertices separate deterministically")
    .seed(0x7A31_FDD0)
    .check();
}

#[test]
fn cloth_budget_fails_closed() {
    property(r#gen::f64_range(0.1..=10.), |_cx, size| {
        let l = size as f32;
        let t = Topology::new(
            &[[0.; 3], [l, 0., 0.], [0., l, 0.]],
            &[[0, 1, 2]],
            &[],
            &[0.; 3],
            PRESETS[1],
        )
        .unwrap();
        let settings = Settings {
            budget_mb: 0,
            ..Default::default()
        };
        prop_assert!(
            Solver::new(t, settings, &[], &[])
                .err()
                .unwrap()
                .contains("budget")
        );
    })
    .property_id("P-CLOTH-GPU-3")
    .title("No cloth geometry bypasses a zero GPU buffer budget")
    .seed(0x1B29_12AE)
    .check();
}
