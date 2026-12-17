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
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(180_000))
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
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(180_000))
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

#[path = "../../crates/ba-cloth-gpu/tests/temporal_fixture/mod.rs"]
mod temporal_fixture;

#[test]
fn fitted_cloth_temporal_stability() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _context = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(0.0001..=0.0003), |_cx, breath| {
        for relax in [false, true] {
            for amplitude in [0., breath as f32] {
                let run = || temporal_fixture::sleeve(relax, amplitude, false);
                let frames = run();
                let (rms, flip) = temporal_fixture::jitter(&frames);
                prop_assert!(rms < 0.0005, "RMS acceleration {rms} m/frame²");
                prop_assert!(flip < 0.25, "reversal fraction {flip}");
                prop_assert_eq!(frames, run());
            }
        }
    })
    .runs(3)
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(180_000))
    .property_id("P-CLOTH-GPU-4")
    .title("Fitted sleeves stay outside a breathing body without a two-frame limit cycle")
    .seed(0x5a82_00bc)
    .check();
}

#[test]
fn free_hem_responds_to_wind() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _context = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(3.0..=7.0), |_cx, speed| {
        for speed in [3., speed] {
            let rest = [[0., 0., 0.], [0., 0., 0.2], [0., 0.2, 0.], [0., 0.2, 0.2]];
            for relax_pins in [false, true] {
                let cloth = Topology::new(
                    &rest,
                    &[[0, 2, 1], [1, 2, 3]],
                    &[],
                    &[1., 1., 0., 0.],
                    PRESETS[0],
                )
                .unwrap();
                let s = Settings {
                    relax_pins,
                    wind: [speed as f32, 0., 0.],
                    gravity: [0.; 3],
                    ..Default::default()
                };
                let mut solver = Solver::new(cloth, s, &[], &[]).unwrap();
                let mut peak = 0f32;
                for _ in 0..6 {
                    let p = solver.advance(&rest, &[]).unwrap();
                    peak = peak.max(p[2][0] - p[0][0]);
                }
                prop_assert!((0.05..0.215).contains(&peak), "hem travel {peak}");
            }
        }
    })
    .runs(4)
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(180_000))
    .property_id("P-CLOTH-GPU-5")
    .title("Normal wind moves a free hem without stretching it past its reach")
    .seed(0x3e08_646c)
    .check();
}

// A closed, densely tessellated slab. The first recovery sweep used to
// insert both skins into a single chain of >8192 entries. The sparse
// version isolates the other failure: a seam straddling the medial plane
// gets pulled apart by opposing normals even with stationary targets.
fn fitted_layers(n: u32, start: i32, substeps: u32, offset: f32) -> Vec<Vec<[f32; 3]>> {
    use glam::Vec3;
    let mut body = Vec::new();
    let mut faces = Vec::new();
    let side = n + 1;
    let top = side * side;
    for z in [-0.001, 0.001] {
        for y in 0..=n {
            for x in 0..=n {
                let pos = |v: u32| 0.12 * v as f32 / n as f32 - 0.036;
                body.push([pos(x), pos(y), z]);
            }
        }
    }
    for y in 0..n {
        for x in 0..n {
            let a = y * side + x;
            let b = a + 1;
            let c = a + side;
            let d = c + 1;
            for [i, j, k] in [[a, b, c], [b, d, c]] {
                faces.extend([[i, k, j], [i + top, j + top, k + top]]);
            }
            for (boundary, i, j) in [
                (x == 0, c, a),
                (y == 0, a, b),
                (x + 1 == n, b, d),
                (y + 1 == n, d, c),
            ] {
                if boundary {
                    faces.extend([[i, j, j + top], [i, j + top, i + top]]);
                }
            }
        }
    }
    let settings = Settings {
        fps: if start == -16 { 192. } else { 24. },
        substeps,
        iterations: 2,
        relax_pins: true,
        gravity: [0.; 3],
        thickness: 0.004,
        self_distance: 0.001,
        ..Default::default()
    };
    let patch = [
        [0, 1, 4],
        [0, 4, 3],
        [1, 2, 4],
        [2, 5, 4],
        [3, 4, 6],
        [4, 7, 6],
        [4, 5, 8],
        [4, 8, 7],
    ];
    let inner: [[f32; 3]; 9] = std::array::from_fn(|i| {
        [
            0.02 + 0.002 * (i % 3) as f32,
            0.02 + 0.002 * (i / 3) as f32,
            if i == 0 { -offset } else { offset },
        ]
    });
    let outer = inner.map(|[x, y, _]| [x, y, 0.008]);
    let mesh = |rest: &[[f32; 3]]| {
        Topology::new(
            rest,
            &patch,
            &[],
            &[1., 1., 1., 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            PRESETS[1],
        )
        .unwrap()
    };
    let mut first = Solver::new(mesh(&inner), settings, &body, &faces).unwrap();
    let count = body.len();
    faces.extend(patch.map(|face| face.map(|i| i + count as u32)));
    body.extend(inner);
    let mut second = Solver::new(mesh(&outer), settings, &body, &faces).unwrap();
    let mut samples = Vec::new();
    for frame in start + 1..=8 {
        let x = (frame - start) as f32 * 0.0001;
        let shift = |[a, b, c]: [f32; 3]| [a + x, b, c];
        let mut wall: Vec<_> = body[..count].iter().copied().map(shift).collect();
        // The first solve starts astride the slab's medial plane. Bring
        // the seam targets up to the supported height by frame zero;
        // measure chatter on the subsequent constant-speed take.
        let lift = 0.005 * (1. - frame.min(0) as f32 / (start + 1) as f32);
        let targets = inner.map(|[a, b, c]| [a + x, b, c + lift]);
        let a = first.advance(&targets, &wall).unwrap();
        wall.extend_from_slice(&a);
        let b = second.advance(&outer.map(shift), &wall).unwrap();
        for (rest, actual) in [(&inner, &a), (&outer, &b)] {
            for [i, j] in patch
                .into_iter()
                .flat_map(|[a, b, c]| [[a, b], [b, c], [c, a]])
            {
                let (i, j) = (i as usize, j as usize);
                let length = |p: &[[f32; 3]]| Vec3::from(p[i]).distance(Vec3::from(p[j]));
                assert!(
                    length(actual) < 1.1 * length(rest),
                    "frame {frame}: {actual:?}"
                );
            }
        }
        if frame > 0 {
            assert!(a.iter().all(|p| p[2] > 0.001), "inside slab: {a:?}");
            samples.push([a, b].concat());
        }
    }
    samples
}

#[test]
fn dense_yielding_preroll() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _context = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(0.0001..=0.0003), |_cx, offset| {
        for (n, start, steps) in [(4, -9, 14), (96, -16, 20)] {
            let run = || fitted_layers(n, start, steps, offset as f32);
            let frames = run();
            let (rms, flip) = temporal_fixture::jitter(&frames);
            prop_assert!(rms < 0.00025 && flip < 0.20, "n={n} rms={rms}, flip={flip}");
            prop_assert_eq!(frames, run());
        }
    })
    .runs(2)
    .slow_case_ms(Some(120_000))
    .total_generation_timeout_ms(Some(300_000))
    .property_id("P-CLOTH-GPU-6")
    .title("Dense moving layers survive negative preroll without seam explosion or chatter")
    .seed(0xac60_0514)
    .check();
}
