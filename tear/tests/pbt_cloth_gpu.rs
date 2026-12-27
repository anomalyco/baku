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

#[test]
fn cloth_fast_collider_and_degenerate_triangles() {
    // Zero-area cloth triangles are rejected before any solver allocation.
    let degenerate = [
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
    ];
    for rest in degenerate {
        let err = Topology::new(&rest, &[[0, 1, 2]], &[], &[0.0; 3], PRESETS[0])
            .err()
            .unwrap();
        assert!(err.contains("degenerate"), "{err}");
    }
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let _context = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(1.0..=6.0), |_cx, speed_f64| {
        let speed = speed_f64 as f32;
        let rest = [
            [0.0, 0.0, 0.04],
            [0.1, 0.0, 0.04],
            [0.0, 0.1, 0.04],
            [0.1, 0.1, 0.04],
        ];
        let topology = Topology::new(
            &rest,
            &[[0, 1, 2], [1, 3, 2]],
            &[],
            &[1.0, 1.0, 0.0, 0.0],
            PRESETS[2],
        )
        .unwrap();
        let body_at = |z: f32| {
            [
                [-1.0, -1.0, z],
                [1.0, -1.0, z],
                [0.0, 1.0, z],
                [-1.0, -1.0, z],
            ]
        };
        // The second collider triangle repeats its first vertex, so it has zero area.
        let faces = [[0, 1, 2], [0, 1, 3]];
        let settings = Settings {
            substeps: 20,
            damping: 1.0,
            ..Default::default()
        };
        let mut solver = Solver::new(topology, settings, &body_at(0.0), &faces).unwrap();
        for frame in 1..=12 {
            let z = (speed / 24.0 * frame as f32).min(0.035);
            let out = solver.advance(&rest, &body_at(z)).unwrap();
            for i in 0..2 {
                prop_assert_eq!(out[i], rest[i]);
            }
            for (i, p) in out.iter().enumerate() {
                prop_assert!(p.iter().all(|v| v.is_finite()), "frame {frame} v{i}: {p:?}");
                prop_assert!(
                    p[2] >= z + 0.00299,
                    "frame {frame} v{i} through collider: {p:?} floor {z}"
                );
            }
            for i in 0..2 {
                let anchor = out[i];
                let tip = out[i + 2];
                let reach = (0..3)
                    .map(|axis| (tip[axis] - anchor[axis]).powi(2))
                    .sum::<f32>();
                prop_assert!(reach < 0.03, "frame {frame} hem escaped: {out:?}");
            }
            for edge in [[0, 1], [0, 2], [1, 3], [2, 3]] {
                let rest_len =
                    glam::Vec3::from(rest[edge[0]]).distance(glam::Vec3::from(rest[edge[1]]));
                let now = glam::Vec3::from(out[edge[0]]).distance(glam::Vec3::from(out[edge[1]]));
                prop_assert!(
                    (now / rest_len - 1.0).abs() < 0.35,
                    "frame {frame} edge {edge:?} strain {}",
                    now / rest_len - 1.0
                );
            }
        }
    })
    .runs(4)
    .slow_case_ms(Some(60_000))
    .total_generation_timeout_ms(Some(180_000))
    .property_id("P-CLOTH-GPU-16")
    .title("Fast collider and zero-area collider triangles keep pins exact and cloth bounded")
    .seed(0x7001_0016)
    .check();
}

// --- Real `garment::Simulation` P0/P1 properties ---

mod garment_props {
    use ba_cloth_gpu::garment::cache::{Session, Shot, Track};
    use ba_cloth_gpu::garment::measure::{crossings, penetration};
    use ba_cloth_gpu::garment::{
        Attachment, Body, Config, Frame, Garment, Material, Rest, RestFold, Simulation, Tie,
    };
    use ba_cloth_gpu::{Face, Point};
    use glam::{Mat4, Vec3};
    use std::f32::consts::{PI, TAU};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    use tear_pbt::prelude::*;

    fn tube(
        radius: f32,
        height: f32,
        around: usize,
        rows: usize,
        top: f32,
        m: Material,
    ) -> Garment {
        let mut p: Vec<Point> = Vec::with_capacity((rows + 1) * around);
        for r in 0..=rows {
            for k in 0..around {
                let a = TAU * k as f32 / around as f32;
                p.push([
                    radius * a.cos(),
                    radius * a.sin(),
                    top - height * r as f32 / rows as f32,
                ]);
            }
        }
        let at = |r: usize, k: usize| (r * around + k % around) as u32;
        let (mut f, mut c): (Vec<Face>, Vec<[[f32; 2]; 3]>) = (vec![], vec![]);
        let w = TAU * radius / around as f32;
        let h = height / rows as f32;
        for r in 0..rows {
            for k in 0..around {
                let q = [at(r, k), at(r, k + 1), at(r + 1, k + 1), at(r + 1, k)];
                let uv = [
                    [k as f32 * w, -(r as f32) * h],
                    [(k + 1) as f32 * w, -(r as f32) * h],
                    [(k + 1) as f32 * w, -((r + 1) as f32) * h],
                    [k as f32 * w, -((r + 1) as f32) * h],
                ];
                let cut: [[usize; 3]; 2] = if (r + k) % 2 == 0 {
                    [[0, 2, 1], [0, 3, 2]]
                } else {
                    [[0, 3, 1], [1, 3, 2]]
                };
                for t in cut {
                    f.push(t.map(|i| q[i]));
                    c.push(t.map(|i| [-uv[i][0], uv[i][1]]));
                }
            }
        }
        let mut g = Garment::new("tube", p, f, m);
        g.rest = Rest::Pattern { corners: c };
        g.folds = RestFold::FromShape;
        g
    }

    fn lathe(
        profile: impl Fn(f32) -> f32,
        lo: f32,
        hi: f32,
        around: usize,
        rings: usize,
    ) -> (Vec<Point>, Vec<Face>) {
        let mut p: Vec<Point> = vec![[0., 0., lo]];
        for r in 0..=rings {
            let z = lo + (hi - lo) * r as f32 / rings as f32;
            let q = profile(z);
            for k in 0..around {
                let a = TAU * k as f32 / around as f32;
                p.push([q * a.cos(), q * a.sin(), z]);
            }
        }
        p.push([0., 0., hi]);
        let at = |r: usize, k: usize| (1 + r * around + k % around) as u32;
        let mut f: Vec<Face> = vec![];
        let last = p.len() as u32 - 1;
        for k in 0..around {
            f.push([0, at(0, k + 1), at(0, k)]);
            for r in 0..rings {
                f.push([at(r, k), at(r, k + 1), at(r + 1, k + 1)]);
                f.push([at(r, k), at(r + 1, k + 1), at(r + 1, k)]);
            }
            f.push([at(rings, k), at(rings, k + 1), last]);
        }
        (p, f)
    }

    fn capsule(r: f32, length: f32, rings: usize) -> (Vec<Point>, Vec<Face>) {
        let half = rings / 2;
        let around = 2 * rings;
        let arc = |j: usize, z: f32| {
            let a = PI * j as f32 / (2 * half) as f32;
            [r * a.sin(), z - r * a.cos()]
        };
        let steps = (length / (PI * r / rings as f32)).ceil() as usize;
        let mut prof: Vec<[f32; 2]> = (0..=half).map(|j| arc(j, -0.5 * length)).collect();
        prof.extend((1..steps).map(|k| [r, (k as f32 / steps as f32 - 0.5) * length]));
        prof.extend((half..=2 * half).map(|j| arc(j, 0.5 * length)));
        let last = prof.len() - 1;
        let mut points = vec![[0., 0., prof[0][1]]];
        for &[rad, z] in &prof[1..last] {
            for k in 0..around {
                let a = TAU * k as f32 / around as f32;
                points.push([rad * a.cos(), rad * a.sin(), z]);
            }
        }
        points.push([0., 0., prof[last][1]]);
        let ring = |j: usize, k: usize| (1 + j * around + k % around) as u32;
        let top = points.len() as u32 - 1;
        let mut faces = vec![];
        for k in 0..around {
            faces.push([0, ring(0, k + 1), ring(0, k)]);
            for j in 0..last - 2 {
                let [a, b] = [ring(j, k), ring(j, k + 1)];
                let [c, d] = [ring(j + 1, k + 1), ring(j + 1, k)];
                faces.extend([[a, b, c], [a, c, d]]);
            }
            faces.push([ring(last - 2, k), ring(last - 2, k + 1), top]);
        }
        (points, faces)
    }

    fn flat_sheet(nx: usize, ny: usize, size: [f32; 2], z: f32) -> (Vec<Point>, Vec<Face>) {
        let at = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
        let mut points = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                points.push([
                    (i as f32 / nx as f32 - 0.5) * size[0],
                    (j as f32 / ny as f32 - 0.5) * size[1],
                    z,
                ]);
            }
        }
        let mut faces = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                if (i + j) % 2 == 0 {
                    faces.extend([[a, b, c], [a, c, d]]);
                } else {
                    faces.extend([[a, b, d], [b, c, d]]);
                }
            }
        }
        (points, faces)
    }

    fn mean_z(p: &[Point]) -> f32 {
        p.iter().map(|q| q[2]).sum::<f32>() / p.len() as f32
    }

    #[test]
    fn garment_distant_long_edge_does_not_inflate_body_touches() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let (bp, bf) = lathe(|_| 0.148, -0.1, 0.5, 96, 60);
        let body = Body {
            name: "cyl".into(),
            positions: bp,
            triangles: bf,
            friction: 1.,
            gap: 0.0006,
        };
        let mut base = tube(0.15, 0.3, 96, 30, 0.35, Material::cotton_poplin());
        base.pins = (0..base.positions.len())
            .map(|i| if i < 96 { 1. } else { 0. })
            .collect();
        let cfg = Config {
            substeps: Some(16),
            self_collision: false,
            ..Default::default()
        };
        let mut sim0 =
            Simulation::new(cfg.clone(), &[base.clone()], std::slice::from_ref(&body)).unwrap();
        sim0.advance(&Frame::default()).unwrap();
        let expected = sim0.last_body_touches();

        property(r#gen::f64_range(0.2..=2.0), |_cx, len| {
            let l = len as f32;
            let mut far = Garment::new(
                "far",
                vec![[50., 0., 0.], [50. + l, 0., 0.], [50., l, 0.]],
                vec![[0, 1, 2]],
                Material::cotton_poplin(),
            );
            far.pins = vec![1.; 3];
            let mut sim = Simulation::new(
                cfg.clone(),
                &[base.clone(), far],
                std::slice::from_ref(&body),
            )
            .unwrap();
            sim.advance(&Frame::default()).unwrap();
            prop_assert_eq!(sim.last_body_touches(), expected);
        })
        .runs(3)
        .slow_case_ms(Some(60_000))
        .total_generation_timeout_ms(Some(180_000))
        .property_id("P-CLOTH-GPU-7")
        .title(
            "Adding a distant long cloth edge leaves body touch counts for other cloth unchanged",
        )
        .seed(0x7001_0007)
        .check();
    }

    #[test]
    fn garment_poke_one_vertex_bounded_cost() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        // Ribbed body with many sharp ridges and a snug elastic tube so the
        // body-contact plane list is genuinely populated (tens of thousands of touches).
        let (bp, bf) = lathe(|z| 0.145 + 0.008 * (z * 80.).sin(), -0.2, 1.0, 96, 160);
        let body = Body {
            name: "torso".into(),
            positions: bp,
            triangles: bf,
            friction: 1.,
            gap: 0.0006,
        };
        let measure_poke = |poke: f32| -> (f64, u32) {
            let mut g = tube(0.156, 0.6, 96, 60, 0.7, Material::heavy_denim());
            g.pins = (0..g.positions.len())
                .map(|i| if i < 96 { 1. } else { 0. })
                .collect();
            g.elastic = vec![[1., 0.96]; g.positions.len()];
            if poke > 0. {
                let idx = 30 * 96;
                let p = Vec3::from(g.positions[idx]);
                let dir = Vec3::new(p.x, p.y, 0.).normalize();
                g.positions[idx] = (p + dir * poke).into();
            }
            let cfg = Config {
                substeps: Some(40),
                damping: 4.,
                self_collision: true,
                ..Default::default()
            };
            let mut sim = Simulation::new(cfg, &[g], std::slice::from_ref(&body)).unwrap();
            let mut times = Vec::new();
            let mut peak_touches = 0u32;
            for _ in 0..3 {
                let t0 = Instant::now();
                sim.advance(&Frame::default()).unwrap();
                let wall = t0.elapsed().as_secs_f64() * 1000.;
                // Prefer hardware GPU timestamp totals when BA_CLOTH_TIMINGS is enabled;
                // otherwise exclude CPU command-recording jitter and normalize per pass.
                let ts: f64 = sim.costs().unwrap().iter().map(|c| c.ms as f64).sum();
                let gpu = if ts > 0. {
                    ts
                } else {
                    (wall - sim.recording() as f64).max(0.1) / sim.last_passes().max(1) as f64
                };
                peak_touches = peak_touches.max(sim.last_body_touches());
                times.push(gpu);
            }
            times.sort_by(f64::total_cmp);
            (times[1], peak_touches)
        };
        // Warm up GPU pipelines and clocks.
        let (_, base_touches) = measure_poke(0.);
        assert!(
            base_touches > 1000,
            "expected active sharp-ridge body touches, got {base_touches}"
        );
        let _ = measure_poke(0.30);

        for poke in [0.0f32, 0.05, 0.15, 0.30] {
            let mut base_min = f64::INFINITY;
            let mut poke_min = f64::INFINITY;
            let mut touches = 0u32;
            for _ in 0..7 {
                base_min = base_min.min(measure_poke(0.).0);
                let (ms, t) = measure_poke(poke);
                poke_min = poke_min.min(ms);
                touches = touches.max(t);
            }
            let ratio = poke_min / base_min.max(1e-3);
            println!(
                "poke {poke:.3} m: {poke_min:.2} ms vs base {base_min:.2} ms ({ratio:.2}x, touches={touches})"
            );
            assert!(
                ratio <= 1.2,
                "poke {poke:.3} m cost {poke_min:.2} ms vs unpoked {base_min:.2} ms ({ratio:.2}x > 1.2x)"
            );
        }
    }

    #[test]
    fn garment_moving_collider_walk_low_passes_and_deterministic() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let (bp, bf) = lathe(|z| 0.12 + 0.01 * (z * 6.).cos(), -0.2, 1.0, 64, 60);
        let run = |amp: f32| -> (Vec<Point>, f32) {
            let body = Body {
                name: "walker".into(),
                positions: bp.clone(),
                triangles: bf.clone(),
                friction: 1.,
                gap: 0.0008,
            };
            let mut g = tube(0.145, 0.5, 48, 32, 0.7, Material::cotton_poplin());
            g.pins = (0..g.positions.len())
                .map(|i| if i < 48 { 1. } else { 0. })
                .collect();
            let start = g.positions.clone();
            let cfg = Config {
                substeps: Some(40),
                damping: 2.,
                self_collision: true,
                ..Default::default()
            };
            let mut sim = Simulation::new(cfg, &[g], &[body]).unwrap();
            let frames = 131usize;
            let mut total_passes = 0u32;
            let mut last = start.clone();
            for k in 1..=frames {
                let t = k as f32 / 24.;
                let dx = amp * (TAU * t).sin();
                let dy = 0.5 * amp * (2. * TAU * t).sin();
                let b_at: Vec<Point> = bp.iter().map(|p| [p[0] + dx, p[1] + dy, p[2]]).collect();
                let t_at: Vec<Point> = start.iter().map(|p| [p[0] + dx, p[1] + dy, p[2]]).collect();
                last = sim
                    .advance(&Frame {
                        targets: &t_at,
                        bodies: &b_at,
                        wind: None,
                    })
                    .unwrap();
                let lp = sim.last_passes();
                if lp > 1 {
                    println!(
                        "  walk frame {k}: {lp} passes (touches={})",
                        sim.last_body_touches()
                    );
                }
                total_passes += lp;
            }
            (last, total_passes as f32 / frames as f32)
        };

        property(r#gen::f64_range(0.02..=0.06), |_cx, amp| {
            let (a, avg_a) = run(amp as f32);
            let (b, avg_b) = run(amp as f32);
            println!("walk amp {amp:.3} m: {avg_a:.3} passes/frame");
            prop_assert!(avg_a <= 1.05, "avg passes/frame {avg_a:.3} > 1.05");
            prop_assert_eq!(avg_a.to_bits(), avg_b.to_bits());
            prop_assert_eq!(a, b, "moving-collider walk was not bit-identical");
        })
        .runs(2)
        .slow_case_ms(Some(120_000))
        .total_generation_timeout_ms(Some(300_000))
        .property_id("P-CLOTH-GPU-9")
        .title("Moving-collider walk averages <= 1.05 passes/frame and is bit-identical")
        .seed(0x7001_0009)
        .check();
    }

    #[test]
    fn garment_overlapping_limbs_with_sleeve_stay_clean() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let r = 0.05f32;
        let half_len = 0.10f32;
        let limb = capsule(r, 2. * half_len, 14);
        let count = limb.0.len() as u32;
        let mut bfaces = limb.1.clone();
        bfaces.extend(limb.1.iter().map(|f| f.map(|v| v + count)));

        property(r#gen::f64_range(0.008..=0.030), |_cx, overlap| {
            let ov = overlap as f32;
            let open = 0.05f32;
            let space = |f: usize| match f {
                0..=10 => open - (open + ov) * f as f32 / 10.,
                11..=20 => -ov,
                21..=30 => -ov + (open + ov) * (f - 20) as f32 / 10.,
                _ => open,
            };
            // Two horizontal capsules along X (z in [-r, +r]) closing along Y,
            // with the sleeve's hard-pinned top row well above them at z = 0.18.
            let pose = |f: usize| -> Vec<Point> {
                let y = r + 0.5 * space(f);
                let rot = |p: &Point, dy: f32| [p[2], p[1] + dy, -p[0]];
                let left = limb.0.iter().map(move |p| rot(p, -y));
                let right = limb.0.iter().map(move |p| rot(p, y));
                left.chain(right).collect()
            };
            let mut sleeve = tube(0.018, 0.34, 28, 28, 0.18, Material::cotton_poplin());
            sleeve.pins = (0..sleeve.positions.len())
                .map(|i| if i < 28 { 1. } else { 0. })
                .collect();
            let sfaces = sleeve.triangles.clone();
            let targets = sleeve.positions.clone();
            let body = Body {
                name: "limbs".into(),
                positions: pose(0),
                triangles: bfaces.clone(),
                friction: 1.,
                gap: 0.0008,
            };
            let cfg = Config {
                substeps: Some(40),
                damping: 4.,
                self_collision: true,
                ..Default::default()
            };
            let mut sim = Simulation::new(cfg, &[sleeve], &[body]).unwrap();
            let mut last = targets.clone();
            for f in 1..=36 {
                let bp = pose(f);
                last = sim
                    .advance(&Frame {
                        targets: &targets,
                        bodies: &bp,
                        wind: None,
                    })
                    .unwrap();
                let sp = space(f);
                let y = r + 0.5 * sp;
                let cap_dist = |p: Point, cy: f32| {
                    let cx = p[0].clamp(-half_len, half_len);
                    Vec3::new(p[0] - cx, p[1] - cy, p[2]).length()
                };
                let in_overlap = |p: Point| {
                    if sp >= 0.002 {
                        return false;
                    }
                    cap_dist(p, -y) < r + 0.006 && cap_dist(p, y) < r + 0.006
                };
                let xs = crossings(&last, &sfaces, &[]);
                let outside = xs
                    .iter()
                    .filter(|&&[a, b]| {
                        let tri_in = |t: u32| {
                            sfaces[t as usize].iter().any(|&v| in_overlap(last[v as usize]))
                        };
                        !tri_in(a) && !tri_in(b)
                    })
                    .count();
                if f >= 30 || (f <= 4 && sp > 0.01) {
                    prop_assert_eq!(
                        xs.len(),
                        0,
                        "overlap {:.1} mm frame {f} (parted, sp={:.1} mm): {} crossings",
                        ov * 1000.,
                        sp * 1000.,
                        xs.len()
                    );
                } else {
                    prop_assert_eq!(
                        outside,
                        0,
                        "overlap {:.1} mm frame {f} (sp={:.1} mm): {outside} crossings outside overlap (total {})",
                        ov * 1000.,
                        sp * 1000.,
                        xs.len()
                    );
                }
            }
            let pen = penetration(&last, &sfaces, &pose(36), &bfaces).unwrap();
            prop_assert_eq!(
                pen.vertices.len(),
                0,
                "overlap {:.1} mm: {} vertices still inside limbs after parting",
                ov * 1000.,
                pen.vertices.len()
            );
        })
        .runs(3)
        .slow_case_ms(Some(120_000))
        .total_generation_timeout_ms(Some(300_000))
        .property_id("P-CLOTH-GPU-10")
        .title("Two closed limbs overlapping 8-30 mm and parting leave a sleeve crossing-free")
        .seed(0x7001_0010)
        .check();
    }

    #[test]
    fn garment_soft_pin_sag_is_mesh_independent() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let (radius, height) = (0.15f32, 0.4f32);
        let mut m = Material::heavy_denim();
        m.crease_angle = f32::INFINITY;
        let load = m.kg_m2 * (TAU * radius * height) * 9.81;

        property(r#gen::f64_range(100.0..=400.0), |_cx, k_total| {
            let k_total = k_total as f32;
            let expected = load / k_total;
            for (around, rows) in [(24usize, 16usize), (48, 32), (96, 64)] {
                let mut g = tube(radius, height, around, rows, 1., m.clone());
                g.pin_stiffness = (0..g.positions.len())
                    .map(|i| if i < around { k_total / around as f32 } else { 0. })
                    .collect();
                let start = g.positions.clone();
                let cfg = Config {
                    damping: 8.,
                    air_density: 0.,
                    substeps: Some(40),
                    self_collision: false,
                    ..Default::default()
                };
                let mut sim = Simulation::new(cfg, &[g], &[]).unwrap();
                let mut p = start.clone();
                for _ in 0..72 {
                    p = sim
                        .advance(&Frame {
                            targets: &start,
                            ..Default::default()
                        })
                        .unwrap();
                }
                let sag = 1. - mean_z(&p[..around]);
                let rel = (sag - expected).abs() / expected;
                println!(
                    "sag k={k_total:.0} N/m {around}x{rows}: expected {:.4} m, got {:.4} m (err {:.2}%)",
                    expected,
                    sag,
                    rel * 100.
                );
                prop_assert!(
                    rel <= 0.05,
                    "k={k_total} {around}x{rows}: sag {sag:.5} vs expected {expected:.5} ({:.2}% > 5%)",
                    rel * 100.
                );
            }
        })
        .runs(2)
        .slow_case_ms(Some(120_000))
        .total_generation_timeout_ms(Some(300_000))
        .property_id("P-CLOTH-GPU-11")
        .title("Hanging-tube soft-pin sag matches load/stiffness within 5% across 1x, 2x, 4x meshes")
        .seed(0x7001_0011)
        .check();
    }

    #[test]
    fn garment_body_triangle_attachment_anisotropic() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        // Horizontal body triangle at z = 0 with +Z normal.
        let bp = vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]];
        let body = Body {
            name: "plate".into(),
            positions: bp.clone(),
            triangles: vec![[0, 1, 2]],
            friction: 0.,
            gap: 0.001,
        };
        let (sp, sf) = flat_sheet(4, 4, [0.1, 0.1], 0.02);
        let run = |k_t: f32| -> Point {
            let mut g = Garment::new("patch", sp.clone(), sf.clone(), Material::cotton_poplin());
            g.attachments = (0..sp.len())
                .map(|i| Attachment {
                    vertex: i as u32,
                    body: 0,
                    triangle: 0,
                    barycentric: [1. / 3., 1. / 3., 1. / 3.],
                    offset: 0.02,
                    normal_stiffness: 200.,
                    tangent_stiffness: k_t,
                })
                .collect();
            let cfg = Config {
                gravity: [5., 0., -9.81],
                damping: 4.,
                air_density: 0.,
                substeps: Some(20),
                self_collision: false,
                ..Default::default()
            };
            let mut sim = Simulation::new(cfg, &[g], std::slice::from_ref(&body)).unwrap();
            let mut p = sp.clone();
            for _ in 0..24 {
                p = sim.advance(&Frame::default()).unwrap();
            }
            let n = p.len() as f32;
            [
                p.iter().map(|q| q[0]).sum::<f32>() / n,
                p.iter().map(|q| q[1]).sum::<f32>() / n,
                p.iter().map(|q| q[2]).sum::<f32>() / n,
            ]
        };
        let sliding = run(0.);
        let held = run(200.);
        assert!(
            (sliding[2] - 0.02).abs() < 0.002,
            "normal held: {sliding:?}"
        );
        assert!(sliding[0] > 0.2, "should slide tangentially: {sliding:?}");
        assert!((held[2] - 0.02).abs() < 0.002, "normal held: {held:?}");
        assert!(
            held[0].abs() < 0.01,
            "should stay anchored tangentially: {held:?}"
        );
    }

    #[test]
    fn garment_swaying_body_friction_substep_invariance() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let (around, rows) = (128usize, 100usize);
        let (r, gap, sway) = (0.15f32, 0.0006f32, 0.05f32);
        let (bp, bf) = lathe(|_| r - gap - 0.002, -0.2, 1.4, 192, 240);
        let run = |substeps: u32| -> f32 {
            let mut m = Material::heavy_denim();
            m.crease_angle = f32::INFINITY;
            let mut g = tube(r, 0.9, around, rows, 1., m);
            g.elastic = g
                .positions
                .iter()
                .map(|p| {
                    if p[2] > 1. - 0.04 {
                        [1., 0.95]
                    } else {
                        [1., 1.]
                    }
                })
                .collect();
            let b = Body {
                name: "b".into(),
                positions: bp.clone(),
                triangles: bf.clone(),
                friction: 1.,
                gap,
            };
            let cfg = Config {
                damping: 4.,
                substeps: Some(substeps),
                self_collision: false,
                ..Default::default()
            };
            let mut sim = Simulation::new(cfg, &[g], &[b]).unwrap();
            let mut slip = 0f32;
            for k in 1..=48 {
                let t = k as f32 / 24.;
                let (dx, dz) = (sway * (TAU * t).sin(), 0.5 * sway * (2. * TAU * t).sin());
                let at: Vec<Point> = bp.iter().map(|p| [p[0] + dx, p[1], p[2] + dz]).collect();
                let p = sim
                    .advance(&Frame {
                        bodies: &at,
                        ..Default::default()
                    })
                    .unwrap();
                slip = mean_z(&p[..around]) - dz - 1.;
            }
            slip
        };
        let s40 = run(40);
        let s160 = run(160);
        let delta = (s40 - s160).abs();
        println!(
            "ring slip @40={:.4} m, @160={:.4} m, delta={:.2} mm",
            s40,
            s160,
            delta * 1000.
        );
        assert!(
            delta < 0.001,
            "slip delta {:.2} mm >= 1 mm (@40={s40:.4}, @160={s160:.4})",
            delta * 1000.
        );
    }

    #[test]
    fn garment_one_stiff_panel_leaves_substeps_unchanged() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let run = |factor: f32| -> u32 {
            let (around, rows) = (64usize, 48usize);
            let mut g = tube(0.15, 0.5, around, rows, 1., Material::heavy_denim());
            g.folds = RestFold::Flat;
            // Bend a small 5% patch sharply and stiffen it.
            g.pins = (0..g.positions.len())
                .map(|i| if i < around { 1. } else { 0. })
                .collect();
            g.stiffness = (0..g.positions.len())
                .map(|i| {
                    let (r, c) = (i / around, i % around);
                    if (2..8).contains(&r) && c < 8 {
                        factor
                    } else {
                        1.
                    }
                })
                .collect();
            let cfg = Config {
                damping: 2.,
                self_collision: false,
                ..Default::default()
            };
            let mut sim = Simulation::new(cfg, &[g], &[]).unwrap();
            let mut steps = 0;
            for _ in 0..8 {
                sim.advance(&Frame::default()).unwrap();
                steps = sim
                    .costs()
                    .unwrap()
                    .into_iter()
                    .find(|p| p.name == "Flight")
                    .unwrap()
                    .dispatches;
            }
            steps
        };
        let base = run(1.);
        property(r#gen::f64_range(50.0..=250.0), |_cx, factor| {
            let stiff = run(factor as f32);
            println!("bend substeps: base={base}, stiff({factor:.0})={stiff}");
            prop_assert_eq!(stiff, base, "stiff panel changed global substep count");
        })
        .runs(2)
        .slow_case_ms(Some(60_000))
        .total_generation_timeout_ms(Some(180_000))
        .property_id("P-CLOTH-GPU-14")
        .title("One stiff panel leaves the global substep count unchanged")
        .seed(0x7001_0014)
        .check();
    }

    #[test]
    fn garment_ties_part_filter_and_panel_layers() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();

        // 1. Cross-garment vertex-to-edge tie holds a free sheet beneath a pinned sheet.
        let (p0, f0) = flat_sheet(4, 4, [0.2, 0.2], 0.2);
        let (p1, f1) = flat_sheet(4, 4, [0.2, 0.2], 0.15);
        let mut top = Garment::new("top", p0.clone(), f0, Material::cotton_poplin());
        top.pins = vec![1.; p0.len()];
        let bot = Garment::new("bot", p1.clone(), f1, Material::cotton_poplin());
        let cfg = Config {
            substeps: Some(20),
            damping: 4.,
            ties: vec![Tie {
                garment_a: 1,
                vertex_a: 12,
                garment_b: 0,
                vertex_b: [11, 13],
                t: 0.5,
                rest_length: 0.05,
                stiffness: f32::INFINITY,
            }],
            ..Default::default()
        };
        let mut sim = Simulation::new(cfg, &[top, bot], &[]).unwrap();
        let mut out = vec![];
        for _ in 0..12 {
            out = sim.advance(&Frame::default()).unwrap();
        }
        let a = Vec3::from(out[p0.len() + 12]);
        let b = 0.5 * (Vec3::from(out[11]) + Vec3::from(out[13]));
        assert!(
            (a.distance(b) - 0.05).abs() < 0.003,
            "tie distance {}",
            a.distance(b)
        );

        // 2. Collision filter lets disabled part pair pass through while enabled collides.
        let drop_sheet = |disable: bool| -> f32 {
            let (lp, lf) = flat_sheet(6, 6, [0.2, 0.2], 0.);
            let (hp, hf) = flat_sheet(5, 5, [0.12, 0.12], 0.01);
            let mut floor =
                Garment::new("floor", lp.clone(), lf.clone(), Material::cotton_poplin());
            floor.pins = vec![1.; lp.len()];
            floor.triangle_part = vec![1; lf.len()];
            let mut leaf = Garment::new("leaf", hp, hf.clone(), Material::cotton_poplin());
            leaf.triangle_part = vec![2; hf.len()];
            let cfg = Config {
                substeps: Some(20),
                air_density: 0.,
                disabled_collisions: if disable { vec![[1, 2]] } else { vec![] },
                ..Default::default()
            };
            let mut sim = Simulation::new(cfg, &[floor, leaf], &[]).unwrap();
            let mut p = vec![];
            for _ in 0..6 {
                p = sim.advance(&Frame::default()).unwrap();
            }
            mean_z(&p[lp.len()..])
        };
        let blocked = drop_sheet(false);
        let passed = drop_sheet(true);
        assert!(blocked > 0., "unfiltered parts must collide: z={blocked}");
        assert!(
            passed < -0.05,
            "disabled part pair must pass through: z={passed}"
        );

        // 3. Panel-level `triangle_layer` orders a higher-layer panel above a lower-layer
        //    panel inside the SAME garment when starting coplanar.
        let (ap, af) = flat_sheet(4, 4, [0.16, 0.16], 0.);
        let (bp, bf) = flat_sheet(4, 4, [0.12, 0.12], 0.);
        let off = ap.len() as u32;
        let mut pts = ap.clone();
        pts.extend(bp);
        let mut tris = af.clone();
        tris.extend(bf.iter().map(|t| t.map(|v| v + off)));
        let mut shirt = Garment::new("shirt", pts, tris, Material::cotton_poplin());
        shirt.pins = (0..shirt.positions.len())
            .map(|i| if i < ap.len() { 1. } else { 0. })
            .collect();
        shirt.triangle_layer = std::iter::repeat_n(0u32, af.len())
            .chain(std::iter::repeat_n(1u32, bf.len()))
            .collect();
        let cfg = Config {
            gravity: [0.; 3],
            air_density: 0.,
            substeps: Some(20),
            ..Default::default()
        };
        let mut sim = Simulation::new(cfg, &[shirt], &[]).unwrap();
        let p = sim.advance(&Frame::default()).unwrap();
        let collar_z = mean_z(&p[ap.len()..]);
        assert!(
            collar_z > 0.,
            "higher-layer panel must separate outside (+Z): {collar_z}"
        );
    }

    #[test]
    fn garment_cache_preserves_state_on_cancel_and_resumes_identically() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        let (sp, sf) = flat_sheet(6, 6, [0.2, 0.2], 1.);
        let mut g = Garment::new("s", sp.clone(), sf, Material::cotton_poplin());
        g.pins = (0..sp.len()).map(|i| if i < 7 { 1. } else { 0. }).collect();
        let mut track = Track::default();
        for _ in 0..=6 {
            track.push(Mat4::IDENTITY, sp.clone()).unwrap();
        }
        let make_shot = |cancel: Option<Arc<AtomicBool>>| Shot {
            config: Config {
                substeps: Some(12),
                timeout: Some(Duration::from_secs(60)),
                cancel,
                ..Default::default()
            },
            garments: vec![g.clone()],
            bodies: vec![],
            cloth: vec![track.clone()],
            body: vec![],
            settle: 0,
        };
        let mut clean = Session::new(make_shot(None), None).unwrap();
        let expected = clean.frame(5).unwrap();

        let cancel = Arc::new(AtomicBool::new(false));
        let mut session = Session::new(make_shot(Some(cancel.clone())), None).unwrap();
        let _ = session.frame(3).unwrap();
        assert_eq!(session.report().solved, 3);
        cancel.store(true, Ordering::Release);
        assert!(session.frame(5).is_err());
        assert_eq!(session.report().solved, 3);
        cancel.store(false, Ordering::Release);
        let resumed = session.frame(5).unwrap();
        // Must have solved ONLY frames 4 and 5 (not restarted from frame 0!).
        assert_eq!(session.report().solved, 5);
        assert_eq!(*resumed, *expected);
    }

    #[test]
    fn garment_multilayer_drape_over_moving_curved_body() {
        use ba_cloth_gpu::garment::measure::Cloth;

        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let _ctx = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
        property(r#gen::f64_range(0.004..=0.012), |_cx, amp_f64| {
            let amp = amp_f64 as f32;
            let around = 36usize;
            let rows = 18usize;
            let (bp, bf) = lathe(|z| 0.082 + 0.010 * (z * 10.).cos(), -0.12, 0.42, 36, 28);
            let mut inner = tube(0.105, 0.30, around, rows, 0.38, Material::cotton_poplin());
            inner.layer = 0;
            inner.pins = (0..inner.positions.len())
                .map(|i| if i < around { 1.0 } else { 0.0 })
                .collect();
            let mut outer = tube(0.135, 0.30, around, rows, 0.38, Material::cotton_poplin());
            outer.layer = 1;
            outer.pins = (0..outer.positions.len())
                .map(|i| if i < around { 1.0 } else { 0.0 })
                .collect();
            let n_inner = inner.positions.len();
            let start: Vec<Point> = inner
                .positions
                .iter()
                .chain(&outer.positions)
                .copied()
                .collect();
            let cloth = Cloth::new(&[inner.clone(), outer.clone()]).unwrap();
            let body = Body {
                name: "curved".into(),
                positions: bp.clone(),
                triangles: bf.clone(),
                friction: 1.0,
                gap: 0.0008,
            };
            let cfg = Config {
                substeps: Some(20),
                damping: 4.0,
                self_collision: true,
                air_density: 0.0,
                ..Default::default()
            };
            let mut sim =
                Simulation::new(cfg, &[inner.clone(), outer.clone()], std::slice::from_ref(&body)).unwrap();
            let mut last = start.clone();
            let mut last_body = bp.clone();
            for frame in 1..=16 {
                let t = frame as f32 / 24.0;
                let dx = amp * (TAU * t).sin();
                let dy = 0.5 * amp * (2.0 * TAU * t).sin();
                let b_at: Vec<Point> = bp
                    .iter()
                    .map(|p| [p[0] + dx, p[1] + dy, p[2]])
                    .collect();
                let targets: Vec<Point> = start
                    .iter()
                    .map(|p| [p[0] + dx, p[1] + dy, p[2]])
                    .collect();
                last = sim
                    .advance(&Frame {
                        targets: &targets,
                        bodies: &b_at,
                        wind: None,
                    })
                    .unwrap();
                prop_assert_eq!(last.len(), start.len());
                for (i, p) in last.iter().enumerate() {
                    prop_assert!(
                        p.iter().all(|v| v.is_finite()),
                        "frame {frame} vertex {i} is not finite: {p:?}"
                    );
                }
                for i in 0..2 * around {
                    let d = Vec3::from(last[i]).distance(Vec3::from(targets[i]));
                    prop_assert!(d < 5e-4, "frame {frame} pinned vertex {i} drifted {d}");
                }
                let mut min_gap = f32::INFINITY;
                let mut sum_gap = 0.0f32;
                for i in 0..n_inner {
                    let r_in = ((last[i][0] - dx).powi(2) + (last[i][1] - dy).powi(2)).sqrt();
                    let outer_p = last[n_inner + i];
                    let r_out =
                        ((outer_p[0] - dx).powi(2) + (outer_p[1] - dy).powi(2)).sqrt();
                    let gap = r_out - r_in;
                    min_gap = min_gap.min(gap);
                    sum_gap += gap;
                }
                prop_assert!(
                    min_gap > 0.0,
                    "frame {frame}: outer layer crossed inside inner layer, min radial gap {min_gap}"
                );
                prop_assert!(
                    sum_gap / n_inner as f32 > 0.01,
                    "frame {frame}: layers collapsed, mean gap {}",
                    sum_gap / n_inner as f32
                );
                last_body = b_at;
            }
            let posed = Body {
                positions: last_body,
                ..body
            };
            let q = cloth.quality(&last, &[posed]).unwrap();
            prop_assert!(
                q.strain.edge.max < 0.2,
                "catastrophic edge stretch {}",
                q.strain.edge.max
            );
            prop_assert!(
                q.strain.edge.min > -0.6,
                "catastrophic edge collapse {}",
                q.strain.edge.min
            );
            prop_assert!(
                q.strain.area.min > -0.75,
                "catastrophic triangle inversion, area strain {:?}",
                q.strain.area
            );
            prop_assert!(
                q.strain.area.max < 0.5,
                "catastrophic triangle expansion, area strain {:?}",
                q.strain.area
            );
            prop_assert!(
                q.crossings.is_empty(),
                "layers or cloth self-cross after drape: {} pairs",
                q.crossings.len()
            );
            prop_assert!(
                q.bodies[0].vertices.is_empty() && q.bodies[0].edges.is_empty(),
                "cloth penetrated moving body: {:?}",
                q.bodies[0]
            );
        })
        .runs(2)
        .slow_case_ms(Some(120_000))
        .total_generation_timeout_ms(Some(240_000))
        .property_id("P-CLOTH-GPU-17")
        .title("Two draped layers stay separated, strain-bounded and pinned on a moving curved body")
        .seed(0x7001_0017)
        .check();
    }
}
