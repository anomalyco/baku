//! Geometry, CCD and playback are GPU-free. The tied-guide property
//! follows the fluid suite and uses an available hardware adapter.
use ba_hair_gpu::{Contact, Guide, POINTS, PointCache, Pose, SEGMENTS, swept_segment};
use tear_pbt::prelude::*;

#[test]
fn p_hair_frame_inverse() {
    property(
        r#gen::f64_range(-std::f64::consts::PI..=std::f64::consts::PI),
        |_cx, t| {
            let (s, c) = (t as f32).sin_cos();
            let pose = Pose {
                origin: [0.34, -0.23, 1.41],
                rotation: [0., 0., s, c],
                ..Pose::default()
            };
            let x = [s, c, s * c];
            let y = pose.local_point(pose.world_point(x));
            for i in 0..3 {
                prop_assert!((x[i] - y[i]).abs() < 2e-6);
            }
        },
    )
    .property_id("P-HAIR-GPU-1")
    .title("World-to-local round trip preserves moving root positions")
    .seed(0x102F_7A01)
    .check();
}

#[test]
fn p_hair_sweep() {
    property(r#gen::f64_range(0.02..=2.), |_cx, d| {
        let r = d as f32;
        let start = [[-2. * r, -2. * r, 0.], [-2. * r, 2. * r, 0.]];
        let end = [[2. * r, -2. * r, 0.], [2. * r, 2. * r, 0.]];
        prop_assert_eq!(swept_segment(start, end, [0.; 3], [0.; 3], r), Contact::Hit);
        prop_assert_eq!(swept_segment(end, start, [0.; 3], [0.; 3], r), Contact::Hit);
        prop_assert_eq!(
            swept_segment(start, end, [0., 0., 2. * r], [0., 0., 2. * r], r),
            Contact::Clear
        );
        prop_assert_eq!(
            swept_segment(start, start, [-4. * r, 0., 0.], [0.; 3], r),
            Contact::Hit
        );
    })
    .property_id("P-HAIR-GPU-2")
    .title("Between-frame crossings with clear knots and clear endpoints are caught")
    .seed(0x102F_7A02)
    .check();
}

#[test]
fn p_hair_darboux() {
    property(r#gen::f64_range(-0.9..=0.9), |_cx, angle| {
        let a = angle as f32;
        let mut g = Guide {
            roll: [a; SEGMENTS],
            points: std::array::from_fn(|i| {
                let s = i as f32;
                [(a * s).sin() * 0.009, (a * s).cos() * 0.009, -s * 0.004]
            }),
        };
        for q in g.intrinsic().unwrap() {
            let norm = q.iter().map(|v| v * v).sum::<f32>();
            prop_assert!((norm - 1.).abs() < 1e-5);
        }
        g.points[1] = g.points[0];
        prop_assert!(g.intrinsic().is_err());
    })
    .property_id("P-HAIR-GPU-3")
    .title("Curled rest frames are unit directors and reject collapsed edges")
    .seed(0x102F_7A03)
    .check();
}

#[test]
fn p_hair_pc2() {
    property(r#gen::usize_range(1..=64), |_cx, count| {
        let v = vec![[0.02, -0.1, 0.4]; count * POINTS];
        let mut w = PointCache::new(Vec::new(), count, 2).unwrap();
        prop_assert!(w.write_frame(&v[1..]).is_err());
        w.write_frame(&v).unwrap();
        prop_assert!(w.finish().is_err());
        let mut w = PointCache::new(Vec::new(), count, 1).unwrap();
        w.write_frame(&v).unwrap();
        let b = w.finish().unwrap();
        prop_assert_eq!(&b[..12], b"POINTCACHE2\0");
        prop_assert_eq!(b.len(), 32 + v.len() * 12);
        prop_assert_eq!(
            u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize,
            v.len()
        );
        prop_assert_eq!(f32::from_le_bytes(b[36..40].try_into().unwrap()), -0.1);
    })
    .property_id("P-HAIR-GPU-4")
    .title("PC2 sizes are exact and an incomplete file cannot be finished")
    .seed(0x102F_7A04)
    .check();
}

use ba_hair_gpu::{
    Bending, Binding, CacheKey, Diagnostics, Fibre, Frame, Rod, Settings, aperture,
    arc_subdivisions, axial_phase, directors, drag_force, exchange, follow, friction_response,
    implicit_slip, reference, shelter, swept_capsule, swept_triangle,
};
use glam::{DVec3, Quat, Vec3};
use std::f64::consts::PI;

// A fixed historical counterexample runs before the generated neighbourhood.
macro_rules! audit {
    ($name:ident,$id:literal,$seed:literal,$title:literal,$lo:expr,$hi:expr,$sentinel:expr,|$x:ident|$condition:block) => {
        #[test]
        fn $name() {
            let passes = |$x: f64| -> bool { $condition };
            assert!(passes($sentinel), "fixed sentinel: {}", $title);
            property(r#gen::f64_range($lo..=$hi), move |_cx, x| {
                prop_assert!(passes(x));
            })
            .property_id($id)
            .title($title)
            .seed($seed)
            .check();
        }
    };
}
fn line(n: usize, l: f64) -> Rod {
    Rod::straight(
        (0..=n)
            .map(|j| [0., 0., -(j as f64 * l / n as f64) as f32])
            .collect(),
    )
}
fn hinge(x: f64) -> Binding {
    let a = 65f32.to_radians();
    Binding::Hinge {
        axis: [0., a.sin(), -a.cos()],
        stiffness: Fibre::default().hinge(x) as f32,
    }
}
audit!(
    p_hair_5,
    "P-HAIR-GPU-5",
    0x102F_7A05,
    "Free gravity has a unique downward minimum",
    0.25,
    0.45,
    0.32,
    |length| {
        let m = Fibre::default();
        let l = vec![length / 32.; 32];
        let r = reference::settle(&l, m, 9.81, PI * 0.5, Binding::Swivel, [0.; 2]).unwrap();
        r.angle(0.03).abs() < 10f64.to_radians()
            && r.tip[1] >= 0.95 * length
            && r.tip[0].abs() <= 0.1 * length
            && (r.force[1] + m.mass_per_metre() * length * 9.81).abs() < 1e-14
    }
);
audit!(
    p_hair_6,
    "P-HAIR-GPU-6",
    0x102F_7A06,
    "Elastic exit and hard clamped reference",
    0.29,
    0.31,
    0.30,
    |l| {
        let lengths = vec![l / 300.; 300];
        let material = Fibre::default();
        let e = reference::settle(
            &lengths,
            material,
            9.81,
            65f64.to_radians(),
            hinge(l),
            [0.; 2],
        )
        .unwrap();
        let hard = reference::settle(
            &lengths,
            material,
            9.81,
            PI / 2.,
            Binding::Clamp { axis: [0., 1., 0.] },
            [0.; 2],
        )
        .unwrap();
        let [x, y] = e.sample(0.03);
        (0..3).all(|j| {
            (e.angle(0.01 * (j + 1) as f64).to_degrees() - [12.47, 6.71, 3.65][j]).abs() < 2.
        }) && (hard.angle(0.03).to_degrees() - 14.79).abs() < 2.
            && (x - 0.00546).abs() < 0.0015
            && (y - 0.02936).abs() < 0.0015
    }
);
audit!(
    p_hair_7,
    "P-HAIR-GPU-7",
    0x102F_7A07,
    "End loads reach roots with EI proportional to d^4",
    0.8,
    2.0,
    1.0,
    |k| {
        let m = Fibre::default();
        let f = 1.06073e-8 * k;
        let clamp = Binding::Clamp {
            axis: [0., 0., -1.],
        };
        let solve = |mat| reference::settle(&[0.001; 100], mat, 0., 0., clamp, [f, 0.]).unwrap();
        let a = solve(m);
        let b = solve(Fibre {
            diameter: m.diameter * 2.,
            ..m
        });
        (a.tip[0] / (k * 0.001) - 1.).abs() < 0.003
            && (a.tip[0] / b.tip[0] - 16.).abs() < 0.05
            && (a.angles[99] / (k * 0.015) - 1.).abs() < 0.01
            && (a.moment.abs() / (f * 0.1) - 1.).abs() < 0.01
    }
);
audit!(
    p_hair_8,
    "P-HAIR-GPU-8",
    0x102F_7A08,
    "Torque, incremental twist and sign-equivalent frames",
    -15.0,
    15.0,
    PI / 6.,
    |angle| {
        let m = Fibre::default();
        let mut rod = line(32, 0.10);
        rod.roll = vec![0.072; 32];
        let phase = axial_phase(&rod, m, angle * m.gj() / 0.1);
        let a = directors(&rod.points, Quat::IDENTITY, &phase).unwrap();
        let b = directors(&rod.points, -Quat::IDENTITY, &phase).unwrap();
        (phase[31] - 2.304 - angle).abs() < 1e-5
            && a.iter()
                .zip(b)
                .all(|(q, r)| q.dot(r).abs() > 0.99999 && (q.length() - 1.).abs() < 1e-5)
    }
);
audit!(
    p_hair_9,
    "P-HAIR-GPU-9",
    0x102F_7A09,
    "Arc refinement converges without retuning Young's modulus",
    0.24,
    0.38,
    0.30,
    |l| {
        let sample = |n| {
            reference::settle(
                &vec![l / n as f64; n],
                Fibre::default(),
                9.81,
                65f64.to_radians(),
                hinge(l),
                [0.; 2],
            )
            .unwrap()
        };
        let a = sample(64);
        let b = sample(128);
        [16, 32, 64, 128]
            .iter()
            .all(|&n| line(n, l).validate().is_ok())
            && (a.tip[0] - b.tip[0]).abs() < 0.002
            && (a.angle(0.03) - b.angle(0.03)).abs().to_degrees() < 2.
    }
);
audit!(
    p_hair_10,
    "P-HAIR-GPU-10",
    0x102F_7A0A,
    "Spectators cannot change compliance or gravitational loading",
    -2.0,
    2.0,
    0.0,
    |u| {
        let mut g = line(32, 0.32);
        let s = Settings::default();
        let a = Bending::new(&g, &s).unwrap();
        for v in &mut g.points {
            v[0] += u as f32
        }
        let b = Bending::new(&g, &s).unwrap();
        a.inverse == b.inverse && a.mass == b.mass && a.influence == b.influence
    }
);
audit!(
    p_hair_11,
    "P-HAIR-GPU-11",
    0x102F_7A0B,
    "Quadratic directional drag and finite cross section",
    0.1,
    24.0,
    2.0,
    |speed| {
        let s = Settings::default();
        let axis = DVec3::Z;
        let f = |v| drag_force(&s, v, axis, 0.01, 1., 0.).length();
        let u = speed * DVec3::X;
        let a = f(u);
        let slip = implicit_slip(speed, 1. / 12., 200.);
        (f(2. * u) / a - 4.).abs() < 0.001
            && (a / f(speed * axis) - 20.).abs() < 0.001
            && f(DVec3::ZERO) == 0.
            && f(-u) == a
            && slip >= 0.
            && slip <= speed
            && (shelter(87.5) * 87.5 - 1.).abs() < 1e-6
    }
);
audit!(
    p_hair_12,
    "P-HAIR-GPU-12",
    0x102F_7A0C,
    "Population viscosity conserves momentum and dissipates relative motion",
    0.01,
    5.0,
    1.0,
    |ratio| {
        let v = DVec3::new(-1., 2., 0.5);
        let w = -v;
        let (a, b) = exchange((v, ratio), (w, 1.), 14., 1. / 240.);
        let off = exchange((v, ratio), (w, 1.), 0., 1. / 240.);
        ((a - v) * ratio + b - w).length() < 1e-12
            && (a - b).length() < (v - w).length()
            && off == (v, w)
    }
);
audit!(
    p_hair_13,
    "P-HAIR-GPU-13",
    0x102F_7A0D,
    "Inclined plane stick-slip in the material surface frame",
    0.0,
    40.0,
    20.0,
    |angle| {
        let n = DVec3::Z;
        let dt: f64 = 1. / 240.;
        let (sn, cs) = angle.to_radians().sin_cos();
        let base = DVec3::new(-2., 0.3, 0.);
        let v = friction_response(
            base + 9.81 * dt * DVec3::new(sn, 0., -cs),
            base,
            n,
            0.3,
            0.2,
        );
        let expected = if sn <= 0.3 * cs {
            0.
        } else {
            9.81 * (sn - 0.2 * cs)
        };
        ((v - base).x / dt - expected).abs() < 1e-8
            && friction_response(base, base, n, 0.3, 0.2) == base
    }
);
audit!(
    p_hair_14,
    "P-HAIR-GPU-14",
    0x102F_7A0E,
    "Swept edge interior, finite capsule and deforming triangle",
    0.001,
    0.008,
    0.003,
    |r| {
        let e = [DVec3::X * (-0.01), DVec3::X * 0.01];
        let a = [
            DVec3::new(0., -0.012, -0.006),
            DVec3::new(0., -0.012, 0.006),
        ];
        let b = a.map(|v| v + 0.024 * DVec3::Y);
        let t = [a[0], a[1], a[1] + 0.04 * DVec3::X];
        let end = t.map(|p| p + 0.024 * DVec3::Y);
        swept_capsule([e, e], [a, b], r) == Contact::Hit
            && swept_triangle([e, e], [t, end], r) == Contact::Hit
            && swept_triangle([e, e], [t, t], r) == Contact::Clear
    }
);
audit!(
    p_hair_15,
    "P-HAIR-GPU-15",
    0x102F_7A0F,
    "An angular path cannot be replaced by an endpoint chord",
    PI,
    PI * 6.,
    PI,
    |angle| {
        let count = arc_subdivisions(angle, 0.055, 0.0001).unwrap();
        let at = |x: f64| {
            [-0.02, 0.02]
                .map(|y| (Quat::from_rotation_z(x as f32) * Vec3::new(-0.05, y, 0.)).to_array())
        };
        let c = [0.; 3];
        swept_segment(at(0.), at(PI), c, c, 0.01) == Contact::Hit
            && (0..count).all(|i| {
                swept_segment(
                    at(angle * i as f64 / count as f64),
                    at(angle * (i + 1) as f64 / count as f64),
                    c,
                    c,
                    0.01,
                ) == Contact::Clear
            })
    }
);
audit!(
    p_hair_16,
    "P-HAIR-GPU-16",
    0x102F_7A10,
    "Do not publish non-converged intermediate steps",
    0.0,
    0.002,
    0.0011,
    |strain| {
        let mut frame = Frame {
            vertices: vec![],
            relative: vec![],
            reactions: vec![],
            segments: 32,
            gpu_ms: None,
            diagnostics: Diagnostics {
                peak_strain: strain as f32,
                ..Diagnostics::default()
            },
        };
        let ok = frame.qualify(false).is_ok() == ((strain as f32) < 0.001);
        frame.diagnostics.peak_residual = 0.001;
        ok && frame.qualify(true).is_err()
    }
);
audit!(
    p_hair_17,
    "P-HAIR-GPU-17",
    0x102F_7A11,
    "Transported follower detail is rotation equivariant",
    -PI,
    PI,
    PI / 2.,
    |angle| {
        let q = Quat::from_rotation_y(angle as f32);
        let root = Vec3::new(0., 0., 0.15);
        let e = [
            Vec3::X * 0.01,
            Vec3::NEG_Z * 0.017,
            Vec3::new(0., 0.003, -0.007),
        ];
        let p = follow(q * root, &e, &[q; 3]).unwrap();
        (p[3] - q * (root + e.iter().sum::<Vec3>())).length() < 0.00005
            && p.windows(2)
                .zip(e)
                .all(|(a, b)| (a[0].distance(a[1]) / b.length() - 1.).abs() < 0.0001)
    }
);
audit!(
    p_hair_18,
    "P-HAIR-GPU-18",
    0x102F_7A12,
    "Actor, clock, order and binary identity survive cache roundtrip",
    1.,
    44.,
    3.,
    |tag| {
        let mut w = PointCache::new(Vec::new(), 1, 2).unwrap();
        for f in [1., 2.] {
            w.write_frame(&vec![[f, tag as f32, 0.]; POINTS]).unwrap()
        }
        let mut b = w.finish().unwrap();
        let id = CacheKey::inspect(b"Juliana:24", &b).unwrap();
        let okay = id.verify(b"Lumi:24", &b).is_err()
            && id.verify(b"Juliana:30", &b).is_err()
            && id.verify(b"Juliana:24", &b[..b.len() - 1]).is_err();
        b[36] ^= 1;
        let changed = id.verify(b"Juliana:24", &b).is_err();
        b[32..36].copy_from_slice(&f32::NAN.to_le_bytes());
        okay && changed && CacheKey::inspect(b"Juliana:24", &b).is_err()
    }
);
audit!(
    p_hair_19,
    "P-HAIR-GPU-19",
    0x102F_7A13,
    "Connected part coverage rejects missing banks and invalid samples",
    0.0,
    1.0,
    0.25,
    |fraction| {
        let mut a = [fraction * 0.45; 101];
        a[43..58].fill(0.75);
        let ok = reference::part_width(&a, 50, 0.1).unwrap() == 1.5;
        a[..50].fill(0.75);
        let clipped = reference::part_width(&a, 50, 0.1).is_err();
        a[7] = f64::NAN;
        ok && clipped && reference::part_width(&a, 50, 0.1).is_err()
    }
);
audit!(
    p_hair_20,
    "P-HAIR-GPU-20",
    0x102F_7A14,
    "Contact release and bounded band clearance",
    0.001,
    0.004,
    0.002,
    |gap| {
        let a = [0.01055, 0.01055];
        let face = [DVec3::ZERO, DVec3::Z, DVec3::X];
        let p = DVec3::new(0.1, gap, 0.1);
        let (d, n) = ba_hair_gpu::signed_distance(p, face);
        let e = [p, p + DVec3::Z * 0.1];
        let low = face.map(|x| x - DVec3::Y * 0.01);
        aperture([0.009, 0.], a, 35e-6)
            && !aperture([0.01055, 0.], a, 35e-6)
            && (d - gap).abs() < 1e-10
            && n.y > 0.999
            && swept_triangle([e, e], [face, low], 35e-6) == Contact::Clear
    }
);

/// Rapidly translating and rotating scalp motion over a full second must keep
/// pinned roots exact, strand arc length within 0.1%, and all dynamics finite.
#[test]
fn moving_scalp_hair_stability() {
    use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};
    use ba_hair_gpu::Solver;

    if !gpu_available() {
        return;
    }
    let gpu = GpuContext::acquire().unwrap();
    property(r#gen::f64_range(0.04..=0.08), |_, orbit| {
        let orbit = orbit as f32;
        let length = 0.26f32;
        let dirs = [
            Vec3::X,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.35, -0.25, 0.9).normalize(),
        ];
        let rods: Vec<Rod> = dirs
            .iter()
            .enumerate()
            .map(|(i, dir)| {
                let root = Vec3::new(
                    if i % 2 == 0 { 0.012 } else { -0.012 },
                    if i < 2 { 0.008 } else { -0.008 },
                    0.02,
                );
                Rod::straight(
                    (0..=32)
                        .map(|j| (root + *dir * (length * j as f32 / 32.0)).to_array())
                        .collect(),
                )
            })
            .collect();
        let settings = Settings {
            air_density: 0.15,
            viscosity: 6.0,
            iterations: 10,
            substeps: 12,
            ..Default::default()
        };
        let mut solver = Solver::new_rods(
            &gpu.device,
            &gpu.queue,
            &rods,
            &Pose::default(),
            settings,
            None,
            None,
        )
        .unwrap();
        for frame in 1..=24 {
            let t = frame as f32 / 24.0;
            let axis = Vec3::new(0.25, 0.4, 0.88).normalize();
            let rotation = Quat::from_axis_angle(axis, 2.5 * t);
            let pose = Pose {
                origin: [
                    orbit * (std::f32::consts::TAU * t).sin(),
                    orbit * (std::f32::consts::TAU * t).cos(),
                    0.02 * (2.0 * std::f32::consts::TAU * t).sin(),
                ],
                rotation: rotation.to_array(),
                spheres: vec![],
                wind: [0.3, 0.0, 0.0],
            };
            let out = solver.advance(&pose).unwrap();
            assert_eq!(out.relative.len(), rods.len() * 33, "frame {frame}");
            assert_eq!(out.vertices.len(), rods.len() * 33, "frame {frame}");
            assert!(
                out.vertices.iter().flatten().all(|v| v.is_finite()),
                "frame {frame}: non-finite hair vertex"
            );
            assert!(
                out.relative.iter().flatten().all(|v| v.is_finite()),
                "frame {frame}: non-finite relative vertex"
            );
            assert!(
                out.reactions.iter().flatten().all(|v| v.is_finite()),
                "frame {frame}: non-finite root reaction"
            );
            let d = out.diagnostics;
            assert!(
                d.max_speed.is_finite() && d.max_speed < 30.0,
                "frame {frame}: runaway hair speed {}",
                d.max_speed
            );
            assert!(
                d.peak_strain < 0.0012,
                "frame {frame}: strain {}",
                d.peak_strain
            );
            for (index, rod) in rods.iter().enumerate() {
                let start = index * 33;
                let rest_root = Vec3::from(rod.points[0]);
                let expected_relative = (rotation * rest_root).to_array();
                for axis in 0..3 {
                    assert!(
                        (out.relative[start][axis] - expected_relative[axis]).abs() < 1e-4,
                        "frame {frame} rod {index}: root relative drift"
                    );
                }
                let expected_root = pose.world_point(rod.points[0]);
                let got = out.vertices[start];
                let root_error =
                    Vec3::new(got[0], got[1], got[2]).distance(Vec3::from(expected_root));
                assert!(
                    root_error < 1e-4,
                    "frame {frame} rod {index}: root pin drift {root_error}"
                );
                let rest_length: f32 = rod.lengths().iter().map(|&l| l as f32).sum();
                let mut arc = 0.0f32;
                for j in 0..32 {
                    let a = out.vertices[start + j];
                    let b = out.vertices[start + j + 1];
                    let seg = Vec3::new(a[0], a[1], a[2]).distance(Vec3::new(b[0], b[1], b[2]));
                    arc += seg;
                }
                let rel = arc / rest_length - 1.0;
                assert!(
                    rel.abs() < 0.0015,
                    "frame {frame} rod {index}: arc length error {rel}"
                );
            }
        }
    })
    .runs(2)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-HAIR-GPU-22")
    .title("Moving and rotating scalp keeps roots pinned and strand length within tolerance")
    .seed(0x102F_7A16)
    .check();
}

/// Empty and single-segment strand boundaries fail closed or simulate without
/// panics, preserving the single edge under a moving rigid root.
#[test]
fn hair_empty_and_single_segment_boundaries() {
    use ba_hair_gpu::{Groom, GroomSettings};

    let empty = Groom::from_strands(&[], 40e-6, 8e-6).unwrap_err();
    assert!(
        empty.to_string().contains("strand") || empty.to_string().contains("offsets"),
        "unexpected empty-strand error: {empty}"
    );
    let one_point = Groom::from_strands(&[vec![[0.0, 0.0, 0.0]]], 40e-6, 8e-6).unwrap_err();
    assert!(
        one_point.to_string().contains("strand"),
        "unexpected one-point error: {one_point}"
    );
    let collapsed =
        Groom::from_strands(&[vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], 40e-6, 8e-6).unwrap_err();
    assert!(
        collapsed.to_string().contains("zero-length"),
        "unexpected zero-length error: {collapsed}"
    );
    let two_point = Rod::straight(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.05]]);
    assert!(two_point.validate().is_err());
    assert_eq!(two_point.lengths().len(), 1);

    let single =
        Groom::from_strands(&[vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.05]]], 40e-6, 8e-6).unwrap();
    assert_eq!(single.strand_count(), 1);
    assert_eq!(single.point_count(), 2);
    assert_eq!(single.edge_count(), 1);
    assert_eq!(single.max_strand_len(), 2);
    assert_eq!(single.bindings.len(), 1);

    let settings = GroomSettings {
        gravity: [0.0; 3],
        air_density: 0.0,
        wind: [0.0; 3],
        wind_turbulence: 0.0,
        root_stiffness: 1.0,
        bend_compliance: 1e-6,
        twist_compliance: 1e-6,
        damping: 8.0,
        angular_damping: 8.0,
        substeps: 8,
        iterations: 8,
        ..Default::default()
    };
    single_moving_edge_gpu(&single, settings);
}

fn single_moving_edge_gpu(single: &ba_hair_gpu::Groom, settings: ba_hair_gpu::GroomSettings) {
    use ba_hair_gpu::{Colliders, GroomSolver, RigidFrame, StepInput};
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    let mut solver = GroomSolver::new(
        &gpu.device,
        &gpu.queue,
        single,
        settings,
        RigidFrame::default(),
        None,
    )
    .unwrap();
    let colliders = Colliders::default();
    for frame in 1..=10 {
        let angle = 0.22 * frame as f32;
        let rigid = RigidFrame {
            origin: [0.01 * frame as f32, -0.006 * frame as f32, 0.02],
            rotation: Quat::from_rotation_z(angle).to_array(),
        };
        let input = StepInput {
            rigid,
            ..StepInput::new(&colliders)
        };
        let out = solver.step(&input).unwrap();
        assert_eq!(out.points.len(), 2);
        assert_eq!(out.orientations.len(), 1);
        assert!(
            out.points.iter().flatten().all(|v| v.is_finite()),
            "frame {frame}: non-finite single-segment state"
        );
        let expected_root = rigid.world_point([0.0, 0.0, 0.0]);
        let root_error = Vec3::from(out.points[0]).distance(Vec3::from(expected_root));
        assert!(root_error < 2e-5, "frame {frame}: root error {root_error}");
        let length = Vec3::from(out.points[1]).distance(Vec3::from(out.points[0]));
        assert!(
            (length / 0.05 - 1.0).abs() < 1e-3,
            "frame {frame}: single edge stretched to {length}"
        );
        assert!(
            out.diagnostics.peak_strain < 1e-3,
            "frame {frame}: peak strain {}",
            out.diagnostics.peak_strain
        );
    }
}

/// Horizontal rods sharing an anchor model a tied tuft. In still air the
/// first step must sag below rest, and a duplicate guide must not depend on
/// which side of an unrelated guide it occupies in the batch.
#[tear_pbt::test(profile = "pr")]
fn tied_guides() {
    use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};
    use ba_hair_gpu::Solver;
    if !gpu_available() {
        return;
    }
    let gpu = GpuContext::acquire().unwrap();
    property(r#gen::f64_range(0.26..=0.42), |_, length| {
        let rod = |dir: Vec3| {
            Rod::straight(
                (0..=32)
                    .map(|i| (dir * (i as f32 * length as f32 / 32.)).to_array())
                    .collect(),
            )
        };
        let rods = [rod(Vec3::X), rod(Vec3::Y), rod(Vec3::X)];
        let pose = Pose::default();
        let settings = Settings {
            air_density: 0.,
            viscosity: 5.,
            iterations: 7,
            substeps: 10,
            ..Default::default()
        };
        let mut solver =
            Solver::new_rods(&gpu.device, &gpu.queue, &rods, &pose, settings, None, None).unwrap();
        let f = solver.advance(&pose).unwrap();
        prop_assert_eq!(f.relative.len(), 99);
        prop_assert_eq!(&f.relative[..33], &f.relative[66..]);
        for guide in f.relative.as_chunks::<33>().0 {
            prop_assert_eq!(guide[0], [0.; 3]);
            prop_assert!(guide[32][2] < 0.);
            let arc = guide
                .windows(2)
                .map(|w| Vec3::from(w[0]).distance(Vec3::from(w[1])))
                .sum::<f32>();
            prop_assert!((f64::from(arc) / length - 1.).abs() < 0.001);
        }
    })
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-HAIR-GPU-21")
    .seed(0x0510_0227)
    .check();
}
