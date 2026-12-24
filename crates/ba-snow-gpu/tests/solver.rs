//! GPU physics checks. Skipped only where no adapter exists.
use ba_fluid_gpu::collider::{ColliderKeyframe, ColliderShape};
use ba_snow_gpu::{
    PowderConfig, SnowCollider, SnowConfig, SnowMaterial, SnowParticle, SnowSceneConfig, SnowSession,
    SnowSolver, Volume, VolumeShape,
};
use bytemuck::Zeroable;

fn gpu() -> bool {
    let ok = ba_fluid_gpu::gpu_context::gpu_available();
    if !ok {
        eprintln!("no GPU adapter; skipped");
    }
    ok
}

fn block(min: [f32; 3], max: [f32; 3], spacing: f32, v: [f32; 3]) -> Vec<SnowParticle> {
    let n: [u32; 3] = std::array::from_fn(|k| ((max[k] - min[k]) / spacing).round() as u32);
    let mut out = Vec::new();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = [x, y, z];
                out.push(SnowParticle {
                    position: std::array::from_fn(|k| min[k] + (i[k] as f32 + 0.5) * spacing),
                    fill: 1.0,
                    velocity: v,
                    overburden: (n[2] - z) as f32 * spacing,
                    ..Zeroable::zeroed()
                });
            }
        }
    }
    out
}

fn ground() -> SnowCollider {
    SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
}

fn mean(p: &[SnowParticle], f: impl Fn(&SnowParticle) -> f32) -> f32 {
    p.iter().map(|p| f64::from(f(p))).sum::<f64>() as f32 / p.len() as f32
}

#[test]
fn free_fall_and_drift_are_exact() {
    if !gpu() {
        return;
    }
    let mut s = SnowSolver::new(SnowConfig {
        cell: 0.02,
        min: [-0.5, -0.5, -1.0],
        max: [0.8, 0.5, 1.0],
        ..Default::default()
    })
    .unwrap();
    let points = block([-0.1, -0.1, 0.4], [0.1, 0.1, 0.6], 0.01, [1.0, 0.0, 0.0]);
    s.add(&points, false).unwrap();
    for _ in 0..6 {
        let stats = s.step_frame().unwrap();
        assert_eq!(stats.particles as usize, points.len());
        assert_eq!(stats.escaped, 0);
    }
    let out = s.read_particles().unwrap();
    let t = 6.0 / 24.0;
    let (vx, vz) = (mean(&out, |p| p.velocity[0]), mean(&out, |p| p.velocity[2]));
    let (x, z) = (mean(&out, |p| p.position[0]), mean(&out, |p| p.position[2]));
    eprintln!("v {vx} {vz} x {x} z {z} stats {:?}", s.stats());
    assert!((vx - 1.0).abs() < 2e-3, "{vx}");
    assert!((vz + 9.81 * t).abs() < 5e-3, "{vz}");
    assert!((x - t).abs() < 1e-3, "{x}");
    assert!((z - (0.5 - 0.5 * 9.81 * t * t)).abs() < 3e-3, "{z}");
}

#[test]
fn a_resting_cover_stays_put_and_costs_nothing() {
    if !gpu() {
        return;
    }
    let mut s = SnowSolver::new(SnowConfig {
        cell: 0.02,
        colliders: vec![ground()],
        ..Default::default()
    })
    .unwrap();
    let points = block([-0.6, -0.6, 0.0], [0.6, 0.6, 0.2], 0.01, [0.0; 3]);
    s.add(&points, true).unwrap();
    let stats = s.step_frame().unwrap();
    eprintln!("{stats:?}");
    assert_eq!(stats.active, 0);
    let mut top: f32 = 0.0;
    for p in s.read_particles().unwrap() {
        top = top.max(p.position[2]);
    }
    assert!((top - 0.195).abs() < 1e-4);
}

#[test]
fn a_dropped_block_lands_and_comes_to_rest() {
    if !gpu() {
        return;
    }
    let mut s = SnowSolver::new(SnowConfig {
        cell: 0.02,
        colliders: vec![ground()],
        ..Default::default()
    })
    .unwrap();
    let points = block([-0.15, -0.15, 0.3], [0.15, 0.15, 0.6], 0.01, [0.0; 3]);
    s.add(&points, false).unwrap();
    for f in 0..48 {
        let stats = s.step_frame().unwrap();
        if f % 6 == 0 {
            let out = s.read_particles().unwrap();
            eprintln!(
                "f{f} z {:.3} min {:.3} vmax {:.3} active {} grid {} limited {} comp {:.3} dmg {:.3} sub {} sorts {}",
                mean(&out, |p| p.position[2]),
                out.iter().map(|p| p.position[2]).fold(9.0, f32::min),
                stats.max_speed,
                stats.active,
                stats.grid_blocks,
                stats.limited,
                mean(&out, |p| p.compaction),
                mean(&out, |p| p.damage),
                stats.substeps,
                stats.sorts
            );
        }
    }
    let out = s.read_particles().unwrap();
    assert_eq!(out.len(), points.len());
    let z = mean(&out, |p| p.position[2]);
    assert!((0.06..0.18).contains(&z), "{z}");
    assert!(out.iter().all(|p| p.position[2] > -0.012));
    assert_eq!(s.stats().active, 0, "must fall asleep");
}

#[test]
fn a_press_leaves_a_print_with_a_raised_rim() {
    if !gpu() {
        return;
    }
    let key = |frame, z| ColliderKeyframe {
        frame,
        translation: [0.0, 0.0, z],
        rotation: [0.0, 0.0, 0.0, 1.0],
    };
    let foot = SnowCollider::new(
        "foot",
        ColliderShape::Box {
            center: [0.0, 0.0, 0.05],
            half_extents: [0.06, 0.1, 0.05],
        },
    )
    .keys(vec![
        key(0, 0.22),
        key(8, 0.06),
        key(12, 0.06),
        key(20, 0.3),
    ]);
    let mut s = SnowSolver::new(SnowConfig {
        cell: 0.0125,
        colliders: vec![ground(), foot],
        // Loosely bonded snow gives way sideways; settled snow mostly compacts.
        materials: vec![SnowMaterial {
            displacement: 0.95,
            cohesion: 800.0,
            tensile: 600.0,
            ..SnowMaterial::packed()
        }],
        ..Default::default()
    })
    .unwrap();
    let h = 0.0125 * 0.5;
    let points = block([-0.4, -0.4, 0.0], [0.4, 0.4, 0.2], h, [0.0; 3]);
    let before = points.len();
    s.add(&points, true).unwrap();
    for _ in 0..30 {
        let st = s.step_frame().unwrap();
        eprintln!(
            "active {} vmax {:.2} limited {}",
            st.active, st.max_speed, st.limited
        );
    }
    let out = s.read_particles().unwrap();
    assert_eq!(out.len(), before);
    let top = |x0: f32, x1: f32| {
        out.iter()
            .filter(|p| {
                p.position[0].abs() >= x0 && p.position[0].abs() < x1 && p.position[1].abs() < 0.05
            })
            .map(|p| p.position[2])
            .fold(0.0, f32::max)
    };
    let floor = top(0.0, 0.04);
    let rim = top(0.075, 0.14);
    let far = top(0.3, 0.38);
    for (z0, z1) in [(0.0, 0.03), (0.03, 0.06), (0.06, 0.09), (0.09, 0.12)] {
        let layer: Vec<_> = out
            .iter()
            .filter(|p| {
                p.position[0].abs() < 0.04
                    && p.position[1].abs() < 0.05
                    && p.position[2] >= z0
                    && p.position[2] < z1
            })
            .copied()
            .collect();
        let density = layer.len() as f32 * h * h * h / (0.08 * 0.1 * 0.03);
        eprintln!(
            "z {z0} density {density:.3} comp {:.3} dmg {:.3} over {:.3}",
            mean(&layer, |p| p.compaction),
            mean(&layer, |p| p.damage),
            mean(&layer, |p| p.overburden)
        );
    }
    let inside = out
        .iter()
        .filter(|p| p.position[0].abs() < 0.04 && p.position[1].abs() < 0.05);
    let pressed = inside.clone().map(|p| p.compaction).sum::<f32>() / inside.count() as f32;
    eprintln!("floor {floor:.4} rim {rim:.4} far {far:.4} compaction {pressed:.3}");
    assert!((0.05..0.08).contains(&floor), "print depth");
    assert!(pressed > 0.35, "pressed snow densifies");
    assert!(rim > far, "displaced snow rises");
    assert!((far - 0.2).abs() < 0.006, "untouched snow stays");
}

#[test]
fn the_surface_is_closed_and_encloses_the_snow() {
    if !gpu() {
        return;
    }
    let mut s = SnowSolver::new(SnowConfig {
        cell: 0.02,
        colliders: vec![ground()],
        ..Default::default()
    })
    .unwrap();
    s.add(
        &block([-0.3, -0.2, 0.0], [0.3, 0.2, 0.2], 0.01, [0.0; 3]),
        true,
    )
    .unwrap();
    s.step_frame().unwrap();
    let mesh = s.mesh().unwrap();
    assert_eq!(mesh.positions.len(), mesh.surface.len());
    let mut edges = std::collections::HashMap::new();
    let mut volume = 0.0;
    let mut facing = 0.0;
    for t in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = [0, 1, 2].map(|k| glam::Vec3::from(mesh.positions[t[k] as usize]));
        volume += f64::from(a.dot(b.cross(c))) / 6.0;
        facing += (b - a)
            .cross(c - a)
            .normalize_or_zero()
            .dot(mesh.normals[t[0] as usize].into());
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            *edges.entry((t[i], t[j])).or_insert(0) += 1;
            *edges.entry((t[j], t[i])).or_insert(0) -= 1;
        }
    }
    let top: Vec<f32> = mesh
        .positions
        .iter()
        .filter(|p| p[2] > 0.15 && p[0].abs() < 0.2 && p[1].abs() < 0.1)
        .map(|p| p[2])
        .collect();
    let (lo, hi) = top
        .iter()
        .fold((9.0f32, 0.0f32), |(a, b), z| (a.min(*z), b.max(*z)));
    eprintln!(
        "verts {} tris {} volume {volume:.5} facing {:.4} top {lo:.5}..{hi:.5}",
        mesh.positions.len(),
        mesh.indices.len() / 3,
        facing / (mesh.indices.len() / 3) as f32
    );
    assert!(edges.values().all(|n| *n == 0), "closed manifold");
    assert!((volume - 0.048).abs() < 0.003, "{volume}");
    assert!(facing > 0.0);
    assert!(hi - lo < 0.0005, "an untouched top is flat");
}

#[test]
fn a_rolling_wheel_leaves_a_continuous_track() {
    if !gpu() {
        return;
    }
    let (r, x0, x1, n) = (0.3f32, -0.7f32, 0.7f32, 40);
    let lie = glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let keys = (0..=n)
        .map(|f| {
            let x = x0 + (x1 - x0) * f as f32 / n as f32;
            ColliderKeyframe {
                frame: f,
                translation: [x, 0.0, r + 0.03],
                rotation: (glam::Quat::from_rotation_y((x - x0) / r) * lie).to_array(),
            }
        })
        .collect();
    let wheel = SnowCollider::new(
        "wheel",
        ColliderShape::Cylinder {
            center: [0.0; 3],
            radius: r,
            half_height: 0.08,
        },
    )
    .keys(keys)
    .grip(0.4, 0.0);
    let mut s = SnowSolver::new(SnowConfig {
        cell: 0.02,
        min: [-1.1, -0.4, -0.1],
        max: [1.1, 0.4, 0.8],
        colliders: vec![ground(), wheel],
        ..Default::default()
    })
    .unwrap();
    s.add(
        &block([-0.6, -0.3, 0.0], [0.6, 0.3, 0.14], 0.01, [0.0; 3]),
        true,
    )
    .unwrap();
    for _ in 0..n + 4 {
        s.step_frame().unwrap();
    }
    let out = s.read_particles().unwrap();
    let tops: Vec<f32> = (0..10)
        .map(|k| {
            let x = -0.5 + 0.1 * k as f32;
            out.iter()
                .filter(|p| (p.position[0] - x).abs() < 0.03 && p.position[1].abs() < 0.04)
                .map(|p| p.position[2])
                .fold(0.0, f32::max)
        })
        .collect();
    eprintln!("track {tops:?}");
    assert!(tops.iter().all(|t| *t < 0.08), "{tops:?}");
}

#[test]
fn snow_with_powder_in_the_air_still_comes_to_rest() {
    if !gpu() {
        return;
    }
    let shape = |min, max, at_rest| Volume {
        shape: VolumeShape::Box { min, max },
        velocity: [0.0; 3],
        material: 0,
        at_rest,
    };
    let mut s = SnowSession::new(SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.025,
            colliders: vec![ground()],
            ..Default::default()
        },
        volumes: vec![
            shape([-0.6, -0.6, 0.0], [0.6, 0.6, 0.12], true),
            shape([-0.12, -0.12, 0.5], [0.12, 0.12, 0.7], false),
        ],
        powder: Some(PowderConfig::default()),
        ..Default::default()
    })
    .unwrap();
    let mut woken = 0;
    for _ in 0..60 {
        woken = s.step().unwrap().active.max(woken);
    }
    assert!(woken > 0);
    assert_eq!(s.solver().stats().active, 0, "must fall asleep");
}