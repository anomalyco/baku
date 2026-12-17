//! P-RIGID-GPU: properties of the GPU rigid-body bake solver.
//!
//! Hardware properties reuse the process-wide `ba-fluid-gpu` `GpuContext` device and
//! skip cleanly when no `wgpu` adapter exists (the Baku GPU opt-in convention).
//! Pure estimation runs even without an adapter.
//!
//! Covers:
//! - **P-RIGID-GPU-1**: free fall follows gravity regardless of shape/mass, keeps
//!   the unmodified start pose, leaves static bodies fixed and moves only vertically.
//! - **P-RIGID-GPU-2**: restitution returns a localized bounce whose apex grows with
//!   the coefficient, stays below the release height and never tunnels through the floor.
//! - **P-RIGID-GPU-3**: Coulomb friction stops a sliding flat box and locks it against
//!   creep, while resting bodies stay put and a frictionless floor preserves speed.
//! - **P-RIGID-GPU-4**: repeated solves of the same scene on one device are bit-identical.
//! - **P-RIGID-GPU-5**: a thin, fast projectile never crosses the near face of a floor or wall.
//! - **P-RIGID-GPU-6**: a vertical box stack settles without collapsing, interpenetrating,
//!   gaining energy or sliding apart.
//! - **P-RIGID-GPU-7**: `estimate_bytes` and `solve` reject over-budget settings and
//!   `solve` accepts a setting with headroom.

use std::sync::{Arc, OnceLock};

use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};
use ba_rigid_gpu::{Body, Pose, Settings, Shape, estimate_bytes, solve};
use glam::{Quat, Vec3};
use tear_pbt::prelude::*;

fn gpu() -> Option<Arc<GpuContext>> {
    static GPU: OnceLock<Option<Arc<GpuContext>>> = OnceLock::new();
    GPU.get_or_init(|| {
        if gpu_available() {
            GpuContext::acquire().ok()
        } else {
            None
        }
    })
    .clone()
}

fn finite(pose: &Pose) -> bool {
    pose.position.is_finite() && pose.rotation.is_finite()
}

fn pose_bits_equal(a: Pose, b: Pose) -> bool {
    a.position
        .to_array()
        .iter()
        .zip(b.position.to_array().iter())
        .all(|(x, y)| x.to_bits() == y.to_bits())
        && a.rotation
            .to_array()
            .iter()
            .zip(b.rotation.to_array().iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn p_rigid_free_fall() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-RIGID-GPU-1] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((
            r#gen::f64_range(3.0..=5.0),
            r#gen::f64_range(5.0..=12.0),
            r#gen::u32_range(10..=20),
            r#gen::u32_range(4..=8),
            r#gen::u32_range(0..=1),
        )),
        |_cx, (z0, g, frames, substeps, kind)| {
            let z0 = z0 as f32;
            let g = g as f32;
            let shape = if kind == 0 {
                Shape::Sphere { radius: 0.1 }
            } else {
                Shape::Box {
                    half: Vec3::new(0.1, 0.15, 0.08),
                }
            };
            let moving_pos = Vec3::new(0.0, 0.0, z0);
            let mut moving = Body::new(shape.clone(), moving_pos, 1.0);
            moving.linear_damping = 0.0;
            moving.angular_damping = 0.0;
            let static_pos = Vec3::new(4.0, 1.0, z0);
            let fixed = Body::new(shape, static_pos, 0.0);
            let bodies = vec![moving.clone(), fixed];
            let settings = Settings {
                frames,
                fps: 60.0,
                gravity: Vec3::new(0.0, 0.0, -g),
                substeps,
                iterations: 4,
                ..Settings::default()
            };
            let out = solve(&gpu.device, &gpu.queue, &bodies, settings)
                .expect("free-fall solve must succeed");
            prop_assert_eq!(out.len(), frames as usize);
            prop_assert_eq!(
                out[0][0],
                Pose {
                    position: moving_pos,
                    rotation: Quat::IDENTITY,
                }
            );
            let t = (frames - 1) as f32 / settings.fps;
            let expected_z = z0 - 0.5 * g * t * t;
            let tolerance = 0.02 + 0.01 * g * t * t;
            let mut last_z = z0;
            for (frame, poses) in out.iter().enumerate() {
                prop_assert_eq!(poses.len(), 2);
                prop_assert!(finite(&poses[0]), "non-finite moving pose at frame {frame}");
                prop_assert!(finite(&poses[1]), "non-finite static pose at frame {frame}");
                let p = poses[0].position;
                prop_assert!(
                    p.x.abs() <= 1e-4 && p.y.abs() <= 1e-4,
                    "free fall drifted horizontally at frame {frame}: {p:?}"
                );
                prop_assert!(
                    p.z <= last_z + 1e-4,
                    "free fall rose at frame {frame}: {} -> {}",
                    last_z,
                    p.z
                );
                last_z = p.z;
                let s = poses[1].position;
                prop_assert!(
                    (s - static_pos).length() <= 1e-4,
                    "static body moved at frame {frame}: {s:?}"
                );
            }
            let final_z = out.last().unwrap()[0].position.z;
            prop_assert!(
                (final_z - expected_z).abs() <= tolerance,
                "free-fall height {} differs from {expected_z} by more than {tolerance}",
                final_z
            );
        },
    )
    .property_id("P-RIGID-GPU-1")
    .title("Free fall integrates gravity while keeping start, static bodies and the vertical axis")
    .seed(0x051D_0001)
    .runs(6)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

const BALL_RADIUS: f32 = 0.12;
const DROP_FPS: f32 = 60.0;
const DROP_FRAMES: u32 = 90;

fn drop_run(gpu: &GpuContext, drop: f32, restitution: f32) -> Vec<Vec<Pose>> {
    let mut ball = Body::new(
        Shape::Sphere {
            radius: BALL_RADIUS,
        },
        Vec3::new(0.0, 0.0, BALL_RADIUS + drop),
        1.0,
    );
    ball.friction = 0.0;
    ball.restitution = restitution;
    ball.linear_damping = 0.0;
    ball.angular_damping = 0.0;
    let mut floor = Body::new(
        Shape::Box {
            half: Vec3::new(2.0, 2.0, 0.1),
        },
        Vec3::new(0.0, 0.0, -0.1),
        0.0,
    );
    floor.friction = 0.0;
    floor.restitution = restitution;
    let settings = Settings {
        frames: DROP_FRAMES,
        fps: DROP_FPS,
        gravity: Vec3::new(0.0, 0.0, -9.81),
        substeps: 8,
        iterations: 8,
        ..Settings::default()
    };
    solve(&gpu.device, &gpu.queue, &[ball, floor], settings).expect("drop solve must succeed")
}

#[test]
fn p_rigid_restitution() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-RIGID-GPU-2] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((r#gen::f64_range(0.5..=1.0), r#gen::f64_range(0.45..=0.85))),
        |_cx, (drop, restitution)| {
            let drop = drop as f32;
            let e = restitution as f32;
            let bouncy = drop_run(&gpu, drop, e);
            let dead = drop_run(&gpu, drop, 0.0);
            prop_assert_eq!(bouncy.len(), DROP_FRAMES as usize);
            prop_assert_eq!(dead.len(), DROP_FRAMES as usize);
            let zs = |run: &[Vec<Pose>]| -> Vec<f32> {
                run.iter().map(|poses| poses[0].position.z).collect()
            };
            let bouncy_z = zs(&bouncy);
            let dead_z = zs(&dead);
            prop_assert!(bouncy.iter().flatten().all(finite));
            prop_assert!(dead.iter().flatten().all(finite));
            prop_assert!(
                bouncy_z.iter().all(|&z| z >= BALL_RADIUS - 1e-4),
                "bouncy ball tunneled below the floor top: {bouncy_z:?}"
            );
            prop_assert!(
                dead_z.iter().all(|&z| z >= BALL_RADIUS - 1e-4),
                "inelastic ball tunneled below the floor top: {dead_z:?}"
            );
            // A global minimum may be the final resting pose. Locate the
            // first impact independently from the analytic fall time.
            let impact = ((2.0 * drop / 9.81).sqrt() * DROP_FPS).ceil() as usize;
            let bouncy_min = impact;
            let dead_min = impact;
            prop_assert!(
                bouncy_z[bouncy_min] <= BALL_RADIUS + 0.1,
                "bouncy ball never reached the floor: min {}",
                bouncy_z[bouncy_min]
            );
            prop_assert!(
                dead_z[dead_min] <= BALL_RADIUS + 0.1,
                "inelastic ball never reached the floor: min {}",
                dead_z[dead_min]
            );
            let bouncy_peak = bouncy_z[bouncy_min..]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let dead_peak = dead_z[dead_min..]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            prop_assert!(
                (bouncy_peak - (BALL_RADIUS + e * e * drop)).abs() < 0.025
                    && bouncy_peak > dead_peak + 0.03,
                "restitution {e} did not rebound: bouncy apex {bouncy_peak}, dead apex {dead_peak}"
            );
            prop_assert!(
                bouncy_peak <= BALL_RADIUS + drop + 0.05,
                "restitution {e} gained energy: apex {bouncy_peak} above release {}",
                BALL_RADIUS + drop
            );
            prop_assert!(
                dead_peak <= BALL_RADIUS + 0.08,
                "zero restitution bounced too high: {dead_peak}"
            );
        },
    )
    .property_id("P-RIGID-GPU-2")
    .title(
        "Restitution rebounds, preserves energy bound and does not tunnel; zero restitution rests",
    )
    .seed(0x051D_0002)
    .runs(4)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

fn slide_run(gpu: &GpuContext, mu: f32, vx: f32, frames: u32) -> Vec<Vec<Pose>> {
    let mut floor = Body::new(
        Shape::Box {
            half: Vec3::new(4.0, 4.0, 0.1),
        },
        Vec3::new(0.0, 0.0, -0.1),
        0.0,
    );
    floor.friction = mu;
    let mut slider = Body::new(
        Shape::Box {
            half: Vec3::new(0.3, 0.3, 0.1),
        },
        Vec3::new(0.0, 0.0, 0.1),
        1.0,
    );
    slider.friction = mu;
    slider.restitution = 0.0;
    slider.velocity = Vec3::new(vx, 0.0, 0.0);
    slider.linear_damping = 0.0;
    slider.angular_damping = 0.0;
    let mut rester = Body::new(
        Shape::Box {
            half: Vec3::new(0.3, 0.3, 0.1),
        },
        Vec3::new(-3.0, 0.0, 0.1),
        1.0,
    );
    rester.friction = mu;
    rester.restitution = 0.0;
    rester.linear_damping = 0.0;
    rester.angular_damping = 0.0;
    let settings = Settings {
        frames,
        fps: 60.0,
        gravity: Vec3::new(0.0, 0.0, -9.81),
        substeps: 10,
        iterations: 8,
        ..Settings::default()
    };
    solve(&gpu.device, &gpu.queue, &[floor, slider, rester], settings)
        .expect("friction solve must succeed")
}

#[test]
fn p_rigid_friction_cutoff() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-RIGID-GPU-3] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    const FRAMES: u32 = 90;
    property(
        r#gen::tuple((
            r#gen::f64_range(0.6..=1.2),
            r#gen::f64_range(1.5..=2.5),
        )),
        |_cx, (mu, vx)| {
            let mu = mu as f32;
            let vx = vx as f32;
            let slide = slide_run(&gpu, mu, vx, FRAMES);
            let free = slide_run(&gpu, 0.0, vx, FRAMES);
            prop_assert_eq!(slide.len(), FRAMES as usize);
            prop_assert_eq!(free.len(), FRAMES as usize);
            prop_assert!(slide.iter().flatten().all(finite));
            prop_assert!(free.iter().flatten().all(finite));
            let t = (FRAMES - 1) as f32 / 60.0;
            let free_disp = free.last().unwrap()[1].position.x;
            prop_assert!(
                (free_disp - vx * t).abs() <= 0.03 * vx * t + 0.02,
                "frictionless slide traveled {free_disp}, expected about {}",
                vx * t
            );
            let disp = slide.last().unwrap()[1].position.x;
            prop_assert!(
                disp > 0.02,
                "sliding box never moved: displacement {disp}"
            );
            prop_assert!(
                disp < free_disp * 0.85,
                "friction {mu} did not shorten the slide: {disp} vs frictionless {free_disp}"
            );
            let locked = slide.last().unwrap()[1].position.x
                - slide[(FRAMES - 11) as usize][1].position.x;
            prop_assert!(
                locked.abs() < 5e-3,
                "friction {mu} left residual creep of {locked} in the last 10 frames"
            );
            let rester_start = Vec3::new(-3.0, 0.0, 0.1);
            for (frame, poses) in slide.iter().enumerate() {
                for body in [1, 2] {
                    let p = poses[body].position;
                    prop_assert!(p.z >= 0.0, "box sank through the floor at frame {frame}: {p:?}");
                }
                let r = poses[2].position;
                prop_assert!(
                    (r.x - rester_start.x).abs() < 0.01
                        && (r.y - rester_start.y).abs() < 0.01
                        && (r.z - rester_start.z).abs() < 0.05,
                    "resting box crept on friction {mu} at frame {frame}: {r:?}"
                );
            }
        },
    )
    .property_id("P-RIGID-GPU-3")
    .title("Friction damps sliding to a locked rest without moving resting bodies or damping frictionless motion")
    .seed(0x051D_0003)
    .runs(4)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

fn determinism_bodies(t: f32) -> Vec<Body> {
    let mut floor = Body::new(
        Shape::Box {
            half: Vec3::new(4.0, 4.0, 0.1),
        },
        Vec3::new(0.0, 0.0, -0.1),
        0.0,
    );
    floor.friction = 0.6;
    let mut ball = Body::new(
        Shape::Sphere { radius: 0.2 },
        Vec3::new(-0.4 - 0.1 * t, 0.0, 0.6 + 0.2 * t),
        1.0,
    );
    ball.velocity = Vec3::new(0.2 * t, -0.1, -0.3);
    ball.angular_velocity = Vec3::new(0.5, 0.2 * t, 0.1);
    ball.friction = 0.6;
    let mut lower = Body::new(
        Shape::Box {
            half: Vec3::new(0.25, 0.25, 0.25),
        },
        Vec3::new(0.5, 0.1 * t, 0.3),
        1.0,
    );
    lower.rotation = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.1 * t);
    lower.friction = 0.6;
    let mut upper = Body::new(
        Shape::Box {
            half: Vec3::new(0.25, 0.25, 0.25),
        },
        Vec3::new(0.5, 0.1 * t, 0.85),
        1.0,
    );
    upper.rotation = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), 0.15 * t);
    upper.angular_velocity = Vec3::new(0.0, 0.3 * t, 0.0);
    upper.friction = 0.6;
    vec![floor, ball, lower, upper]
}

#[test]
fn p_rigid_determinism() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-RIGID-GPU-4] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(r#gen::f64_range(0.0..=1.0), |_cx, t| {
        let bodies = determinism_bodies(t as f32);
        let initial: Vec<Pose> = bodies
            .iter()
            .map(|b| Pose {
                position: b.position,
                rotation: b.rotation,
            })
            .collect();
        let settings = Settings {
            frames: 30,
            fps: 60.0,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            substeps: 8,
            iterations: 6,
            ..Settings::default()
        };
        let first = solve(&gpu.device, &gpu.queue, &bodies, settings)
            .expect("first deterministic solve must succeed");
        let second = solve(&gpu.device, &gpu.queue, &bodies, settings)
            .expect("second deterministic solve must succeed");
        prop_assert_eq!(first.len(), 30);
        prop_assert_eq!(second.len(), 30);
        for (index, _) in bodies.iter().enumerate() {
            prop_assert!(
                pose_bits_equal(first[0][index], initial[index]),
                "body {index} start pose changed"
            );
        }
        prop_assert!(
            first.iter().flatten().all(finite),
            "determinism scene produced a non-finite pose"
        );
        for (frame, (a, b)) in first.iter().zip(&second).enumerate() {
            prop_assert_eq!(a.len(), bodies.len());
            prop_assert_eq!(b.len(), bodies.len());
            for (index, (pa, pb)) in a.iter().zip(b).enumerate() {
                prop_assert!(
                    pose_bits_equal(*pa, *pb),
                    "body {index} diverged bitwise at frame {frame}: {pa:?} vs {pb:?}"
                );
            }
        }
        let moved = first
            .last()
            .unwrap()
            .iter()
            .zip(&initial)
            .any(|(p, start)| (p.position - start.position).length() > 0.01);
        prop_assert!(moved, "determinism scene did not move");
    })
    .property_id("P-RIGID-GPU-4")
    .title("Repeated solves on one device are bit-identical including free rotation and contacts")
    .seed(0x051D_0004)
    .runs(5)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_rigid_no_tunnel() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-RIGID-GPU-5] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((
            r#gen::u32_range(0..=1),
            r#gen::f64_range(40.0..=120.0),
            r#gen::f64_range(0.03..=0.06),
            r#gen::f64_range(0.02..=0.04),
            r#gen::u32_range(1..=3),
        )),
        |_cx, (orientation, speed, radius, thickness, substeps)| {
            let horizontal = orientation == 1;
            let speed = speed as f32;
            let radius = radius as f32;
            let thickness = thickness as f32;
            let (start, velocity, obstacle_pos, obstacle_half) = if horizontal {
                (
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(speed, 0.0, 0.0),
                    Vec3::new(1.0 + 0.5 * thickness, 0.0, 0.0),
                    Vec3::new(0.5 * thickness, 2.0, 2.0),
                )
            } else {
                (
                    Vec3::new(0.0, 0.0, 0.5),
                    Vec3::new(0.0, 0.0, -speed),
                    Vec3::new(0.0, 0.0, -0.5 * thickness),
                    Vec3::new(2.0, 2.0, 0.5 * thickness),
                )
            };
            let mut ball = Body::new(Shape::Sphere { radius }, start, 1.0);
            ball.velocity = velocity;
            ball.friction = 0.0;
            ball.restitution = 0.0;
            ball.linear_damping = 0.0;
            ball.angular_damping = 0.0;
            let obstacle = Body::new(
                Shape::Box {
                    half: obstacle_half,
                },
                obstacle_pos,
                0.0,
            );
            let settings = Settings {
                frames: 15,
                fps: 60.0,
                gravity: Vec3::ZERO,
                substeps,
                iterations: 6,
                ..Settings::default()
            };
            let out = solve(&gpu.device, &gpu.queue, &[ball, obstacle], settings)
                .expect("no-tunnel solve must succeed");
            prop_assert_eq!(out.len(), 15);
            prop_assert!(out.iter().flatten().all(finite));
            let allow = 0.25 * radius + 0.005;
            for (frame, poses) in out.iter().enumerate() {
                let p = poses[0].position;
                if horizontal {
                    prop_assert!(
                        p.x <= 1.0 + allow,
                        "fast sphere tunneled through the wall at frame {frame}: x={} (allow {allow})",
                        p.x
                    );
                } else {
                    prop_assert!(
                        p.z >= -allow,
                        "fast sphere tunneled through the floor at frame {frame}: z={} (allow {allow})",
                        p.z
                    );
                }
            }
            let end = out.last().unwrap()[0].position;
            if horizontal {
                prop_assert!(
                    end.x >= 0.5 && end.x <= 1.0 + allow,
                    "wall projectile did not approach and stop at the wall: {end:?}"
                );
            } else {
                prop_assert!(
                    end.z <= 0.4 && end.z >= -allow,
                    "floor projectile did not approach and stop at the floor: {end:?}"
                );
            }
        },
    )
    .property_id("P-RIGID-GPU-5")
    .title("Fast small spheres never pass through thin static floors or walls")
    .seed(0x051D_0005)
    .runs(5)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_rigid_stacks() {
    let Some(gpu) = gpu() else {
        eprintln!("[P-RIGID-GPU-6] no wgpu adapter; skipping the real-GPU property");
        return;
    };
    property(
        r#gen::tuple((
            r#gen::u32_range(2..=4),
            r#gen::f64_range(0.0..=0.02),
            r#gen::u32_range(48..=72),
            r#gen::u32_range(8..=12),
            r#gen::u32_range(8..=12),
        )),
        |_cx, (count, gap, frames, substeps, iterations)| {
            let gap = gap as f32;
            let half = Vec3::new(0.3, 0.3, 0.15);
            let mut floor = Body::new(
                Shape::Box {
                    half: Vec3::new(3.0, 3.0, 0.25),
                },
                Vec3::new(0.0, 0.0, -0.25),
                0.0,
            );
            floor.friction = 0.7;
            let mut bodies = vec![floor];
            for index in 0..count {
                let z = half.z + index as f32 * (2.0 * half.z + gap);
                let mut box_body = Body::new(
                    Shape::Box { half },
                    Vec3::new(0.0, 0.0, z),
                    1.0,
                );
                box_body.friction = 0.7;
                box_body.restitution = 0.0;
                box_body.linear_damping = 0.0;
                box_body.angular_damping = 0.0;
                bodies.push(box_body);
            }
            let initial_top = bodies[count as usize].position.z;
            let settings = Settings {
                frames,
                fps: 60.0,
                gravity: Vec3::new(0.0, 0.0, -9.81),
                substeps,
                iterations,
                ..Settings::default()
            };
            let out = solve(&gpu.device, &gpu.queue, &bodies, settings)
                .expect("stack solve must succeed");
            prop_assert_eq!(out.len(), frames as usize);
            prop_assert!(out.iter().flatten().all(finite));
            let last = out.last().unwrap();
            prop_assert_eq!(last.len(), count as usize + 1);
            let bottom = last[1].position;
            prop_assert!(
                bottom.z >= half.z - 0.06 && bottom.z <= half.z + 0.15,
                "bottom box did not settle on the floor: {bottom:?}"
            );
            for index in 0..count as usize {
                let p = last[index + 1].position;
                prop_assert!(
                    p.x.abs() < 0.3 && p.y.abs() < 0.3,
                    "stack box {index} slid apart: {p:?}"
                );
                prop_assert!(
                    p.z >= half.z - 0.06,
                    "stack box {index} sank below the floor: {p:?}"
                );
            }
            for index in 1..count as usize {
                let lower = last[index].position.z;
                let upper = last[index + 1].position.z;
                prop_assert!(
                    upper > lower + 0.8 * half.z,
                    "stack collapsed between boxes {index} and {}: {lower} -> {upper}",
                    index + 1
                );
            }
            let final_top = last[count as usize].position.z;
            let allowed_drop = 0.25 + 0.04 * count as f32;
            prop_assert!(
                final_top >= initial_top - allowed_drop,
                "stack dropped too far: {initial_top} -> {final_top}"
            );
            prop_assert!(
                final_top <= initial_top + 0.05,
                "stack gained height/energy: {initial_top} -> {final_top}"
            );
        },
    )
    .property_id("P-RIGID-GPU-6")
    .title("Box stacks settle on the floor preserving order, height and spacing without gaining energy")
    .seed(0x051D_0006)
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn p_rigid_budget_rejection() {
    let gpu = gpu();
    property(
        r#gen::tuple((
            r#gen::u32_range(1..=6),
            r#gen::u32_range(0..=1),
            r#gen::u32_range(1..=2),
        )),
        |_cx, (count, shape_kind, frames)| {
            let mut floor = Body::new(
                Shape::Box {
                    half: Vec3::new(4.0, 4.0, 0.1),
                },
                Vec3::new(0.0, 0.0, -0.1),
                0.0,
            );
            floor.friction = 0.5;
            let mut bodies = vec![floor];
            for index in 0..count {
                let shape = if shape_kind == 0 {
                    Shape::Sphere { radius: 0.15 }
                } else {
                    Shape::Capsule {
                        radius: 0.1,
                        half_segment: 0.2,
                    }
                };
                let mut body = Body::new(shape, Vec3::new(0.0, 0.0, 2.0 + index as f32), 1.0);
                body.friction = 0.5;
                bodies.push(body);
            }
            let settings = Settings {
                frames,
                fps: 60.0,
                gravity: Vec3::new(0.0, 0.0, -9.81),
                substeps: 2,
                iterations: 2,
                ..Settings::default()
            };
            let need = estimate_bytes(&bodies, settings)
                .expect("estimate_bytes must succeed within the default budget");
            prop_assert!(
                need > 0,
                "estimate_bytes returned zero for a non-empty scene"
            );
            let over = Settings {
                budget_bytes: need.saturating_sub(1),
                ..settings
            };
            prop_assert!(
                estimate_bytes(&bodies, over).is_err(),
                "estimate_bytes accepted a budget of {} for an estimated {need} bytes",
                over.budget_bytes
            );
            if let Some(gpu) = gpu.as_ref() {
                prop_assert!(
                    solve(&gpu.device, &gpu.queue, &bodies, over).is_err(),
                    "solve accepted an over-budget setting of {} bytes (estimate {need})",
                    over.budget_bytes
                );
                let roomy = Settings {
                    budget_bytes: need.saturating_add(1 << 20),
                    ..settings
                };
                let out = match solve(&gpu.device, &gpu.queue, &bodies, roomy) {
                    Ok(out) => out,
                    Err(err) => {
                        prop_assert!(false, "solve with budget headroom failed: {err:#}");
                        return;
                    }
                };
                prop_assert_eq!(out.len(), frames as usize);
                prop_assert_eq!(out[0].len(), bodies.len());
            }
        },
    )
    .property_id("P-RIGID-GPU-7")
    .title("estimate_bytes and solve reject over-budget settings and solve accepts headroom")
    .seed(0x051D_0007)
    .runs(8)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}
