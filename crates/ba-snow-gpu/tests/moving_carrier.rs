//! GPU physics tests for snow riding a moving curved carrier, odd sort-count
//! grid-parity preservation, and high-acceleration shake-off onto a snowpack.
use ba_fluid_gpu::collider::{ColliderKeyframe, ColliderShape, TriangleMeshData};
use ba_snow_gpu::{
    SnowCollider, SnowConfig, SnowMaterial, SnowParticle, SnowSolver,
    cover::{CoverConfig, Receiver, sample_cover},
};
use bytemuck::Zeroable;
use glam::{Quat, Vec3};

fn gpu() -> bool {
    let ok = ba_fluid_gpu::gpu_context::gpu_available();
    if !ok {
        eprintln!("no GPU adapter; skipped");
    }
    ok
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Closed horizontal ellipsoid-capped barrel representing a curved back
/// (axis along X, lateral radius `ry`, vertical radius `rz`).
fn barrel_mesh(half_len: f32, ry: f32, rz: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let rings = 20u32;
    let segs = 32u32;
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    verts.push([-half_len - ry, 0.0, 0.0]);
    for r in 1..rings {
        let u = r as f32 / rings as f32;
        let (x, scale) = if u < 0.25 {
            let a = (u / 0.25) * std::f32::consts::FRAC_PI_2;
            (-half_len - ry * a.cos(), a.sin())
        } else if u > 0.75 {
            let a = ((1.0 - u) / 0.25) * std::f32::consts::FRAC_PI_2;
            (half_len + ry * a.cos(), a.sin())
        } else {
            let t = (u - 0.25) / 0.5;
            (-half_len + 2.0 * half_len * t, 1.0)
        };
        for s in 0..segs {
            let phi = s as f32 / segs as f32 * std::f32::consts::TAU;
            verts.push([x, ry * scale * phi.cos(), rz * scale * phi.sin()]);
        }
    }
    let end_idx = verts.len() as u32;
    verts.push([half_len + ry, 0.0, 0.0]);
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([0, 1 + n, 1 + s]);
    }
    for r in 0..(rings - 2) {
        let a = 1 + r * segs;
        let b = a + segs;
        for s in 0..segs {
            let n = (s + 1) % segs;
            tris.push([a + s, a + n, b + n]);
            tris.push([a + s, b + n, b + s]);
        }
    }
    let last = 1 + (rings - 2) * segs;
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([end_idx, last + s, last + n]);
    }
    (verts, tris)
}

fn snow_block(
    min: [f32; 3],
    max: [f32; 3],
    spacing: f32,
    velocity: [f32; 3],
    material: u32,
) -> Vec<SnowParticle> {
    let n: [u32; 3] = std::array::from_fn(|k| ((max[k] - min[k]) / spacing).round() as u32);
    let mut out = Vec::new();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let i = [x, y, z];
                out.push(SnowParticle {
                    position: std::array::from_fn(|k| min[k] + (i[k] as f32 + 0.5) * spacing),
                    fill: 1.0,
                    velocity,
                    material,
                    overburden: (n[2] - z) as f32 * spacing,
                    ..Zeroable::zeroed()
                });
            }
        }
    }
    out
}

fn reindeer_snow() -> SnowMaterial {
    SnowMaterial {
        density: 170.0,
        cohesion: 420.0,
        tensile: 260.0,
        variation: 0.55,
        wetness: 0.12,
        ..SnowMaterial::powder()
    }
}

fn ground_plane() -> SnowCollider {
    SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
    .grip(0.7, 400.0)
}

/// Regression test for the `sorts > steps` (`done % 2 == 1`) fallback:
/// a trailing parity-restoring layout must not leave `layout_side` pointing at
/// an unpopulated `Grid` buffer on the following frame.
#[test]
fn single_substep_odd_parity_preserves_drift_velocity() {
    if !gpu() {
        return;
    }
    let fps = 1200.0f32;
    let mut solver = SnowSolver::new(SnowConfig {
        cell: 0.025,
        fps,
        min: [-0.5, -0.5, -0.5],
        max: [0.8, 0.5, 0.5],
        gravity: [0.0; 3],
        materials: vec![SnowMaterial::powder()],
        substeps: 1,
        ..Default::default()
    })
    .unwrap();
    let pts = snow_block(
        [-0.08, -0.08, -0.08],
        [0.08, 0.08, 0.08],
        0.0125,
        [1.5, 0.0, 0.0],
        0,
    );
    let start_x = pts.iter().map(|p| p.position[0]).sum::<f32>() / pts.len() as f32;
    solver.add(&pts, false).unwrap();
    for _ in 0..12 {
        solver.step_frame().unwrap();
    }
    let out = solver.read_particles().unwrap();
    let mean_vx = out.iter().map(|p| p.velocity[0]).sum::<f32>() / out.len() as f32;
    let mean_x = out.iter().map(|p| p.position[0]).sum::<f32>() / out.len() as f32;
    let expected_x = start_x + 1.5 * 12.0 / fps;
    eprintln!(
        "single-substep drift: mean_vx={mean_vx:.4} mean_x={mean_x:.5} expected_x={expected_x:.5}"
    );
    assert!(
        (mean_vx - 1.5).abs() < 1e-2,
        "lost velocity across odd-parity frame: {mean_vx}"
    );
    assert!(
        (mean_x - expected_x).abs() < 1e-3,
        "drift mismatch: {mean_x} vs {expected_x}"
    );
}

/// Regression test for the `ceil(steps / every)` odd-batch bug triggered when
/// an unrelated fast collider (e.g. a swinging hoof at 3.2 m/s) raises the
/// sort count so `steps = 53, sorts = 12, every = 5` previously ran 11 batches
/// and corrupted the carried snow's grid velocities on the next frame.
#[test]
fn odd_sort_batch_parity_does_not_drop_carried_snow() {
    if !gpu() {
        return;
    }
    let fps = 24.0f32;
    let cell = 0.02f32;
    let (half_len, ry, rz) = (0.35, 0.22, 0.24);
    let (x0, z0) = (-0.80f32, 0.70f32);
    let (verts, tris) = barrel_mesh(half_len, ry, rz);
    let last_frame = 48u32;

    let mut keys = Vec::new();
    let mut hoof_keys = Vec::new();
    let mut x = x0;
    for f in 0..=last_frame {
        let ff = f as f32;
        let moving = smoothstep(0.0, 14.0, ff);
        let z = z0 + 0.020 * moving * (ff * 0.44).cos();
        let roll = 0.03 * moving * (ff * 0.22).sin();
        keys.push(ColliderKeyframe {
            frame: f as i32,
            translation: [x, 0.0, z],
            rotation: Quat::from_rotation_x(roll).to_array(),
        });
        // Far-away sphere at 3.2 m/s: never touches the snow, only forces `sorts = 12`.
        hoof_keys.push(ColliderKeyframe {
            frame: f as i32,
            translation: [-1.0 + (ff / fps) * 3.2, 0.85, 0.05],
            rotation: Quat::IDENTITY.to_array(),
        });
        x += 0.668 * smoothstep(0.0, 14.0, ff + 0.5) / fps;
    }

    let carrier = SnowCollider::new(
        "carrier",
        ColliderShape::TriangleMesh(TriangleMeshData {
            vertices: verts.clone(),
            triangles: tris.clone(),
        }),
    )
    .pivot([0.0; 3])
    .grip(0.65, 42.0)
    .keys(keys.clone());
    let hoof = SnowCollider::new(
        "hoof",
        ColliderShape::Sphere {
            center: [0.0; 3],
            radius: 0.03,
        },
    )
    .grip(0.35, 0.0)
    .keys(hoof_keys);

    let mut solver = SnowSolver::new(SnowConfig {
        cell,
        fps,
        min: [-1.8, -1.0, -0.15],
        max: [2.0, 1.0, 1.4],
        materials: vec![reindeer_snow()],
        colliders: vec![ground_plane(), carrier, hoof],
        substeps: 53,
        ..Default::default()
    })
    .unwrap();

    let world_verts: Vec<[f32; 3]> = verts.iter().map(|v| [v[0] + x0, v[1], v[2] + z0]).collect();
    let cover = sample_cover(
        &[Receiver {
            vertices: &world_verts,
            triangles: &tris,
            holds_snow: true,
        }],
        &CoverConfig {
            depth_m: 0.065,
            max_slope_deg: 64.0,
            seed: 12,
            ..Default::default()
        },
        cell * 0.5,
    )
    .unwrap();
    let n0 = cover.len();
    solver.add(&cover, true).unwrap();

    for _ in 1..=last_frame {
        solver.step_frame().unwrap();
    }
    let cpos = Vec3::from(keys[last_frame as usize].translation);
    let out = solver.read_particles().unwrap();
    let attached = out
        .iter()
        .filter(|p| {
            let rel = Vec3::from(p.position) - cpos;
            rel.x.abs() <= half_len + ry + 0.12
                && rel.y.abs() <= ry + 0.12
                && rel.z >= -0.05
                && rel.z <= rz + 0.18
        })
        .count();
    let mean_dx = out.iter().map(|p| p.position[0] - cpos.x).sum::<f32>() / out.len() as f32;
    let mean_vx = out.iter().map(|p| p.velocity[0]).sum::<f32>() / out.len() as f32;
    let frac = attached as f32 / n0 as f32;
    eprintln!(
        "odd-parity carrier (adh=42, sub=53, hoof=3.2): attached={:.2}% ({attached}/{n0}) mean_dx={mean_dx:+.4} mean_vx={mean_vx:+.4}",
        100.0 * frac
    );
    assert!(
        frac >= 0.98,
        "carried snow slipped off: {:.2}%",
        100.0 * frac
    );
    assert!(
        mean_dx.abs() < 0.02,
        "carried snow lagged behind carrier: {mean_dx}"
    );
    assert!(
        (mean_vx - 0.668).abs() < 0.02,
        "carried snow velocity mismatch: {mean_vx}"
    );
}

/// End-to-end curved moving carrier test:
/// 1. Walks horizontally for 2.0 s (48 frames at 24 fps) with gentle gait bob
///    and roll above a resting ground snowpack (plus a fast unrelated hoof).
///    Asserts >= 85% stays attached and zero snow floats motionless behind it.
/// 2. Stops smoothly and performs a sharp high-acceleration roll/sway shake
///    (~40 m/s^2 peak). Asserts most carried snow detaches cleanly, flings
///    outward with realistic lateral momentum, and lands/merges onto the
///    ground snowpack below.
#[test]
fn curved_moving_carrier_holds_snow_during_walk_then_shakes_off() {
    if !gpu() {
        return;
    }
    let fps = 24.0f32;
    let cell = 0.025f32;
    let (half_len, ry, rz) = (0.32, 0.22, 0.24);
    let (x0, z0) = (-0.85f32, 0.68f32);
    let (verts, tris) = barrel_mesh(half_len, ry, rz);

    let walk_end = 48u32; // 2.0 s steady walk
    let stop_end = 60u32; // smooth deceleration to rest
    let shake_start = 62u32;
    let shake_end = 94u32; // ~1.33 s vigorous roll + lateral sway shake
    let last_frame = 118u32; // 1.0 s settle onto the ground snowpack

    let walk_speed = 0.70f32;
    let mut keys = Vec::new();
    let mut hoof_keys = Vec::new();
    let mut x = x0;
    for f in 0..=last_frame {
        let ff = f as f32;
        let moving =
            smoothstep(0.0, 12.0, ff) * (1.0 - smoothstep(walk_end as f32, stop_end as f32, ff));
        let shake_env = smoothstep(shake_start as f32, (shake_start + 5) as f32, ff)
            * (1.0 - smoothstep((shake_end - 8) as f32, shake_end as f32, ff));
        // 0.905 rad/frame * 24 fps = 21.7 rad/s; +X roll shifts the top (+rz)
        // by -rz * sin(roll), so net lateral amplitude is ~0.071 m and peak
        // tangential acceleration is ~0.071 * 21.7^2 ≈ 33.5 m/s^2.
        let phase = (ff - shake_start as f32) * 0.905;
        let sway = 0.025 * shake_env * phase.sin();
        let shake_roll = 0.40 * shake_env * phase.sin();
        let z = z0 + 0.018 * moving * (ff * 0.44).cos();
        let roll = 0.03 * moving * (ff * 0.22).sin() + shake_roll;
        keys.push(ColliderKeyframe {
            frame: f as i32,
            translation: [x, sway, z],
            rotation: Quat::from_rotation_x(roll).to_array(),
        });
        // Unrelated swinging hoof far off to the side to exercise varying sort counts.
        let hx = -1.2 + 0.4 * (ff * 0.35).sin();
        hoof_keys.push(ColliderKeyframe {
            frame: f as i32,
            translation: [hx, 1.05, 0.08],
            rotation: Quat::IDENTITY.to_array(),
        });
        let v = walk_speed
            * smoothstep(0.0, 12.0, ff + 0.5)
            * (1.0 - smoothstep(walk_end as f32, stop_end as f32, ff + 0.5));
        x += v / fps;
    }

    let carrier = SnowCollider::new(
        "carrier",
        ColliderShape::TriangleMesh(TriangleMeshData {
            vertices: verts.clone(),
            triangles: tris.clone(),
        }),
    )
    .pivot([0.0; 3])
    .grip(0.65, 160.0)
    .keys(keys.clone());
    let hoof = SnowCollider::new(
        "hoof",
        ColliderShape::Sphere {
            center: [0.0; 3],
            radius: 0.03,
        },
    )
    .grip(0.35, 0.0)
    .keys(hoof_keys);

    let mat = reindeer_snow();
    let mut solver = SnowSolver::new(SnowConfig {
        cell,
        fps,
        min: [-1.8, -1.4, -0.15],
        max: [2.0, 1.4, 1.5],
        materials: vec![mat, mat],
        colliders: vec![ground_plane(), carrier, hoof],
        ..Default::default()
    })
    .unwrap();

    let world_verts: Vec<[f32; 3]> = verts.iter().map(|v| [v[0] + x0, v[1], v[2] + z0]).collect();
    let cover = sample_cover(
        &[Receiver {
            vertices: &world_verts,
            triangles: &tris,
            holds_snow: true,
        }],
        &CoverConfig {
            depth_m: 0.065,
            max_slope_deg: 60.0,
            seed: 12,
            ..Default::default()
        },
        cell * 0.5,
    )
    .unwrap();
    let n_cover = cover.len();
    solver.add(&cover, true).unwrap();

    // Resting ground snowpack beneath the stop/shake zone (material 1).
    let stop_x = keys[stop_end as usize].translation[0];
    let pack = snow_block(
        [stop_x - 0.85, -1.0, 0.0],
        [stop_x + 0.85, 1.0, 0.075],
        cell * 0.5,
        [0.0; 3],
        1,
    );
    solver.add(&pack, true).unwrap();

    let is_on_carrier = |p: &SnowParticle, cpos: Vec3| {
        let rel = Vec3::from(p.position) - cpos;
        rel.x.abs() <= half_len + ry + 0.10
            && rel.y.abs() <= ry + 0.12
            && rel.z >= -0.08
            && rel.z <= rz + 0.18
    };

    // Phase 1: 2.0 s walk.
    for _ in 1..=walk_end {
        solver.step_frame().unwrap();
    }
    let walk_pos = Vec3::from(keys[walk_end as usize].translation);
    let after_walk: Vec<_> = solver
        .read_particles()
        .unwrap()
        .into_iter()
        .filter(|p| p.material == 0)
        .collect();
    let walk_attached = after_walk
        .iter()
        .filter(|p| is_on_carrier(p, walk_pos))
        .count();
    let walk_frac = walk_attached as f32 / n_cover as f32;
    let walk_floating_behind = after_walk
        .iter()
        .filter(|p| {
            p.position[0] < walk_pos.x - (half_len + ry + 0.12)
                && p.position[2] > 0.20
                && Vec3::from(p.velocity).length() < 0.15
        })
        .count();
    let walk_dx = after_walk
        .iter()
        .map(|p| p.position[0] - walk_pos.x)
        .sum::<f32>()
        / after_walk.len() as f32;
    let walk_vx = after_walk.iter().map(|p| p.velocity[0]).sum::<f32>() / after_walk.len() as f32;
    eprintln!(
        "after 2s walk (f={walk_end}, x={:.2}): attached={:.1}% ({walk_attached}/{n_cover}) floating_behind={walk_floating_behind} mean_dx={walk_dx:+.4} mean_vx={walk_vx:+.3}",
        walk_pos.x,
        100.0 * walk_frac
    );
    assert!(
        walk_frac >= 0.85,
        "expected >= 85% attached after 2s walk, got {:.1}%",
        100.0 * walk_frac
    );
    assert_eq!(
        walk_floating_behind, 0,
        "snow left floating motionless behind the moving carrier"
    );

    // Phase 2: stop, shake sharply, and let detached snow settle onto the ground snowpack.
    let mut peak_lateral_speed = 0.0f32;
    for f in (walk_end + 1)..=last_frame {
        solver.step_frame().unwrap();
        if (shake_start..=shake_end).contains(&f) && f % 4 == 0 {
            let pts = solver.read_particles().unwrap();
            for p in pts
                .iter()
                .filter(|p| p.material == 0 && p.position[2] > 0.25)
            {
                peak_lateral_speed = peak_lateral_speed.max(p.velocity[1].abs());
            }
        }
    }
    let end_pos = Vec3::from(keys[last_frame as usize].translation);
    let after_shake: Vec<_> = solver
        .read_particles()
        .unwrap()
        .into_iter()
        .filter(|p| p.material == 0)
        .collect();
    let still_attached = after_shake
        .iter()
        .filter(|p| is_on_carrier(p, end_pos))
        .count();
    let detached = n_cover - still_attached;
    let detached_frac = detached as f32 / n_cover as f32;
    let landed = after_shake.iter().filter(|p| p.position[2] <= 0.22).count();
    let flung_wide = after_shake
        .iter()
        .filter(|p| p.position[2] <= 0.22 && p.position[1].abs() > ry + 0.05)
        .count();
    let touches_carrier_hull = |p: &SnowParticle, cpos: Vec3| {
        let rel = Vec3::from(p.position) - cpos;
        let cx = rel.x.clamp(-half_len, half_len);
        let d = Vec3::new(rel.x - cx, rel.y, rel.z);
        let r_max = ry.max(rz);
        d.length() <= r_max + 0.10
    };
    let floating: Vec<_> = after_shake
        .iter()
        .filter(|p| {
            !touches_carrier_hull(p, end_pos)
                && p.position[2] > 0.25
                && Vec3::from(p.velocity).length() < 0.15
        })
        .collect();
    if !floating.is_empty() {
        for p in floating.iter().take(8) {
            eprintln!(
                "  floating: pos={:?} vel={:?} rel={:?}",
                p.position,
                p.velocity,
                Vec3::from(p.position) - end_pos
            );
        }
    }
    let floating_midair = floating.len();
    let landed_frac = landed as f32 / detached.max(1) as f32;
    eprintln!(
        "after shake+settle (f={last_frame}): detached={:.1}% ({detached}/{n_cover}) still_on={still_attached} landed={landed} ({:.1}% of detached) flung_wide={flung_wide} peak_vy={peak_lateral_speed:.2} m/s floating_midair={floating_midair} escaped={}",
        100.0 * detached_frac,
        100.0 * landed_frac,
        solver.stats().escaped,
    );
    assert!(
        detached_frac >= 0.60,
        "expected most (>= 60%) snow to detach during sharp shake, got {:.1}%",
        100.0 * detached_frac
    );
    assert!(
        peak_lateral_speed > 1.0,
        "detached snow lacked outward lateral momentum: peak |vy| = {peak_lateral_speed:.2} m/s"
    );
    assert!(
        flung_wide > detached / 4,
        "expected snow to fling laterally past the carrier flank: {flung_wide} of {detached}"
    );
    assert!(
        landed_frac >= 0.85,
        "expected detached snow to land on the ground snowpack: {:.1}%",
        100.0 * landed_frac
    );
    assert_eq!(
        floating_midair, 0,
        "detached snow left floating motionless in mid-air"
    );
}
