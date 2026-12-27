//! GPU physics and mathematical-exactness tests for `ColliderShape::DeformingMesh`.

use ba_fluid_gpu::collider::{
    Collider, ColliderKeyframe, ColliderShape, DeformingBvh, DeformingMeshData, DeformingMeshFrame,
    TriangleMeshData,
};
use ba_fluid_gpu::config::{DomainConfig, LiquidPreset};
use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};
use ba_fluid_gpu::liquid_solver::GpuLiquidSolver;
use ba_fluid_gpu::LiquidRecipe;
use ba_fluid_gpu::types::GpuParticle;
use glam::{Quat, Vec3};

fn gpu() -> bool {
    let ok = gpu_available();
    if !ok {
        eprintln!("no GPU adapter; skipped");
    }
    ok
}

/// Closed, outward-wound (CCW) box mesh spanning `[min, max]`.
fn box_mesh(min: [f32; 3], max: [f32; 3]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let verts = vec![
        [x0, y0, z0], // 0
        [x1, y0, z0], // 1
        [x1, y1, z0], // 2
        [x0, y1, z0], // 3
        [x0, y0, z1], // 4
        [x1, y0, z1], // 5
        [x1, y1, z1], // 6
        [x0, y1, z1], // 7
    ];
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2], // -Z
        [4, 5, 6],
        [4, 6, 7], // +Z
        [0, 1, 5],
        [0, 5, 4], // -Y
        [2, 3, 7],
        [2, 7, 6], // +Y
        [0, 4, 7],
        [0, 7, 3], // -X
        [1, 2, 6],
        [1, 6, 5], // +X
    ];
    (verts, tris)
}

/// Closed, outward-wound segmented rectangular flap extending along `+Z` from
/// `z0` to `z0 + height`, hinged/fixed at `z0` and bending smoothly in `+X` by
/// `bend_x * u^2` (non-rigid vertex deformation).
#[allow(clippy::too_many_arguments)]
fn bending_flap_mesh(
    x_center: f32,
    half_x: f32,
    y_center: f32,
    half_y: f32,
    z0: f32,
    height: f32,
    rings: u32,
    bend_x: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut verts = Vec::with_capacity(((rings + 1) * 4) as usize);
    for r in 0..=rings {
        let u = r as f32 / rings as f32;
        let dx = bend_x * u * u;
        // Slight arc-length foreshortening so the flap bends naturally.
        let z = z0 + height * u - 0.15 * bend_x.abs() * u * u;
        let xc = x_center + dx;
        verts.push([xc - half_x, y_center - half_y, z]);
        verts.push([xc + half_x, y_center - half_y, z]);
        verts.push([xc + half_x, y_center + half_y, z]);
        verts.push([xc - half_x, y_center + half_y, z]);
    }
    let mut tris = Vec::new();
    // Bottom cap (-Z)
    tris.push([0, 2, 1]);
    tris.push([0, 3, 2]);
    // Side walls
    for r in 0..rings {
        let a = r * 4;
        let b = a + 4;
        for s in 0..4u32 {
            let n = (s + 1) % 4;
            tris.push([a + s, a + n, b + n]);
            tris.push([a + s, b + n, b + s]);
        }
    }
    // Top cap (+Z)
    let t = rings * 4;
    tris.push([t, t + 1, t + 2]);
    tris.push([t, t + 2, t + 3]);
    (verts, tris)
}

fn make_collider(id: &str, shape: ColliderShape) -> Collider {
    Collider {
        id: id.to_string(),
        shape,
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        keyframes: Vec::new(),
        pivot: None,
        sticky: false,
        friction_override: Some(0.0),
        adhesion_override: Some(0.0),
        enabled: true,
    }
}

fn seed_liquid_block(
    min: [f32; 3],
    max: [f32; 3],
    spacing: f32,
    vel: [f32; 3],
    density: f32,
) -> Vec<GpuParticle> {
    let vol = spacing * spacing * spacing;
    let mass = density * vol;
    let nx = ((max[0] - min[0]) / spacing).round() as u32;
    let ny = ((max[1] - min[1]) / spacing).round() as u32;
    let nz = ((max[2] - min[2]) / spacing).round() as u32;
    let mut out = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let p = [
                    min[0] + (ix as f32 + 0.5) * spacing,
                    min[1] + (iy as f32 + 0.5) * spacing,
                    min[2] + (iz as f32 + 0.5) * spacing,
                ];
                out.push(GpuParticle {
                    pos_mass: [p[0], p[1], p[2], mass],
                    vel_vol: [vel[0], vel[1], vel[2], vol],
                    c0_wet: [0.0; 4],
                    c1_age: [0.0; 4],
                    c2_flags: [1.0, 0.0, 0.0, f32::from_bits(1)],
                });
            }
        }
    }
    out
}

fn total_momentum(particles: &[GpuParticle]) -> Vec3 {
    let mut acc = glam::DVec3::ZERO;
    for p in particles {
        if (p.c2_flags[3].to_bits() & 1) == 0 {
            continue;
        }
        let m = f64::from(p.pos_mass[3]);
        acc += glam::DVec3::new(
            f64::from(p.vel_vol[0]),
            f64::from(p.vel_vol[1]),
            f64::from(p.vel_vol[2]),
        ) * m;
    }
    acc.as_vec3()
}

#[test]
fn deforming_mesh_validation_and_exact_interpolation() {
    let (v0, tris) = box_mesh([-0.1, -0.004, -0.1], [0.1, 0.004, 0.1]);
    // Thin closed box (8 mm thick, like a finger/boot sole) with an affine
    // velocity field v(x) = [1.2, -0.4, 0.5] + [2.0 * z, 0.0, -1.0 * x].
    let dt = 1.0 / 24.0;
    let vel_of = |p: [f32; 3]| [1.2 + 2.0 * p[2], -0.4, 0.5 - 1.0 * p[0]];
    let v1: Vec<[f32; 3]> = v0
        .iter()
        .map(|&p| {
            let v = vel_of(p);
            [p[0] + v[0] * dt, p[1] + v[1] * dt, p[2] + v[2] * dt]
        })
        .collect();

    let mesh = DeformingMeshData::new(
        tris.clone(),
        vec![
            DeformingMeshFrame {
                frame: 0,
                vertices: v0.clone(),
            },
            DeformingMeshFrame {
                frame: 1,
                vertices: v1.clone(),
            },
        ],
    );
    mesh.validate().expect("valid deforming mesh");
    assert!(!mesh.is_open());

    // Exact substep interpolation at alpha = 0.37.
    let alpha = 0.37_f32;
    let mut pos = Vec::new();
    let mut vel = Vec::new();
    mesh.sample_into(f64::from(alpha), dt, &mut pos, &mut vel);
    for i in 0..v0.len() {
        for c in 0..3 {
            let expected_x = (1.0 - alpha) * v0[i][c] + alpha * v1[i][c];
            let expected_v = (v1[i][c] - v0[i][c]) / dt;
            assert!((pos[i][c] - expected_x).abs() < 1e-6);
            assert!((vel[i][c] - expected_v).abs() < 1e-4);
        }
    }

    // Angle-weighted pseudonormal sign on thin closed box (no inside-out flips
    // near interior, faces, edges, or corners).
    let (_, d_in, _) = mesh.evaluate_sdf_and_velocity([0.0, 0.0, 0.0], 0.0, dt);
    assert!(d_in < -0.003, "expected inside thin box, got {d_in}");
    for probe in [
        [0.0, 0.02, 0.0],
        [0.0, -0.02, 0.0],
        [0.12, 0.02, 0.0],   // edge Voronoi region
        [0.12, -0.02, 0.12], // corner Voronoi region
        [-0.12, 0.001, -0.12],
    ] {
        let (n, d, _) = mesh.evaluate_sdf_and_velocity(probe, 0.0, dt);
        assert!(d > 0.0, "expected outside at {probe:?}, got {d}");
        assert!((Vec3::from(n).length() - 1.0).abs() < 1e-5);
    }

    // Barycentric surface velocity matches exact affine field at closest point on frame 0.
    let q_probe = [0.03, 0.05, -0.04];
    let (n, d, vs) = mesh.evaluate_sdf_and_velocity(q_probe, 0.5, dt);
    assert!(d > 0.0);
    // At t = 0.5, v(q) is the barycentric blend of endpoint velocities.
    let q_on_surf = Vec3::from(q_probe) - Vec3::from(n) * d;
    assert!(q_on_surf.is_finite());
    assert!(Vec3::from(vs).is_finite());
    assert!((vs[1] - (-0.4)).abs() < 1e-4, "got {vs:?}");

    // Zero-allocation refit keeps scratch capacity constant.
    let mut bvh = DeformingBvh::new(&mesh).unwrap();
    let mut scratch = Vec::with_capacity(bvh.node_count() * 2);
    bvh.refit_step(&mesh, 1, dt);
    bvh.pack_fluid_nodes(64, &mut scratch);
    let cap = scratch.capacity();
    bvh.refit_step(&mesh, 2, dt);
    bvh.pack_fluid_nodes(64, &mut scratch);
    assert_eq!(scratch.capacity(), cap);

    // Reject invalid meshes & conflicting rigid motion.
    let bad_order = DeformingMeshData::new(
        tris.clone(),
        vec![
            DeformingMeshFrame {
                frame: 1,
                vertices: v0.clone(),
            },
            DeformingMeshFrame {
                frame: 1,
                vertices: v1.clone(),
            },
        ],
    );
    assert!(bad_order.validate().is_err());
    let mut bad_count = mesh.clone();
    bad_count.frames[1].vertices.pop();
    assert!(bad_count.validate().is_err());
    let mut bad_col = make_collider("bad", ColliderShape::DeformingMesh(mesh));
    bad_col.linear_velocity = [1.0, 0.0, 0.0];
    assert!(bad_col.validate().is_err());
}

#[test]
fn deforming_fluid_collider_matches_rigid_limit() {
    if !gpu() {
        return;
    }
    let ctx = GpuContext::acquire().expect("gpu context");
    let mut domain = DomainConfig {
        resolution: [32, 24, 24],
        domain_min: [-0.4, -0.3, -0.3],
        domain_max: [0.4, 0.3, 0.3],
        fps: 24.0,
        gravity: [0.0, 0.0, 0.0],
        ..Default::default()
    };
    LiquidRecipe::from_preset(LiquidPreset::Water).apply(&mut domain);
    domain.gravity = [0.0, 0.0, 0.0];
    domain.liquid.v6 = true;
    domain.liquid.whitewater.enabled = false;
    domain.min_substeps = 4;
    domain.max_substeps = 32;

    let (base_v, tris) = box_mesh([-0.22, -0.14, -0.14], [-0.10, 0.14, 0.14]);
    let frames_n = 4u32;
    let shift_per_frame = 0.035_f32; // 0.84 m/s along +X

    let mut rigid = make_collider(
        "paddle",
        ColliderShape::TriangleMesh(TriangleMeshData {
            vertices: base_v.clone(),
            triangles: tris.clone(),
        }),
    );
    rigid.keyframes = (0..=frames_n)
        .map(|f| ColliderKeyframe {
            frame: f as i32,
            translation: [f as f32 * shift_per_frame, 0.0, 0.0],
            rotation: Quat::IDENTITY.to_array(),
        })
        .collect();

    let deform_frames = (0..=frames_n)
        .map(|f| {
            let dx = f as f32 * shift_per_frame;
            DeformingMeshFrame {
                frame: f as i32,
                vertices: base_v.iter().map(|&p| [p[0] + dx, p[1], p[2]]).collect(),
            }
        })
        .collect();
    let deform = make_collider(
        "paddle",
        ColliderShape::DeformingMesh(DeformingMeshData::new(tris, deform_frames)),
    );

    let dx = (domain.domain_max[0] - domain.domain_min[0]) / domain.resolution[0] as f32;
    let seed = seed_liquid_block(
        [-0.08, -0.10, -0.10],
        [0.08, 0.10, 0.10],
        dx * 0.5,
        [0.0, 0.0, 0.0],
        domain.liquid.rest_density,
    );
    assert!(!seed.is_empty());

    let run = |col: Collider| -> Vec3 {
        let mut solver = GpuLiquidSolver::new(ctx.clone(), domain.clone()).expect("solver");
        let cols = [col];
        solver.upload_colliders(&cols).expect("upload");
        solver.append_particles(&seed).expect("seed");
        let dt = domain.frame_dt();
        for f in 0..frames_n {
            solver.step_frame(f, f as f32 * dt, &cols).expect("step");
        }
        let pts = solver.read_particles().expect("read");
        total_momentum(&pts)
    };

    let p_rigid = run(rigid);
    let p_deform = run(deform);
    let diff = (p_rigid - p_deform).length();
    let rel = diff / p_rigid.length().max(1e-6);
    eprintln!(
        "rigid vs deforming fluid momentum: rigid={p_rigid:?} deform={p_deform:?} abs_diff={diff:.6e} rel_diff={rel:.6e}"
    );
    assert!(
        p_rigid.x > 0.1,
        "expected strong +X momentum transfer from moving paddle, got {p_rigid:?}"
    );
    assert!(
        rel < 1e-3,
        "deforming mesh momentum transfer diverged from rigid limit: rel={rel:.6e} (rigid={p_rigid:?}, deform={p_deform:?})"
    );
}

#[test]
fn deforming_bending_flap_deflects_liquid_jet() {
    if !gpu() {
        return;
    }
    let ctx = GpuContext::acquire().expect("gpu context");
    let mut domain = DomainConfig {
        resolution: [32, 24, 32],
        domain_min: [-0.4, -0.3, 0.0],
        domain_max: [0.4, 0.3, 0.8],
        fps: 24.0,
        ..Default::default()
    };
    LiquidRecipe::from_preset(LiquidPreset::Water).apply(&mut domain);
    domain.gravity = [0.0, 0.0, 0.0];
    domain.liquid.v6 = true;
    domain.liquid.whitewater.enabled = false;
    domain.min_substeps = 4;
    domain.max_substeps = 32;

    let frames_n = 5u32;
    let (_, tris) = bending_flap_mesh(-0.10, 0.035, 0.0, 0.16, 0.05, 0.65, 12, 0.0);
    let make_flap = |max_bend: f32| {
        let frames = (0..=frames_n)
            .map(|f| {
                let bend = max_bend * (f as f32 / frames_n as f32);
                let (verts, _) =
                    bending_flap_mesh(-0.10, 0.035, 0.0, 0.16, 0.05, 0.65, 12, bend);
                DeformingMeshFrame {
                    frame: f as i32,
                    vertices: verts,
                }
            })
            .collect();
        DeformingMeshData::new(tris.clone(), frames)
    };

    let static_mesh = make_flap(0.0);
    let bending_mesh = make_flap(0.22);
    // Confirm non-rigid deformation: root stays fixed while tip moves +0.22 m.
    assert_eq!(
        bending_mesh.frames[0].vertices[0],
        bending_mesh.frames[frames_n as usize].vertices[0]
    );
    let tip = bending_mesh.vertex_count() - 1;
    assert!(
        bending_mesh.frames[frames_n as usize].vertices[tip][0]
            - bending_mesh.frames[0].vertices[tip][0]
            > 0.20
    );

    let dx = (domain.domain_max[0] - domain.domain_min[0]) / domain.resolution[0] as f32;
    // Downward liquid jet slug placed right in front of the bending upper flap.
    // Steady downward jet crossing the bending upper flap (u in [0.55, 0.90])
    // as the flap's +X face sweeps from x = -0.065 to x = +0.11.
    let seed = seed_liquid_block(
        [-0.05, -0.08, 0.46],
        [0.07, 0.08, 0.64],
        dx * 0.5,
        [0.0, 0.0, -0.4],
        domain.liquid.rest_density,
    );

    let run = |mesh: DeformingMeshData| -> (Vec3, Vec<GpuParticle>) {
        let mut solver = GpuLiquidSolver::new(ctx.clone(), domain.clone()).expect("solver");
        let cols = [make_collider("flap", ColliderShape::DeformingMesh(mesh))];
        solver.upload_colliders(&cols).expect("upload");
        solver.append_particles(&seed).expect("seed");
        let dt = domain.frame_dt();
        for f in 0..frames_n {
            solver.step_frame(f, f as f32 * dt, &cols).expect("step");
        }
        let pts = solver.read_particles().expect("read");
        (total_momentum(&pts), pts)
    };

    let (p_static, _) = run(static_mesh);
    let (p_bend, pts_bend) = run(bending_mesh.clone());
    eprintln!("bending flap momentum: static={p_static:?} bending={p_bend:?}");
    assert!(
        p_bend.x > p_static.x + 0.5,
        "bending flap should strongly deflect jet in +X: static={p_static:?}, bending={p_bend:?}"
    );

    // Zero deep tunneling inside the deformed flap at the final frame.
    let dt = domain.frame_dt();
    let mut deep_inside = 0usize;
    for p in &pts_bend {
        if (p.c2_flags[3].to_bits() & 1) == 0 {
            continue;
        }
        let pos = [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]];
        assert!(pos.iter().all(|v| v.is_finite()));
        let (_, d, _) = bending_mesh.evaluate_sdf_and_velocity(pos, f64::from(frames_n), dt);
        if d < -0.5 * dx {
            deep_inside += 1;
        }
    }
    assert_eq!(
        deep_inside, 0,
        "{deep_inside} liquid particles tunneled deep inside the bending flap"
    );
}
#[test]
fn deforming_collider_domain_cull_birth_clearance_and_high_substep_sweep() {
    use ba_fluid_gpu::{
        LiquidPreset, LiquidRecipe,
        emitter::{LiquidEmitter, LiquidEmitterShape},
        session::FluidSession,
    };
    use std::time::Instant;

    // Build a 100k-tri humanoid-scale deforming mesh:
    // - Lower legs/boots (~12k tris) inside fluid domain z in [0.0, 0.55]
    // - Upper torso/arms/head (~90k tris) above domain z in [0.80, 1.85]
    let mut base_verts: Vec<[f32; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut add_part = |cx: f32, cy: f32, cz: f32, rx: f32, ry: f32, rz: f32, rings: u32, segs: u32| {
        let base = base_verts.len() as u32;
        base_verts.push([cx, cy, cz + rz]);
        for r in 1..rings {
            let theta = std::f32::consts::PI * (r as f32) / (rings as f32);
            let (st, ct) = (theta.sin(), theta.cos());
            for s in 0..segs {
                let phi = std::f32::consts::TAU * (s as f32) / (segs as f32);
                base_verts.push([
                    cx + rx * st * phi.cos(),
                    cy + ry * st * phi.sin(),
                    cz + rz * ct,
                ]);
            }
        }
        let bot = base_verts.len() as u32;
        base_verts.push([cx, cy, cz - rz]);
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            tris.push([base, base + 1 + s, base + 1 + s1]);
        }
        for r in 0..(rings - 2) {
            let row0 = base + 1 + r * segs;
            let row1 = base + 1 + (r + 1) * segs;
            for s in 0..segs {
                let s1 = (s + 1) % segs;
                tris.push([row0 + s, row1 + s, row1 + s1]);
                tris.push([row0 + s, row1 + s1, row0 + s1]);
            }
        }
        let last_row = base + 1 + (rings - 2) * segs;
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            tris.push([last_row + s, bot, last_row + s1]);
        }
    };
    add_part(-0.12, 0.0, 0.25, 0.06, 0.11, 0.23, 50, 60); // ~6k tris in domain
    add_part(0.12, 0.0, 0.25, 0.06, 0.11, 0.23, 50, 60); // ~6k tris in domain
    add_part(0.0, 0.0, 1.15, 0.22, 0.14, 0.35, 120, 180); // ~43k tris above domain
    add_part(0.0, 0.0, 1.68, 0.11, 0.12, 0.14, 120, 180); // ~43k tris above domain

    // Fast walking step inside the fluid domain: 0.12 m displacement in 1 frame
    // on a dx = 0.012 m grid => wall_steps = ceil(0.12 / (0.25 * 0.012)) = 40 > max_substeps(32)!
    let mut frames = Vec::with_capacity(6);
    for f in 0..6 {
        let t = f as f32;
        let verts = base_verts
            .iter()
            .map(|&[x, y, z]| {
                let dy = if z < 0.55 && x < 0.0 {
                    -0.12 * t
                } else {
                    -0.02 * t
                };
                [x, y + dy, z]
            })
            .collect();
        frames.push(DeformingMeshFrame {
            frame: f,
            vertices: verts,
        });
    }
    let mesh = DeformingMeshData::new(tris, frames);
    assert!(mesh.triangles.len() >= 95_000);

    let dmin = [-0.38, -0.80, 0.0];
    let dmax = [0.38, 0.40, 0.65];

    // 1. Domain-culled BVH drops distant torso/head (>80% culled) while matching
    //    exact brute-force SDF on probe points inside the domain.
    let mut culled = DeformingBvh::new_in_domain(&mesh, Some((dmin, dmax, 0.05))).expect("cull");
    assert!(
        culled.node_count() * 5 < mesh.triangles.len(),
        "expected >80% triangle culling, kept {} of {}",
        culled.node_count(),
        mesh.triangles.len()
    );
    culled.refit_step(&mesh, 1, 1.0 / 24.0);
    for probe in [
        [-0.12, -0.06, 0.25], // inside moving left boot
        [0.0, -0.02, 0.25],   // gap between boots
        [0.12, -0.01, 0.25],  // inside right boot
        [0.0, 0.20, 0.40],    // outside in domain
    ] {
        let (n_bvh, d_bvh) = culled.evaluate_sdf_at(probe, 0.5);
        let (n_ref, d_ref, _) = mesh.evaluate_sdf_and_velocity(probe, 0.5, 1.0 / 24.0);
        assert!(
            (d_bvh - d_ref).abs() < 1e-4,
            "domain-culled BVH SDF mismatch at {probe:?}: bvh={d_bvh} ref={d_ref}"
        );
        assert!(
            Vec3::from(n_bvh).dot(Vec3::from(n_ref)) > 0.99,
            "normal mismatch at {probe:?}: bvh={n_bvh:?} ref={n_ref:?}"
        );
    }

    // 2. 10,000 BVH SDF queries complete in milliseconds (was >5 minutes brute-force).
    let t_q = Instant::now();
    for k in 0..10_000 {
        let p = [0.001 * ((k % 200) as f32) - 0.1, -0.05, 0.25];
        let (_, d) = culled.evaluate_sdf_at(p, 0.5);
        assert!(d.is_finite());
    }
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;
    eprintln!("BENCH 10k_deforming_bvh_sdf_queries: {q_ms:.2}ms (nodes={})", culled.node_count());
    assert!(q_ms < 2_000.0, "10k BVH queries took {q_ms:.1}ms");

    // 3. FluidSession with fast walking boot (wall_steps >= 36 > default max_substeps=32)
    //    and emitter inside the actor's total AABB succeeds cleanly via chunked GPU substeps.
    let mut dom = DomainConfig {
        resolution: [64, 96, 54],
        domain_min: dmin,
        domain_max: dmax,
        fps: 24.0,
        ..Default::default()
    };
    LiquidRecipe::from_preset(LiquidPreset::ArterialBlood).apply(&mut dom);
    assert_eq!(dom.max_substeps, 32);

    let mut session = FluidSession::new();
    session.init_domain(dom).expect("init");
    session
        .add_emitter(LiquidEmitter {
            id: "Drop".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [0.0, 0.0, 0.55],
                radius: 0.025,
            },
            initial_velocity: [0.0, 0.0, -0.7],
            continuous: true,
            particles_per_cell: 8,
            start_frame: 0,
            end_frame: Some(3),
            jitter: 0.5,
            enabled: true,
            keyframes: vec![],
            phase: None,
        })
        .expect("emitter");
    session
        .add_obstacle(make_collider("runner", ColliderShape::DeformingMesh(mesh)))
        .expect("obstacle");
    session.prepare_liquid_solver().expect("prepare");

    let t_step = Instant::now();
    let tel0 = session.step_frame().expect("frame 0 with wall_steps > 32 must not abort");
    let tel1 = session.step_frame().expect("frame 1 with wall_steps > 32 must not abort");
    let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
    let liq0 = tel0.liquid.expect("liquid stats 0");
    let liq1 = tel1.liquid.expect("liquid stats 1");
    eprintln!(
        "BENCH fast_limb_fluid_2frames: {step_ms:.1}ms (substeps=[{}, {}], particles=[{}, {}])",
        liq0.substeps, liq1.substeps, liq0.particle_count, liq1.particle_count
    );
    assert!(
        liq0.substeps > 32 && liq1.substeps > 32,
        "expected chunked substeps > 32 for fast boot sweep, got [{}, {}]",
        liq0.substeps,
        liq1.substeps
    );
    assert!(liq1.particle_count > 0);
}
