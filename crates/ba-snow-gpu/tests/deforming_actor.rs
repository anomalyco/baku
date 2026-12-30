//! GPU physics, contact-feedback, and performance tests for deforming / actor
//! colliders in `ba-snow-gpu`.

use std::time::Instant;

use ba_fluid_gpu::collider::{
    ColliderShape, DeformingMeshData, DeformingMeshFrame, TriangleMeshData,
};
use ba_fluid_gpu::gpu_context::gpu_available;
use ba_snow_gpu::{SnowCollider, SnowConfig, SnowMaterial, SnowParticle, SnowSolver};
use bytemuck::Zeroable;
use glam::Vec3;

fn gpu() -> bool {
    let ok = gpu_available();
    if !ok {
        eprintln!("no GPU adapter; skipped");
    }
    ok
}

fn ground() -> SnowCollider {
    SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
    .grip(0.6, 200.0)
}

fn snow_block(min: [f32; 3], max: [f32; 3], spacing: f32, material: u32) -> Vec<SnowParticle> {
    let n: [u32; 3] = std::array::from_fn(|k| ((max[k] - min[k]) / spacing).round() as u32);
    let mut out = Vec::with_capacity((n[0] * n[1] * n[2]) as usize);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let p = [
                    min[0] + (x as f32 + 0.5) * spacing,
                    min[1] + (y as f32 + 0.5) * spacing,
                    min[2] + (z as f32 + 0.5) * spacing,
                ];
                out.push(SnowParticle {
                    position: p,
                    fill: 1.0,
                    velocity: [0.0; 3],
                    material,
                    overburden: (max[2] - p[2]).max(0.0),
                    ..Zeroable::zeroed()
                });
            }
        }
    }
    out
}

/// Closed, outward-wound (CCW) articulated two-segment leg + boot mesh.
///
/// The lower segment (boot + shin, `u in [0, 0.5]`) bends at the knee (`u = 0.5`)
/// relative to the upper thigh (`u in [0.5, 1.0]`), and the boot sole flares
/// forward along `+X` — genuine non-rigid vertex deformation.
fn articulated_leg_boot(
    rings: u32,
    segs: u32,
    hip_x: f32,
    sole_z: f32,
    knee_bend: f32,
    ankle_flex: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let total_h = 0.46_f32;
    let mut verts = Vec::with_capacity(((rings + 1) * segs + 2) as usize);
    let ring_center = |u: f32| -> (f32, f32, f32, f32) {
        // Returns (cx, cz, rx, ry)
        let z = sole_z + u * total_h;
        // Two-segment bend about knee (u = 0.5):
        let knee_offset = if u < 0.5 {
            let s = 0.5 - u;
            knee_bend * (1.0 - 2.0 * s) - ankle_flex * (2.0 * s)
        } else {
            let s = u - 0.5;
            knee_bend * (1.0 - 2.0 * s)
        };
        // Boot flares forward in +X below u = 0.22.
        let boot_t = ((0.22 - u) / 0.22).clamp(0.0, 1.0);
        let rx = 0.055 + 0.045 * boot_t;
        let ry = 0.052 + 0.012 * boot_t;
        let cx = hip_x + knee_offset + 0.03 * boot_t;
        (cx, z, rx, ry)
    };

    // Bottom cap center (index 0)
    let (bcx, bcz, _, _) = ring_center(0.0);
    verts.push([bcx, 0.0, bcz]);
    for r in 0..=rings {
        let u = r as f32 / rings as f32;
        let (cx, cz, rx, ry) = ring_center(u);
        for s in 0..segs {
            let phi = s as f32 / segs as f32 * std::f32::consts::TAU;
            verts.push([cx + rx * phi.cos(), ry * phi.sin(), cz]);
        }
    }
    let top_idx = verts.len() as u32;
    let (tcx, tcz, _, _) = ring_center(1.0);
    verts.push([tcx, 0.0, tcz]);

    let mut tris = Vec::with_capacity(((rings * 2 + 2) * segs) as usize);
    // Bottom cap: outward normal -Z
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([0, 1 + n, 1 + s]);
    }
    // Side wall: outward radial normal
    for r in 0..rings {
        let a = 1 + r * segs;
        let b = a + segs;
        for s in 0..segs {
            let n = (s + 1) % segs;
            tris.push([a + s, a + n, b + n]);
            tris.push([a + s, b + n, b + s]);
        }
    }
    // Top cap: outward normal +Z
    let last = 1 + rings * segs;
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([top_idx, last + s, last + n]);
    }
    (verts, tris)
}

#[test]
fn deforming_walking_leg_carves_trench_and_accumulates_contact() {
    if !gpu() {
        return;
    }
    let cell = 0.02_f32;
    let snow_top = 0.14_f32;
    let rings = 14u32;
    let segs = 16u32;
    let (_, tris) = articulated_leg_boot(rings, segs, -0.18, 0.18, 0.0, 0.0);

    // 10 frames:
    //  0..=3: boot descends from z=0.18 (above snow) down to z=0.03 (deep in snow) while bending
    //  3..=7: boot strides forward from x=-0.10 to x=+0.12 while flexing knee & ankle (non-rigid!)
    //  7..=9: boot lifts back up to z=0.20 (verifying packed snow stays on the boot!)
    let pose_at = |f: u32| -> (f32, f32, f32, f32) {
        match f {
            0 => (-0.14, 0.18, 0.00, 0.00),
            1 => (-0.13, 0.13, 0.02, 0.01),
            2 => (-0.11, 0.08, 0.04, 0.02),
            3 => (-0.09, 0.035, 0.05, 0.02),
            4 => (-0.04, 0.035, 0.03, -0.01),
            5 => (0.01, 0.035, 0.01, -0.02),
            6 => (0.06, 0.035, -0.02, -0.03),
            7 => (0.11, 0.04, -0.04, -0.02),
            8 => (0.13, 0.11, 0.02, 0.03),
            _ => (0.14, 0.20, 0.05, 0.04),
        }
    };

    let frames: Vec<DeformingMeshFrame> = (0..=10)
        .map(|f| {
            let (hx, sz, kb, af) = pose_at(f);
            let (verts, _) = articulated_leg_boot(rings, segs, hx, sz, kb, af);
            DeformingMeshFrame {
                frame: f as i32,
                vertices: verts,
            }
        })
        .collect();

    // Verify genuine non-rigid deformation (sole-to-knee-to-hip distance changes).
    let d0 = Vec3::from(frames[0].vertices[0])
        .distance(Vec3::from(*frames[0].vertices.last().unwrap()));
    let d7 = Vec3::from(frames[7].vertices[0])
        .distance(Vec3::from(*frames[7].vertices.last().unwrap()));
    let knee_v = (1 + (rings / 2) * segs) as usize;
    let dk0 = Vec3::from(frames[0].vertices[0]).distance(Vec3::from(frames[0].vertices[knee_v]));
    let dk3 = Vec3::from(frames[3].vertices[0]).distance(Vec3::from(frames[3].vertices[knee_v]));
    assert!(
        (d7 - d0).abs() > 1e-4 || (dk3 - dk0).abs() > 1e-3,
        "expected non-rigid leg deformation"
    );

    let leg_mesh = DeformingMeshData::new(tris, frames);
    assert!(!leg_mesh.is_open(), "leg+boot mesh must be closed");

    // Use damp packed snow (wetness = 0.45) to verify both snow_pack and snow_wet.
    let mut mat = SnowMaterial::packed();
    mat.wetness = 0.45;

    let leg_col = SnowCollider::new("leg_boot", ColliderShape::DeformingMesh(leg_mesh.clone()))
        .grip(0.45, 120.0);
    assert!(leg_col.track_contact, "deforming mesh tracks contact by default");

    let cfg = SnowConfig {
        cell,
        fps: 24.0,
        min: [-0.40, -0.28, -0.04],
        max: [0.40, 0.28, 0.72],
        materials: vec![mat],
        colliders: vec![ground(), leg_col],
        measure_contact: true,
        ..Default::default()
    };
    let spacing = cfg.spacing();
    let mut solver = SnowSolver::new(cfg).expect("snow solver");
    assert!(!solver.has_vertex_contact(0), "plane must not track vertex contact");
    assert!(solver.has_vertex_contact(1), "deforming leg must track vertex contact");

    let bed = snow_block([-0.34, -0.22, 0.0], [0.34, 0.22, snow_top], spacing, 0);
    solver.add(&bed, true).expect("add snow");

    let mut total_impulse = Vec3::ZERO;
    for f in 1..=7 {
        let stats = solver.step_frame().expect("step");
        assert!(stats.active > 0, "frame {f}: deforming leg must wake snow");
        total_impulse += Vec3::from(solver.contact()[1].impulse);
    }

    // 1. Check momentum transfer: boot pushed downward (-Z) and forward (+X),
    //    so reaction impulse on the boot (v_before - v_after) is negative X / positive Z.
    eprintln!("walking boot cumulative impulse (f1..7): {total_impulse:?}");
    assert!(
        total_impulse.x < -0.01 && total_impulse.z > 0.01,
        "expected opposing contact impulse on striding boot, got {total_impulse:?}"
    );

    // 2. Check zero deep tunneling inside the closed leg+boot at frame 7.
    let pts7 = solver.read_particles().expect("read particles");
    let dt = 1.0 / 24.0;
    let mut tunneled = 0usize;
    for p in &pts7 {
        let (_, d, _) = leg_mesh.evaluate_sdf_and_velocity(p.position, 7.0, dt);
        if d < -0.75 * cell {
            tunneled += 1;
        }
    }
    assert_eq!(
        tunneled, 0,
        "{tunneled} snow particles tunneled inside the deforming boot at frame 7"
    );

    // 3. Check continuous footprint trench carved along x in [-0.08, 0.10], |y| < 0.03
    //    versus undisturbed flank |y| in [0.14, 0.20].
    let max_z_in = |x0: f32, x1: f32, y_min: f32, y_max: f32| -> f32 {
        pts7.iter()
            .filter(|p| {
                p.position[0] >= x0
                    && p.position[0] <= x1
                    && p.position[1].abs() >= y_min
                    && p.position[1].abs() <= y_max
            })
            .map(|p| p.position[2])
            .fold(0.0_f32, f32::max)
    };
    let flank_z = max_z_in(-0.10, 0.10, 0.15, 0.20);
    for (x0, x1) in [(-0.08, -0.02), (-0.02, 0.04), (0.04, 0.10)] {
        let trench_z = max_z_in(x0, x1, 0.0, 0.025);
        eprintln!("trench [{x0:.2}, {x1:.2}]: max_z={trench_z:.4} vs flank={flank_z:.4}");
        assert!(
            trench_z < flank_z - 0.04,
            "expected carved trench at [{x0}, {x1}]: trench_z={trench_z:.4}, flank_z={flank_z:.4}"
        );
    }

    // 4. Check per-vertex snow_pack and snow_wet feedback at frame 7.
    let fb7 = solver.vertex_contact(1).expect("read vertex contact");
    assert_eq!(fb7.len(), leg_mesh.vertex_count());
    let mut submerged_packed = 0usize;
    let mut submerged_wet = 0usize;
    let mut max_pack = 0.0_f32;
    let mut max_wet = 0.0_f32;
    let mut upper_checked = 0usize;
    // Check minimum z reached by each vertex across frames 0..=7.
    for (vi, c) in fb7.iter().enumerate() {
        assert!((0.0..=1.0).contains(&c.snow_pack));
        assert!((0.0..=1.0).contains(&c.snow_wet));
        let min_z = (0..=7)
            .map(|f| leg_mesh.frames[f].vertices[vi][2])
            .fold(f32::INFINITY, f32::min);
        if min_z < 0.08 {
            if c.snow_pack > 0.0 {
                submerged_packed += 1;
            }
            if c.snow_wet > 0.0 {
                submerged_wet += 1;
            }
            max_pack = max_pack.max(c.snow_pack);
            max_wet = max_wet.max(c.snow_wet);
        } else if min_z > snow_top + 0.12 {
            upper_checked += 1;
            assert_eq!(
                c.snow_pack, 0.0,
                "vertex {vi} (min_z={min_z:.3}) above snowline must have snow_pack == 0.0"
            );
            assert_eq!(
                c.snow_wet, 0.0,
                "vertex {vi} (min_z={min_z:.3}) above snowline must have snow_wet == 0.0"
            );
            assert_eq!(c.snow_stain, [0.0; 4]);
        }
    }
    eprintln!(
        "contact feedback f7: submerged_packed={submerged_packed}, submerged_wet={submerged_wet}, max_pack={max_pack:.4}, max_wet={max_wet:.4}, upper_zero={upper_checked}"
    );
    assert!(submerged_packed >= 10 && max_pack > 0.1);
    assert!(submerged_wet >= 10 && max_wet > 0.05);
    assert!(upper_checked >= 20);

    // 5. Lift boot out of snow (frames 8..=9): accumulated snow_pack must persist!
    solver.step_frame().expect("step 8");
    solver.step_frame().expect("step 9");
    let fb9 = solver.vertex_contact(1).expect("read vertex contact f9");
    let max_pack_9 = fb9.iter().map(|c| c.snow_pack).fold(0.0_f32, f32::max);
    assert!(
        max_pack_9 >= max_pack - 1e-6,
        "packed snow should persist after lifting boot: f7={max_pack}, f9={max_pack_9}"
    );
}

#[test]
fn static_triangle_mesh_has_zero_contact_tracking_overhead_by_default() {
    let (verts, tris) = articulated_leg_boot(6, 8, 0.0, 0.0, 0.0, 0.0);
    let col = SnowCollider::new(
        "static_prop",
        ColliderShape::TriangleMesh(TriangleMeshData {
            vertices: verts,
            triangles: tris,
        }),
    );
    assert!(!col.track_contact);
}

#[test]
fn deforming_collider_gpu_update_benchmark() {
    if !gpu() {
        return;
    }
    // ~4,096 triangles (rings=63, segs=32 -> 2*64*32 = 4,096 tris) and
    // ~10,240 triangles (rings=79, segs=64 -> 2*80*64 = 10,240 tris).
    for (rings, segs) in [(63u32, 32u32), (79u32, 64u32)] {
        let (_, tris) = articulated_leg_boot(rings, segs, 0.0, 0.02, 0.0, 0.0);
        let tri_count = tris.len();
        let n_frames = 24u32;
        let frames: Vec<DeformingMeshFrame> = (0..=n_frames + 2)
            .map(|f| {
                let t = f as f32 / n_frames as f32;
                let (verts, _) = articulated_leg_boot(
                    rings,
                    segs,
                    -0.15 + 0.30 * t,
                    0.02 + 0.04 * (t * std::f32::consts::PI).sin(),
                    0.06 * (t * std::f32::consts::TAU).sin(),
                    0.03 * (t * std::f32::consts::TAU).cos(),
                );
                DeformingMeshFrame {
                    frame: f as i32,
                    vertices: verts,
                }
            })
            .collect();
        let mesh = DeformingMeshData::new(tris, frames);
        let v_count = mesh.vertex_count();
        let cfg = SnowConfig {
            cell: 0.015,
            fps: 24.0,
            min: [-0.6, -0.4, -0.05],
            max: [0.6, 0.4, 0.65],
            colliders: vec![
                ground(),
                SnowCollider::new("actor_leg", ColliderShape::DeformingMesh(mesh)),
            ],
            ..Default::default()
        };
        let mut solver = SnowSolver::new(cfg).expect("solver");
        // Warmup
        for f in 1..=3 {
            solver.update_deforming_colliders(f).expect("warmup");
        }
        let mut times_ms = Vec::new();
        for f in 4..=n_frames {
            let t0 = Instant::now();
            solver.update_deforming_colliders(f).expect("update");
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(f64::total_cmp);
        let min = times_ms[0];
        let med = times_ms[times_ms.len() / 2];
        let max = *times_ms.last().unwrap();
        let mean = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
        eprintln!(
            "BENCH deforming_collider_update: verts={v_count} tris={tri_count} min={min:.3}ms median={med:.3}ms mean={mean:.3}ms max={max:.3}ms"
        );
        assert!(
            med.is_finite() && med < 50.0,
            "unexpectedly slow deforming collider update: median={med:.3}ms"
        );
    }
}
#[test]
fn large_terrain_cover_and_clamped_sdf_plus_domain_culled_actor() {
    use ba_snow_gpu::{
        Cover, SnowMaterial, SnowSceneConfig, SnowSession, Surface,
        cover::{CoverConfig, Receiver, sample_cover_with_skirt},
        sdf::MeshSdf,
    };

    // 90m x 90m terrain mesh (~180k tris) like an outdoor forest floor.
    let n = 301usize;
    let mut tv = Vec::with_capacity(n * n);
    for j in 0..n {
        let y = -45.0 + 90.0 * (j as f32) / ((n - 1) as f32);
        for i in 0..n {
            let x = -45.0 + 90.0 * (i as f32) / ((n - 1) as f32);
            let z = -0.08 + 0.02 * (x * 0.4).sin() * (y * 0.4).cos();
            tv.push([x, y, z]);
        }
    }
    let mut tt = Vec::with_capacity(2 * (n - 1) * (n - 1));
    for j in 0..(n - 1) {
        for i in 0..(n - 1) {
            let c = (j * n + i) as u32;
            let n32 = n as u32;
            tt.push([c, c + 1, c + n32 + 1]);
            tt.push([c, c + n32 + 1, c + n32]);
        }
    }

    // 1. SnowCover.within(small window) on 90m terrain completes in well under a second.
    let cover_cfg = CoverConfig {
        depth_m: 0.14,
        min: [-0.55, -0.80],
        max: [0.55, 0.70],
        max_slope_deg: 88.0,
        feather_m: 0.20,
        ..Default::default()
    };
    let t_cov = Instant::now();
    let (parts, _skirt) = sample_cover_with_skirt(
        &[Receiver {
            vertices: &tv,
            triangles: &tt,
            holds_snow: true,
        }],
        &cover_cfg,
        0.007,
    )
    .expect("cover on 90m terrain");
    let cov_ms = t_cov.elapsed().as_secs_f64() * 1e3;
    eprintln!("BENCH 90m_terrain_cover: {cov_ms:.1}ms, particles={}", parts.len());
    assert!(!parts.is_empty());

    // 2. Domain-clamped MeshSdf on 90m terrain stays compact and accurate (never 49B voxels!).
    let dom_min = [-0.62, -0.90, -0.15];
    let dom_max = [0.62, 0.80, 0.65];
    let t_sdf = Instant::now();
    let sdf = MeshSdf::build_in_bounds(&tv, &tt, 0.007, 0.021, 0.0035, Some((dom_min, dom_max)))
        .expect("clamped 90m MeshSdf");
    let sdf_ms = t_sdf.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "BENCH 90m_terrain_clamped_sdf: {sdf_ms:.1}ms, dims={:?} ({} voxels)",
        sdf.dims,
        sdf.phi.len()
    );
    assert!(sdf.phi.len() < 15_000_000, "unclamped SDF leaked: {:?}", sdf.dims);
    let exact_z = -0.08 + 0.02 * (0.15f32 * 0.4).sin() * (-0.20f32 * 0.4).cos();
    let d_above = sdf.sample([0.15, -0.20, exact_z + 0.04]);
    assert!(
        (d_above - (0.04 - 0.0035)).abs() < 0.003,
        "clamped terrain SDF height error: got {d_above}"
    );

    // 3. Full SnowSession with 90m static terrain + 60k-tri deforming actor (mostly above domain).
    let (mut boot_v, mut boot_t) = articulated_leg_boot(24, 32, 0.0, 0.02, 0.0, 0.0);
    // Add 50k distant upper-body triangles above the snow domain (z in [0.9, 1.8]).
    let base = boot_v.len() as u32;
    let rings = 100u32;
    let segs = 250u32;
    boot_v.push([0.0, 0.0, 1.8]);
    for r in 1..rings {
        let th = std::f32::consts::PI * (r as f32) / (rings as f32);
        for s in 0..segs {
            let ph = std::f32::consts::TAU * (s as f32) / (segs as f32);
            boot_v.push([0.2 * th.sin() * ph.cos(), 0.2 * th.sin() * ph.sin(), 1.35 + 0.45 * th.cos()]);
        }
    }
    let bot = boot_v.len() as u32;
    boot_v.push([0.0, 0.0, 0.9]);
    for s in 0..segs {
        let s1 = (s + 1) % segs;
        boot_t.push([base, base + 1 + s, base + 1 + s1]);
    }
    for r in 0..(rings - 2) {
        let r0 = base + 1 + r * segs;
        let r1 = base + 1 + (r + 1) * segs;
        for s in 0..segs {
            let s1 = (s + 1) % segs;
            boot_t.push([r0 + s, r1 + s, r1 + s1]);
            boot_t.push([r0 + s, r1 + s1, r0 + s1]);
        }
    }
    let last_r = base + 1 + (rings - 2) * segs;
    for s in 0..segs {
        let s1 = (s + 1) % segs;
        boot_t.push([last_r + s, bot, last_r + s1]);
    }
    let frames: Vec<DeformingMeshFrame> = (0..5)
        .map(|f| {
            let dy = -0.02 * f as f32;
            DeformingMeshFrame {
                frame: f,
                vertices: boot_v.iter().map(|&[x, y, z]| [x, y + dy, z]).collect(),
            }
        })
        .collect();
    let actor_mesh = DeformingMeshData::new(boot_t, frames);

    let t_init = Instant::now();
    let mut session = SnowSession::new(SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.014,
            fps: 24.0,
            min: dom_min,
            max: dom_max,
            materials: vec![SnowMaterial::packed()],
            colliders: vec![
                SnowCollider::new(
                    "terrain90m",
                    ColliderShape::TriangleMesh(ba_fluid_gpu::collider::TriangleMeshData {
                        vertices: tv.clone(),
                        triangles: tt.clone(),
                    }),
                ),
                SnowCollider::new("actor", ColliderShape::DeformingMesh(actor_mesh)),
            ],
            ..Default::default()
        },
        covers: vec![Cover {
            surfaces: vec![Surface {
                vertices: tv,
                triangles: tt,
                holds_snow: true,
            }],
            config: cover_cfg,
        }],
        ..Default::default()
    })
    .expect("SnowSession with 90m terrain + 50k-tri actor");
    let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
    let t_run = Instant::now();
    for _ in 0..3 {
        session.step().expect("step");
    }
    let run_ms = t_run.elapsed().as_secs_f64() * 1e3;
    eprintln!("BENCH snow_90m_terrain_plus_actor: init={init_ms:.1}ms, 3_steps={run_ms:.1}ms");
}

#[test]
fn dry_boot_has_partial_coverage_and_sheds_on_a_kick() {
    if !gpu() {
        return;
    }
    let (_, tris) = articulated_leg_boot(10, 16, 0.0, 0.0, 0.0, 0.0);
    let frames = [0.16, 0.1, 0.04, 0.04, 0.04, 0.04, 0.04, 0.2, 0.36, 0.36]
        .into_iter()
        .enumerate()
        .map(|(i, z)| DeformingMeshFrame {
            frame: i as i32,
            vertices: articulated_leg_boot(10, 16, 0.0, z, 0.0, 0.0).0,
        })
        .collect();
    let boot = SnowCollider::new(
        "boot",
        ColliderShape::DeformingMesh(DeformingMeshData::new(tris, frames)),
    )
    .grip(0.45, 120.0);
    let cfg = SnowConfig {
        cell: 0.02,
        fps: 24.0,
        min: [-0.4, -0.28, -0.04],
        max: [0.4, 0.28, 0.96],
        materials: vec![SnowMaterial::powder()],
        colliders: vec![ground(), boot],
        ..Default::default()
    };
    let bed = snow_block([-0.31, -0.2, 0.0], [0.31, 0.2, 0.14], cfg.spacing(), 0);
    let mut solver = SnowSolver::new(cfg).unwrap();
    solver.add(&bed, true).unwrap();
    let mut before = 0.0;
    for f in 1..=9 {
        solver.step_frame().unwrap();
        let feedback = solver.vertex_contact(1).unwrap();
        let sum: f32 = feedback.iter().map(|v| v.snow_pack).sum();
        if f == 6 {
            assert!(feedback.iter().all(|v| v.snow_pack < 0.99));
            assert!(feedback.iter().any(|v| v.snow_pack > 0.1));
            before = sum;
        }
        if f == 9 {
            assert!(sum > 0.0 && sum < before, "coating {before} -> {sum}");
        }
    }
}
