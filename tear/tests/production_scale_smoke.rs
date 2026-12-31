//! Production-scale smoke gate for Baku's heaviest real workloads.
//!
//! Every test exercises real runtime behavior (GPU physics, cover meshing,
//! cache round-trips, linked masters, camera cuts, workbench and Cycles GPU
//! renders) and prints wall-clock timings. Tests skip only when no GPU adapter
//! is present; Cycles skips only when no Cycles worker/runtime is installed.

use std::{
    collections::BTreeSet,
    env,
    ffi::CString,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::{Arc, Mutex, PoisonError},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use ba_core::dom::{
    Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
};
use ba_ffi::sim_persist::{
    Liquid01BindSpec, SnowBindSpec, apply_bfluid01_to_engine, apply_snow_frame_to_engine,
    bfluid01_frame_name, encode_bfluid01_bytes,
};
use ba_ffi::*;
use ba_fluid_gpu::{
    DomainConfig, LiquidConfig, LiquidPreset,
    collider::{Collider, ColliderShape, DeformingMeshData, DeformingMeshFrame},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    gpu_context::{GpuContext, gpu_available},
    session::FluidSession,
};
use ba_snow_gpu::{
    CoupledStepper, Cover, SnowCollider, SnowConfig, SnowLiquidCoupling, SnowMaterial,
    SnowParticle, SnowSceneConfig, SnowSession, SnowSolver, Surface, Volume, VolumeShape, cache,
    cover::CoverConfig, derive_stain_color,
};
use bytemuck::Zeroable;
use glam::Vec3;

/// Serializes in-process GPU sessions and context-drop observations within
/// this test binary.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn skip_no_gpu(test: &str) -> bool {
    if gpu_available() {
        false
    } else {
        eprintln!("skip {test}: no usable GPU adapter on this host");
        true
    }
}

fn ms(elapsed: std::time::Duration) -> f64 {
    elapsed.as_secs_f64() * 1000.0
}

// ---------------------------------------------------------------------------
// 1. 100k+ triangle animated deforming limb, > 32 auto substeps
// ---------------------------------------------------------------------------

/// Closed outward-wound articulated two-segment limb + boot with real
/// non-rigid knee/ankle deformation.
fn articulated_limb(
    rings: u32,
    segs: u32,
    root_x: f32,
    sole_z: f32,
    knee_bend: f32,
    ankle_flex: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let total_h = 0.42_f32;
    let mut verts = Vec::with_capacity(((rings + 1) * segs + 2) as usize);
    let ring_center = |u: f32| -> (f32, f32, f32, f32) {
        let z = sole_z + u * total_h;
        let knee_offset = if u < 0.5 {
            let s = 0.5 - u;
            knee_bend * (1.0 - 2.0 * s) - ankle_flex * (2.0 * s)
        } else {
            let s = u - 0.5;
            knee_bend * (1.0 - 2.0 * s)
        };
        let boot_t = ((0.22 - u) / 0.22).clamp(0.0, 1.0);
        let rx = 0.055 + 0.045 * boot_t;
        let ry = 0.052 + 0.012 * boot_t;
        let cx = root_x + knee_offset + 0.03 * boot_t;
        (cx, z, rx, ry)
    };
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
    let (tcx, _, _, _) = ring_center(1.0);
    verts.push([tcx, 0.0, sole_z + total_h]);

    let mut tris = Vec::with_capacity(((rings * 2 + 2) * segs) as usize);
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([0, 1 + n, 1 + s]);
    }
    for r in 0..rings {
        let a = 1 + r * segs;
        let b = a + segs;
        for s in 0..segs {
            let n = (s + 1) % segs;
            tris.push([a + s, a + n, b + n]);
            tris.push([a + s, b + n, b + s]);
        }
    }
    let last = 1 + rings * segs;
    for s in 0..segs {
        let n = (s + 1) % segs;
        tris.push([top_idx, last + s, last + n]);
    }
    (verts, tris)
}

#[test]
fn production_100k_deforming_limb_snow_requires_fast_substeps() {
    let started = Instant::now();
    if skip_no_gpu("production_100k_deforming_limb_snow_requires_fast_substeps") {
        return;
    }
    let _guard = lock_gpu();

    // 196 rings x 256 segs closed limb: 100,864 triangles and 50,434 vertices.
    let (rings, segs) = (196u32, 256u32);
    let (_, tris) = articulated_limb(rings, segs, 0.0, 0.0, 0.0, 0.0);
    assert!(
        tris.len() >= 100_000,
        "production deforming mesh must have >= 100k triangles, got {}",
        tris.len()
    );
    assert_eq!(tris.len(), 100_864);

    let mut frames = Vec::with_capacity(25);
    for f in 0..=24u32 {
        let t = f as f32 / 24.0;
        let root_x = -0.24 + 0.48 * t;
        let sole_z = 0.035 + 0.02 * (std::f32::consts::TAU * 2.0 * t).sin();
        // Fast 6 Hz reciprocating kick (4 frames per cycle, alternating
        // +/-1/0 amplitude) so every frame crosses many cells.
        let phase = (t * 6.0).fract();
        let tri = 4.0 * (phase - 0.5).abs() - 1.0;
        let knee = 0.26 * tri;
        let ankle = -0.07 * tri;
        let (verts, _) = articulated_limb(rings, segs, root_x, sole_z, knee, ankle);
        for v in &verts {
            assert!(
                v.iter().all(|c| c.is_finite()),
                "frame {f} non-finite vertex"
            );
        }
        frames.push(DeformingMeshFrame {
            frame: f as i32,
            vertices: verts,
        });
    }
    let mesh = DeformingMeshData::new(tris, frames);
    mesh.validate().expect("deforming mesh validates");
    assert!(mesh.is_animated());
    assert!(!mesh.is_open(), "limb + boot must be closed");

    let cell = 0.02f32;
    let ground = SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
    .grip(0.5, 0.0);
    let limb =
        SnowCollider::new("limb", ColliderShape::DeformingMesh(mesh.clone())).grip(0.45, 120.0);
    let cfg = SnowConfig {
        cell,
        fps: 24.0,
        min: [-0.75, -0.35, -0.05],
        max: [0.75, 0.35, 0.65],
        materials: vec![SnowMaterial::packed()],
        colliders: vec![ground, limb],
        substeps: 0,
        measure_contact: true,
        ..Default::default()
    };
    let min_speed = (1..=24)
        .map(|f| cfg.collider_speed(f))
        .fold(f32::INFINITY, f32::min);
    assert!(
        min_speed > 32.0 * cfg.fps * cell / 3.0,
        "limb motion must demand > 32 substeps (min collider speed {min_speed:.3} m/s)"
    );

    let spacing = cfg.spacing();
    let mut bed = Vec::new();
    let min = [-0.38f32, -0.20, 0.0];
    let max = [0.38f32, 0.20, 0.10];
    let n = [0, 1, 2].map(|k| ((max[k] - min[k]) / spacing).round() as usize);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let p = [x, y, z].map(|i| (i as f32 + 0.5) * spacing);
                let pos = [min[0] + p[0], min[1] + p[1], min[2] + p[2]];
                bed.push(SnowParticle {
                    position: pos,
                    fill: 1.0,
                    material: 0,
                    overburden: (max[2] - pos[2]).max(0.0),
                    ..Zeroable::zeroed()
                });
            }
        }
    }

    let t_build = Instant::now();
    let mut solver =
        SnowSolver::new(cfg.clone()).expect("snow solver with 100k-tri deforming collider");
    assert!(solver.has_vertex_contact(1));
    solver.add(&bed, true).expect("add snow bed");
    let build_ms = ms(t_build.elapsed());
    eprintln!(
        "production_100k_deforming_limb_snow stage: tris={} verts={} bed={} build={build_ms:.1}ms",
        100_864u32,
        mesh.vertex_count(),
        bed.len()
    );

    let t_solve = Instant::now();
    let mut max_substeps = 0u32;
    let mut min_substeps = u32::MAX;
    for f in 1..=24u32 {
        let stats = solver
            .step_frame()
            .unwrap_or_else(|e| panic!("frame {f}: {e}"));
        assert_eq!(stats.frame, f);
        assert!(
            stats.substeps > 32,
            "frame {f}: fast limb must require > 32 substeps, got {} (speed {:.3} m/s)",
            stats.substeps,
            cfg.collider_speed(f)
        );
        max_substeps = max_substeps.max(stats.substeps);
        min_substeps = min_substeps.min(stats.substeps);
        assert!(stats.max_speed.is_finite() && stats.max_speed < 100.0);
        assert!(
            stats.active > 0,
            "frame {f}: deforming limb must keep snow active"
        );
        let elapsed = ms(t_solve.elapsed());
        eprintln!(
            "production_100k_deforming_limb_snow frame {f}: substeps={} active={} elapsed={elapsed:.1}ms timings={:?}",
            stats.substeps, stats.active, stats.timings
        );
        assert!(
            elapsed < 120_000.0,
            "frame {f}: solve exceeded 120 s budget ({elapsed:.1} ms) - CPU spin guard"
        );
    }
    let solve_ms = ms(t_solve.elapsed());

    let particles = solver.read_particles().expect("read particles");
    assert!(!particles.is_empty());
    let mut max_particle_speed = 0.0f32;
    for p in &particles {
        assert!(
            p.position.iter().all(|c| c.is_finite()),
            "non-finite snow particle position {:?}",
            p.position
        );
        for axis in 0..3 {
            assert!(
                p.position[axis] >= cfg.min[axis] - 0.1 && p.position[axis] <= cfg.max[axis] + 0.1,
                "snow particle escaped/exploded to {:?}",
                p.position
            );
        }
        let v = Vec3::from(p.velocity).length();
        assert!(v.is_finite(), "non-finite snow velocity {:?}", p.velocity);
        max_particle_speed = max_particle_speed.max(v);
    }
    assert!(
        max_particle_speed < 100.0,
        "snow exploded at {max_particle_speed} m/s"
    );

    let impulse = Vec3::from(solver.contact()[1].impulse);
    assert!(
        impulse.length() > 1e-4,
        "deforming limb must receive real collision impulse, got {impulse:?}"
    );
    let vertex_contact = solver.vertex_contact(1).expect("vertex contact");
    assert_eq!(vertex_contact.len(), mesh.vertex_count());
    let max_pack = vertex_contact
        .iter()
        .map(|c| c.snow_pack)
        .fold(0.0f32, f32::max);
    assert!(
        max_pack > 0.05,
        "limb vertices must accumulate snow contact, got {max_pack}"
    );

    let mesh_out = solver.mesh().expect("snow surface mesh");
    assert!(
        !mesh_out.positions.is_empty(),
        "snow surface mesh must be non-empty"
    );
    assert_eq!(mesh_out.positions.len(), mesh_out.normals.len());
    let vertex_count = mesh_out.positions.len();
    for p in &mesh_out.positions {
        assert!(
            p.iter().all(|c| c.is_finite()),
            "non-finite mesh vertex {p:?}"
        );
        for axis in 0..3 {
            assert!(p[axis] >= cfg.min[axis] - 0.25 && p[axis] <= cfg.max[axis] + 0.25);
        }
    }
    for normal in &mesh_out.normals {
        assert!(
            normal.iter().all(|c| c.is_finite()),
            "non-finite mesh normal {normal:?}"
        );
        let len = Vec3::from(*normal).length();
        assert!(
            len > 0.25 && len < 1.75,
            "degenerate mesh normal length {len}"
        );
    }
    assert!(!mesh_out.indices.is_empty());
    assert!(
        mesh_out
            .indices
            .iter()
            .all(|&i| (i as usize) < vertex_count)
    );

    let total_ms = ms(started.elapsed());
    eprintln!(
        "production_100k_deforming_limb_snow: tris={} verts={} frames=24 build={build_ms:.1}ms solve={solve_ms:.1}ms total={total_ms:.1}ms substeps={min_substeps}..={max_substeps} particles={} mesh_verts={vertex_count} max_speed={max_particle_speed:.2} impulse={:.4}",
        100_864u32,
        mesh.vertex_count(),
        particles.len(),
        impulse.length()
    );
    assert!(
        solve_ms < 120_000.0,
        "100k deforming snow solve exceeded 120 s budget: {solve_ms:.1} ms"
    );
}

// ---------------------------------------------------------------------------
// 2. 90 m sloped terrain with feathered local SnowCover window
// ---------------------------------------------------------------------------

fn sloped_terrain_grid(
    half_extent: f32,
    cells: u32,
    slope_rad: f32,
) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let tan = slope_rad.tan();
    let n = cells + 1;
    let mut verts = Vec::with_capacity((n * n) as usize);
    for j in 0..n {
        let y = -half_extent + 2.0 * half_extent * j as f32 / cells as f32;
        for i in 0..n {
            let x = -half_extent + 2.0 * half_extent * i as f32 / cells as f32;
            verts.push([x, y, x * tan]);
        }
    }
    let mut tris = Vec::with_capacity((cells * cells * 2) as usize);
    for j in 0..cells {
        for i in 0..cells {
            let a = j * n + i;
            let b = a + n;
            tris.push([a, a + 1, b + 1]);
            tris.push([a, b + 1, b]);
        }
    }
    (verts, tris)
}

#[test]
fn production_90m_sloped_terrain_feathered_cover_has_no_rim_seam() {
    let started = Instant::now();
    if skip_no_gpu("production_90m_sloped_terrain_feathered_cover_has_no_rim_seam") {
        return;
    }
    let _guard = lock_gpu();

    let angle_deg = 18.0f32;
    let angle = angle_deg.to_radians();
    let tan_a = angle.tan();
    let (terrain_v, terrain_t) = sloped_terrain_grid(45.0, 180, angle);
    assert_eq!(terrain_t.len(), 64_800, "90 m terrain at 0.5 m grid");

    let cell = 0.03f32;
    let depth = 0.08f32;
    let feather = 0.15f32;
    let win_min = [-1.2f32, -0.9];
    let win_max = [1.2f32, 0.9];
    let cfg = SnowSceneConfig {
        solver: SnowConfig {
            cell,
            fps: 24.0,
            min: [-1.5, -1.2, -0.9],
            max: [1.5, 1.2, 0.9],
            materials: vec![SnowMaterial::packed()],
            ..Default::default()
        },
        covers: vec![Cover {
            surfaces: vec![Surface {
                vertices: terrain_v,
                triangles: terrain_t,
                holds_snow: true,
            }],
            config: CoverConfig {
                depth_m: depth,
                min: win_min,
                max: win_max,
                undulation: 0.0,
                feather_m: feather,
                ..Default::default()
            },
        }],
        ..Default::default()
    };

    let t_build = Instant::now();
    let mut session = SnowSession::new(cfg).expect("build 90 m terrain snow session");
    let build_ms = ms(t_build.elapsed());
    let t_frame = Instant::now();
    let frame = session.frame().expect("frame-0 snow mesh");
    let frame_ms = ms(t_frame.elapsed());
    let total_ms = ms(t_build.elapsed());
    eprintln!(
        "production_90m_sloped_terrain_feathered_cover: terrain=90m/64800tris cover={:.1}x{:.1}m cell={cell} depth={depth} feather={feather} frame0_build={build_ms:.1}ms mesh={frame_ms:.1}ms total={total_ms:.1}ms",
        win_max[0] - win_min[0],
        win_max[1] - win_min[1]
    );
    assert!(
        total_ms < 30_000.0,
        "90 m terrain frame-0 cover build exceeded 30 s budget: {total_ms:.1} ms (build={build_ms:.1} ms mesh={frame_ms:.1} ms)"
    );

    // The cover must stay local to the requested window, not scan or seed the 90 m terrain.
    let particles = session
        .solver()
        .read_particles()
        .expect("read cover particles");
    assert!(!particles.is_empty(), "cover must seed local particles");
    for p in &particles {
        assert!(p.position.iter().all(|c| c.is_finite()));
        assert!(
            p.position[0] >= win_min[0] - 0.05
                && p.position[0] <= win_max[0] + 0.05
                && p.position[1] >= win_min[1] - 0.05
                && p.position[1] <= win_max[1] + 0.05,
            "cover escaped local active window: {:?}",
            p.position
        );
    }

    let mesh = &frame.mesh;
    assert!(!mesh.positions.is_empty());
    assert_eq!(mesh.positions.len(), mesh.normals.len());
    assert!(
        mesh.indices
            .iter()
            .all(|&i| (i as usize) < mesh.positions.len())
    );
    let exact_n = [-angle.sin(), 0.0, angle.cos()];
    let mut max_dz = 0.0f32;
    let mut max_nerr = 0.0f32;
    let mut max_above_any = 0.0f32;
    let mut rim_count = 0usize;
    let mut center_h = 0.0f32;
    let mut center_count = 0usize;
    let mut outer_h = 0.0f32;
    let mut outer_count = 0usize;
    let mut inner_h = 0.0f32;
    let mut inner_count = 0usize;
    const SECTORS: usize = 72;
    let mut sector_hit = [false; SECTORS];

    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        assert!(
            p.iter().all(|c| c.is_finite()),
            "non-finite cover vertex {p:?}"
        );
        assert!(
            n.iter().all(|c| c.is_finite()),
            "non-finite cover normal {n:?}"
        );
        let zg = p[0] * tan_a;
        let dx = (p[0] - win_min[0]).min(win_max[0] - p[0]);
        let dy = (p[1] - win_min[1]).min(win_max[1] - p[1]);
        let d_edge = dx.min(dy);
        let dot = n[0] * exact_n[0] + n[1] * exact_n[1] + n[2] * exact_n[2];
        if d_edge <= 0.5 * cell {
            max_above_any = max_above_any.max(p[2] - zg);
            if dot > 0.2 {
                min_dz_update(&mut max_dz, p[2] - zg);
                max_nerr = max_nerr.max(dot.clamp(-1.0, 1.0).acos().to_degrees());
                rim_count += 1;
                let u = (p[1].atan2(p[0]) + std::f32::consts::PI) / std::f32::consts::TAU;
                let s = ((u * SECTORS as f32).floor() as usize).min(SECTORS - 1);
                sector_hit[s] = true;
            }
        } else if p[2] >= zg - 0.001 {
            let h = p[2] - zg;
            if dot > 0.9 && p[0].abs() < 0.30 && p[1].abs() < 0.30 && h > depth * 0.5 {
                center_h += h;
                center_count += 1;
            }
            // Mid-feather top vertices carry the analytic taper slope, so their
            // normals tilt away from the bare terrain normal; classify the top
            // surface by an upward normal and height above ground instead.
            if n[2] > 0.35 && h > 0.0002 {
                if d_edge >= 0.25 * feather && d_edge <= 0.40 * feather {
                    outer_h += h;
                    outer_count += 1;
                }
                if d_edge >= 0.65 * feather && d_edge <= 0.85 * feather {
                    inner_h += h;
                    inner_count += 1;
                }
            }
        }
    }
    let covered = sector_hit.iter().filter(|&&h| h).count();
    let mean_center = center_h / center_count.max(1) as f32;
    let mean_outer = outer_h / outer_count.max(1) as f32;
    let mean_inner = inner_h / inner_count.max(1) as f32;
    eprintln!(
        "production_90m_terrain rim: rim={rim_count} sectors={covered}/{SECTORS} max_dz={:.4}mm max_above_any={:.4}mm max_nerr={:.3}deg center_h={mean_center:.4}m ({center_count}) feather_outer={mean_outer:.4}m ({outer_count}) feather_inner={mean_inner:.4}m ({inner_count})",
        max_dz * 1000.0,
        max_above_any * 1000.0,
        max_nerr
    );
    assert!(rim_count > 200, "too few rim vertices: {rim_count}");
    assert_eq!(
        covered, SECTORS,
        "gap in outer feathered perimeter coverage"
    );
    assert!(
        max_dz < 0.0005,
        "rim height seam vs sloped terrain: {:.4} mm >= 0.5 mm",
        max_dz * 1000.0
    );
    assert!(
        max_above_any < 0.0005,
        "rim vertex poked {:.4} mm above terrain",
        max_above_any * 1000.0
    );
    assert!(
        max_nerr < 2.0,
        "rim normal mismatch vs terrain: {max_nerr:.3} deg >= 2.0 deg"
    );
    assert!(
        (mean_center - depth).abs() < 0.003,
        "interior cover depth drifted: {mean_center:.4} m vs {depth:.4} m"
    );
    assert!(outer_count > 100 && inner_count > 100);
    assert!(
        mean_inner > mean_outer + 0.010,
        "feather falloff missing: outer={mean_outer:.4} m inner={mean_inner:.4} m"
    );
    assert!(
        mean_inner < mean_center + 0.005,
        "inner feather band overshoots interior depth: {mean_inner:.4} m vs {mean_center:.4} m"
    );
    eprintln!(
        "production_90m_sloped_terrain_feathered_cover PASS total={:.1}ms",
        ms(started.elapsed())
    );
}

fn min_dz_update(max_dz: &mut f32, dz: f32) {
    *max_dz = max_dz.max(dz.abs());
}

// ---------------------------------------------------------------------------
// 3. Coupled snow + arterial blood + caches + #673 playback + GPU release
// ---------------------------------------------------------------------------

fn blood_domain(min: [f32; 3], max: [f32; 3], res: [u32; 3]) -> DomainConfig {
    DomainConfig {
        domain_min: min,
        domain_max: max,
        resolution: res,
        fps: 24.0,
        liquid: LiquidConfig::from_preset(LiquidPreset::ArterialBlood),
        ..DomainConfig::default()
    }
}

fn blood_jet_emitter() -> LiquidEmitter {
    LiquidEmitter {
        id: "blood_jet".into(),
        shape: LiquidEmitterShape::Jet {
            origin: [0.0, 0.0, 0.36],
            direction: [0.0, 0.0, -1.0],
            radius: 0.05,
        },
        initial_velocity: [0.0, 0.0, -5.5],
        continuous: true,
        particles_per_cell: 8,
        start_frame: 0,
        end_frame: Some(8),
        jitter: 0.5,
        enabled: true,
        keyframes: Vec::new(),
        phase: None,
    }
}

fn floor_collider() -> Collider {
    Collider {
        id: "floor".into(),
        shape: ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        keyframes: Vec::new(),
        pivot: None,
        sticky: false,
        friction_override: None,
        adhesion_override: None,
        enabled: true,
    }
}

fn seed_stale_corner_custom_normal(engine: &mut NativeEngine, object_name: &str) {
    let Ok(object) = engine.find(Kind::Object, object_name) else {
        return;
    };
    let mesh = engine
        .ptr(object, "data")
        .expect("object data lookup")
        .expect("object mesh");
    let corners = engine
        .mesh_geometry(mesh)
        .expect("mesh geometry")
        .corner_verts
        .len();
    if corners == 0 {
        return;
    }
    let stale = [0.0f32, 0.0, 1.0].repeat(corners);
    engine
        .mesh_attribute_set(
            object,
            "custom_normal",
            MeshAttributeDomain::Corner,
            MeshAttributeType::FloatVector,
            MeshAttributeValues::Floats(&stale),
        )
        .expect("seed stale CORNER custom_normal");
}

fn verify_mesh_playback(
    engine: &NativeEngine,
    object_name: &str,
    expected_vertices: usize,
    expected_indices: usize,
    expected_positions: &[[f32; 3]],
    expected_normals: &[[f32; 3]],
) {
    let object = engine
        .find(Kind::Object, object_name)
        .unwrap_or_else(|e| panic!("missing playback object {object_name}: {e}"));
    let mesh = engine
        .ptr(object, "data")
        .expect("object data")
        .expect("playback mesh");
    let geom = engine.mesh_geometry(mesh).expect("playback geometry");
    assert_eq!(
        geom.positions.len(),
        expected_vertices,
        "{object_name}: vertex count mismatch"
    );
    assert_eq!(
        geom.corner_verts.len(),
        expected_indices,
        "{object_name}: corner count mismatch"
    );
    if expected_vertices == 0 {
        let attrs = engine.mesh_attributes(object).expect("attributes");
        assert!(
            attrs.iter().all(|a| a.name != "custom_normal"),
            "{object_name}: empty frame must drop stale custom_normal, got {attrs:?}"
        );
        return;
    }
    for (actual, expected) in geom.positions.iter().zip(expected_positions) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() < 2e-2,
                "{object_name}: decoded position drift {actual:?} vs {expected:?}"
            );
        }
    }
    let attrs = engine.mesh_attributes(object).expect("attributes");
    let normal_attr = attrs
        .iter()
        .find(|a| a.name == "custom_normal")
        .unwrap_or_else(|| {
            panic!("{object_name}: missing custom_normal after playback: {attrs:?}")
        });
    assert_eq!(
        normal_attr.domain, "POINT",
        "{object_name}: stale CORNER custom_normal was not dropped cleanly"
    );
    assert_eq!(
        normal_attr.data_type, "FLOAT_VECTOR",
        "{object_name}: custom_normal type"
    );
    assert_eq!(
        normal_attr.len, expected_vertices,
        "{object_name}: custom_normal length"
    );
    let normals = engine
        .foreach_get_floats(mesh, "attributes", "custom_normal", 3)
        .expect("read custom_normal");
    assert_eq!(normals.len(), expected_vertices * 3);
    for (i, chunk) in normals.as_chunks::<3>().0.iter().enumerate() {
        let n = [chunk[0], chunk[1], chunk[2]];
        assert!(
            n.iter().all(|c| c.is_finite()),
            "{object_name}: non-finite normal {n:?}"
        );
        let len = Vec3::from(n).length();
        assert!(
            (len - 1.0).abs() < 1e-3,
            "{object_name}: custom_normal[{i}] not unit length: {len} ({n:?})"
        );
        let expected = expected_normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        let dot = Vec3::from(n).dot(Vec3::from(expected)).clamp(-1.0, 1.0);
        assert!(
            dot > 0.99,
            "{object_name}: custom_normal[{i}] {n:?} drifted from {expected:?} (dot={dot})"
        );
    }
}

#[test]
fn production_coupled_snow_arterial_blood_caches_and_playback() {
    let started = Instant::now();
    if skip_no_gpu("production_coupled_snow_arterial_blood_caches_and_playback") {
        return;
    }
    let _guard = lock_gpu();

    let ctx = GpuContext::acquire().expect("acquire GPU context");
    let summary = &ctx.summary;
    eprintln!(
        "production_coupled GPU adapter: name='{}' backend={} type={} vram={}",
        summary.name, summary.backend, summary.device_type, summary.device_local_vram_bytes
    );
    assert!(
        matches!(
            summary.device_type.as_str(),
            "DiscreteGpu" | "IntegratedGpu"
        ),
        "expected hardware GPU adapter, got software/CPU fallback: {summary:?}"
    );
    let lower = summary.name.to_ascii_lowercase();
    assert!(
        !lower.contains("llvmpipe")
            && !lower.contains("swiftshader")
            && !lower.contains("softpipe"),
        "expected hardware GPU, got software rasterizer '{}'",
        summary.name
    );
    let weak = Arc::downgrade(&ctx);

    // s.snow_look() must install the shared built-in snow material graph.
    {
        let mut look_engine = NativeEngine::new().expect("look engine");
        let mut look_overlay = EngineOverlay::default();
        let ((), _) = with_engine_scene_overlay(&mut look_engine, &mut look_overlay, |scene| {
            let mut first = u32::MAX;
            let mut second = u32::MAX;
            assert_eq!(
                unsafe { ba_scene_snow_look(scene, &mut first) },
                BaStatus::Ok,
                "s.snow_look failed: {}",
                last_error_string()
            );
            assert_eq!(
                unsafe { ba_scene_snow_look(scene, &mut second) },
                BaStatus::Ok,
                "s.snow_look repeat failed: {}",
                last_error_string()
            );
            assert_eq!(first, second, "snow_look must reuse its shared material");
        });
        let has_graph = look_engine
            .items(Kind::Material)
            .into_iter()
            .any(|m| look_engine.node_tree(m).is_ok_and(|tree| tree.is_some()));
        assert!(
            has_graph,
            "snow_look must install a node-tree material graph"
        );
    }

    let mut snow = SnowSession::with_context(
        Arc::clone(&ctx),
        SnowSceneConfig {
            solver: SnowConfig {
                cell: 0.025,
                fps: 24.0,
                min: [-0.45, -0.45, -0.05],
                max: [0.45, 0.45, 0.65],
                materials: vec![SnowMaterial::packed()],
                colliders: vec![
                    SnowCollider::new(
                        "floor",
                        ColliderShape::Plane {
                            normal: [0.0, 0.0, 1.0],
                            offset: 0.0,
                        },
                    )
                    .grip(0.5, 40.0),
                ],
                ..Default::default()
            },
            volumes: vec![Volume {
                shape: VolumeShape::Box {
                    min: [-0.32, -0.32, 0.0],
                    max: [0.32, 0.32, 0.16],
                },
                velocity: [0.0; 3],
                material: 0,
                at_rest: true,
            }],
            ..Default::default()
        },
    )
    .expect("coupled snow session");

    let mut fluid = FluidSession::new();
    fluid
        .init_domain(blood_domain(
            [-0.4, -0.4, 0.0],
            [0.4, 0.4, 0.6],
            [40, 40, 32],
        ))
        .expect("init blood domain");
    fluid
        .add_obstacle(floor_collider())
        .expect("floor obstacle");
    fluid
        .add_emitter(blood_jet_emitter())
        .expect("blood jet emitter");

    let stain_rgb = derive_stain_color(LiquidPreset::ArterialBlood, None);
    let coupling = SnowLiquidCoupling {
        stain_color: stain_rgb,
        ..SnowLiquidCoupling::default()
    };
    CoupledStepper::prepare(&mut fluid, &mut snow, &coupling)
        .expect("prepare two-way snow + arterial blood coupling");
    assert!(snow.solver().is_coupled(), "snow solver must be coupled");
    assert!(
        fluid
            .liquid_solver()
            .expect("liquid solver")
            .has_dynamic_solid(),
        "liquid solver must bind the deforming snow solid"
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let snow_dir = tmp.path().join("bsnow_cache");
    let fluid_dir = tmp.path().join("bfluid_cache");
    fs::create_dir_all(&snow_dir).unwrap();
    fs::create_dir_all(&fluid_dir).unwrap();

    let mut playback = NativeEngine::new().expect("playback engine");
    seed_stale_corner_custom_normal(&mut playback, "Fluid.0.Liquid");
    seed_stale_corner_custom_normal(&mut playback, "Snow.0.Surface");
    let fluid_spec = Liquid01BindSpec {
        index: 0,
        body_material: "",
        spray_material: "",
        pool_material: "",
    };
    let snow_spec = SnowBindSpec {
        index: 0,
        target_object: "",
        fps: 24.0,
        show_powder_mesh: false,
        mist_density: 0.0,
        mist_cell: 0.0,
        snow_material: "",
        flake_material: "",
        powder_material: "",
        contact_targets: &[],
    };

    let t_sim = Instant::now();
    let mut fluid_counts = BTreeSet::new();
    let mut snow_counts = BTreeSet::new();
    let mut fluid_nonempty_frames = 0usize;
    let mut max_stain = 0.0f32;
    for frame in 1..=8u32 {
        let stats = CoupledStepper::step_frame(&mut fluid, &mut snow, &coupling)
            .unwrap_or_else(|e| panic!("coupled step {frame}: {e}"));
        if stats.active > 0 {
            // Snow woke from the blood impact.
        }

        // BSNOW002 cache round-trip from the real GPU snow frame.
        let snow_frame = snow.frame().expect("snow frame");
        let snow_path = cache::write_frame(&snow_dir, &snow_frame).expect("write BSNOW002");
        let snow_bytes = fs::read(&snow_path).expect("read BSNOW002 bytes");
        assert_eq!(&snow_bytes[..8], &cache::MAGIC_V2, "BSNOW002 magic");
        let snow_decoded = cache::read_frame(&snow_dir, frame).expect("read BSNOW002");
        assert_eq!(snow_decoded.frame, frame);
        assert_eq!(
            snow_decoded.mesh.positions.len(),
            snow_frame.mesh.positions.len()
        );
        assert_eq!(
            snow_decoded.mesh.indices.len(),
            snow_frame.mesh.indices.len()
        );
        assert_eq!(
            snow_decoded.mesh.normals.len(),
            snow_frame.mesh.positions.len()
        );
        if !snow_frame.mesh.stain.is_empty() {
            for s in &snow_frame.mesh.stain {
                max_stain = max_stain.max(s[3]);
            }
        }
        snow_counts.insert(snow_decoded.mesh.positions.len());

        // #673: stale incompatible CORNER custom_normal must be dropped cleanly
        // when playback replaces topology with the new POINT custom_normal.
        seed_stale_corner_custom_normal(&mut playback, "Snow.0.Surface");
        apply_snow_frame_to_engine(&mut playback, &snow_spec, &snow_decoded, None)
            .unwrap_or_else(|e| panic!("snow playback frame {frame}: {e:#}"));
        verify_mesh_playback(
            &playback,
            "Snow.0.Surface",
            snow_frame.mesh.positions.len(),
            snow_frame.mesh.indices.len(),
            &snow_frame.mesh.positions,
            &snow_frame.mesh.normals,
        );
        if !snow_frame.mesh.positions.is_empty() {
            let snow_obj = playback.find(Kind::Object, "Snow.0.Surface").unwrap();
            let snow_mesh = playback.ptr(snow_obj, "data").unwrap().unwrap();
            let state = playback
                .foreach_get_floats(snow_mesh, "attributes", "snow_state", 4)
                .expect("snow_state after playback");
            assert_eq!(state.len(), snow_frame.mesh.positions.len() * 4);
        }

        // BFLUID01 cache round-trip from the real GPU liquid mesh.
        let fluid_mesh = fluid.extract_mesh().expect("extract blood mesh");
        let fluid_bytes =
            encode_bfluid01_bytes(frame, fluid_mesh.clone(), None, None).expect("encode BFLUID01");
        assert_eq!(&fluid_bytes[..8], &BFLUID01_MAGIC, "BFLUID01 magic");
        let fluid_path = fluid_dir.join(bfluid01_frame_name(frame));
        fs::write(&fluid_path, &fluid_bytes).expect("write BFLUID01");
        let disk_bytes = fs::read(&fluid_path).expect("read BFLUID01 bytes");
        assert_eq!(&disk_bytes[..8], &BFLUID01_MAGIC);
        seed_stale_corner_custom_normal(&mut playback, "Fluid.0.Liquid");
        apply_bfluid01_to_engine(&mut playback, &fluid_spec, &disk_bytes, frame)
            .unwrap_or_else(|e| panic!("fluid playback frame {frame}: {e:#}"));
        verify_mesh_playback(
            &playback,
            "Fluid.0.Liquid",
            fluid_mesh.positions.len(),
            fluid_mesh.indices.len(),
            &fluid_mesh.positions,
            &fluid_mesh.normals,
        );
        if !fluid_mesh.positions.is_empty() {
            fluid_nonempty_frames += 1;
        }
        fluid_counts.insert(fluid_mesh.positions.len());
        assert!(
            ms(t_sim.elapsed()) < 60_000.0,
            "coupled snow+arterial-blood solve exceeded 60 s budget at frame {frame}"
        );
    }
    let sim_ms = ms(t_sim.elapsed());

    // Real GPU coupling effects: crimson stain/wetness and a carved crater.
    let wet_stain = snow.solver().read_wet_stain().expect("wet/stain state");
    let max_wet = wet_stain.iter().map(|v| v[0]).fold(0.0f32, f32::max);
    let particle_max_stain = wet_stain.iter().map(|v| v[1]).fold(0.0f32, f32::max);
    let after = snow.solver().read_particles().expect("snow particles");
    let center_top = after
        .iter()
        .filter(|p| p.position[0].hypot(p.position[1]) < 0.05)
        .map(|p| p.position[2])
        .fold(0.0f32, f32::max);
    assert!(
        max_wet > 0.30,
        "arterial blood must wet snow (got {max_wet})"
    );
    assert!(
        particle_max_stain > 0.20 || max_stain > 0.20,
        "arterial blood must stain snow (particles={particle_max_stain}, mesh={max_stain})"
    );
    assert!(
        center_top < 0.16 - 0.01,
        "blood jet must carve snow crater (center top {center_top:.4} m)"
    );
    assert!(
        fluid_nonempty_frames >= 4,
        "expected real blood surface frames, got {fluid_nonempty_frames} non-empty"
    );
    assert!(
        fluid_counts.len() > 1,
        "blood surface topology must change across frames, counts={fluid_counts:?}"
    );
    assert!(
        snow_counts.len() > 1,
        "snow surface topology must change across frames, counts={snow_counts:?}"
    );

    // Empty BFLUID01 frame must clear topology and drop stale attributes (#673).
    let empty_mesh = ba_fluid_gpu::mesher::FluidMesh {
        positions: Vec::new(),
        normals: Vec::new(),
        velocities: Vec::new(),
        indices: Vec::new(),
        active_cells: 0,
        vertex_overflow: false,
        triangle_overflow: false,
        extract_ms: 0.0,
    };
    let empty_bytes =
        encode_bfluid01_bytes(999, empty_mesh, None, None).expect("encode empty BFLUID01");
    seed_stale_corner_custom_normal(&mut playback, "Fluid.0.Liquid");
    apply_bfluid01_to_engine(&mut playback, &fluid_spec, &empty_bytes, 999)
        .expect("empty fluid frame playback");
    verify_mesh_playback(&playback, "Fluid.0.Liquid", 0, 0, &[], &[]);

    // Bounded VRAM / buffer release after solve and drop.
    let snow_vram = snow.vram_bytes();
    let fluid_live = fluid.liquid_live_bytes();
    assert!(snow_vram > 0, "expected live snow solver VRAM");
    assert!(fluid_live > 0, "expected live liquid solver VRAM");
    snow.release_scratch();
    let vram = snow.vram_stats();
    assert_eq!(
        vram.mesh, 0,
        "snow mesher buffers must release after release_scratch"
    );
    assert_eq!(
        vram.staging, 0,
        "snow staging buffers must release after release_scratch"
    );
    drop(snow);
    drop(fluid);
    drop(ctx);
    drop(playback);
    assert!(
        weak.upgrade().is_none(),
        "GpuContext must be released once coupled snow/liquid solvers drop"
    );
    let total_ms = ms(started.elapsed());
    eprintln!(
        "production_coupled_snow_arterial_blood: solve+cache+playback={sim_ms:.1}ms total={total_ms:.1}ms fluid_frames={fluid_nonempty_frames} fluid_topologies={} snow_topologies={} max_wet={max_wet:.3} max_stain={:.3} snow_vram={snow_vram} fluid_live={fluid_live}",
        fluid_counts.len(),
        snow_counts.len(),
        particle_max_stain.max(max_stain)
    );
    assert!(
        sim_ms < 60_000.0,
        "coupled snow+arterial-blood solve/cache/playback exceeded 60 s budget: {sim_ms:.1} ms"
    );
}

// ---------------------------------------------------------------------------
// 4. Linked master hierarchy, live render, reopen propagation, cut continuity
// ---------------------------------------------------------------------------

fn ok(status: BaStatus, what: &str) {
    assert_eq!(
        status,
        BaStatus::Ok,
        "{what}: {}",
        ba_ffi::last_error_string()
    );
}

fn camera(eye: [f32; 3], target: [f32; 3], lens_mm: f32) -> BaCamera {
    BaCamera {
        eye,
        target,
        lens_mm,
        focus_m: 0.0,
        fstop: 0.0,
        shutter: 0.0,
        shutter_open: 0.0,
        shutter_close: 0.0,
        continuous: 0,
    }
}

fn render_workbench_frame(scene: u64, frame: u32, out_png: &Path) -> image::RgbImage {
    let c_png = CString::new(out_png.to_str().unwrap()).unwrap();
    let film = BaFilm {
        width: 128,
        height: 96,
        samples: 1,
        columns: 0,
        shutter: 0.0,
    };
    ok(
        unsafe { ba_scene_set_render_engine(scene, c"WORKBENCH".as_ptr()) },
        "set WORKBENCH engine",
    );
    ba_ffi::with_preview_preset(Some(ba_core::preview_raster::Preset::Workbench), || {
        ok(
            unsafe {
                ba_scene_render_ex(
                    scene,
                    &film,
                    c"CPU".as_ptr(),
                    [frame].as_ptr(),
                    1,
                    0,
                    c_png.as_ptr(),
                )
            },
            "render workbench frame",
        );
    });
    let img = image::open(out_png).expect("open rendered PNG").to_rgb8();
    assert_eq!((img.width(), img.height()), (128, 96));
    img
}

fn assert_non_blank(img: &image::RgbImage, label: &str) {
    let first = img.get_pixel(0, 0);
    let varied = img.pixels().any(|p| p != first);
    let bright = img
        .pixels()
        .map(|p| u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2]))
        .max()
        .unwrap_or(0);
    assert!(
        varied && bright > 30,
        "{label}: render is blank/flat (max={bright})"
    );
}

fn material_color(scene: u64, id: u32, param: u32) -> [f32; 4] {
    let mut rgba = [0.0f32; 4];
    ok(
        unsafe { ba_material_get_color(scene, id, param, rgba.as_mut_ptr()) },
        "material get color",
    );
    rgba
}

fn object_first_material(scene: u64, name: &str) -> u32 {
    let c_name = CString::new(name).unwrap();
    let mut id = 0u32;
    ok(
        unsafe { ba_scene_find_object(scene, c_name.as_ptr(), &mut id) },
        "find object",
    );
    let mut slots = [0u32; 16];
    let mut len = 0usize;
    ok(
        unsafe { ba_object_material_slots(scene, id, slots.as_mut_ptr(), slots.len(), &mut len) },
        "object material slots",
    );
    assert!(len > 0, "object {name} has no material slot");
    slots[0]
}

fn decode_exported_snapshot(descriptor: &[u8], arena: &[u8]) -> ba_data_abi::scene_graph::Snapshot {
    assert!(descriptor.len() >= 128 && &descriptor[..4] == b"BSG1");
    let count = u32::from_le_bytes(descriptor[24..28].try_into().unwrap()) as usize;
    assert_eq!(descriptor.len(), 128 + count * 64);
    let mut offset = 0usize;
    let mut payloads = Vec::new();
    for index in 0..count {
        let row = &descriptor[128 + index * 64..128 + (index + 1) * 64];
        let length = u64::from_le_bytes(row[48..56].try_into().unwrap()) as usize;
        payloads.extend_from_slice(&arena[offset..offset + length]);
        let padding = if length == 0 {
            64
        } else {
            (64 - length % 64) % 64
        };
        offset += length + padding;
    }
    assert_eq!(offset, arena.len());
    ba_data_abi::scene_graph::Snapshot::read_payloads(
        descriptor,
        std::io::Cursor::new(&payloads),
        payloads.len() as u64,
    )
    .unwrap()
}

fn export_scene_snapshot(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    frame: u32,
) -> ba_data_abi::scene_graph::Snapshot {
    let temp = tempfile::tempdir().unwrap();
    let descriptor_path = temp.path().join("scene.bsg1");
    let arena_path = temp.path().join("scene.arena");
    let descriptor_c = CString::new(descriptor_path.to_str().unwrap()).unwrap();
    let arena_c = CString::new(arena_path.to_str().unwrap()).unwrap();
    let ((), _) = with_engine_scene_overlay(engine, overlay, |scene| {
        ok(ba_scene_frame(scene, frame), "scene frame");
        ok(
            unsafe {
                ba_scene_export_bsg1(scene, descriptor_c.as_ptr(), arena_c.as_ptr(), 64, 40, 1)
            },
            "scene_export_bsg1",
        );
    });
    let descriptor = fs::read(descriptor_path).unwrap();
    let arena = fs::read(arena_path).unwrap();
    decode_exported_snapshot(&descriptor, &arena)
}

fn snapshot_string(snapshot: &ba_data_abi::scene_graph::Snapshot, hash: ba_data_abi::scene_graph::H) -> Option<String> {
    let bytes = snapshot.bytes(hash)?;
    if bytes.len() < 8 {
        return None;
    }
    let len = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    std::str::from_utf8(bytes.get(8..8 + len)?)
        .ok()
        .map(str::to_owned)
}

fn snapshot_entity_named(
    snapshot: &ba_data_abi::scene_graph::Snapshot,
    name: &str,
) -> Option<ba_data_abi::scene_graph::Entity> {
    ba_core::scene::entities(snapshot)
        .find(|entity| snapshot_string(snapshot, entity.name).as_deref() == Some(name))
}

fn entity_world_position(snapshot: &ba_data_abi::scene_graph::Snapshot, name: &str) -> [f32; 3] {
    let e = snapshot_entity_named(snapshot, name).unwrap_or_else(|| panic!("missing {name}"));
    [e.transform[3], e.transform[7], e.transform[11]]
}

fn build_truck_master(path: &Path, color: [f32; 3], mat_name: &str, truck_dims: [f32; 3]) {
    let mut eng = NativeEngine::new().expect("master engine");
    let mut overlay = EngineOverlay::default();
    let c_truck = CString::new(path.to_str().unwrap()).unwrap();
    eng.defer_edit_no_flush(|engine| {
        let _ = with_engine_scene_overlay(engine, &mut overlay, |s| unsafe {
            let mut mat_id = 0u32;
            let mut pbr: BaPbr = std::mem::zeroed();
            pbr.base_color = color;
            pbr.roughness = 0.35;
            pbr.ior = 1.45;
            pbr.specular = 0.5;
            ok(
                ba_scene_pbr(
                    s,
                    CString::new(mat_name).unwrap().as_ptr(),
                    &pbr,
                    &mut mat_id,
                ),
                "master pbr",
            );
            let (mut truck, mut cab, mut headlight, mut wheel) = (0u32, 0u32, 0u32, 0u32);
            ok(
                ba_scene_primitive(
                    s,
                    c"Truck".as_ptr(),
                    0,
                    truck_dims[0],
                    truck_dims[1],
                    truck_dims[2],
                    0,
                    &mut truck,
                ),
                "Truck root",
            );
            ok(ba_scene_assign(s, truck, mat_id), "assign truck mat");
            ok(
                ba_scene_primitive(s, c"Cab".as_ptr(), 0, 0.9, 1.0, 0.7, 0, &mut cab),
                "Cab child",
            );
            ok(ba_scene_assign(s, cab, mat_id), "assign cab mat");
            ok(ba_scene_parent(s, cab, truck), "parent Cab -> Truck");
            ok(ba_scene_pose(s, cab, 0, 0, 0.0, 0.15, 0.55), "position Cab");
            ok(
                ba_scene_primitive(
                    s,
                    c"Headlight".as_ptr(),
                    0,
                    0.2,
                    0.2,
                    0.2,
                    0,
                    &mut headlight,
                ),
                "Headlight grandchild",
            );
            ok(
                ba_scene_parent(s, headlight, cab),
                "parent Headlight -> Cab",
            );
            ok(
                ba_scene_pose(s, headlight, 0, 0, 0.55, 0.45, 0.0),
                "position Headlight",
            );
            ok(
                ba_scene_primitive(s, c"Wheel_FL".as_ptr(), 0, 0.4, 0.7, 0.7, 0, &mut wheel),
                "Wheel_FL child",
            );
            ok(ba_scene_parent(s, wheel, truck), "parent Wheel_FL -> Truck");
            ok(
                ba_scene_pose(s, wheel, 0, 0, -0.55, 0.45, -0.1),
                "position Wheel_FL",
            );
            ok(ba_scene_save_blend(s, c_truck.as_ptr()), "save truck.blend");
        });
        Ok(())
    })
    .expect("build master");
    eng.flush_deferred().expect("flush master");
}

#[test]
fn production_linked_master_hierarchy_live_render_and_camera_cut_continuity() {
    let started = Instant::now();
    let temp = tempfile::tempdir().expect("tempdir");
    let assets = temp.path().join("assets");
    fs::create_dir_all(&assets).unwrap();
    let master_path = assets.join("truck.blend");
    let shot_path = temp.path().join("truck_shot.blend");

    // 1. Author blue multi-level master hierarchy: Truck -> Cab -> Headlight, Wheel_FL.
    build_truck_master(
        &master_path,
        [0.05, 0.15, 0.92],
        "TruckBlue",
        [1.2, 1.6, 0.5],
    );

    // 2. Build an UNSAVED shot session, link hierarchy with override, animate root
    //    linearly across frames 0..24, define two camera cuts at frames 0 and 12.
    {
        let mut eng = NativeEngine::new().expect("shot engine");
        let mut overlay = EngineOverlay::default();
        let c_master = CString::new(master_path.to_str().unwrap()).unwrap();
        let c_shot = CString::new(shot_path.to_str().unwrap()).unwrap();
        eng.defer_edit_no_flush(|engine| {
            let _ = with_engine_scene_overlay(engine, &mut overlay, |s| unsafe {
                ok(ba_scene_sky(s, 0.12, 0.14, 0.18), "sky");
                let mut linked_ids = [0u32; 16];
                let mut linked_len = 0usize;
                ok(
                    ba_scene_link_asset(
                        s,
                        c_master.as_ptr(),
                        c"Truck".as_ptr(),
                        1,
                        linked_ids.as_mut_ptr(),
                        linked_ids.len(),
                        &mut linked_len,
                    ),
                    "link Truck hierarchy override",
                );
                assert_eq!(linked_len, 4, "expected Truck + Cab + Headlight + Wheel_FL");
                let names: Vec<String> = (0..linked_len)
                    .map(|i| {
                        let mut buf = [0u8; 128];
                        let mut len = 0usize;
                        ok(
                            ba_object_name(s, linked_ids[i], buf.as_mut_ptr(), buf.len(), &mut len),
                            "object name",
                        );
                        String::from_utf8_lossy(&buf[..len]).into_owned()
                    })
                    .collect();
                assert_eq!(names[0], "Truck", "root must be first: {names:?}");
                for expected in ["Cab", "Headlight", "Wheel_FL"] {
                    assert!(
                        names.iter().any(|n| n == expected),
                        "missing {expected}: {names:?}"
                    );
                }
                let truck_id = linked_ids[0];
                let wheel_id = linked_ids[..linked_len]
                    .iter()
                    .copied()
                    .find(|&id| {
                        let mut buf = [0u8; 128];
                        let mut len = 0usize;
                        ok(
                            ba_object_name(s, id, buf.as_mut_ptr(), buf.len(), &mut len),
                            "wheel name",
                        );
                        &buf[..len] == b"Wheel_FL"
                    })
                    .unwrap();
                ok(
                    ba_scene_pose(s, truck_id, 3, 0, -1.0, 0.0, 0.5),
                    "key Truck f0",
                );
                ok(
                    ba_scene_pose(s, truck_id, 3, 24, 1.4, 0.0, 0.5),
                    "key Truck f24",
                );
                ok(
                    ba_scene_pose(s, wheel_id, 4, 0, 0.0, 0.0, 0.0),
                    "key Wheel f0",
                );
                ok(
                    ba_scene_pose(s, wheel_id, 4, 24, std::f32::consts::TAU, 0.0, 0.0),
                    "key Wheel f24",
                );
                let wide = camera([0.0, -5.5, 2.0], [0.0, 0.0, 0.5], 35.0);
                let close = camera([0.4, -2.6, 0.9], [0.2, 0.0, 0.5], 75.0);
                ok(ba_scene_shot(s, 0, c"Wide".as_ptr(), &wide), "shot Wide");
                ok(
                    ba_scene_shot(s, 12, c"Close".as_ptr(), &close),
                    "shot Close",
                );
            });
            Ok(())
        })
        .expect("build shot");
        eng.flush_deferred().expect("flush shot");

        // 3. Live same-session render BEFORE saving or reopening.
        let live_f11 = temp.path().join("live_f11.png");
        let live_f12 = temp.path().join("live_f12.png");
        with_engine_scene_overlay(&mut eng, &mut overlay, |scene| {
            let img11 = render_workbench_frame(scene, 11, &live_f11);
            let img12 = render_workbench_frame(scene, 12, &live_f12);
            assert_ne!(
                img11.as_raw(),
                img12.as_raw(),
                "live render must show camera cut between frames 11 and 12"
            );
            assert_non_blank(&img11, "live f11");
            assert_non_blank(&img12, "live f12");
            let mat_id = object_first_material(scene, "Truck");
            let base = material_color(scene, mat_id, BA_MAT_BASE_COLOR);
            assert!(
                base[2] > base[0] + 0.15,
                "live render before save must have blue Hero material, got base={base:?}"
            );
        });

        // Save the shot only after the live render succeeded.
        with_engine_scene_overlay(&mut eng, &mut overlay, |scene| {
            ok(
                unsafe { ba_scene_save_blend(scene, c_shot.as_ptr()) },
                "save shot.blend",
            );
        });
    }

    // 4. Edit master ONLY (red material + larger Truck geometry), without touching shot.blend.
    build_truck_master(
        &master_path,
        [0.95, 0.05, 0.05],
        "TruckRed",
        [2.0, 1.6, 0.8],
    );

    // 5. Reopen shot.blend: master edits propagate, overrides/hierarchy stay unique,
    //    local animation survives, and the camera cut has 0.000 mm object discontinuity.
    let mut reopened = NativeEngine::open(&shot_path).expect("reopen shot.blend");
    let mut reopen_overlay = EngineOverlay::default();
    for expected in ["Truck", "Cab", "Headlight", "Wheel_FL"] {
        let local_count = reopened
            .items(Kind::Object)
            .into_iter()
            .filter(|&h| {
                reopened
                    .value(h)
                    .is_ok_and(|v| v.ptr("id.lib") == 0 && v.id_name() == expected)
            })
            .count();
        assert_eq!(
            local_count, 1,
            "expected exactly 1 local override for {expected} after reopen, got {local_count}"
        );
    }
    {
        let truck_h = reopened.find(Kind::Object, "Truck").expect("Truck object");
        let truck_mesh = reopened.ptr(truck_h, "data").unwrap().unwrap();
        let geom = reopened.mesh_geometry(truck_mesh).unwrap();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &geom.positions {
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
        }
        let extent = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        assert!(
            (extent[0] - 2.0).abs() < 1e-3
                && (extent[1] - 1.6).abs() < 1e-3
                && (extent[2] - 0.8).abs() < 1e-3,
            "master geometry edit did not propagate: extent={extent:?}"
        );
    }

    let mut snaps = Vec::new();
    for frame in 10..=13u32 {
        snaps.push(export_scene_snapshot(
            &mut reopened,
            &mut reopen_overlay,
            frame,
        ));
    }
    let pos = |i: usize, name: &str| entity_world_position(&snaps[i], name);
    let frames = [10u32, 11, 12, 13];
    for (i, &frame) in frames.iter().enumerate() {
        let expected_x = -1.0 + 2.4 * (frame as f32 / 24.0);
        let p = pos(i, "Truck");
        assert!(
            (p[0] - expected_x).abs() < 0.01,
            "frame {frame}: override animation lost, Truck x={} expected {expected_x}",
            p[0]
        );
        assert!(
            (p[2] - 0.5).abs() < 0.01,
            "frame {frame}: Truck z={} expected 0.5",
            p[2]
        );
    }
    let truck_discontinuity_mm = {
        let p0 = pos(0, "Truck");
        let p1 = pos(1, "Truck");
        let p2 = pos(2, "Truck");
        let p3 = pos(3, "Truck");
        let before = Vec3::from(p1) - Vec3::from(p0);
        let cut = Vec3::from(p2) - Vec3::from(p1);
        let after = Vec3::from(p3) - Vec3::from(p2);
        let expected = 2.4 / 24.0;
        let err = (cut.x - expected)
            .abs()
            .max((before.x - expected).abs())
            .max((after.x - expected).abs())
            .max((cut.y).abs())
            .max((cut.z).abs());
        err * 1000.0
    };
    let headlight_discontinuity_mm = {
        let hl0 = pos(0, "Headlight");
        let hl1 = pos(1, "Headlight");
        let hl2 = pos(2, "Headlight");
        let hl3 = pos(3, "Headlight");
        let cut = Vec3::from(hl2) - Vec3::from(hl1);
        let before = Vec3::from(hl1) - Vec3::from(hl0);
        let after = Vec3::from(hl3) - Vec3::from(hl2);
        let local0 = Vec3::from(hl0) - Vec3::from(pos(0, "Truck"));
        let local2 = Vec3::from(hl2) - Vec3::from(pos(2, "Truck"));
        let err = (cut.x - before.x)
            .abs()
            .max((cut.x - after.x).abs())
            .max((cut.y).abs())
            .max((cut.z).abs())
            .max((local2 - local0).length());
        err * 1000.0
    };
    let cam11 = snaps[1].render_settings().camera;
    let cam12 = snaps[2].render_settings().camera;
    assert_ne!(
        cam11, cam12,
        "camera cut must switch active camera at frame 12"
    );
    let c11 = snaps[1].camera(cam11).expect("camera f11");
    let c12 = snaps[2].camera(cam12).expect("camera f12");
    assert!(
        (c11.lens_mm - 35.0).abs() < 1e-2,
        "f11 lens {}",
        c11.lens_mm
    );
    assert!(
        (c12.lens_mm - 75.0).abs() < 1e-2,
        "f12 lens {}",
        c12.lens_mm
    );
    eprintln!(
        "production_linked_master_cut: truck_discontinuity={truck_discontinuity_mm:.3}mm headlight_discontinuity={headlight_discontinuity_mm:.3}mm cam11={}mm cam12={}mm",
        c11.lens_mm, c12.lens_mm
    );
    assert!(
        truck_discontinuity_mm < 0.0005,
        "object transform discontinuity across camera cut: {truck_discontinuity_mm:.4} mm (expected 0.000 mm)"
    );
    assert!(
        headlight_discontinuity_mm < 0.0005,
        "child transform discontinuity across camera cut: {headlight_discontinuity_mm:.4} mm (expected 0.000 mm)"
    );

    // Reopened render shows propagated red master material + distinct cut frames.
    let c_shot = CString::new(shot_path.to_str().unwrap()).unwrap();
    let mut scene = 0u64;
    ok(
        unsafe { ba_scene_open_native(c_shot.as_ptr(), &mut scene) },
        "open shot native",
    );
    let after_f11 = temp.path().join("after_f11.png");
    let after_f12 = temp.path().join("after_f12.png");
    let img11 = render_workbench_frame(scene, 11, &after_f11);
    let img12 = render_workbench_frame(scene, 12, &after_f12);
    assert_ne!(img11.as_raw(), img12.as_raw());
    assert_non_blank(&img11, "reopened f11");
    assert_non_blank(&img12, "reopened f12");
    let mat_id = object_first_material(scene, "Truck");
    let base = material_color(scene, mat_id, BA_MAT_BASE_COLOR);
    assert!(
        base[0] > base[2] + 0.15,
        "after master edit expected red hierarchy without editing shot.blend, got base={base:?}"
    );
    ok(unsafe { ba_scene_free(scene) }, "free shot native");
    eprintln!(
        "production_linked_master_hierarchy_live_render_and_camera_cut_continuity PASS total={:.1}ms",
        ms(started.elapsed())
    );
}

// ---------------------------------------------------------------------------
// 5. CLI --preset workbench default 960x540/GPU + Cycles GPU frame
// ---------------------------------------------------------------------------

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives under repo root")
        .to_path_buf()
}

fn find_rust_bin(name: &str) -> Option<PathBuf> {
    let exe = format!("{name}{}", env::consts::EXE_SUFFIX);
    if let Some(dir) = env::var_os("BA_TEAR_BIN_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(dir).join(&exe);
        if p.is_file() {
            return Some(fs::canonicalize(&p).unwrap_or(p));
        }
    }
    let root = repo_root();
    let mut dirs = Vec::new();
    if let Some(td) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(td).join("blood-host/bin"));
    }
    dirs.push(root.join("target/blood-host/bin"));
    dirs.push(root.join("dist/blood-host/bin"));
    for d in dirs {
        let cand = d.join(&exe);
        if cand.is_file() {
            return Some(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    None
}

fn find_cycles_worker() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("BA_CYCLES_WORKER").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&raw);
        if p.is_file() {
            return Some(fs::canonicalize(&p).unwrap_or(p));
        }
    }
    if let Ok(p) = ba_core::cycles_live::discover_worker(&[])
        && p.is_file()
    {
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    let exe = format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX);
    for sub in [".local/share/baku/current/lib/cycles", ".local/bin"] {
        let cand = PathBuf::from(&home).join(sub).join(&exe);
        if cand.is_file() {
            return Some(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    None
}

fn short_tempdir() -> tempfile::TempDir {
    let mut builder = tempfile::Builder::new();
    builder.prefix("pss-");
    if cfg!(unix) {
        builder
            .tempdir_in("/tmp")
            .expect("create short /tmp tempdir")
    } else {
        builder.tempdir().expect("create tempdir")
    }
}

fn parse_cli_json(out: &Output, label: &str) -> serde_json::Value {
    assert!(
        out.status.success(),
        "{label} failed ({})\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{label}: invalid JSON output: {e}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

#[test]
fn production_workbench_gpu_defaults_and_cycles_gpu_frame() {
    let started = Instant::now();
    if skip_no_gpu("production_workbench_gpu_defaults_and_cycles_gpu_frame") {
        return;
    }
    let _guard = lock_gpu();

    let Some(ba) = find_rust_bin("ba") else {
        panic!("GPU adapter present but ba binary was not found (set BA_TEAR_BIN_DIR)");
    };
    let Some(daemon) = find_rust_bin("ba-daemon") else {
        panic!("GPU adapter present but ba-daemon binary was not found (set BA_TEAR_BIN_DIR)");
    };
    let cycles_worker = find_cycles_worker();
    if let Some(worker) = &cycles_worker {
        eprintln!("production_workbench cycles worker: {}", worker.display());
    } else {
        eprintln!(
            "production_workbench: ba-cycles-worker not found; Cycles GPU frame will be skipped with reason"
        );
    }

    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let state = tmp.path().join("state");
    let cfg = tmp.path().join("cfg");
    let cache_root = tmp.path().join("cache");
    for dir in [&rt, &state, &cfg, &cache_root] {
        fs::create_dir_all(dir).unwrap();
    }
    let scene_path = tmp.path().join("scene.blend");
    let reset = ba_core::dom::ResetSpec {
        width: 1920,
        height: 1080,
        samples: 8,
        fps: 24,
        factory: true,
    };
    let bytes = reset.encode().expect("encode factory blend");
    let mut engine = NativeEngine::from_bytes(&bytes).expect("load factory blend");
    engine
        .file_save(&scene_path, false, false)
        .expect("save factory blend");
    let scene_str = scene_path.to_str().unwrap().to_owned();

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let session = format!("pss-{}-{nanos:x}", std::process::id());

    let run_cli = |args: &[&str]| -> Output {
        let mut cmd = Command::new(&ba);
        cmd.args(args)
            .env("BAKU_RUNTIME_DIR", &rt)
            .env("BAKU_STATE_DIR", &state)
            .env("XDG_CONFIG_HOME", &cfg)
            .env("XDG_CACHE_HOME", &cache_root)
            .env("BAKU_DAEMON_BIN", &daemon)
            .env("BA_OFFLINE", "1")
            .env_remove("BAKU_SESSION")
            .env_remove("BAKU_TOKEN")
            .env_remove("BA_NATIVE")
            .env_remove("BA_DAEMON");
        if let Some(worker) = &cycles_worker {
            cmd.env("BA_CYCLES_WORKER", worker);
        } else {
            cmd.env_remove("BA_CYCLES_WORKER");
            cmd.env_remove("BA_CORE_CYCLES_WORKER");
            cmd.env_remove("BA_CCL_WORKER");
        }
        cmd.output().expect("spawn ba")
    };
    struct Shutdown<'a> {
        ba: &'a Path,
        rt: &'a Path,
        state: &'a Path,
        cfg: &'a Path,
        cache: &'a Path,
        daemon: &'a Path,
        session: &'a str,
    }
    impl Drop for Shutdown<'_> {
        fn drop(&mut self) {
            let _ = Command::new(self.ba)
                .args(["--session", self.session, "session.shutdown"])
                .env("BAKU_RUNTIME_DIR", self.rt)
                .env("BAKU_STATE_DIR", self.state)
                .env("XDG_CONFIG_HOME", self.cfg)
                .env("XDG_CACHE_HOME", self.cache)
                .env("BAKU_DAEMON_BIN", self.daemon)
                .env("BA_OFFLINE", "1")
                .output();
        }
    }
    let _shutdown = Shutdown {
        ba: &ba,
        rt: &rt,
        state: &state,
        cfg: &cfg,
        cache: &cache_root,
        daemon: &daemon,
        session: &session,
    };

    let open = run_cli(&["--session", &session, "session.open", "--path", &scene_str]);
    parse_cli_json(&open, "session.open scene.blend");

    // 1. Explicit GPU workbench: default 1920x1080 scene at preset workbench
    //    must report 960x540 (not 320x180) and true device GPU.
    let wb0 = tmp.path().join("wb0.png");
    let wb0_str = wb0.to_str().unwrap().to_owned();
    let t_first = Instant::now();
    let out0 = run_cli(&[
        "--session",
        &session,
        "render.frame",
        "--preset",
        "workbench",
        "--device",
        "GPU",
        "--frame",
        "0",
        "--path",
        &wb0_str,
        "--attach",
        "none",
    ]);
    let first_wall_ms = ms(t_first.elapsed());
    let j0 = parse_cli_json(&out0, "render.frame --preset workbench --device GPU");
    assert_eq!(
        j0["width"], 960,
        "workbench default width must be 960, got {j0}"
    );
    assert_eq!(
        j0["height"], 540,
        "workbench default height must be 540, got {j0}"
    );
    assert_eq!(
        j0["device"], "GPU",
        "workbench GPU render must report device GPU: {j0}"
    );
    assert_eq!(j0["preset"], "workbench");
    assert_eq!(
        j0["stats"]["is_blank"], false,
        "workbench render is blank: {j0}"
    );
    let img0 = image::open(&wb0).expect("open wb0.png");
    assert_eq!((img0.width(), img0.height()), (960, 540));

    // 2. Warm frame wall time (daemon/GPU pipelines warm).
    let wb1 = tmp.path().join("wb1.png");
    let wb1_str = wb1.to_str().unwrap().to_owned();
    let t_warm = Instant::now();
    let out1 = run_cli(&[
        "--session",
        &session,
        "render.frame",
        "--preset",
        "workbench",
        "--device",
        "GPU",
        "--frame",
        "0",
        "--path",
        &wb1_str,
        "--attach",
        "none",
    ]);
    let warm_wall_ms = ms(t_warm.elapsed());
    let j1 = parse_cli_json(&out1, "warm render.frame --preset workbench");
    let warm_render_ms = j1["render_ms"].as_f64().unwrap_or(f64::INFINITY);
    assert_eq!(j1["width"], 960);
    assert_eq!(j1["height"], 540);
    assert_eq!(j1["device"], "GPU");
    assert!(
        warm_wall_ms < 10_000.0,
        "warm workbench CLI wall time {warm_wall_ms:.1} ms >= 10 s"
    );
    assert!(
        warm_render_ms < 2_000.0,
        "warm workbench render_ms {warm_render_ms:.1} ms >= 2 s"
    );

    // 3. Omitted device on a GPU-enabled session must also report true GPU (#674).
    let wb_auto = tmp.path().join("wb_auto.png");
    let wb_auto_str = wb_auto.to_str().unwrap().to_owned();
    let out_auto = run_cli(&[
        "--session",
        &session,
        "render.frame",
        "--preset",
        "workbench",
        "--frame",
        "0",
        "--path",
        &wb_auto_str,
        "--attach",
        "none",
    ]);
    let j_auto = parse_cli_json(&out_auto, "render.frame auto-device workbench");
    assert_eq!(j_auto["width"], 960);
    assert_eq!(j_auto["height"], 540);
    assert_eq!(
        j_auto["device"], "GPU",
        "workbench AUTO on a GPU host must report real GPU backend: {j_auto}"
    );
    eprintln!(
        "production_workbench: first_wall={first_wall_ms:.1}ms warm_wall={warm_wall_ms:.1}ms warm_render_ms={warm_render_ms:.1}ms device={} auto_device={} size=960x540",
        j1["device"], j_auto["device"]
    );

    // 4. Real Cycles GPU frame; skip only when no Cycles worker/runtime exists.
    let Some(worker) = cycles_worker.as_ref() else {
        eprintln!(
            "skipping Cycles GPU frame: ba-cycles-worker / Cycles runtime not available on this host"
        );
        eprintln!(
            "production_workbench_gpu_defaults_and_cycles_gpu_frame PASS workbench-only total={:.1}ms",
            ms(started.elapsed())
        );
        return;
    };
    let cyc_png = tmp.path().join("cycles_gpu.png");
    let cyc_str = cyc_png.to_str().unwrap().to_owned();
    let t_cyc = Instant::now();
    let out_cyc = run_cli(&[
        "--session",
        &session,
        "render.frame",
        "--engine",
        "CYCLES",
        "--device",
        "GPU",
        "--samples",
        "4",
        "--width",
        "160",
        "--height",
        "90",
        "--frame",
        "0",
        "--path",
        &cyc_str,
        "--attach",
        "none",
    ]);
    let cycles_wall_ms = ms(t_cyc.elapsed());
    let j_cyc = parse_cli_json(&out_cyc, "render.frame CYCLES GPU");
    let cyc_device = j_cyc["device"].as_str().unwrap_or("CPU");
    assert!(
        matches!(cyc_device, "OPTIX" | "CUDA" | "HIP" | "METAL" | "ONEAPI"),
        "Cycles GPU frame with worker {} reported non-GPU device {cyc_device}: {j_cyc}",
        worker.display()
    );
    assert_eq!(j_cyc["width"], 160);
    assert_eq!(j_cyc["height"], 90);
    assert_eq!(
        j_cyc["stats"]["is_blank"], false,
        "Cycles GPU render is blank: {j_cyc}"
    );
    let img_cyc = image::open(&cyc_png).expect("open cycles_gpu.png");
    assert_eq!((img_cyc.width(), img_cyc.height()), (160, 90));
    assert!(
        cycles_wall_ms < 120_000.0,
        "Cycles GPU frame wall time {cycles_wall_ms:.1} ms >= 120 s"
    );
    eprintln!(
        "production_workbench_cycles: worker={} device={cyc_device} render_ms={} wall_ms={cycles_wall_ms:.1}",
        worker.display(),
        j_cyc["render_ms"]
    );
    eprintln!(
        "production_workbench_gpu_defaults_and_cycles_gpu_frame PASS total={:.1}ms",
        ms(started.elapsed())
    );
}
