//! Real physical / geometric / render invariant tests for the SOTA fluid pillars:
//! tilted rigid domain transform, sparse brick scaling, sleeping-tile paging,
//! moving window shifts, and nested coarse-to-fine BNST feeding.

use std::f32::consts::FRAC_PI_6;
use std::sync::Arc;

use ba_fluid_gpu::config::{
    BoundaryMask, DomainConfig, LiquidConfig, LiquidPreset, MeshingConfig, NestedConfig,
    SolverMode, WindowConfig, WindowKeyframe,
};
use ba_fluid_gpu::emitter::{LiquidEmitter, LiquidEmitterShape};
use ba_fluid_gpu::gpu_context::GpuContext;
use ba_fluid_gpu::nested::{read_bnst_bytes, write_bnst_bytes};
use ba_fluid_gpu::session::FluidSession;
use ba_fluid_gpu::transform::DomainTransform;
use ba_fluid_gpu::types::GpuParticle;

fn acquire_gpu(test: &str) -> Option<Arc<GpuContext>> {
    match GpuContext::acquire() {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            eprintln!("[sota_mountain] skipping {test}: no GPU ({err})");
            None
        }
    }
}

fn water_liquid(max_particles: u32) -> LiquidConfig {
    LiquidConfig {
        max_particles,
        narrow_band: Some(false),
        pressure_iters: 16,
        ..LiquidConfig::from_preset(LiquidPreset::Water)
    }
}

fn one_shot_box(
    id: &str,
    min: [f32; 3],
    max: [f32; 3],
    velocity: [f32; 3],
    ppc: u32,
) -> LiquidEmitter {
    LiquidEmitter {
        id: id.to_string(),
        shape: LiquidEmitterShape::Box { min, max },
        initial_velocity: velocity,
        continuous: false,
        particles_per_cell: ppc,
        start_frame: 0,
        end_frame: Some(0),
        jitter: 0.5,
        enabled: true,
        keyframes: Vec::new(),
        phase: None,
    }
}

fn active_particles(session: &FluidSession) -> Vec<GpuParticle> {
    session
        .read_particles()
        .expect("read particles")
        .into_iter()
        .filter(|p| p.c2_flags[3].to_bits() & 1 != 0)
        .collect()
}

fn mean_velocity(particles: &[GpuParticle]) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    for p in particles {
        for axis in 0..3 {
            sum[axis] += f64::from(p.vel_vol[axis]);
        }
    }
    let inv = 1.0 / particles.len().max(1) as f64;
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn cell_count_for_aabb(cfg: &DomainConfig) -> u64 {
    let (lo, hi) = cfg.transform.world_aabb(cfg.domain_min, cfg.domain_max);
    let dx = cfg.voxel_size();
    let mut cells = 1u64;
    for axis in 0..3 {
        let n = ((hi[axis] - lo[axis]) / dx).ceil().max(1.0) as u64;
        cells = cells.saturating_mul(n);
    }
    cells
}

fn is_finite3(v: [f32; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

// ---------------------------------------------------------------------------
// 1. Tilted 30 deg rigid domain transform: downhill acceleration + world mesh
// ---------------------------------------------------------------------------

#[test]
fn tilted_domain_30deg_matches_downhill_acceleration_and_cuts_voxels() {
    let Some(_gpu) =
        acquire_gpu("tilted_domain_30deg_matches_downhill_acceleration_and_cuts_voxels")
    else {
        return;
    };

    let transform = DomainTransform::from_euler_xyz([0.0; 3], [0.0, FRAC_PI_6, 0.0])
        .expect("30 deg Y rotation");
    let local_min = [-4.0f32, -1.0, 0.0];
    let local_max = [4.0f32, 1.0, 1.5];
    let cfg = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [64, 16, 12],
        domain_min: local_min,
        domain_max: local_max,
        gravity: [0.0, 0.0, -9.81],
        fps: 24.0,
        max_substeps: 4,
        boundaries: BoundaryMask::all_closed(),
        transform,
        liquid: water_liquid(4096),
        meshing: MeshingConfig {
            surface_scale: 1,
            sdf_smoothing_iters: 2,
            taubin_iters: 1,
            ..MeshingConfig::default()
        },
        ..DomainConfig::default()
    };
    let tilted_cells =
        u64::from(cfg.resolution[0]) * u64::from(cfg.resolution[1]) * u64::from(cfg.resolution[2]);
    let aabb_cells = cell_count_for_aabb(&cfg);
    let ratio = aabb_cells as f64 / tilted_cells as f64;
    assert!(
        ratio >= 2.5,
        "tilted 64x16x12 slab needs {aabb_cells} AABB cells vs {tilted_cells} tilted cells (ratio {ratio:.2})"
    );

    // A 200 x 60 x 10 m mountain slab at 30 deg must cut >= 5x the AABB voxels.
    let mountain = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [1600, 480, 80],
        domain_min: [-100.0, -30.0, 0.0],
        domain_max: [100.0, 30.0, 10.0],
        transform,
        liquid: water_liquid(4096),
        ..DomainConfig::default()
    };
    let mountain_tilted = u64::from(mountain.resolution[0])
        * u64::from(mountain.resolution[1])
        * u64::from(mountain.resolution[2]);
    let mountain_aabb = cell_count_for_aabb(&mountain);
    let mountain_ratio = mountain_aabb as f64 / mountain_tilted as f64;
    assert!(
        mountain_ratio >= 5.0,
        "200x60x10 m slab at 30 deg must cut >= 5x voxels (got {mountain_ratio:.2})"
    );

    let mut session = FluidSession::new();
    session.init_domain(cfg).expect("init tilted domain");
    assert_eq!(session.domain_transform(), transform);

    let center_world = transform.point_local_to_world([-2.5, 0.0, 0.46]);
    session
        .add_emitter(LiquidEmitter {
            id: "block".to_string(),
            shape: LiquidEmitterShape::Sphere {
                center: center_world,
                radius: 0.45,
            },
            initial_velocity: [0.0; 3],
            continuous: false,
            particles_per_cell: 4,
            start_frame: 0,
            end_frame: Some(0),
            jitter: 0.5,
            enabled: true,
            keyframes: Vec::new(),
            phase: None,
        })
        .expect("add tilted block");

    let dt = 1.0 / 24.0;
    let mut parallel_velocities = Vec::new();
    let mut last_mean = [0.0f64; 3];
    let slope_world = transform.dir_local_to_world([1.0, 0.0, 0.0]);
    for _ in 0..6 {
        session.step_frame().expect("tilted step");
        let parts = active_particles(&session);
        assert!(!parts.is_empty(), "tilted slab lost every particle");
        for p in &parts {
            assert!(p.pos_mass.iter().all(|v| v.is_finite()));
            assert!(p.vel_vol.iter().all(|v| v.is_finite()));
        }
        let mean = mean_velocity(&parts);
        let parallel = mean[0] * f64::from(slope_world[0])
            + mean[1] * f64::from(slope_world[1])
            + mean[2] * f64::from(slope_world[2]);
        parallel_velocities.push(parallel);
        last_mean = mean;
    }

    let elapsed = 5.0 * dt;
    let a_along_slope = (parallel_velocities[5] - parallel_velocities[0]) / elapsed;
    let expected = 9.81 * FRAC_PI_6.sin();
    assert!(
        (a_along_slope - f64::from(expected)).abs() <= 0.35 * f64::from(expected),
        "downhill acceleration {a_along_slope:.3} m/s^2 deviates from g*sin(30)={expected:.3} (per-frame v {parallel_velocities:?})"
    );
    assert!(
        last_mean[0] > 0.25 && last_mean[2] < -0.1,
        "world mean velocity must point downhill (+X, -Z), got {last_mean:?}"
    );
    assert!(
        last_mean[1].abs() < 0.15,
        "tilted slab must have negligible Y drift, got {}",
        last_mean[1]
    );

    let mesh = session.extract_mesh().expect("extract tilted mesh");
    assert!(!mesh.is_empty(), "tilted slab must produce a surface mesh");
    assert_eq!(mesh.positions.len(), mesh.normals.len());
    let (world_lo, world_hi) = transform.world_aabb(local_min, local_max);
    let mut local_z_sum = 0.0f64;
    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        assert!(is_finite3(*p), "non-finite tilted mesh vertex {p:?}");
        assert!(is_finite3(*n), "non-finite tilted mesh normal {n:?}");
        let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!(
            (n_len - 1.0).abs() < 0.05,
            "tilted mesh normal is not unit length: {n_len}"
        );
        let local = transform.point_world_to_local(*p);
        assert!(
            local[0] >= local_min[0] - 0.3
                && local[0] <= local_max[0] + 0.3
                && local[1] >= local_min[1] - 0.3
                && local[1] <= local_max[1] + 0.3
                && local[2] >= -0.30
                && local[2] <= local_max[2] + 0.3,
            "mesh vertex {p:?} is outside the tilted slab (local {local:?})"
        );
        for axis in 0..3 {
            assert!(
                p[axis] >= world_lo[axis] - 0.3 && p[axis] <= world_hi[axis] + 0.3,
                "mesh vertex {p:?} outside world AABB"
            );
        }
        local_z_sum += f64::from(local[2]);
    }
    let mean_local_z = local_z_sum / mesh.positions.len() as f64;
    assert!(
        mean_local_z > 0.0,
        "mesh appears to be in untransformed local space (mean local z {mean_local_z:.3})"
    );
}

// ---------------------------------------------------------------------------
// 2. Sparse bricks scale with occupied volume and exceed dense cap
// ---------------------------------------------------------------------------

#[test]
fn sparse_bricks_scale_with_occupied_volume_and_exceed_dense_cap() {
    let Some(_gpu) = acquire_gpu("sparse_bricks_scale_with_occupied_volume_and_exceed_dense_cap")
    else {
        return;
    };

    let transform = DomainTransform::from_euler_xyz([0.0; 3], [0.0, FRAC_PI_6, 0.0])
        .expect("30 deg Y rotation");
    let cfg = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [640, 128, 256],
        domain_min: [0.0, 0.0, 0.0],
        domain_max: [160.0, 32.0, 64.0],
        gravity: [0.0, 0.0, -9.81],
        fps: 24.0,
        transform,
        liquid: LiquidConfig {
            sparse: ba_fluid_gpu::config::SparseGridConfig {
                enabled: true,
                ghost_bricks: 1,
                ..ba_fluid_gpu::config::SparseGridConfig::default()
            },
            ..water_liquid(8192)
        },
        meshing: MeshingConfig {
            surface_scale: 1,
            ..MeshingConfig::default()
        },
        ..DomainConfig::default()
    };

    let mut session = FluidSession::new();
    session.init_domain(cfg).expect("init huge sparse domain");

    let center = transform.point_local_to_world([20.0, 16.0, 32.0]);
    session
        .add_emitter(one_shot_box(
            "box",
            [center[0] - 0.9, center[1] - 0.9, center[2] - 0.9],
            [center[0] + 0.9, center[1] + 0.9, center[2] + 0.9],
            [0.0; 3],
            8,
        ))
        .expect("add compact box");

    let mut initial_count = 0usize;
    let mut initial_mean_z = 0.0f64;
    for frame in 0..4 {
        session.step_frame().expect("sparse step");
        let parts = active_particles(&session);
        assert!(!parts.is_empty(), "sparse domain must retain fluid");
        let stats = session.sparse_stats().expect("sparse stats");
        assert!(
            stats.active_bricks > 0,
            "frame {frame}: sparse solver must activate bricks"
        );
        assert!(
            u64::from(stats.active_bricks) * 20 < stats.total_domain_bricks,
            "frame {frame}: active bricks {} must stay < 5% of {} domain bricks",
            stats.active_bricks,
            stats.total_domain_bricks
        );
        assert!(
            stats.gpu_grid_bytes * 10 < stats.dense_equivalent_bytes,
            "frame {frame}: sparse grid {} B must be > 10x smaller than dense {} B",
            stats.gpu_grid_bytes,
            stats.dense_equivalent_bytes
        );
        assert_eq!(
            session.grid_vram_bytes(),
            stats.gpu_grid_bytes,
            "grid_vram_bytes must report sparse pool bytes"
        );
        assert!(
            session.liquid_solver().is_none(),
            "sparse mode must not allocate dense solver"
        );
        if frame == 0 {
            initial_count = parts.len();
            assert!(
                (2_000..=4_000).contains(&initial_count),
                "compact tilted box must emit ~2k-4k particles (got {initial_count})"
            );
            initial_mean_z =
                parts.iter().map(|p| f64::from(p.pos_mass[2])).sum::<f64>() / parts.len() as f64;
        } else {
            assert_eq!(
                parts.len(),
                initial_count,
                "closed sparse domain must conserve particle count"
            );
        }
        for p in &parts {
            assert!(p.pos_mass.iter().all(|v| v.is_finite()));
            assert!(p.vel_vol.iter().all(|v| v.is_finite()));
        }
    }
    let parts = active_particles(&session);
    let final_mean_z =
        parts.iter().map(|p| f64::from(p.pos_mass[2])).sum::<f64>() / parts.len() as f64;
    assert!(
        final_mean_z < initial_mean_z - 0.02,
        "tilted sparse particles must fall under world gravity ({initial_mean_z:.3} -> {final_mean_z:.3})"
    );

    let mesh = session.extract_mesh().expect("sparse mesh extraction");
    assert!(
        !mesh.is_empty(),
        "sparse fluid must extract a non-empty mesh"
    );
    assert_eq!(mesh.positions.len(), mesh.normals.len());
    assert_eq!(mesh.indices.len() % 3, 0);
    let mut particle_lo = [f32::INFINITY; 3];
    let mut particle_hi = [f32::NEG_INFINITY; 3];
    for p in &parts {
        for axis in 0..3 {
            particle_lo[axis] = particle_lo[axis].min(p.pos_mass[axis]);
            particle_hi[axis] = particle_hi[axis].max(p.pos_mass[axis]);
        }
    }
    for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
        assert!(is_finite3(*p), "non-finite sparse mesh vertex {p:?}");
        assert!(is_finite3(*n), "non-finite sparse mesh normal {n:?}");
        for axis in 0..3 {
            assert!(
                p[axis] >= particle_lo[axis] - 2.5 && p[axis] <= particle_hi[axis] + 2.5,
                "sparse mesh vertex {p:?} escaped the tight occupied bounds"
            );
        }
    }
    let local = transform.point_world_to_local(mesh.positions[0]);
    assert!(is_finite3(local));
}

// ---------------------------------------------------------------------------
// 3. Sleeping sparse tiles page out and back in bit-exactly
// ---------------------------------------------------------------------------

#[test]
fn sparse_sleeping_tiles_page_out_and_in_losslessly() {
    let Some(_gpu) = acquire_gpu("sparse_sleeping_tiles_page_out_and_in_losslessly") else {
        return;
    };

    let cfg = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [64, 32, 32],
        domain_min: [0.0, 0.0, 0.0],
        domain_max: [16.0, 8.0, 8.0],
        gravity: [0.0; 3],
        fps: 24.0,
        liquid: LiquidConfig {
            sparse: ba_fluid_gpu::config::SparseGridConfig {
                enabled: true,
                ghost_bricks: 1,
                sleep_frames: 2,
                sleep_speed_mps: 0.05,
                host_paging: true,
                ..ba_fluid_gpu::config::SparseGridConfig::default()
            },
            ..water_liquid(4096)
        },
        ..DomainConfig::default()
    };
    let mut session = FluidSession::new();
    session
        .init_domain(cfg)
        .expect("init sleeping sparse domain");
    session
        .add_emitter(one_shot_box(
            "rest_block",
            [2.0, 2.0, 2.0],
            [3.0, 3.0, 3.0],
            [0.0; 3],
            4,
        ))
        .expect("add stationary block");

    let mut initial_len = 0usize;
    for frame in 0..4 {
        session.step_frame().expect("sleeping step");
        session.sparse_stats().expect("sparse stats");
        if frame == 0 {
            initial_len = session.particle_count() as usize;
            assert!(initial_len > 0);
        }
        assert_eq!(
            session.particle_count() as usize,
            initial_len,
            "particle total must include parked tiles"
        );
        let all = session.read_particles().expect("read particles");
        assert_eq!(
            all.len(),
            initial_len,
            "read_particles must include parked tiles"
        );
    }
    let stats = session.sparse_stats().expect("sparse stats");
    assert!(
        stats.sleeping_tiles > 0,
        "stationary sparse tiles must park after sleep_frames"
    );
    assert!(stats.sleeping_particles > 0);
    assert!(stats.paged_out_events > 0);

    let before = session.read_particles().expect("read before page in");
    assert_eq!(before.len(), initial_len);
    let restored = session
        .page_in_all_sleeping()
        .expect("page in all sleeping tiles");
    assert!(
        restored > 0,
        "page_in_all_sleeping must restore parked tiles"
    );
    let after_stats = session.sparse_stats().expect("sparse stats after page in");
    assert_eq!(after_stats.sleeping_particles, 0);
    assert_eq!(after_stats.sleeping_tiles, 0);
    assert!(after_stats.paged_in_events > 0);

    let after = session.read_particles().expect("read after page in");
    assert_eq!(after.len(), before.len());
    let key = |p: &GpuParticle| -> ([u32; 3], u32) {
        (
            [
                p.pos_mass[0].to_bits(),
                p.pos_mass[1].to_bits(),
                p.pos_mass[2].to_bits(),
            ],
            p.pos_mass[3].to_bits(),
        )
    };
    let mut before_keys: Vec<_> = before.iter().map(key).collect();
    let mut after_keys: Vec<_> = after.iter().map(key).collect();
    before_keys.sort_unstable();
    after_keys.sort_unstable();
    assert_eq!(
        before_keys, after_keys,
        "sleeping tile page-out/page-in must preserve positions and masses bit-for-bit"
    );
}

// ---------------------------------------------------------------------------
// 4. Moving window tracks > 2.5 domain lengths without explosion
// ---------------------------------------------------------------------------

#[test]
fn moving_window_tracks_across_multiple_domain_lengths_without_explosion() {
    let Some(_gpu) =
        acquire_gpu("moving_window_tracks_across_multiple_domain_lengths_without_explosion")
    else {
        return;
    };

    let cfg = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [24, 16, 16],
        domain_min: [0.0, 0.0, 0.0],
        domain_max: [3.0, 2.0, 2.0],
        gravity: [0.0; 3],
        fps: 24.0,
        boundaries: BoundaryMask::open_all(),
        window: WindowConfig {
            enabled: true,
            keyframes: vec![
                WindowKeyframe {
                    frame: 0,
                    center: [1.5, 1.0, 1.0],
                },
                WindowKeyframe {
                    frame: 12,
                    center: [9.5, 1.0, 1.0],
                },
            ],
            sponge_cells: 0,
            ..WindowConfig::default()
        },
        liquid: water_liquid(4096),
        meshing: MeshingConfig {
            surface_scale: 1,
            ..MeshingConfig::default()
        },
        ..DomainConfig::default()
    };
    let mut session = FluidSession::new();
    session.init_domain(cfg).expect("init window domain");
    session
        .add_emitter(one_shot_box(
            "slug",
            [1.0, 0.8, 0.8],
            [1.6, 1.2, 1.2],
            [16.0, 0.0, 0.0],
            4,
        ))
        .expect("add moving slug");
    session
        .add_emitter(one_shot_box(
            "trailing",
            [0.25, 0.8, 0.8],
            [0.55, 1.2, 1.2],
            [0.0; 3],
            4,
        ))
        .expect("add trailing block");

    let mut first_count = 0usize;
    let mut total_culled = 0usize;
    for _ in 0..8 {
        session.step_frame().expect("window step");
        if let Some(stats) = session.last_window_stats() {
            total_culled += stats.culled_particles;
        }
        if first_count == 0 {
            first_count = session.particle_count() as usize;
        }
    }
    let stats = session.last_window_stats().expect("window stats");
    assert!(stats.shift_events > 0, "moving window must shift");
    let (bounds_min, bounds_max) = session.current_domain_bounds_local();
    assert!(
        bounds_min[0] > 3.0,
        "window must travel > one domain length (min {bounds_min:?})"
    );
    assert!(
        total_culled > 0,
        "stationary trailing block must be culled by the open leading face"
    );
    let parts = active_particles(&session);
    assert!(!parts.is_empty(), "moving slug must survive");
    assert!(
        parts.len() < first_count,
        "trailing particles must be cleanly culled ({} -> {})",
        first_count,
        parts.len()
    );
    let mut max_speed = 0.0f32;
    let mut mean_x = 0.0f64;
    for p in &parts {
        assert!(p.pos_mass.iter().all(|v| v.is_finite()));
        assert!(p.vel_vol.iter().all(|v| v.is_finite()));
        let speed = (p.vel_vol[0] * p.vel_vol[0]
            + p.vel_vol[1] * p.vel_vol[1]
            + p.vel_vol[2] * p.vel_vol[2])
            .sqrt();
        max_speed = max_speed.max(speed);
        assert!(
            p.pos_mass[0] >= bounds_min[0] - 0.1 && p.pos_mass[0] <= bounds_max[0] + 0.1,
            "particle escaped the shifted window x bounds: {:?} vs {bounds_min:?}..{bounds_max:?}",
            p.pos_mass
        );
        mean_x += f64::from(p.pos_mass[0]);
    }
    mean_x /= parts.len() as f64;
    assert!(
        mean_x > 3.0,
        "surviving slug must ride inside shifted window (mean x {mean_x:.2})"
    );
    assert!(
        max_speed < 30.0,
        "fast slug must not explode (max speed {max_speed:.2} m/s)"
    );

    let mesh = session.extract_mesh().expect("extract windowed mesh");
    assert!(!mesh.is_empty(), "windowed slug must mesh");
    for p in &mesh.positions {
        assert!(is_finite3(*p), "non-finite windowed mesh vertex {p:?}");
        for axis in 0..3 {
            assert!(
                p[axis] >= bounds_min[axis] - 0.2 && p[axis] <= bounds_max[axis] + 0.2,
                "mesh vertex {p:?} outside shifted window {bounds_min:?}..{bounds_max:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Nested coarse BNST snapshot feeds child domain without seam explosion
// ---------------------------------------------------------------------------

#[test]
fn nested_coarse_to_fine_bnst_feeds_child_domain() {
    let Some(_gpu) = acquire_gpu("nested_coarse_to_fine_bnst_feeds_child_domain") else {
        return;
    };

    let coarse_cfg = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [16, 16, 16],
        domain_min: [0.0, 0.0, 0.0],
        domain_max: [4.0, 4.0, 4.0],
        gravity: [0.0; 3],
        fps: 24.0,
        liquid: water_liquid(4096),
        ..DomainConfig::default()
    };
    let mut coarse = FluidSession::new();
    coarse.init_domain(coarse_cfg).expect("init coarse");
    coarse
        .add_emitter(one_shot_box(
            "coarse_block",
            [0.05, 0.05, 0.05],
            [1.5, 1.5, 1.5],
            [4.0, 0.0, 0.0],
            8,
        ))
        .expect("add coarse block");
    coarse.step_frame().expect("coarse step");
    let snapshot = coarse.capture_nested_snapshot().expect("capture snapshot");
    assert!(
        !snapshot.cells.is_empty(),
        "coarse snapshot must carry cells"
    );
    let bytes = write_bnst_bytes(&snapshot).expect("write BNST");
    assert!(bytes.starts_with(b"BNST"), "BNST magic");
    let decoded = read_bnst_bytes(&bytes).expect("read BNST");
    assert_eq!(decoded, snapshot, "BNST round-trip must be lossless");

    let fine_cfg = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [24, 16, 16],
        domain_min: [0.0, 0.0, 0.0],
        domain_max: [3.0, 2.0, 2.0],
        gravity: [0.0, 0.0, -9.81],
        fps: 24.0,
        nested: NestedConfig {
            enabled: true,
            band_cells: 4,
            ..NestedConfig::default()
        },
        liquid: water_liquid(8192),
        ..DomainConfig::default()
    };
    let mut child = FluidSession::new();
    child.init_domain(fine_cfg).expect("init fine child");
    assert_eq_particles_empty(&child);
    let feed = child
        .apply_nested_snapshot(&decoded)
        .expect("apply nested snapshot");
    assert!(
        feed.seeded_particles > 0,
        "coarse snapshot must seed the fine boundary shell"
    );
    for _ in 0..2 {
        child.step_frame().expect("fine step");
    }
    let parts = active_particles(&child);
    assert!(!parts.is_empty(), "fine child must retain seeded particles");
    let mut mean_vx = 0.0f64;
    for p in &parts {
        assert!(p.pos_mass.iter().all(|v| v.is_finite()));
        assert!(p.vel_vol.iter().all(|v| v.is_finite()));
        mean_vx += f64::from(p.vel_vol[0]);
    }
    mean_vx /= parts.len() as f64;
    assert!(
        mean_vx > 1.0,
        "seeded fine particles must inherit coarse velocity (mean vx {mean_vx:.3})"
    );
}

fn assert_eq_particles_empty(session: &FluidSession) {
    assert!(
        active_particles(session).is_empty(),
        "child domain must start empty before nested feed"
    );
}
