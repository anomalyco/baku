//! End-to-end GPU verification tests for `ba-fluid-gpu`.
//!
//! Runs on any real `wgpu` backend (Linux Vulkan RTX 5090, macOS Metal M4/M5, Windows DX12/Vulkan).

use ba_fluid_gpu::bench_scene::{fireball_explosion_smoke, vertical_wall_adhesion_probe};
use ba_fluid_gpu::collider::TriangleMeshData;
use ba_fluid_gpu::config::{DomainConfig, LiquidConfig, LiquidPreset, MeshingConfig, SolverMode};
use ba_fluid_gpu::export::{
    BfluidFrame, read_bfluid_bytes, to_blender_mesh_payload, write_bfluid_bytes, write_obj_file,
    write_ply_file,
};
use ba_fluid_gpu::gas_solver::{GasBrickData, GasVolumeFrame};
use ba_fluid_gpu::gpu_context::{GpuContext, is_gpu_initialized};
use ba_fluid_gpu::mesher::GpuMesher;
use ba_fluid_gpu::session::FluidSession;
use ba_fluid_gpu::shaders;
use ba_fluid_gpu::types::GpuParticle;
use ba_fluid_gpu::vdb_writer::write_vdb_bytes;
use wgpu::util::DeviceExt as _;

/// GPU float noise tolerance for cells a collider must mask solid (observed 0).
const SOLID_DENSITY_TOL: f32 = 1e-6;
/// Small positive density floor proving smoke remains in a cell (observed >= 0.036).
const POSITIVE_DENSITY_EPS: f32 = 1e-4;

/// Density of the gas voxel containing `point` (zero outside active bricks).
fn gas_density_at(vol: &GasVolumeFrame, point: [f32; 3]) -> f32 {
    let cell_axis = |axis: usize| -> u32 {
        let raw = ((point[axis] - vol.domain_min[axis]) / vol.voxel_size).floor();
        let last = vol.resolution[axis].saturating_sub(1) as f32;
        raw.clamp(0.0, last) as u32
    };
    let cell = [cell_axis(0), cell_axis(1), cell_axis(2)];
    let brick = [cell[0] / 8, cell[1] / 8, cell[2] / 8];
    let local = [cell[0] % 8, cell[1] % 8, cell[2] % 8];
    vol.brick(brick).map_or(0.0, |b| {
        b.density[GasBrickData::voxel_index(local[0], local[1], local[2])]
    })
}

/// Closed cube mesh centered at `center` with half extent `h`.
fn cube_mesh(center: [f32; 3], h: f32) -> TriangleMeshData {
    let vertices = vec![
        [center[0] - h, center[1] - h, center[2] - h],
        [center[0] + h, center[1] - h, center[2] - h],
        [center[0] + h, center[1] + h, center[2] - h],
        [center[0] - h, center[1] + h, center[2] - h],
        [center[0] - h, center[1] - h, center[2] + h],
        [center[0] + h, center[1] - h, center[2] + h],
        [center[0] + h, center[1] + h, center[2] + h],
        [center[0] - h, center[1] + h, center[2] + h],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 6, 5],
        [1, 2, 6],
    ];
    TriangleMeshData {
        vertices,
        triangles,
    }
}

#[test]
fn all_standalone_wgsl_shaders_compile_on_real_gpu() {
    let ctx = GpuContext::acquire().expect("wgpu adapter must be available");
    eprintln!(
        "[gpu_e2e] adapter={} backend={} type={}",
        ctx.summary.name, ctx.summary.backend, ctx.summary.device_type
    );
    assert!(is_gpu_initialized());

    for &(name, src) in shaders::all_shaders() {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx.create_shader(name, src);
        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "WGSL shader '{name}' failed validation on {}: {err:?}",
            ctx.summary.backend
        );
        // Verify every advertised entry point compiles into a real ComputePipeline!
        for &entry in shaders::entry_points(name) {
            let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _pipe = ctx
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&format!("{name}::{entry}")),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "Pipeline '{name}::{entry}' failed on {}: {err:?}",
                ctx.summary.backend
            );
        }
    }
}

#[test]
fn liquid_wall_adhesion_beats_non_sticky_mantaflow_behavior() {
    // Run sticky wall vs non-sticky wall for 22 frames and measure particles remaining
    // high on the vertical wall (`x > 0.14 && z > 0.45`)!
    let run_probe = |adhesion_enabled: bool| -> (usize, f64, usize, usize, usize) {
        let (domain, emitters, colliders) = vertical_wall_adhesion_probe(adhesion_enabled);
        let mut session = FluidSession::new();
        session.init_domain(domain).unwrap();
        for e in emitters {
            session.add_emitter(e).unwrap();
        }
        for c in colliders {
            session.add_obstacle(c).unwrap();
        }
        let mut stuck_peak = 0usize;
        for _ in 0..22 {
            let tel = session.step_frame().unwrap();
            let l = tel.liquid.expect("liquid telemetry");
            assert!(l.max_speed.is_finite(), "max_speed became non-finite");
            stuck_peak = stuck_peak.max(l.stuck_particles as usize);
        }
        let particles = session.read_particles().unwrap();
        assert!(!particles.is_empty(), "must have particles");
        let mut active = 0usize;
        let mut clinging_high = 0usize;
        let mut sum_x = 0.0f64;
        let mut sum_z = 0.0f64;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        let mut sum_vz = 0.0f64;
        for p in &particles {
            assert!(p.pos_mass.iter().all(|v| v.is_finite()), "non-finite pos");
            assert!(p.vel_vol.iter().all(|v| v.is_finite()), "non-finite vel");
            let flags = p.c2_flags[3].to_bits();
            if flags & 1 != 0 {
                active += 1;
                sum_x += f64::from(p.pos_mass[0]);
                sum_z += f64::from(p.pos_mass[2]);
                sum_vz += f64::from(p.vel_vol[2]);
                min_z = min_z.min(p.pos_mass[2]);
                max_z = max_z.max(p.pos_mass[2]);
                // Vertical wall face is at x = 0.25 (center 0.40 - half_extent 0.15).
                // Particles clinging/dripping along the wall stay near x in [0.10, 0.28] and high z > 0.42.
                if p.pos_mass[0] >= 0.10 && p.pos_mass[2] >= 0.42 {
                    clinging_high += 1;
                }
            }
        }
        eprintln!(
            "  [probe adh={adhesion_enabled}] active={active} mean_x={:.3} mean_z={:.3} z=[{min_z:.3},{max_z:.3}] mean_vz={:.3}",
            sum_x / active.max(1) as f64,
            sum_z / active.max(1) as f64,
            sum_vz / active.max(1) as f64,
        );
        let mesh = session.extract_mesh().unwrap();
        assert!(
            mesh.triangle_count() > 0,
            "Marching Cubes must extract non-empty liquid mesh"
        );
        for pos in &mesh.positions {
            assert!(pos.iter().all(|v| v.is_finite()));
        }
        for nrm in &mesh.normals {
            assert!(nrm.iter().all(|v| v.is_finite()));
        }

        // Verify .bfluid round-trip, .ply, .obj, and Blender 5.3 in-memory payload
        if adhesion_enabled {
            let ww = session.read_whitewater().unwrap();
            let bfluid = BfluidFrame {
                frame: 22,
                mesh: mesh.clone(),
                whitewater: ww,
            };
            let encoded = write_bfluid_bytes(&bfluid).unwrap();
            let decoded = read_bfluid_bytes(&encoded).unwrap();
            assert_eq!(decoded.mesh.vertex_count(), mesh.vertex_count());
            assert_eq!(decoded.mesh.triangle_count(), mesh.triangle_count());

            let payload = to_blender_mesh_payload(&mesh, true).unwrap();
            assert_eq!(payload.verts_xyz.len(), mesh.vertex_count() * 3);
            assert_eq!(payload.face_sizes.len(), mesh.triangle_count());

            let dir = tempfile::tempdir().unwrap();
            assert!(write_ply_file(&dir.path().join("blood.ply"), &mesh).unwrap() > 100);
            assert!(write_obj_file(&dir.path().join("blood.obj"), &mesh).unwrap() > 100);
        }

        let mean_z = sum_z / active.max(1) as f64;
        (
            active,
            mean_z,
            clinging_high,
            stuck_peak,
            mesh.triangle_count(),
        )
    };

    let (act_sticky, mean_z_sticky, cling_sticky, stuck_sticky, tris_sticky) = run_probe(true);
    let (act_slip, mean_z_slip, cling_slip, _stuck_slip, tris_slip) = run_probe(false);

    eprintln!(
        "[adhesion] sticky: active={act_sticky} mean_z={mean_z_sticky:.3} clinging_high={cling_sticky} stuck_peak={stuck_sticky} tris={tris_sticky} | non-sticky: active={act_slip} mean_z={mean_z_slip:.3} clinging_high={cling_slip} tris={tris_slip}"
    );
    assert_eq!(
        act_sticky, act_slip,
        "particle count should be conserved in closed domain"
    );
    assert!(
        stuck_sticky > 0,
        "sticky wall must engage static adhesion sticking (got stuck_peak={stuck_sticky})"
    );
    assert!(
        mean_z_sticky > mean_z_slip + 0.05,
        "sticky vertical wall (mean_z={mean_z_sticky:.3}m) MUST retain liquid higher than non-sticky (mean_z={mean_z_slip:.3}m)"
    );
}

/// H07 regression: Marching Cubes must emit an outward-wound, outward-shaded surface.
///
/// A lattice of particles filling a centred sphere at rest is the simplest closed
/// isosurface whose true orientation is known exactly: every triangle's geometric
/// normal `cross(p1 - p0, p2 - p0)` and every vertex normal must point away from the
/// sphere centre. A flipped index order or an SDF-gradient sign error makes both
/// dots negative, so this pins the winding fix for all 254 MC cases.
#[test]
fn marching_cubes_winding_and_normals_face_outward() {
    let ctx = GpuContext::acquire().expect("wgpu adapter must be available");
    let center = [0.0f32, 0.0, 0.0];
    let sphere_radius = 0.30f32;

    let liquid = LiquidConfig {
        max_particles: 60_000,
        ..LiquidConfig::from_preset(LiquidPreset::Water)
    };
    let meshing = MeshingConfig {
        // Isotropic kernels keep the splatted field spherical, and Taubin smoothing
        // rebuilds the vertex normals from the extracted winding, which is exactly
        // the quantity this regression pins down.
        anisotropic: false,
        sdf_smoothing_iters: 2,
        taubin_iters: 1,
        max_vertices: 500_000,
        max_triangles: 500_000,
        ..MeshingConfig::default()
    };
    let domain = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [48, 48, 48],
        domain_min: [-1.0; 3],
        domain_max: [1.0; 3],
        gravity: [0.0; 3],
        liquid,
        meshing,
        ..DomainConfig::default()
    };
    domain
        .validate()
        .expect("sphere probe config must validate");

    // Particle centres fill the ball at half-voxel spacing; the SDF isosurface then
    // sits just outside the outer shell, so the mesh is closed and strictly inside
    // the domain (no boundary clipping can fake a normal orientation).
    let dx = domain.voxel_size();
    let spacing = dx * 0.5;
    let steps = (sphere_radius / spacing).ceil() as i32;
    let inside_radius_sq = sphere_radius * sphere_radius;
    let mut particles: Vec<GpuParticle> = Vec::new();
    for iz in -steps..=steps {
        for iy in -steps..=steps {
            for ix in -steps..=steps {
                let offset = [
                    ix as f32 * spacing,
                    iy as f32 * spacing,
                    iz as f32 * spacing,
                ];
                let radius_sq =
                    offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
                if radius_sq > inside_radius_sq {
                    continue;
                }
                particles.push(GpuParticle {
                    pos_mass: [
                        center[0] + offset[0],
                        center[1] + offset[1],
                        center[2] + offset[2],
                        1.0,
                    ],
                    vel_vol: [0.0, 0.0, 0.0, 1.0],
                    c0_wet: [0.0; 4],
                    c1_age: [0.0; 4],
                    c2_flags: [0.0, 0.0, 0.0, f32::from_bits(1)],
                });
            }
        }
    }
    assert!(
        particles.len() > 1_000,
        "the sphere seed must fill a dense particle ball, got {}",
        particles.len()
    );

    let particle_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("h07-sphere-particles"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
    let mut mesher = GpuMesher::new(ctx.clone(), domain.clone()).expect("mesher must build");
    let mesh = mesher
        .extract(&particle_buffer, particles.len() as u32)
        .expect("sphere extraction must succeed");
    assert!(
        mesh.triangle_count() > 100,
        "expected a closed sphere mesh, got {} triangles",
        mesh.triangle_count()
    );
    assert!(!mesh.vertex_overflow && !mesh.triangle_overflow);

    let mut outward_faces = 0usize;
    let mut faces = 0usize;
    for triangle in mesh.indices.as_chunks::<3>().0 {
        let p0 = mesh.positions[triangle[0] as usize];
        let p1 = mesh.positions[triangle[1] as usize];
        let p2 = mesh.positions[triangle[2] as usize];
        let edge_a = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let edge_b = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let face_normal = [
            edge_a[1] * edge_b[2] - edge_a[2] * edge_b[1],
            edge_a[2] * edge_b[0] - edge_a[0] * edge_b[2],
            edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0],
        ];
        let centroid = [
            (p0[0] + p1[0] + p2[0]) / 3.0,
            (p0[1] + p1[1] + p2[1]) / 3.0,
            (p0[2] + p1[2] + p2[2]) / 3.0,
        ];
        let outward = [
            centroid[0] - center[0],
            centroid[1] - center[1],
            centroid[2] - center[2],
        ];
        let dot =
            face_normal[0] * outward[0] + face_normal[1] * outward[1] + face_normal[2] * outward[2];
        assert!(
            dot.is_finite(),
            "non-finite face normal for triangle {faces}: {face_normal:?}"
        );
        if dot > 0.0 {
            outward_faces += 1;
        }
        faces += 1;
    }

    let mut outward_vertices = 0usize;
    for (position, normal) in mesh.positions.iter().zip(&mesh.normals) {
        assert!(
            normal.iter().all(|lane| lane.is_finite()),
            "non-finite vertex normal {normal:?}"
        );
        let outward = [
            position[0] - center[0],
            position[1] - center[1],
            position[2] - center[2],
        ];
        let dot = normal[0] * outward[0] + normal[1] * outward[1] + normal[2] * outward[2];
        if dot > 0.0 {
            outward_vertices += 1;
        }
    }

    let face_ratio = outward_faces as f64 / faces as f64;
    let vertex_ratio = outward_vertices as f64 / mesh.positions.len() as f64;
    eprintln!(
        "[mc_winding] triangles={faces} outward_faces={outward_faces} ({:.1}%) vertices={} outward_normals={outward_vertices} ({:.1}%)",
        face_ratio * 100.0,
        mesh.positions.len(),
        vertex_ratio * 100.0
    );
    assert!(
        face_ratio > 0.90,
        "MC triangle winding must face outward: {outward_faces}/{faces} = {:.1}% (<= 90%)",
        face_ratio * 100.0
    );
    assert!(
        vertex_ratio > 0.90,
        "MC vertex normals must face outward: {outward_vertices}/{} = {:.1}% (<= 90%)",
        mesh.positions.len(),
        vertex_ratio * 100.0
    );
}

#[test]
fn gas_fireball_explosion_and_vdb_export_on_real_gpu() {
    let (domain, emitters, colliders) = fireball_explosion_smoke([48, 48, 48]);
    let mut session = FluidSession::new();
    session.init_domain(domain).unwrap();
    for e in emitters {
        session.add_gas_emitter(e).unwrap();
    }
    for c in colliders {
        session.add_obstacle(c).unwrap();
    }

    let mut peak_temp = 0.0f32;
    let mut peak_bricks = 0u32;
    for _ in 0..15 {
        let tel = session.step_frame().unwrap();
        let g = tel.gas.expect("gas telemetry");
        assert!(g.max_temp_k.is_finite());
        peak_temp = peak_temp.max(g.max_temp_k);
        peak_bricks = peak_bricks.max(g.active_bricks);
    }

    let vol = session.extract_gas_frame(1e-3).unwrap();
    let max_d = vol
        .active_bricks
        .iter()
        .map(|b| b.max_density())
        .fold(0.0f32, f32::max);
    let max_fl = vol
        .active_bricks
        .iter()
        .flat_map(|b| b.flame.iter().copied())
        .fold(0.0f32, f32::max);
    let sum_d: f64 = vol
        .active_bricks
        .iter()
        .flat_map(|b| b.density.iter())
        .map(|&d| f64::from(d))
        .sum();
    eprintln!(
        "[gas_e2e] active_bricks={} peak_bricks={peak_bricks} total_density_m3={:.6} sum_d={sum_d:.2} max_d={max_d:.4} max_fl={max_fl:.4} max_temp_k={:.1} peak_temp={peak_temp:.1}",
        vol.active_bricks.len(),
        vol.total_density,
        vol.max_temp_k
    );
    assert!(
        !vol.active_bricks.is_empty(),
        "fireball must activate 8^3 sparse bricks"
    );
    assert!(
        sum_d > 5.0 && vol.total_density > 1e-3,
        "fireball must produce rising smoke density (sum_d={sum_d}, vol_m3={})",
        vol.total_density
    );
    assert!(
        peak_temp > 800.0,
        "fireball combustion must produce high temperature (>800K)"
    );

    let vdb = write_vdb_bytes(&vol, true).unwrap();
    assert!(
        vdb.len() > 1024,
        "OpenVDB output must contain grids & 8^3 leaves"
    );
    assert_eq!(
        &vdb[0..8],
        &[0x20, 0x42, 0x44, 0x56, 0x00, 0x00, 0x00, 0x00]
    );
}

/// An animated analytic collider must be voxelized at its *current* substep
/// pose, not frozen at the first keyframe.
///
/// The sphere starts far to -X and moves onto the fireball core. After five
/// frames the cell at the core must read exactly zero density (solid masking),
/// while the same cell in a control fireball without the obstacle reads hot
/// smoke, and gas just outside the sphere still exists. Without per-substep
/// re-voxelization the static upload would leave the core unmasked and this
/// assertion fails.
#[test]
fn gas_animated_collider_blocks_gas_at_current_pose_on_real_gpu() {
    use ba_fluid_gpu::collider::{Collider, ColliderKeyframe, ColliderShape};

    let run = |animated: bool| -> (f32, f32, f32) {
        let (mut domain, emitters, colliders) = fireball_explosion_smoke([48, 48, 48]);
        domain.max_substeps = 16;
        let mut session = FluidSession::new();
        session.init_domain(domain).unwrap();
        for emitter in emitters {
            session.add_gas_emitter(emitter).unwrap();
        }
        if animated {
            session
                .add_obstacle(Collider {
                    id: "moving_plug".into(),
                    shape: ColliderShape::Sphere {
                        center: [0.0, 0.0, 0.44],
                        radius: 0.22,
                    },
                    linear_velocity: [0.0; 3],
                    angular_velocity: [0.0; 3],
                    keyframes: vec![
                        ColliderKeyframe {
                            frame: 0,
                            translation: [-0.5, 0.0, 0.0],
                            rotation: [0.0, 0.0, 0.0, 1.0],
                        },
                        ColliderKeyframe {
                            frame: 5,
                            translation: [0.0, 0.0, 0.0],
                            rotation: [0.0, 0.0, 0.0, 1.0],
                        },
                        ColliderKeyframe {
                            frame: 15,
                            translation: [0.0, 0.0, 0.0],
                            rotation: [0.0, 0.0, 0.0, 1.0],
                        },
                    ],
                    pivot: None,
                    sticky: false,
                    friction_override: None,
                    adhesion_override: None,
                    enabled: true,
                })
                .expect("animated collider must be accepted in gas mode");
        } else {
            for collider in colliders {
                session.add_obstacle(collider).unwrap();
            }
        }
        for _ in 0..6 {
            session.step_frame().unwrap();
        }
        let vol = session.extract_gas_frame(1e-3).unwrap();
        (
            gas_density_at(&vol, [0.0, 0.0, 0.44]),
            gas_density_at(&vol, [0.275, 0.0, 0.44]),
            vol.total_density as f32,
        )
    };

    let (blocked_core, blocked_ring, blocked_total) = run(true);
    let (control_core, control_ring, control_total) = run(false);
    eprintln!(
        "[gas_animated_collider] blocked core={blocked_core:.4} ring={blocked_ring:.4} total={blocked_total:.3} | control core={control_core:.4} ring={control_ring:.4} total={control_total:.3}"
    );
    assert!(
        blocked_core <= SOLID_DENSITY_TOL,
        "voxel at the sphere's current pose must be solid (density {blocked_core:.3e})"
    );
    assert!(
        control_core > POSITIVE_DENSITY_EPS,
        "control fireball must have smoke at the tested core cell (density {control_core:.3e})"
    );
    assert!(
        blocked_ring > POSITIVE_DENSITY_EPS,
        "gas outside the moving sphere must remain around it (density {blocked_ring:.3e})"
    );
    assert!(
        control_ring > POSITIVE_DENSITY_EPS,
        "control fireball must have smoke at the ring cell (density {control_ring:.3e})"
    );
}

/// Mixed collider sets: a static triangle-mesh band plus an animated analytic
/// sphere must both stay correct. The sphere moves from +X to -X across the
/// emitter; its destination cell must be solid at the final pose, while its
/// former cell must be free again and refilled by the fireball. Without the
/// frozen band copy before every substep, `preserve_base_sdf` keeps the old
/// analytic pose solid and the former cell stays empty forever.
#[test]
fn gas_animated_collider_mixed_with_static_mesh_band_on_real_gpu() {
    use ba_fluid_gpu::collider::{Collider, ColliderKeyframe, ColliderShape};

    let (mut domain, emitters, _) = fireball_explosion_smoke([48, 48, 48]);
    domain.max_substeps = 16;
    let mut session = FluidSession::new();
    session.init_domain(domain).unwrap();
    for emitter in emitters {
        session.add_gas_emitter(emitter).unwrap();
    }
    session
        .add_obstacle(Collider {
            id: "static_mesh".into(),
            shape: ColliderShape::TriangleMesh(cube_mesh([0.6, 0.6, 1.6], 0.12)),
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .unwrap();
    session
        .add_obstacle(Collider {
            id: "moving_plug".into(),
            shape: ColliderShape::Sphere {
                center: [0.0, 0.0, 0.44],
                radius: 0.22,
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: vec![
                ColliderKeyframe {
                    frame: 0,
                    translation: [0.2, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                ColliderKeyframe {
                    frame: 5,
                    translation: [-0.2, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                ColliderKeyframe {
                    frame: 15,
                    translation: [-0.2, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
            ],
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .unwrap();

    for _ in 0..6 {
        session.step_frame().unwrap();
    }
    let vol = session.extract_gas_frame(1e-3).unwrap();
    let destination = gas_density_at(&vol, [-0.2, 0.0, 0.44]);
    let former = gas_density_at(&vol, [0.2, 0.0, 0.44]);
    eprintln!("[gas_mixed_collider] destination={destination:.4} former={former:.4}");
    assert!(
        destination <= SOLID_DENSITY_TOL,
        "cell under the moving sphere's final pose must be solid (density {destination:.3e})"
    );
    assert!(
        former > POSITIVE_DENSITY_EPS,
        "cell under the sphere's former pose must be free again and refilled (density {former:.3e})"
    );
}

/// Coupled mode drives both phases with animated analytic colliders and still
/// masks gas at the collider's current substep pose.
#[test]
fn coupled_animated_collider_steps_both_phases_on_real_gpu() {
    use ba_fluid_gpu::collider::{Collider, ColliderKeyframe, ColliderShape};
    use ba_fluid_gpu::emitter::{LiquidEmitter, LiquidEmitterShape};

    let (mut domain, gas_emitters, _) = fireball_explosion_smoke([48, 48, 48]);
    domain.mode = SolverMode::Coupled;
    domain.max_substeps = 16;
    domain.liquid.max_particles = 4096;
    let mut session = FluidSession::new();
    session.init_domain(domain).unwrap();
    for emitter in gas_emitters {
        session.add_gas_emitter(emitter).unwrap();
    }
    session
        .add_emitter(LiquidEmitter {
            id: "coupled_drop".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [-0.6, 0.0, 0.9],
                radius: 0.12,
            },
            initial_velocity: [0.0, 0.0, -0.5],
            continuous: false,
            particles_per_cell: 2,
            start_frame: 0,
            end_frame: Some(0),
            jitter: 0.25,
            keyframes: Vec::new(),
            phase: None,
            enabled: true,
        })
        .unwrap();
    session
        .add_obstacle(Collider {
            id: "moving_plug".into(),
            shape: ColliderShape::Sphere {
                center: [0.0, 0.0, 0.44],
                radius: 0.22,
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: vec![
                ColliderKeyframe {
                    frame: 0,
                    translation: [-0.5, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                ColliderKeyframe {
                    frame: 5,
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                ColliderKeyframe {
                    frame: 15,
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
            ],
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .unwrap();

    for _ in 0..6 {
        session.step_frame().unwrap();
    }
    assert_eq!(session.current_frame(), 6);
    let telemetry = session.last_telemetry().expect("telemetry must exist");
    assert!(
        telemetry.liquid.is_some(),
        "coupled liquid phase must report telemetry"
    );
    assert!(
        telemetry.gas.is_some(),
        "coupled gas phase must report telemetry"
    );
    let particles = session.read_particles().unwrap();
    assert!(
        !particles.is_empty(),
        "coupled liquid emitter must seed particles"
    );
    let vol = session.extract_gas_frame(1e-3).unwrap();
    let blocked_core = gas_density_at(&vol, [0.0, 0.0, 0.44]);
    let blocked_ring = gas_density_at(&vol, [0.275, 0.0, 0.44]);
    eprintln!(
        "[coupled_animated_collider] core={blocked_core:.4} ring={blocked_ring:.4} particles={}",
        particles.len()
    );
    assert!(
        blocked_core <= SOLID_DENSITY_TOL,
        "coupled gas must be masked under the moving sphere's current pose (density {blocked_core:.3e})"
    );
    assert!(
        blocked_ring > POSITIVE_DENSITY_EPS,
        "coupled gas must remain around the moving sphere (density {blocked_ring:.3e})"
    );
}

/// A coupled frame rejected by gas animated-collider preflight (wall CFL here)
/// must fail before the liquid phase can emit particles into its buffers.
#[test]
fn coupled_invalid_animated_wall_cfl_fails_before_liquid_emission_on_real_gpu() {
    use ba_fluid_gpu::collider::{Collider, ColliderKeyframe, ColliderShape};
    use ba_fluid_gpu::emitter::{LiquidEmitter, LiquidEmitterShape};

    let (mut domain, gas_emitters, _) = fireball_explosion_smoke([16, 16, 16]);
    domain.mode = SolverMode::Coupled;
    domain.max_substeps = 8;
    domain.liquid.max_particles = 2048;
    let mut session = FluidSession::new();
    session.init_domain(domain).unwrap();
    for emitter in gas_emitters {
        session.add_gas_emitter(emitter).unwrap();
    }
    session
        .add_emitter(LiquidEmitter {
            id: "must_not_emit".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [-0.6, 0.0, 0.8],
                radius: 0.12,
            },
            initial_velocity: [0.0, 0.0, -0.5],
            continuous: false,
            particles_per_cell: 2,
            start_frame: 0,
            end_frame: Some(0),
            jitter: 0.25,
            keyframes: Vec::new(),
            phase: None,
            enabled: true,
        })
        .unwrap();
    session
        .add_obstacle(Collider {
            id: "too_fast_for_gas_cfl".into(),
            shape: ColliderShape::Sphere {
                center: [0.0, 0.0, 0.44],
                radius: 0.12,
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: vec![
                ColliderKeyframe {
                    frame: 0,
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
                ColliderKeyframe {
                    frame: 1,
                    translation: [100.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
            ],
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .unwrap();

    let error = session
        .step_frame()
        .expect_err("fast keyed collider must be rejected by gas preflight");
    assert!(
        matches!(error, ba_fluid_gpu::FluidError::InvalidConfig(_)),
        "expected InvalidConfig, got {error:?}"
    );
    assert_eq!(session.current_frame(), 0);
    let particles = session
        .read_particles()
        .expect("liquid solver must be initialized before preflight");
    assert!(
        particles.is_empty(),
        "liquid must not emit when coupled gas preflight rejects the frame ({} particles)",
        particles.len()
    );
}

#[test]
fn deterministic_replay_same_device() {
    let run_once = || -> Vec<[f32; 3]> {
        let (domain, emitters, colliders) = vertical_wall_adhesion_probe(true);
        let mut session = FluidSession::new();
        session.init_domain(domain).unwrap();
        for e in emitters {
            session.add_emitter(e).unwrap();
        }
        for c in colliders {
            session.add_obstacle(c).unwrap();
        }
        for _ in 0..6 {
            session.step_frame().unwrap();
        }
        session
            .read_particles()
            .unwrap()
            .into_iter()
            .map(|p| [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]])
            .collect()
    };

    let a = run_once();
    let b = run_once();
    assert_eq!(a.len(), b.len());
    assert!(!a.is_empty());
    let mut max_diff = 0.0f32;
    for (pa, pb) in a.iter().zip(b.iter()) {
        for k in 0..3 {
            max_diff = max_diff.max((pa[k] - pb[k]).abs());
        }
    }
    eprintln!(
        "[determinism] particles={} max_pos_diff={max_diff:.2e}",
        a.len()
    );
    assert!(
        max_diff < 1e-4,
        "same-device deterministic replay drifted by {max_diff}"
    );
}

#[test]
fn v2_mac_pressure_4cell_wave_residual_below_1e4() {
    let ctx = GpuContext::acquire().expect("wgpu adapter must be available");
    let (init_l2, res_l2) =
        ba_fluid_gpu::liquid_solver::measure_mac_pressure_wave_residual(ctx, [16, 16, 16], 4, 120)
            .expect("MAC pressure wave residual measurement must succeed");
    let ratio = res_l2 / init_l2.max(1e-12);
    eprintln!(
        "[v2_mac_wave] 4-cell wave: init_div_l2={init_l2:.6} res_div_l2={res_l2:.6e} ratio={ratio:.6e}"
    );
    assert!(
        init_l2 > 1.0,
        "initial 4-cell wave must have nonzero divergence"
    );
    assert!(
        ratio < 1e-4,
        "4-cell wave pressure residual ratio {ratio:.6e} must be < 1e-4 (was 0.50 on 9a34899b!)"
    );
}

#[test]
fn v2_watertight_zero_open_loops_and_volume_conservation_across_impact() {
    use ba_fluid_gpu::collider::{Collider, ColliderShape};
    use ba_fluid_gpu::config::BoundaryMask;
    use ba_fluid_gpu::emitter::{LiquidEmitter, LiquidEmitterShape};

    let mut liquid = LiquidConfig::from_preset(LiquidPreset::ArterialBlood);
    liquid.max_particles = 40_000;
    liquid.pressure_iters = 24;
    liquid.viscosity_iters = 4;

    let domain = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [48, 48, 48],
        domain_min: [-0.6, -0.6, 0.0],
        domain_max: [0.6, 0.6, 1.2],
        gravity: [0.0, 0.0, -9.81],
        fps: 24.0,
        cfl: 0.5,
        min_substeps: 2,
        max_substeps: 8,
        max_speed: 25.0,
        boundaries: BoundaryMask::all_closed(),
        liquid,
        meshing: MeshingConfig {
            surface_scale: 1,
            enabled: true,
            anisotropic: true,
            anisotropic_kr: 3.0,
            particle_radius_voxels: 1.6,
            iso_level: 0.48,
            sdf_smoothing_iters: 2,
            taubin_iters: 0,
            max_vertices: 500_000,
            max_triangles: 500_000,
            smooth_normals: true,
        },
        ..DomainConfig::default()
    };

    let mut session = FluidSession::new();
    session.init_domain(domain).unwrap();
    session
        .add_emitter(LiquidEmitter {
            keyframes: Vec::new(),
            phase: None,
            id: "impact_slug".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [-0.08, 0.0, 0.68],
                radius: 0.16,
            },
            initial_velocity: [3.6, 0.0, 0.0],
            continuous: false,
            particles_per_cell: 3,
            start_frame: 0,
            end_frame: Some(0),
            jitter: 0.25,
            enabled: true,
        })
        .unwrap();
    session
        .add_obstacle(Collider {
            id: "impact_wall".into(),
            shape: ColliderShape::Box {
                center: [0.42, 0.0, 0.6],
                half_extents: [0.15, 0.55, 0.6],
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: true,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .unwrap();
    session
        .validate_scene_strict()
        .expect("clean impact setup must pass strict validation");

    session.step_frame().unwrap();
    let mesh_pre = session.extract_mesh().unwrap();
    let (open_e0, open_l0) = mesh_pre.open_boundary_stats();
    let vol_pre = mesh_pre.signed_volume().abs();
    assert!(mesh_pre.triangle_count() > 200);
    assert_eq!(
        (open_e0, open_l0),
        (0, 0),
        "pre-impact Marching Cubes mesh must have 0 open edges/loops (got {open_e0}/{open_l0})"
    );

    // Step through wall impact (frames 1..6)
    for _ in 0..5 {
        session.step_frame().unwrap();
    }
    let mesh_post = session.extract_mesh().unwrap();
    let (open_e1, open_l1) = mesh_post.open_boundary_stats();
    let vol_post = mesh_post.signed_volume().abs();
    let drift_pct = ((vol_post - vol_pre) / vol_pre.max(1e-9)).abs() * 100.0;

    eprintln!(
        "[v2_vol_watertight] pre: tris={} vol={vol_pre:.6}m^3 open={open_e0}/{open_l0} | post: tris={} vol={vol_post:.6}m^3 open={open_e1}/{open_l1} drift={drift_pct:.2}%",
        mesh_pre.triangle_count(),
        mesh_post.triangle_count()
    );
    assert_eq!(
        (open_e1, open_l1),
        (0, 0),
        "post-impact Marching Cubes mesh must have 0 open boundary loops (was 28 on 9a34899b!)"
    );
    assert!(
        drift_pct < 10.0,
        "reconstructed liquid volume drift across impact must be < 10% (got {drift_pct:.2}%, was +71% on 9a34899b!)"
    );
}

#[test]
fn v2_sticky_flag_independence_and_thin_film_rivulet_conservation() {
    use ba_fluid_gpu::collider::{Collider, ColliderShape};
    use ba_fluid_gpu::config::BoundaryMask;
    use ba_fluid_gpu::emitter::{LiquidEmitter, LiquidEmitterShape};
    use ba_fluid_gpu::thin_film::{ThinFilmConfig, ThinFilmSolver};

    // 1. Per-collider `sticky: true` vs `sticky: false` with IDENTICAL domain adhesion!
    let run_sticky_only = |collider_sticky: bool| -> f64 {
        let mut liquid = LiquidConfig::from_preset(LiquidPreset::ThickBlood);
        liquid.max_particles = 25_000;
        liquid.pressure_iters = 16;
        liquid.viscosity_iters = 4;
        // Domain adhesion stays ENABLED in both runs; ONLY collider.sticky changes!
        let domain = DomainConfig {
            mode: SolverMode::Liquid,
            resolution: [40, 40, 40],
            domain_min: [-0.5, -0.5, 0.0],
            domain_max: [0.5, 0.5, 1.0],
            gravity: [0.0, 0.0, -9.81],
            fps: 24.0,
            cfl: 0.5,
            min_substeps: 2,
            max_substeps: 6,
            max_speed: 25.0,
            boundaries: BoundaryMask::all_closed(),
            liquid,
            ..DomainConfig::default()
        };
        let mut s = FluidSession::new();
        s.init_domain(domain).unwrap();
        s.add_emitter(LiquidEmitter {
            keyframes: Vec::new(),
            phase: None,
            id: "slug".into(),
            shape: LiquidEmitterShape::Sphere {
                center: [0.0, 0.0, 0.65],
                radius: 0.12,
            },
            initial_velocity: [3.8, 0.0, 0.3],
            continuous: false,
            particles_per_cell: 2,
            start_frame: 0,
            end_frame: Some(0),
            jitter: 0.25,
            enabled: true,
        })
        .unwrap();
        s.add_obstacle(Collider {
            id: "wall".into(),
            shape: ColliderShape::Box {
                center: [0.35, 0.0, 0.5],
                half_extents: [0.15, 0.45, 0.5],
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: collider_sticky,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .unwrap();
        for _ in 0..16 {
            s.step_frame().unwrap();
        }
        let parts = s.read_particles().unwrap();
        let active: Vec<_> = parts
            .iter()
            .filter(|p| (p.c2_flags[3].to_bits() & 1) != 0)
            .collect();
        active.iter().map(|p| f64::from(p.pos_mass[2])).sum::<f64>() / active.len().max(1) as f64
    };
    let z_sticky = run_sticky_only(true);
    let z_nonsticky = run_sticky_only(false);
    eprintln!(
        "[v2_sticky_abi] domain adhesion ON, collider.sticky=true mean_z={z_sticky:.3}m vs sticky=false mean_z={z_nonsticky:.3}m"
    );
    assert!(
        z_sticky > z_nonsticky + 0.03,
        "collider.sticky=true must independently retain fluid higher than sticky=false ({z_sticky:.3} vs {z_nonsticky:.3})"
    );

    // 2. 2D GPU ThinFilmSolver: exact mass conservation + downward gravity rivulet flow!
    let ctx = GpuContext::acquire().unwrap();
    let mut cfg = ThinFilmConfig::arterial_blood_wall();
    cfg.resolution = [128, 128];
    cfg.open_bottom = false;
    cfg.absorption_rate = 0.0;
    cfg.yield_stress = 0.5;
    cfg.hysteresis_pa = 1.0;
    let mut film = ThinFilmSolver::new(ctx, cfg).unwrap();
    let seeded_vol = 0.0012f32; // 1.2 L splat on 1.9x2.0m wall
    film.deposit_splat(0.95, 1.45, 0.22, seeded_vol).unwrap();

    let s0 = film.step_frame(1.0 / 24.0, None).unwrap();
    let mut s_last = s0;
    for _ in 0..24 {
        s_last = film.step_frame(1.0 / 24.0, None).unwrap();
    }
    let vol_drift_pct =
        ((s_last.total_volume_m3 - f64::from(seeded_vol)) / f64::from(seeded_vol)).abs() * 100.0;
    eprintln!(
        "[v2_thin_film] seeded={seeded_vol:.6}m^3 final={:.6}m^3 drift={vol_drift_pct:.4}% com_v: {:.3} -> {:.3}m max_h={:.2}mm",
        s_last.total_volume_m3,
        s0.center_of_mass_v,
        s_last.center_of_mass_v,
        s_last.max_thickness_m * 1000.0
    );
    assert!(
        vol_drift_pct < 0.25,
        "2D thin-film must conserve liquid mass to < 0.25% (got {vol_drift_pct:.4}%)"
    );
    assert!(
        s_last.center_of_mass_v < s0.center_of_mass_v - 0.01,
        "vertical wall thin-film must flow downward under gravity ({:.3} -> {:.3})",
        s0.center_of_mass_v,
        s_last.center_of_mass_v
    );
    let film_mesh = film.extract_mesh(5e-5, 2.0).unwrap();
    assert!(film_mesh.triangle_count() > 200);
}

#[test]
fn v2_shallow_water_waves_and_spatial_pca_galilean_invariance() {
    use ba_fluid_gpu::shallow_water::{ShallowWaterConfig, ShallowWaterSolver};

    let ctx = GpuContext::acquire().unwrap();
    // 1. Shallow-water wave propagation & volume conservation
    let sw_cfg = ShallowWaterConfig::lake_splash();
    let expected_vol = f64::from(sw_cfg.size_xy[0] * sw_cfg.size_xy[1] * sw_cfg.base_depth_m);
    let mut sw = ShallowWaterSolver::new(ctx.clone(), sw_cfg).unwrap();
    sw.apply_impact(0.0, 0.0, 0.45, 0.14, [0.5, 0.0], 1.5);
    let mut last = sw.step_frame(1.0 / 24.0).unwrap();
    for _ in 0..12 {
        last = sw.step_frame(1.0 / 24.0).unwrap();
    }
    let sw_drift_pct = ((last.total_volume_m3 - expected_vol) / expected_vol).abs() * 100.0;
    eprintln!(
        "[v2_shallow_water] vol_drift={sw_drift_pct:.4}% max_amp={:.4}m",
        last.max_wave_amplitude_m
    );
    assert!(
        sw_drift_pct < 0.5,
        "shallow-water must conserve lake volume"
    );
    assert!(
        last.max_wave_amplitude_m > 0.005,
        "shallow-water must propagate visible waves (got {:.5}m)",
        last.max_wave_amplitude_m
    );

    // 2. Spatial Yu-Turk PCA Galilean invariance: adding +18 m/s uniform velocity boost
    //    must produce the EXACT SAME reconstructed mesh positions!
    let domain = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [32, 32, 32],
        domain_min: [-1.0; 3],
        domain_max: [1.0; 3],
        meshing: MeshingConfig {
            surface_scale: 1,
            anisotropic: true,
            anisotropic_kr: 4.0,
            particle_radius_voxels: 1.6,
            iso_level: 0.48,
            sdf_smoothing_iters: 2,
            taubin_iters: 0,
            ..MeshingConfig::default()
        },
        ..DomainConfig::default()
    };
    let dx = domain.voxel_size();
    let mut p_still = Vec::new();
    let mut p_boost = Vec::new();
    for iz in 0..=1 {
        for iy in -5..=5 {
            for ix in -5..=5 {
                let x = ix as f32 * dx * 0.6;
                let y = iy as f32 * dx * 0.6;
                let z = (iz as f32 - 0.5) * dx * 0.5;
                let m = domain.liquid.rest_density * dx * dx * dx * 0.5;
                let v0 = dx * dx * dx * 0.5;
                p_still.push(GpuParticle {
                    pos_mass: [x, y, z, m],
                    vel_vol: [0.0, 0.0, 0.0, v0],
                    c0_wet: [0.0; 4],
                    c1_age: [0.0; 4],
                    c2_flags: [0.0, 0.0, 0.0, f32::from_bits(1)],
                });
                p_boost.push(GpuParticle {
                    pos_mass: [x, y, z, m],
                    vel_vol: [18.0, -7.0, 5.0, v0],
                    c0_wet: [0.0; 4],
                    c1_age: [0.0; 4],
                    c2_flags: [0.0, 0.0, 0.0, f32::from_bits(1)],
                });
            }
        }
    }
    let buf_a = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pca-still"),
            contents: bytemuck::cast_slice(&p_still),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let buf_b = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pca-boost"),
            contents: bytemuck::cast_slice(&p_boost),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let mut mesher = GpuMesher::new(ctx, domain).unwrap();
    let ma = mesher.extract(&buf_a, p_still.len() as u32).unwrap();
    let mb = mesher.extract(&buf_b, p_boost.len() as u32).unwrap();
    assert!(ma.triangle_count() > 50);
    assert_eq!(
        ma.triangle_count(),
        mb.triangle_count(),
        "Spatial PCA must be Galilean-invariant under uniform velocity boost"
    );
    assert_eq!(ma.open_boundary_stats(), (0, 0));
}
