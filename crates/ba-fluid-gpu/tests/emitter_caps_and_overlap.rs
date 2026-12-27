//! Behavioral tests for uncapped emitter counts (> 256) and graceful
//! emitter-vs-collider SDF push-out during emission.

use ba_fluid_gpu::collider::{Collider, ColliderShape};
use ba_fluid_gpu::config::{DomainConfig, SolverMode};
use ba_fluid_gpu::emitter::{GasEmitter, GasEmitterShape, LiquidEmitter, LiquidEmitterShape};
use ba_fluid_gpu::gpu_context::GpuContext;
use ba_fluid_gpu::session::FluidSession;
use glam::Vec3;

fn make_domain(res: u32, min: [f32; 3], max: [f32; 3]) -> DomainConfig {
    let mut d = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [res, res, res],
        domain_min: min,
        domain_max: max,
        gravity: [0.0, 0.0, 0.0],
        ..Default::default()
    };
    d.liquid.max_particles = 500_000;
    d.liquid.whitewater.enabled = false;
    d
}

fn sphere_emitter(id: String, center: [f32; 3], radius: f32, vel: [f32; 3]) -> LiquidEmitter {
    LiquidEmitter {
        id,
        shape: LiquidEmitterShape::Sphere { center, radius },
        initial_velocity: vel,
        continuous: false,
        particles_per_cell: 2,
        start_frame: 0,
        end_frame: Some(0),
        jitter: 0.05,
        enabled: true,
        keyframes: Vec::new(),
        phase: None,
    }
}

#[test]
fn session_accepts_and_solves_512_liquid_emitters_without_cap() {
    // 8 x 8 x 8 = 512 disjoint sphere emitters inside a [0, 8]^3 domain (dx = 0.125 m).
    let mut session = FluidSession::new();
    session
        .init_domain(make_domain(64, [0.0, 0.0, 0.0], [8.0, 8.0, 8.0]))
        .unwrap();

    let mut centers = Vec::with_capacity(512);
    for idx in 0..512usize {
        let ix = idx % 8;
        let iy = (idx / 8) % 8;
        let iz = idx / 64;
        let c = [ix as f32 + 0.5, iy as f32 + 0.5, iz as f32 + 0.5];
        centers.push(c);
        session
            .add_emitter(sphere_emitter(format!("src_{idx}"), c, 0.22, [0.0; 3]))
            .unwrap_or_else(|e| panic!("emitter #{idx} rejected: {e}"));
    }
    assert_eq!(session.liquid_emitters().len(), 512);
    // 512 disjoint simultaneous emitters must not trigger an arbitrary count error.
    session
        .validate_scene_strict()
        .expect("512 disjoint emitters must pass validation");

    if GpuContext::acquire().is_err() {
        return;
    }
    let tel = session.step_frame().expect("512-emitter GPU step failed");
    let liquid = tel.liquid.expect("liquid telemetry");
    assert!(liquid.particle_count >= 512, "got {} particles", liquid.particle_count);

    let particles = session.read_particles().expect("read_particles");
    for probe in [0usize, 255, 511] {
        let c = Vec3::from(centers[probe]);
        let near = particles
            .iter()
            .filter(|p| Vec3::new(p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]).distance(c) < 0.45)
            .count();
        assert!(
            near > 0,
            "expected emitted particles near emitter #{probe} at {c:?}, found 0"
        );
    }
}

#[test]
fn session_accepts_over_256_gas_emitters_and_colliders() {
    let mut session = FluidSession::new();
    let d = DomainConfig {
        mode: SolverMode::Gas,
        resolution: [32, 32, 32],
        domain_min: [0.0, 0.0, 0.0],
        domain_max: [4.0, 4.0, 4.0],
        ..Default::default()
    };
    session.init_domain(d).unwrap();
    for i in 0..300usize {
        session
            .add_gas_emitter(GasEmitter {
                id: format!("gas_{i}"),
                shape: GasEmitterShape::Sphere {
                    center: [2.0, 2.0, 2.0],
                    radius: 0.2,
                },
                density: 1.0,
                temperature_k: 450.0,
                fuel: 0.0,
                speed: 0.5,
                emission_rate: 1.0,
                start_frame: 0,
                end_frame: None,
                enabled: true,
            })
            .unwrap_or_else(|e| panic!("gas emitter #{i} rejected: {e}"));
        session
            .add_obstacle(Collider {
                id: format!("col_{i}"),
                shape: ColliderShape::Sphere {
                    center: [0.5, 0.5, 0.5],
                    radius: 0.05,
                },
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                keyframes: Vec::new(),
                pivot: None,
                sticky: false,
                friction_override: None,
                adhesion_override: None,
                enabled: true,
            })
            .unwrap_or_else(|e| panic!("collider #{i} rejected: {e}"));
    }
    assert_eq!(session.gas_emitters().len(), 300);
    assert_eq!(session.obstacles().len(), 300);
}

#[test]
fn overlapping_wound_emitter_projects_cleanly_outside_box_and_sphere() {
    if GpuContext::acquire().is_err() {
        return;
    }
    let mut session = FluidSession::new();
    let domain = make_domain(32, [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    let dx = domain.voxel_size();
    session.init_domain(domain).unwrap();

    let box_col = Collider {
        id: "torso_box".into(),
        shape: ColliderShape::Box {
            center: [-0.4, 0.0, 0.0],
            half_extents: [0.25, 0.25, 0.25],
        },
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        keyframes: Vec::new(),
        pivot: None,
        sticky: false,
        friction_override: None,
        adhesion_override: None,
        enabled: true,
    };
    let sphere_col = Collider {
        id: "head_sphere".into(),
        shape: ColliderShape::Sphere {
            center: [0.4, 0.0, 0.0],
            radius: 0.22,
        },
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        keyframes: Vec::new(),
        pivot: None,
        sticky: false,
        friction_override: None,
        adhesion_override: None,
        enabled: true,
    };
    session.add_obstacle(box_col.clone()).unwrap();
    session.add_obstacle(sphere_col.clone()).unwrap();

    // Wound emitters centered right on the solid surfaces (half inside, half outside),
    // plus one slightly buried and aimed outward.
    session
        .add_emitter(sphere_emitter(
            "wound_box".into(),
            [-0.15, 0.0, 0.0],
            0.14,
            [1.0, 0.0, 0.0],
        ))
        .unwrap();
    session
        .add_emitter(sphere_emitter(
            "wound_sphere".into(),
            [0.4, 0.20, 0.0],
            0.14,
            [0.0, 1.0, 0.0],
        ))
        .unwrap();

    let tel = session
        .step_frame()
        .expect("overlapping wound emitter must emit cleanly without error");
    assert!(tel.liquid.unwrap().particle_count > 0);

    let particles = session.read_particles().unwrap();
    assert!(!particles.is_empty());
    let mut trapped = 0usize;
    for p in &particles {
        let pos = [p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]];
        let (_, db) = box_col.evaluate_sdf(pos);
        let (_, ds) = sphere_col.evaluate_sdf(pos);
        if db < -1e-4 * dx || ds < -1e-4 * dx {
            trapped += 1;
        }
    }
    assert_eq!(trapped, 0, "{trapped} particles trapped inside solid colliders");
}

#[test]
fn invalid_emitter_inputs_still_fail_cleanly() {
    let mut session = FluidSession::new();
    session
        .init_domain(make_domain(16, [0.0; 3], [1.0; 3]))
        .unwrap();
    assert!(
        session
            .add_emitter(sphere_emitter("nan".into(), [f32::NAN, 0.5, 0.5], 0.1, [0.0; 3]))
            .is_err()
    );
    assert!(
        session
            .add_emitter(sphere_emitter("neg".into(), [0.5, 0.5, 0.5], -0.1, [0.0; 3]))
            .is_err()
    );
    assert!(
        session
            .init_domain(make_domain(16, [0.0; 3], [0.0; 3]))
            .is_err()
    );
}

#[test]
fn liquid_g2p_preserves_packed_particle_temperature_bits_across_steps() {
    let Ok(ctx) = GpuContext::acquire() else {
        return;
    };
    let domain = make_domain(16, [0.0; 3], [1.0; 3]);
    let mut solver = ba_fluid_gpu::liquid_solver::GpuLiquidSolver::new(ctx, domain).unwrap();
    // Encode 0.0 C using the 9-bit snow-liquid coupling layout (bits 23..31):
    // q = 1 + round((0.0 + 60.0) * 510.0 / 180.0) = 171 (non-zero; 0 means "reset to src_temp_c").
    let temp_q: u32 = 171;
    let flags_in: u32 = 1u32 | (temp_q << 23);
    let p = ba_fluid_gpu::types::GpuParticle {
        pos_mass: [0.5, 0.5, 0.5, 0.01],
        vel_vol: [0.0, 0.0, 0.0, 1e-5],
        c0_wet: [0.0; 4],
        c1_age: [0.0; 4],
        c2_flags: [0.0, 0.0, 0.0, f32::from_bits(flags_in)],
    };
    solver.append_particles(&[p]).unwrap();
    solver.step_frame(0, 0.0, &[]).unwrap();
    solver.step_frame(1, 1.0 / 24.0, &[]).unwrap();
    let out = solver.read_particles().unwrap();
    assert_eq!(out.len(), 1);
    let flags_out = out[0].c2_flags[3].to_bits();
    assert_eq!(flags_out & 1, 1, "particle must stay alive");
    assert_eq!(
        (flags_out >> 23) & 0x1ff,
        temp_q,
        "liquid_g2p wiped packed particle temperature bits (flags_out={flags_out:#010x})"
    );
}
