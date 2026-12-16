//! V3: observe the same quantities as the forensic cache check (not particle count as
//! a proxy for volume, and not the solver's speed clamp as a proxy for stability).
use ba_fluid_gpu::{
    collider::Collider,
    config::{DomainConfig, LiquidConfig, LiquidPreset},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    session::FluidSession,
};
use serde_json::json;

fn wall(id: &str, center: [f32; 3], half: [f32; 3], travel: f32) -> Collider {
    let mut desc = json!({
        "id":id, "shape":{"Box":{"center":center,"half_extents":half}},
        "linear_velocity":[0,0,0], "angular_velocity":[0,0,0],
        "sticky":travel==0.0, "enabled":true
    });
    if travel != 0.0 {
        desc["keyframes"] = json!([
            {"frame":1,"translation":[0,0,0]},
            {"frame":12,"translation":[0,0,0]},
            {"frame":35,"translation":[travel,0,0]}
        ]);
    }
    serde_json::from_value(desc).unwrap()
}

fn source(shape: LiquidEmitterShape, velocity: [f32; 3]) -> LiquidEmitter {
    LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "breach".into(),
        shape,
        initial_velocity: velocity,
        continuous: false,
        particles_per_cell: 3,
        start_frame: 0,
        end_frame: None,
        jitter: 1.0,
        enabled: true,
    }
}

fn speed(v: &[f32]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Original adversarial take. Run explicitly in release on a discrete GPU:
/// cargo test -p ba-fluid-gpu --release --test v3 vesper -- --ignored --nocapture
#[test]
#[ignore = "120 frames, 4.6M cells, 551k particles; full-scale GPU acceptance"]
fn vesper_portal_velocity_volume_and_survivors() {
    flood(1);
}

#[test]
#[ignore = "same 120-frame adversarial release on a sparse 304x532x228 surface"]
fn vesper_half_pitch_volume_and_survivors() {
    flood(2);
}

fn flood(scale: u32) {
    let mut s = FluidSession::new();
    let mut domain = DomainConfig {
        resolution: [152, 266, 114],
        domain_min: [-3.6, -7.2, 0.0],
        domain_max: [3.6, 5.4, 5.4],
        gravity: [0.0, -9.4, -9.81],
        fps: 79.0,
        liquid: LiquidConfig {
            max_particles: 650_000,
            ..LiquidConfig::from_preset(LiquidPreset::ArterialBlood)
        },
        ..Default::default()
    };
    domain.meshing.surface_scale = scale;
    domain.meshing.max_triangles = 4_000_000;
    let dx = domain.voxel_size();
    s.init_domain(domain).unwrap();
    s.add_emitter(source(
        LiquidEmitterShape::Cylinder {
            center: [-0.05, 3.86, 1.56],
            radius: 1.47,
            height: 2.88,
        },
        [-0.75, -14.1, 0.38],
    ))
    .unwrap();
    let mut portals = vec![];
    for side in [-1.0, 1.0] {
        let p = wall(
            &format!("portal{side}"),
            [side * 2.64, 1.8, 2.6],
            [1.0, 0.38, 2.6],
            0.0,
        );
        portals.push(p.clone());
        s.add_obstacle(p).unwrap();
        for i in 0..3 {
            s.add_obstacle(wall(
                &format!("pier{side}{i}"),
                [side * 3.22, 0.7 - i as f32 * 2.7, 2.6],
                [0.34, 0.34, 2.6],
                0.0,
            ))
            .unwrap();
        }
    }
    s.add_obstacle(wall("planter", [-1.55, 0.55, 0.39], [0.41, 0.4, 0.39], 0.0))
        .unwrap();
    s.add_obstacle(wall("trunk", [1.13, -0.85, 0.28], [0.42, 0.27, 0.28], 0.0))
        .unwrap();
    s.add_obstacle(wall("step", [-0.55, 1.35, 0.09], [0.62, 0.12, 0.09], 0.0))
        .unwrap();
    s.validate_scene_strict().unwrap();
    let mut timing = [0.0; 2];
    let mut initial = 0.0;
    let mut worst = 0.0_f64;
    let mut hot = 0;
    let mut overflow = false;
    let mut oldest = 0.0_f32;
    let mut peak_speed = 0.0_f32;
    let mut peak_surface = 0.0_f32;
    let mut survivors = 0;
    for f in 1..=120 {
        let t = s.step_frame().unwrap().liquid.unwrap();
        assert_eq!(t.primary_speed_clamps, 0, "primary speed limit at F{f}");
        assert!(t.requested_substeps <= t.substeps, "CFL limit at F{f}");
        let mesh = s.extract_mesh().unwrap();
        timing[0] += t.step_ms;
        timing[1] += mesh.extract_ms;
        let v = mesh.signed_volume();
        if f == 1 {
            initial = v;
        }
        let drift = v / initial - 1.0;
        worst = worst.max(drift.abs());
        overflow |= mesh.vertex_overflow || mesh.triangle_overflow;
        let fast = mesh
            .positions
            .iter()
            .zip(&mesh.velocities)
            .filter(|(p, u)| {
                speed(&u[..]) > 50.0 && portals.iter().any(|c| c.evaluate_sdf(**p).1 < 2.0 * dx)
            })
            .count();
        hot += fast;
        let peak = mesh
            .velocities
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| speed(*a).total_cmp(&speed(*b)))
            .unwrap();
        peak_surface = peak_surface.max(speed(peak.1));
        peak_speed = peak_speed.max(t.max_speed);
        let ww = s.read_whitewater().unwrap();
        assert_eq!(t.whitewater_count as usize, ww.len());
        for p in &ww {
            let age = p.meta[1] - p.pos_life[3];
            oldest = oldest.max(age);
            survivors += usize::from(age > 1.01 / 79.0);
        }
        if [1, 5, 8, 12, 17, 35, 50, 70, 95, 120].contains(&f) || fast > 0 || overflow {
            eprintln!(
                "F{f}: V={v:.6} drift={:.3}% hot={fast} vmax={:.2} substeps={} triangles={} clipped={overflow} spray={} oldest={oldest:.5} multi={survivors}",
                drift * 100.0,
                t.max_speed,
                t.substeps,
                mesh.triangle_count(),
                ww.len()
            );
        }
    }
    eprintln!(
        "step={:.3}ms extract={:.3}ms worst={worst:.6} peak_surface={peak_surface:.2} peak_speed={peak_speed:.2}",
        timing[0] / 120.0,
        timing[1] / 120.0
    );
    assert!(initial > 18.0 && initial < 21.0);
    assert!(!overflow);
    assert_eq!(hot, 0);
    assert!(peak_speed < 50.0, "max primary speed {peak_speed}");
    assert!(peak_surface < 50.0, "max surface speed {peak_surface}");
    assert!(worst < 0.05, "worst relative volume drift {worst}");
    assert!(oldest > 0.5 && survivors > 0);
}

#[test]
fn sealed_twin_leaves_release_without_solid_intrusion() {
    twin_leaves(false, false);
}

// The automatic-receivers example in the README: full spray pool and
// sticky sliding doors meeting the closed bottom of the domain. A drip
// sliding under the sill previously reached the dry witness at frame 7.
#[test]
fn sticky_moving_leaves_cannot_push_droplets_through_the_floor() {
    twin_leaves(true, false);
}

#[test]
fn narrow_band_gate_with_automatic_receivers() {
    twin_leaves(true, true);
}

fn twin_leaves(sticky: bool, band: bool) {
    let mut s = FluidSession::new();
    let mut domain = DomainConfig {
        resolution: [48, 80, 48],
        dry_witness: Some(ba_fluid_gpu::DryWitness {
            min: [-0.6, -1.0, 0.0],
            max: [0.6, 0.0, 1.2],
            through: 12,
        }),
        domain_min: [-0.6, -1.0, 0.0],
        domain_max: [0.6, 1.0, 1.2],
        fps: 60.0,
        liquid: LiquidConfig {
            max_particles: if band { 550_000 } else { 100_000 },
            narrow_band: Some(band),
            ..LiquidConfig::from_preset(LiquidPreset::ArterialBlood)
        },
        ..Default::default()
    };
    domain.meshing.surface_scale = 2;
    if sticky {
        domain.liquid.whitewater.lifetime_s = 0.8;
    } else {
        domain.liquid.whitewater.max_particles = 512;
    }
    domain.liquid.whitewater.velocity_threshold = 1.2;
    domain.liquid.whitewater.crest_threshold = 0.08;
    s.init_domain(domain).unwrap();
    let mut head = source(
        LiquidEmitterShape::Box {
            min: [-0.45, 0.086, 0.04],
            max: [0.45, 0.80, 0.76],
        },
        [0.0, -1.5, 0.0],
    );
    if sticky {
        head.jitter = 0.25;
    }
    s.add_emitter(head).unwrap();
    for side in [-1.0, 1.0] {
        let mut leaf = wall(
            &format!("door{side}"),
            [side * 0.2, 0.0, 0.4],
            [0.2, 0.020, 0.4],
            side * 0.42,
        );
        leaf.sticky = sticky;
        s.add_obstacle(leaf).unwrap();
        s.add_obstacle(wall(
            &format!("jamb{side}"),
            [side * 0.5, 0.0, 0.4],
            [0.1, 0.075, 0.4],
            0.0,
        ))
        .unwrap();
    }
    s.add_obstacle(wall("lintel", [0.0, 0.0, 1.0], [0.6, 0.075, 0.2], 0.0))
        .unwrap();
    s.validate_scene_strict().unwrap();
    let (mut through, mut vertices, mut survivors) = (0, 0, 0);
    let mut initial = 0.0;
    let mut worst = 0.0_f64;
    for f in 1..=40 {
        s.step_frame().unwrap();
        let ps = s.read_particles().unwrap();
        let ww = s.read_whitewater().unwrap();
        let mesh = s.extract_mesh().unwrap();
        assert!(!mesh.is_empty() && !mesh.vertex_overflow && !mesh.triangle_overflow);
        if f == 1 {
            initial = mesh.signed_volume();
        }
        worst = worst.max((mesh.signed_volume() / initial - 1.0).abs());
        let gap = 0.42 * ((f as f32 - 12.0) / 23.0).clamp(0.0, 1.0);
        // Independent world-space witnesses (do not call the motion implementation).
        let solid = |x: f32, y: f32, z: f32| {
            (y.abs() < 0.075 && (x.abs() > 0.4 || z > 0.8))
                || (y.abs() < 0.020 && x.abs() >= gap)
                || (f <= 12 && y <= 0.0)
        };
        let p_leaks = ps
            .iter()
            .filter(|p| solid(p.pos_mass[0], p.pos_mass[1], p.pos_mass[2]))
            .count();
        let v_leaks = mesh
            .positions
            .iter()
            .filter(|p| solid(p[0], p[1], p[2]))
            .count();
        let s_leaks = ww
            .iter()
            .filter(|p| p.pos_life[2] < 0.0 || solid(p.pos_life[0], p.pos_life[1], p.pos_life[2]))
            .count();
        if s_leaks > 0 {
            eprintln!(
                "spray={:?}",
                ww.iter()
                    .find(|p| solid(p.pos_life[0], p.pos_life[1], p.pos_life[2]))
            );
        }
        assert_eq!(
            (p_leaks, v_leaks, s_leaks),
            (0, 0, 0),
            "F{f} primary, mesh, secondary leaks"
        );
        assert!(ps.iter().all(|p| speed(&p.vel_vol) < 50.0));
        through = ps.iter().filter(|p| p.pos_mass[1] < -0.10).count();
        vertices = mesh.positions.iter().filter(|p| p[1] < -0.10).count();
        survivors += ww
            .iter()
            .filter(|p| p.meta[1] - p.pos_life[3] > 2.0 / 60.0)
            .count();
    }
    eprintln!(
        "F40 downstream particles={through} vertices={vertices} multi={survivors} worst_drift={worst:.5}"
    );
    if band {
        let stats = s.band_summary().unwrap();
        eprintln!("gate {stats:?}");
        assert!(stats.retired > 0 && stats.reseeded > 0);
        assert!(worst < 0.005);
    }
    assert!(through > 1000 && vertices > 200);
    assert!(worst < 0.05);
    assert!(survivors > 0);
}

/// Exact autopsy counterexample, on the real staggered grid. A constant
/// 5 m/s slip at 0.15 dx previously fitted a spurious ~294/s shear at
/// this pitch. Test the affine row *and* the re-scattered velocity.
#[test]
fn uniform_slip_has_no_affine_shear() {
    use ba_fluid_gpu::{GpuParticle, gpu_context::GpuContext, liquid_solver::GpuLiquidSolver};
    let mut d = DomainConfig {
        resolution: [16, 48, 16],
        domain_min: [-0.2, -0.6, 0.0],
        domain_max: [0.2, 0.6, 0.4],
        gravity: [0.0; 3],
        fps: 500.0,
        ..Default::default()
    };
    d.liquid.max_particles = 32;
    d.liquid.whitewater.enabled = false;
    d.liquid.viscosity_iters = 0;
    d.liquid.pressure_iters = 0;
    d.liquid.surface_tension = 0.0;
    let dx = d.voxel_size();
    let volume = dx.powi(3) / 3.0;
    let mut solver = GpuLiquidSolver::new(GpuContext::acquire().unwrap(), d.clone()).unwrap();
    let wall = wall("slip", [-0.1, 0.0, 0.2], [0.1, 0.6, 0.2], 0.0);
    let walls = [Collider {
        sticky: false,
        friction_override: Some(0.0),
        ..wall
    }];
    let samples = [-5.0, 5.0].map(|speed| GpuParticle {
        pos_mass: [
            0.15 * dx,
            -0.04 * speed,
            0.2 + 0.01 * speed,
            d.liquid.rest_density * volume,
        ],
        vel_vol: [0.0, speed, 0.0, volume],
        c2_flags: [0.0, 0.0, 0.0, f32::from_bits(1)],
        ..Default::default()
    });
    solver.append_particles(&samples).unwrap();
    for step in 0..24 {
        solver
            .step_frame(step, step as f32 * d.frame_dt(), &walls)
            .unwrap();
        for p in solver.read_particles().unwrap() {
            assert!(
                (p.vel_vol[1].abs() - 5.0).abs() < 0.005,
                "step {step}: {p:?}"
            );
            assert!(p.c1_age[0].abs() < 0.2, "step {step} tangent shear: {p:?}");
        }
    }
}

#[test]
fn overlap_preflight_finds_small_corner_and_respects_start_pose() {
    let mut session = FluidSession::new();
    session.init_domain(DomainConfig::default()).unwrap();
    session
        .add_emitter(source(
            LiquidEmitterShape::Box {
                min: [-0.4, -0.4, 0.4],
                max: [0.4, 0.4, 1.2],
            },
            [0.0; 3],
        ))
        .unwrap();
    let mut corner = wall("corner", [0.41, 0.41, 1.21], [0.02; 3], 0.0);
    session.add_obstacle(corner.clone()).unwrap();
    assert!(
        session
            .validate_scene_strict()
            .unwrap_err()
            .to_string()
            .contains("corner")
    );
    session.clear_obstacles();
    corner.keyframes =
        serde_json::from_value(json!([{"frame":1,"translation":[0.03,0,0]}])).unwrap();
    session.add_obstacle(corner).unwrap();
    session.validate_scene_strict().unwrap();
    let d = DomainConfig {
        resolution: [16; 3],
        ..Default::default()
    };
    let issue = d.resolution_warning().unwrap();
    assert_eq!(issue.code, "COARSE_LIQUID_VOXEL");
    assert!(issue.fix_hint.contains("[80, 80, 80]"));
}

#[test]
fn rotating_rig_uses_shortest_arc_and_point_velocity() {
    use glam::Vec3;
    let mut rig = wall("handle", [1.0, 0.0, 0.0], [0.4, 0.02, 0.02], 0.0);
    rig.pivot = Some([0.0; 3]);
    let k = std::f32::consts::FRAC_1_SQRT_2;
    rig.keyframes = serde_json::from_value(json!([
        {"frame":1},{"frame":11,"translation":[0,0,1],"rotation":[0,0,-k,-k]}
    ]))
    .unwrap();
    rig.validate().unwrap();
    let pose = rig.pose(6.0, 0.1);
    let point = pose.world(Vec3::X);
    assert!(point.distance(Vec3::new(k, k, 0.5)) < 1e-5);
    let velocity = pose.velocity(point);
    let slope = k * std::f32::consts::FRAC_PI_2;
    assert!(velocity.distance(Vec3::new(-slope, slope, 1.0)) < 1e-5);
    assert!(pose.local(point).distance(Vec3::X) < 1e-5);
    assert!(pose.evaluate(&rig.shape, point).1 < 0.0);
    assert_eq!(rig.pose(12.0, 0.1).velocity(point), Vec3::ZERO);
    rig.keyframes.reverse();
    assert!(rig.validate().is_err());
}

/// The dry-region veto is not a constant success receipt. A deliberately
/// missing gate must trip even when no surface or frame is being exported.
#[test]
fn missing_gate_trips_substep_witness() {
    let mut s = FluidSession::new();
    let domain = DomainConfig {
        resolution: [24; 3],
        domain_min: [-0.3, -0.3, 0.0],
        domain_max: [0.3, 0.3, 0.6],
        fps: 30.0,
        dry_witness: Some(ba_fluid_gpu::DryWitness {
            min: [-0.3, -0.3, 0.0],
            max: [0.3, 0.0, 0.6],
            through: 1,
        }),
        liquid: LiquidConfig {
            max_particles: 4000,
            ..Default::default()
        },
        ..Default::default()
    };
    s.init_domain(domain).unwrap();
    s.add_emitter(source(
        LiquidEmitterShape::Sphere {
            center: [0.0, 0.105, 0.3],
            radius: 0.085,
        },
        [0.0, -3.0, 0.0],
    ))
    .unwrap();
    assert!(
        s.step_frame()
            .unwrap_err()
            .to_string()
            .contains("DRY_WITNESS")
    );
}

/// A 1 mm shutter moves all the way through a stationary marker's
/// position in one frame. Neither endpoint contains the starting marker;
/// post-step point sampling (and a voxel mask alone) miss this collision.
#[test]
fn subvoxel_piston_transfers_velocity_without_tunnelling() {
    use ba_fluid_gpu::{GpuParticle, gpu_context::GpuContext, liquid_solver::GpuLiquidSolver};
    let mut d = DomainConfig {
        resolution: [24; 3],
        domain_min: [-0.3; 3],
        domain_max: [0.3; 3],
        gravity: [0.0; 3],
        fps: 60.0,
        ..Default::default()
    };
    d.liquid.max_particles = 32;
    d.liquid.pressure_iters = 0;
    d.liquid.viscosity_iters = 0;
    d.liquid.surface_tension = 0.0;
    d.liquid.whitewater.enabled = false;
    let mut plate = wall("piston", [-0.05, 0.0, 0.0], [0.0005, 0.29, 0.29], 0.0);
    plate.sticky = false;
    plate.keyframes = serde_json::from_value(json!([
        {"frame":0},{"frame":1,"translation":[0.1,0,0]}
    ]))
    .unwrap();
    let volume = d.voxel_size().powi(3) / 3.0;
    let particle = GpuParticle {
        pos_mass: [0.0, 0.0, 0.0, d.liquid.rest_density * volume],
        vel_vol: [0.0, 0.0, 0.0, volume],
        c2_flags: [0.0, 0.0, 0.0, f32::from_bits(1)],
        ..Default::default()
    };
    let mut solver = GpuLiquidSolver::new(GpuContext::acquire().unwrap(), d).unwrap();
    solver.append_particles(&[particle]).unwrap();
    let t = solver.step_frame(0, 0.0, &[plate]).unwrap();
    let p = solver.read_particles().unwrap()[0];
    assert!(t.substeps >= 16);
    assert!(p.pos_mass[0] > 0.0505 && p.pos_mass[0] < 0.063, "{p:?}");
    assert!((p.vel_vol[0] - 6.0).abs() < 0.02, "{p:?}");
}
