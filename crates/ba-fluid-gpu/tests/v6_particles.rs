//! Manufactured particle fields isolate transfer and transport from projection.
use ba_fluid_gpu::{
    DomainConfig, GpuParticle, LiquidConfig, LiquidPreset, collider::Collider,
    gpu_context::GpuContext, liquid_solver::GpuLiquidSolver,
};

const DX: f32 = 1.0 / 16.0;
const ISOLATED: u32 = 1 << 22;
const PHASE: u32 = 0xabcd << 3;

fn domain() -> DomainConfig {
    let mut liquid = LiquidConfig::from_preset(LiquidPreset::Water);
    liquid.v6 = true;
    liquid.whitewater.enabled = false;
    liquid.enable_morton_sort = false;
    liquid.max_particles = 512;
    liquid.surface_tension = 0.;
    liquid.viscosity_iters = 0;
    liquid.pressure_iters = 0;
    liquid.flip_ratio = 0.;
    DomainConfig {
        domain_min: [0.; 3],
        domain_max: [1.; 3],
        resolution: [16; 3],
        fps: 100.,
        gravity: [0.; 3],
        max_substeps: 1,
        max_speed: 300.,
        liquid,
        ..Default::default()
    }
}

fn marker(x: f32, y: f32, z: f32) -> GpuParticle {
    let vol = DX.powi(3) / 8.;
    GpuParticle {
        pos_mass: [x * DX, y * DX, z * DX, 1000. * vol],
        vel_vol: [0., 0., 0., vol],
        c1_age: [0., 0., 0., 1.],
        c2_flags: [0., 0., 0., f32::from_bits(1 | PHASE)],
        ..Default::default()
    }
}

fn solver(domain: DomainConfig, markers: &[GpuParticle]) -> GpuLiquidSolver {
    let mut solver = GpuLiquidSolver::new(GpuContext::acquire().unwrap(), domain).unwrap();
    solver.append_particles(markers).unwrap();
    solver
}

#[test]
fn jacobi_across_bin_boundary_preserves_mass_momentum_and_phase() {
    // Each close pair straddles two bins. Both ends must see the unmodified
    // gap. The other row supplies support but is outside the repulsion radius.
    let initial = [
        marker(7.9, 8., 8.),
        marker(8.1, 8., 8.),
        marker(7.9, 8.7, 8.),
        marker(8.1, 8.7, 8.),
    ];
    let mut s = solver(domain(), &initial);
    s.step_frame(0, 0., &[]).unwrap();
    let out = s.read_particles().unwrap();
    for (i, p) in out.iter().enumerate() {
        let sign = if i % 2 == 0 { -1. } else { 1. };
        assert!(
            (p.pos_mass[0] / DX - (8. + sign * 0.125 * 1.0985)).abs() < 2e-5,
            "{p:?}"
        );
        assert_eq!(p.pos_mass[1..], initial[i].pos_mass[1..]);
        assert_eq!(p.vel_vol, initial[i].vel_vol);
        assert_eq!(p.c2_flags[3].to_bits(), PHASE | 1);
    }
}

#[test]
fn isolated_marker_is_ballistic_without_wake_then_recouples() {
    let mut d = domain();
    d.gravity[2] = -10.;
    let mut drop = marker(9.3, 8., 8.);
    drop.vel_vol[0] = -0.75 * DX * d.fps;
    let mut s = solver(
        d,
        &[
            marker(7.75, 7.7, 8.),
            marker(8.25, 7.7, 8.),
            marker(7.75, 8.3, 8.),
            marker(8.25, 8.3, 8.),
            drop,
        ],
    );
    s.step_frame(0, 0., &[]).unwrap();
    let first = s.read_particles().unwrap();
    for p in &first[..4] {
        assert!(
            p.vel_vol[0].abs() < 1e-6,
            "isolated momentum leaked to grid: {p:?}"
        );
    }
    let p = first[4];
    assert_eq!(p.c2_flags[3].to_bits(), ISOLATED | PHASE | 1);
    assert_eq!(p.vel_vol[0], drop.vel_vol[0]);
    assert!((p.vel_vol[2] + 0.1).abs() < 1e-6);
    assert!((p.pos_mass[0] / DX - 8.55).abs() < 1e-5);
    s.step_frame(1, 0.01, &[]).unwrap();
    let next = s.read_particles().unwrap();
    assert_eq!(next[4].c2_flags[3].to_bits(), PHASE | 1);
    assert_eq!(next[4].vel_vol[3], drop.vel_vol[3]);
    assert!(next[..4].iter().any(|p| p.vel_vol[0] < -0.01));
}

fn lattice(mut initialize: impl FnMut(&mut GpuParticle, f32, f32, f32)) -> Vec<GpuParticle> {
    let mut out = Vec::new();
    for k in -2..=2 {
        for j in -2..=2 {
            for i in -2..=2 {
                let [x, y, z] = [i, j, k].map(|a| a as f32);
                let mut p = marker(8. + x, 8. + y, 8. + z);
                initialize(&mut p, x * DX, y * DX, z * DX);
                out.push(p);
            }
        }
    }
    out
}

#[test]
fn rk3_follows_rotation_without_feeding_chord_back_to_flip() {
    let w = 20.;
    let particles = lattice(|p, x, y, _| {
        p.vel_vol[0] = -w * y;
        p.vel_vol[1] = w * x;
        p.c0_wet[1] = -w;
        p.c1_age[0] = w;
    });
    // A distant obstacle forces the shared swept path instead of fused G2P.
    let wall: Collider = serde_json::from_value(serde_json::json!({
        "id":"distant", "shape":{"Sphere":{"center":[0.1,0.1,0.1],"radius":0.05}},
        "linear_velocity":[0,0,0], "angular_velocity":[0,0,0], "sticky":false, "enabled":true
    }))
    .unwrap();
    let mut d = domain();
    d.liquid.flip_ratio = 1.;
    let angle = w * d.frame_dt();
    for walls in [&[][..], std::slice::from_ref(&wall)] {
        let mut s = solver(d.clone(), &particles);
        s.step_frame(0, 0., walls).unwrap();
        let p = s.read_particles().unwrap()[63]; // one cell right of the axis
        assert!(
            (p.pos_mass[0] - (0.5 + DX * angle.cos())).abs() < 1e-5,
            "{p:?}"
        );
        assert!(
            (p.pos_mass[1] - (0.5 + DX * angle.sin())).abs() < 1e-5,
            "{p:?}"
        );
        assert!(
            p.vel_vol[0].abs() < 1e-5 && (p.vel_vol[1] - DX * w).abs() < 1e-5,
            "{p:?}"
        );
    }
}

#[test]
fn affine_scale_bounds_determinant_and_rank_one_shear() {
    let mut d = domain();
    d.fps = 1000.;
    let mut s = solver(
        d,
        &lattice(|p, x, y, z| {
            p.vel_vol[..3].copy_from_slice(&[300. * x, 300. * y, -300. * z]);
        }),
    );
    s.step_frame(0, 0., &[]).unwrap();
    let p = s.read_particles().unwrap()[62];
    let det = p.c0_wet[0] * p.c1_age[1] * p.c2_flags[2];
    assert!((-1e6..-999000.).contains(&det), "{p:?}");
    s.reset().unwrap();
    s.append_particles(&lattice(|p, _, y, z| p.vel_vol[0] = 800. * y + 400. * z))
        .unwrap();
    s.step_frame(0, 0., &[]).unwrap();
    let p = s.read_particles().unwrap()[62];
    let [_, a, b, _] = p.c0_wet;
    assert!(
        (a.hypot(b) - 600.).abs() < 0.01 && (a / b - 2.).abs() < 1e-4,
        "{p:?}"
    );
}

#[test]
fn coincident_bin_spans_workgroups_and_replays_exactly() {
    let initial = [marker(8., 8., 8.); 157];
    let mut s = solver(domain(), &initial);
    s.step_frame(0, 0., &[]).unwrap();
    let first = s.read_particles().unwrap();
    // Every pair has an opposite correction, including distance-zero ties.
    // All particles in this bin have the same number of neighbours.
    for axis in 0..3 {
        let delta = first.iter().map(|p| p.pos_mass[axis] - 0.5).sum::<f32>();
        assert!(
            delta.abs() < 1e-5,
            "unbalanced shifts on axis {axis}: {delta}"
        );
    }
    for p in &first {
        assert_ne!(&p.pos_mass[..3], &[0.5; 3]);
        assert_eq!(p.c2_flags[3].to_bits(), PHASE | 1);
    }
    s.reset().unwrap();
    s.append_particles(&initial).unwrap();
    s.step_frame(0, 0., &[]).unwrap();
    let replay = s.read_particles().unwrap();
    for (a, b) in first.iter().zip(replay) {
        assert_eq!(a.pos_mass, b.pos_mass);
    }
}

#[test]
fn underresolved_pair_pulls_together_without_accelerating_its_center() {
    let mut d = domain();
    d.liquid.surface_tension = 0.072;
    let mut pair = [marker(7.7, 8., 8.), marker(8.3, 8., 8.)];
    pair[0].pos_mass[3] *= 0.5;
    pair[0].vel_vol[3] *= 0.5;
    let mut s = solver(d, &pair);
    s.step_frame(0, 0., &[]).unwrap();
    let p = s.read_particles().unwrap();
    assert!(p[0].vel_vol[0] > 0. && p[1].vel_vol[0] < 0.);
    assert!((p[0].vel_vol[0] + 2. * p[1].vel_vol[0]).abs() < 1e-6);
}
