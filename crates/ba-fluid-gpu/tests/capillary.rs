//! Surface tension at millimetre voxels on a real GPU: a bar of blood rounds
//! off, and a drop hangs from a wetted tip but not from a dry one.
use ba_fluid_gpu::{
    DomainConfig, LiquidConfig,
    collider::{Collider, ColliderShape},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    session::FluidSession,
};

/// 12 x 12 x 24 mm of air at 0.25 mm, 480 frames a second.
fn stage(gravity: [f32; 3]) -> FluidSession {
    let mut s = FluidSession::new();
    s.init_domain(DomainConfig {
        resolution: [48, 48, 96],
        domain_min: [-0.006, -0.006, 0.0],
        domain_max: [0.006, 0.006, 0.024],
        fps: 480.0,
        gravity,
        liquid: LiquidConfig {
            max_particles: 200_000,
            ..LiquidConfig::default()
        },
        ..Default::default()
    })
    .unwrap();
    s
}

fn blood(s: &mut FluidSession, shape: LiquidEmitterShape) {
    s.add_emitter(LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "blood".into(),
        shape,
        initial_velocity: [0.; 3],
        particles_per_cell: 8,
        continuous: false,
        start_frame: 0,
        end_frame: None,
        jitter: 0.5,
        enabled: true,
    })
    .unwrap();
}

/// Lowest and highest particle along each axis, and the mean height.
fn extent(s: &FluidSession) -> ([f32; 3], f32) {
    let ps = s.read_particles().unwrap();
    let live: Vec<_> = ps
        .iter()
        .filter(|p| (p.c2_flags[3].to_bits() & 1) != 0)
        .collect();
    assert!(!live.is_empty());
    let mut size = [0.0; 3];
    for (axis, size) in size.iter_mut().enumerate() {
        let (lo, hi) = live
            .iter()
            .map(|p| p.pos_mass[axis])
            .fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
        *size = hi - lo;
    }
    let z = live.iter().map(|p| p.pos_mass[2]).sum::<f32>() / live.len() as f32;
    (size, z)
}

#[test]
fn a_bar_in_no_gravity_pulls_into_a_ball() {
    let mut s = stage([0.; 3]);
    blood(
        &mut s,
        LiquidEmitterShape::Box {
            min: [-0.0015, -0.0015, 0.008],
            max: [0.0015, 0.0015, 0.016],
        },
    );
    // The capillary time of a 3 mm body of blood is about 20 ms: ten frames.
    // One step a frame is twenty times the capillary limit at this voxel and
    // leaves the bar a bar.
    let mut slimmest = f32::MAX;
    for frame in 0..36 {
        s.step_frame().unwrap();
        let ([x, _, z], _) = extent(&s);
        if frame == 0 {
            assert!(z / x > 2.2, "starts as a bar: {x} x {z}");
        }
        slimmest = slimmest.min(z / x);
    }
    assert!(slimmest < 1.35, "aspect never fell below {slimmest}");
}

/// A 1.2 mm drop under a 1.5 mm ball of glass, 100 ms of real gravity:
/// the height its centre ends at.
fn drop_under_a_tip(sticky: bool) -> (f32, f32) {
    let mut s = stage([0.0, 0.0, -9.81]);
    s.add_obstacle(Collider {
        id: "tip".into(),
        shape: ColliderShape::Sphere {
            center: [0.0, 0.0, 0.0205],
            radius: 0.0015,
        },
        keyframes: Vec::new(),
        pivot: None,
        linear_velocity: [0.; 3],
        angular_velocity: [0.; 3],
        friction_override: None,
        adhesion_override: None,
        sticky,
        enabled: true,
    })
    .unwrap();
    blood(
        &mut s,
        LiquidEmitterShape::Sphere {
            center: [0.0, 0.0, 0.0179],
            radius: 0.0012,
        },
    );
    s.step_frame().unwrap();
    let start = extent(&s).1;
    for _ in 0..47 {
        s.step_frame().unwrap();
    }
    (start, extent(&s).1)
}

#[test]
fn a_drop_hangs_from_a_wetted_tip_and_falls_from_a_dry_one() {
    let (start, wet) = drop_under_a_tip(true);
    let (_, dry) = drop_under_a_tip(false);
    eprintln!("start {start}, wetted tip {wet}, dry tip {dry}");
    // Free fall over 100 ms is 49 mm: the dry drop is on the floor.
    assert!(dry < 0.004, "a dry tip held the drop at {dry}");
    assert!(
        (wet - start).abs() < 0.0015,
        "the wetted tip let go: {start} -> {wet}"
    );
}
