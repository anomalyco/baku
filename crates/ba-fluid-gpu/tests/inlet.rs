//! A jet leaves its origin in every sampled frame when the domain asks for a lip inlet,
//! and the air it moves through strips spray off it.
use ba_fluid_gpu::{
    AirShearConfig, DomainConfig, LiquidConfig, WhitewaterConfig,
    emitter::{LiquidEmitter, LiquidEmitterShape},
    session::FluidSession,
};

const SPEED: f32 = 6.0;
const FPS: f32 = 24.0;

fn column(lip: bool) -> Vec<(f32, f32, usize)> {
    let mut s = FluidSession::new();
    s.init_domain(DomainConfig {
        resolution: [96, 32, 32],
        domain_min: [0.0, -0.4, 0.0],
        domain_max: [2.4, 0.4, 0.8],
        fps: FPS,
        gravity: [0.; 3],
        liquid: LiquidConfig {
            max_particles: 400_000,
            lip_inlet: lip,
            ..LiquidConfig::default()
        },
        ..Default::default()
    })
    .unwrap();
    s.add_emitter(LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "hose".into(),
        shape: LiquidEmitterShape::Jet {
            origin: [0.3, 0.0, 0.4],
            direction: [1.0, 0.0, 0.0],
            radius: 0.1,
        },
        initial_velocity: [SPEED, 0.0, 0.0],
        particles_per_cell: 8,
        continuous: true,
        start_frame: 0,
        end_frame: None,
        jitter: 0.5,
        enabled: true,
    })
    .unwrap();
    (0..5)
        .map(|_| {
            s.step_frame().unwrap();
            let mesh = s.extract_mesh().unwrap();
            let x = mesh.positions.iter().map(|p| p[0]);
            let (lo, hi) = x.fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
            (lo - 0.3, hi - 0.3, s.read_particles().unwrap().len())
        })
        .collect()
}

#[test]
fn a_lip_inlet_keeps_the_column_at_the_nozzle_and_emits_the_same_flux() {
    let travel = SPEED / FPS;
    let dx = 0.025;
    let (plain, lip) = (column(false), column(true));
    eprintln!("frame-start seeding: {plain:?}\nlip inlet: {lip:?}");
    for (frame, (near, far, _)) in lip.iter().enumerate() {
        // The surface sits within a cell of the origin plane, and the head
        // of the column has travelled one plug per sampled frame.
        assert!(
            near.abs() < 1.5 * dx,
            "frame {frame}: column starts at {near}"
        );
        let head = travel * (frame + 1) as f32;
        assert!(
            (far - head).abs() < 3.0 * dx,
            "frame {frame}: head {far}, expected {head}"
        );
    }
    // Seeding at the start of a frame leaves a frame of travel of air at the nozzle.
    assert!(plain[3].0 > travel - 3.0 * dx, "{}", plain[3].0);
    // Same volume flux per frame: pi r² v dt, not a stub of two radii.
    let per_frame = (lip[4].2 - lip[3].2) as f32;
    let cell = dx * dx * dx / 8.0;
    let expected = std::f32::consts::PI * 0.1 * 0.1 * travel / cell;
    assert!(
        (per_frame / expected - 1.0).abs() < 0.05,
        "{per_frame} vs {expected}"
    );
}

/// Whitewater alive after two frames of a 20 m/s jet in still air, and how
/// many of the drops have left the column.
fn spray(shear: Option<AirShearConfig>) -> (usize, usize) {
    let mut s = FluidSession::new();
    s.init_domain(DomainConfig {
        resolution: [96, 32, 32],
        domain_min: [0.0, -0.4, 0.0],
        domain_max: [2.4, 0.4, 0.8],
        fps: FPS,
        gravity: [0.; 3],
        liquid: LiquidConfig {
            max_particles: 400_000,
            lip_inlet: true,
            whitewater: WhitewaterConfig {
                max_particles: 200_000,
                air_shear: shear,
                ..WhitewaterConfig::default()
            },
            ..LiquidConfig::default()
        },
        ..Default::default()
    })
    .unwrap();
    s.add_emitter(LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "hose".into(),
        shape: LiquidEmitterShape::Jet {
            origin: [0.3, 0.0, 0.4],
            direction: [1.0, 0.0, 0.0],
            radius: 0.1,
        },
        initial_velocity: [20.0, 0.0, 0.0],
        particles_per_cell: 8,
        continuous: true,
        start_frame: 0,
        end_frame: None,
        jitter: 0.5,
        enabled: true,
    })
    .unwrap();
    s.step_frame().unwrap();
    s.step_frame().unwrap();
    let drops = s.read_whitewater().unwrap();
    let outside = drops
        .iter()
        .filter(|p| (p.pos_life[1].powi(2) + (p.pos_life[2] - 0.4).powi(2)).sqrt() > 0.125)
        .count();
    (drops.len(), outside)
}

#[test]
fn the_air_strips_spray_off_a_free_jet() {
    // A straight column has no crest and feels no impact: only its head sheds.
    let (calm, _) = spray(None);
    let (stripped, outside) = spray(Some(AirShearConfig::default()));
    // Below the onset Weber number the air does nothing.
    let (early, _) = spray(Some(AirShearConfig {
        weber: 4000.0,
        ..AirShearConfig::default()
    }));
    eprintln!(
        "calm {calm}, stripped {stripped} ({outside} outside the column), high onset {early}"
    );
    assert!(
        stripped > 500 && stripped > 10 * calm.max(1),
        "{stripped} vs {calm}"
    );
    // The drops leave along the outward normal: a frame or two after the
    // first are born, a good share is already in the air round the column.
    assert!(outside * 5 > stripped, "{outside} of {stripped}");
    assert_eq!(early, calm);
}
