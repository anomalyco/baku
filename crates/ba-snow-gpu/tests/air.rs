//! Airborne snow: conservation, wind and landing.
use ba_fluid_gpu::collider::ColliderShape;
use ba_snow_gpu::*;

fn gpu() -> bool {
    ba_fluid_gpu::gpu_context::gpu_available()
}

fn ground() -> SnowCollider {
    SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
}

fn scene() -> SnowSceneConfig {
    SnowSceneConfig {
        solver: SnowConfig {
            cell: 0.025,
            min: [-1.0, -1.0, -0.1],
            max: [1.0, 1.0, 1.5],
            colliders: vec![ground()],
            materials: vec![SnowMaterial::powder()],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn snow_mass(s: &SnowSession) -> f64 {
    s.solver()
        .read_particles()
        .unwrap()
        .iter()
        .map(|p| f64::from(s.solver().particle_mass(p)))
        .sum()
}

#[test]
fn landing_flakes_build_the_requested_depth() {
    if !gpu() {
        return;
    }
    let mut config = scene();
    config.fall = Some(SnowfallConfig {
        flakes: 40_000,
        accumulation: 8.0,
        ..Default::default()
    });
    let mut s = SnowSession::new(config).unwrap();
    for _ in 0..48 {
        s.step().unwrap();
    }
    let depth = snow_mass(&s) / (130.0 * 4.0) * 1000.0;
    eprintln!("depth {depth:.2} mm of 16, stats {:?}", s.solver().stats());
    assert!((12.0..20.0).contains(&depth), "{depth}");
    let air = s.frame().unwrap().air;
    assert_eq!(air.len(), 40_000);
    assert!(
        air.iter()
            .all(|a| a.position.iter().all(|v| v.is_finite()) && a.position[2] > -0.1)
    );
}

#[test]
fn a_burst_snowball_keeps_its_mass() {
    if !gpu() {
        return;
    }
    let mut config = scene();
    config.powder = Some(PowderConfig::default());
    config.volumes = vec![Volume {
        shape: VolumeShape::Ball {
            center: [0.0, 0.0, 0.6],
            radius: 0.12,
        },
        velocity: [2.0, 0.0, -5.0],
        material: 0,
        at_rest: false,
    }];
    let mut s = SnowSession::new(config).unwrap();
    let before = snow_mass(&s);
    let mut most = 0;
    for f in 0..36 {
        let stats = s.step().unwrap();
        let air = s.frame().unwrap().air;
        most = most.max(air.len());
        let flying: f64 = air.iter().map(|a| f64::from(a.mass)).sum();
        let now = snow_mass(&s);
        if f % 5 == 0 {
            eprintln!(
                "f{f} grains {} flying {flying:.4} snow {now:.4} of {before:.4} vmax {:.2} active {}",
                air.len(),
                stats.max_speed,
                stats.active
            );
        }
        assert_eq!(stats.escaped, 0);
        assert!(
            ((now + flying) / before - 1.0).abs() < 0.05,
            "frame {f}: {} of {before}",
            now + flying
        );
    }
    assert!(most > 1000, "impact must raise powder, saw {most}");
}
