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

#[test]
fn powder_returns_damaged_to_its_donor_material_in_either_order() {
    if !gpu() {
        return;
    }
    for source in [0, 1] {
        let mut config = scene();
        config.solver.materials = vec![SnowMaterial::packed(), SnowMaterial::packed()];
        config.solver.materials[source as usize] = SnowMaterial::powder();
        config.powder = Some(PowderConfig::default());
        let mut s = SnowSession::new(config).unwrap();
        let donor = SnowParticle {
            position: [0.0, 0.0, 0.35],
            velocity: [0.6, 0.0, -2.0],
            fill: 1.0,
            compaction: 0.0,
            damage: 1.0,
            overburden: 0.0,
            material: source,
            reserved: 0,
        };
        s.solver_mut().add(&[donor], false).unwrap();
        let initial = snow_mass(&s);
        let mut first = None;
        let mut spun = false;
        let mut returned = false;
        for _ in 0..24 {
            s.step().unwrap();
            let frame = s.frame().unwrap();
            let points = s.solver().read_particles().unwrap();
            let flying: f64 = frame.air.iter().map(|p| f64::from(p.mass)).sum();
            assert!((snow_mass(&s) + flying - initial).abs() < initial * 1e-5);
            assert!(points.iter().all(|p| p.material == source));
            if let Some(grain) = frame.air.first() {
                assert_eq!(grain.seed >> 24, source);
                assert_eq!(grain.kind, AirKind::Fragment as u32);
                assert_eq!(frame.air.len(), 1);
                assert!(points.is_empty());
                let prev = first.get_or_insert((grain.id, grain.rotation));
                spun |= prev.0 == grain.id && prev.1 != grain.rotation;
            } else if first.is_some() {
                assert_eq!(points.len(), 1);
                assert_eq!(points[0].damage, 1.0);
                assert_eq!(points[0].compaction, 0.0);
                returned = true;
                break;
            }
        }
        assert!(spun && returned, "expected a tumbling fragment and landing");
    }
}

#[test]
fn fine_returns_share_space_without_swapping_material_or_losing_fill() {
    if !gpu() {
        return;
    }
    let mut config = scene();
    config.solver.materials.push(SnowMaterial::packed());
    config.powder = Some(PowderConfig::default());
    let mut s = SnowSession::new(config).unwrap();
    let mut donors = Vec::new();
    for i in 0..96 {
        donors.push(SnowParticle {
            position: [0.0, 0.0, 0.27],
            velocity: [0.0, 0.0, -1.5],
            fill: 1.0 / 1023.0,
            material: i % 2,
            damage: 1.0,
            ..bytemuck::Zeroable::zeroed()
        });
    }
    s.solver_mut().add(&donors, false).unwrap();
    let initial = snow_mass(&s);
    let mut merged = false;
    let mut landed = false;
    for frame in 1..=24 {
        s.step().unwrap();
        let air = s.frame().unwrap().air;
        if frame == 1 {
            assert_eq!(air.len(), donors.len());
        }
        let mut units = [0; 2];
        for grain in &air {
            assert_eq!(grain.kind, AirKind::Powder as u32);
            units[(grain.seed >> 24) as usize] += 1;
        }
        let points = s.solver().read_particles().unwrap();
        for point in points {
            let count = (1023.0 * point.fill).round() as u32;
            merged |= count > 1;
            units[point.material as usize] += count;
        }
        assert_eq!(units, [48, 48]);
        let flying: f64 = air.iter().map(|a| f64::from(a.mass)).sum();
        assert!((snow_mass(&s) + flying - initial).abs() < initial * 1e-5);
        if air.is_empty() {
            landed = true;
            break;
        }
    }
    assert!(merged && landed);
}
