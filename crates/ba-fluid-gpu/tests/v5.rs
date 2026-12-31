//! Integrated V5 observables. No synthetic CPU implementation of the kernels.
use ba_fluid_gpu::{
    DomainConfig, LiquidPreset, LiquidRecipe, PhaseConfig,
    emitter::{LiquidEmitter, LiquidEmitterShape as Shape},
    sequence::{Layer, Output, Sequence},
    session::FluidSession,
};
use serde_json::json;
use std::time::Instant;

fn domain(dx: f32) -> DomainConfig {
    let mut d = DomainConfig {
        resolution: [32, 24, 32],
        domain_min: [0.; 3],
        domain_max: [32. * dx, 24. * dx, 32. * dx],
        fps: 120.,
        ..Default::default()
    };
    LiquidRecipe::from_preset(LiquidPreset::Water).apply(&mut d);
    d.liquid.max_particles = 150000;
    d.liquid.enable_morton_sort = false;
    d.liquid.whitewater.enabled = false;
    d.meshing.max_vertices = 250000;
    d.meshing.max_triangles = 500000;
    d
}
fn block(id: &str, min: [f32; 3], max: [f32; 3], phase: Option<PhaseConfig>) -> LiquidEmitter {
    LiquidEmitter {
        keyframes: Vec::new(),
        phase,
        id: id.into(),
        shape: Shape::Box { min, max },
        initial_velocity: [0.; 3],
        continuous: false,
        particles_per_cell: 3,
        start_frame: 0,
        end_frame: None,
        jitter: 0.5,
        enabled: true,
    }
}

#[test]
fn phase_inherits_domain_or_explicit_preset() {
    let mut d = domain(0.01);
    d.liquid.mixing_rate = 0.82;
    let phase: PhaseConfig =
        serde_json::from_value(json!({"preset":"honey","viscosity":1.2,"color":[0.88,0.38,0.04]}))
            .unwrap();
    let r = phase.resolve(&d).unwrap();
    let honey = LiquidRecipe::from_preset(LiquidPreset::Honey);
    assert_eq!(r.physics.rest_density, honey.physics.rest_density);
    assert_eq!(r.optics.ior, honey.optics.ior);
    assert_eq!(r.physics.viscosity, 1.2);
    assert_eq!(r.physics.mixing_rate, 0.82);
    assert_eq!(r.optics.base_color, [0.88, 0.38, 0.04, 1.]);
    let phase = PhaseConfig {
        roughness: Some(0.22),
        ..Default::default()
    };
    let r = phase.resolve(&d).unwrap();
    assert_eq!(r.physics, d.liquid);
    assert_eq!(r.optics.roughness, 0.22);
}

#[test]
fn unequal_density_exchange_stratifies_and_keeps_dye() {
    let mut d = domain(0.01);
    d.liquid.mixing_rate = 3.;
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    let heavy = PhaseConfig {
        rest_density: Some(5000.),
        color: Some([0.9, 0.01, 0.02]),
        ..Default::default()
    };
    s.add_emitter(block("light", [0.003; 3], [0.16, 0.237, 0.17], None))
        .unwrap();
    s.add_emitter(block(
        "heavy",
        [0.16, 0.003, 0.003],
        [0.317, 0.237, 0.17],
        Some(heavy),
    ))
    .unwrap();
    let mut reference = None;
    let (mut worst, mut mixed, mut dz, mut solve, mut mesh) = (0_f64, 0, 0., 0., 0.);
    let frames = 40;
    for i in 0..frames {
        let stats = s.step_frame().unwrap().liquid.unwrap();
        assert_eq!(stats.primary_speed_clamps, 0);
        let start = Instant::now();
        let m = s.extract_mesh().unwrap();
        assert!(!m.vertex_overflow && !m.triangle_overflow);
        let attrs = s.surface_attributes(&m).unwrap();
        let green = &attrs.iter().find(|v| v.0 == "mix_color_g").unwrap().1;
        assert!(green.iter().any(|&v| v > 0.99) && green.iter().any(|&v| v < 0.03));
        if i > 0 {
            solve += stats.step_ms;
            mesh += start.elapsed().as_secs_f64() * 1000.;
        }
        let ps = s.read_particles().unwrap();
        let mut sums = [0_f64; 3];
        let mut z = [0.; 2];
        for p in &ps {
            let fractions = p.phase_fractions();
            for j in 0..2 {
                let volume = f64::from(fractions[j] * p.vel_vol[3]);
                sums[j] += volume;
                z[j] += volume * f64::from(p.pos_mass[2]);
            }
            sums[2] += f64::from(p.pos_mass[3]);
            assert!(p.vel_vol.iter().all(|v| v.is_finite()));
        }
        let initial = reference.get_or_insert(sums);
        for j in 0..3 {
            worst = worst.max((sums[j] / initial[j] - 1.).abs());
        }
        mixed = ps
            .iter()
            .filter(|p| (0.03..0.97).contains(&p.phase_fractions()[1]))
            .count();
        dz = z[0] / sums[0] - z[1] / sums[1];
    }
    eprintln!(
        "V5 5:1 solve={:.3}ms mesh+attributes={:.3}ms live={} bytes worst={:.6}% mixed={mixed} dz={dz:.5}m",
        solve / f64::from(frames - 1),
        mesh / f64::from(frames - 1),
        s.liquid_live_bytes(),
        worst * 100.
    );
    assert!(worst < 0.002 && mixed > 300 && dz > 0.02);
}

#[test]
fn thousandfold_viscosity_damps_counterflow() {
    let mut d = domain(0.001);
    d.gravity = [0.; 3];
    d.liquid.pressure_iters = 0;
    d.liquid.surface_tension = 0.;
    d.liquid.flip_ratio = 0.;
    d.liquid.viscosity_iters = 14;
    d.fps = 500.;
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    for j in 0..2 {
        let phase = (j == 1).then_some(PhaseConfig {
            viscosity: Some(1.5),
            ..Default::default()
        });
        let x = 0.002 + 0.016 * j as f32;
        for k in 0..2 {
            let y = 0.008 + 0.004 * k as f32;
            let mut e = block(
                &format!("pair{j}{k}"),
                [x, y, 0.003],
                [x + 0.011, y + 0.004, 0.029],
                phase.clone(),
            );
            e.initial_velocity[2] = if k == 0 { 0.08 } else { -0.08 };
            s.add_emitter(e).unwrap();
        }
    }
    for _ in 0..12 {
        let stats = s.step_frame().unwrap().liquid.unwrap();
        assert_eq!(stats.primary_speed_clamps, 0);
    }
    let mut shear = [0.; 2];
    for p in s.read_particles().unwrap() {
        assert!(p.vel_vol.iter().all(|v| v.is_finite()));
        let j = usize::from(p.phase_fractions()[1] > 0.5);
        shear[j] += p.vel_vol[2].abs();
    }
    let ratio = shear[0] / shear[1];
    eprintln!("1500:1 viscosity, water/viscous residual speed {ratio:.2}x");
    assert!(ratio > 10. && ratio.is_finite());
}

#[test]
fn calm_then_impact_records_and_replays_foam() {
    let mut d = domain(0.01);
    d.liquid.whitewater.enabled = true;
    d.liquid.whitewater.max_particles = 30000;
    d.liquid.foam.edge_affinity = 3.;
    d.liquid.foam.dissolve_rate_s = 4.;
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    s.add_emitter(block("pool", [0.001; 3], [0.319, 0.239, 0.078], None))
        .unwrap();
    let mut jet = block("breaker", [0.05, 0.045, 0.16], [0.12, 0.145, 0.26], None);
    jet.start_frame = 6;
    jet.initial_velocity = [-1.5, -0.8, -3.4];
    s.add_emitter(jet).unwrap();
    for _ in 0..6 {
        s.step_frame().unwrap();
    }
    assert!(s.read_whitewater().unwrap().is_empty());
    let mut kinds = [0; 3];
    let mut edge = 0;
    let mut risen = 0;
    let mut bubbles = std::collections::HashMap::new();
    let mut film = std::collections::HashSet::new();
    for _ in 0..26 {
        s.step_frame().unwrap();
        for w in s.read_whitewater().unwrap() {
            let kind = w.vel_kind[3] as usize;
            kinds[kind] += 1;
            let key = (w.meta[3] as u32, w.meta[2].to_bits());
            if kind == 2 {
                bubbles.entry(key).or_insert(w.pos_life[2]);
            }
            // Follow newly emitted, non-edge films across kind changes.
            // Their lifetime is the inverse of 4/s, rather than the
            // 1.5-second master cap on ballistic spray.
            if kind == 1 && (w.meta[1] - 0.25).abs() < 1e-6 {
                film.insert(key);
            }
            if kind == 1 {
                edge += usize::from(w.pos_life[0] < 0.025 || w.pos_life[1] < 0.025);
                if bubbles.remove(&key).is_some_and(|z| w.pos_life[2] > z) {
                    risen += 1;
                }
            }
        }
    }
    eprintln!("impact spray/foam/bubble observations={kinds:?} edge={edge} risen={risen}");
    assert!(kinds.iter().all(|n| *n > 0) && edge > 100 && risen > 0);
    let dir = tempfile::tempdir().unwrap();
    let mut seq = Sequence::new(
        &s,
        1,
        1,
        Output {
            layers: Some(vec![Layer::Liquid]),
            ..Default::default()
        },
    )
    .unwrap();
    let live = seq
        .capture(&mut s, Layer::Liquid, 1, Some(dir.path()))
        .unwrap()
        .unwrap();
    seq.seal(dir.path()).unwrap();
    let replay = Sequence::open(dir.path()).unwrap();
    let seek = replay.load(dir.path(), Layer::Liquid, 1).unwrap();
    assert_eq!(live.scalars, seek.scalars);
    for (name, values) in &live.scalars {
        assert!(
            values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v > 0.01),
            "{name}"
        );
    }
    assert!(!film.is_empty());
    for _ in 0..31 {
        s.step_frame().unwrap();
    }
    assert!(
        s.read_whitewater()
            .unwrap()
            .iter()
            .all(|w| !film.contains(&(w.meta[3] as u32, w.meta[2].to_bits())))
    );
    std::fs::write(dir.path().join("frame_0001.scalars"), [0; 20]).unwrap();
    assert!(replay.verify(dir.path(), None).is_err());
}

#[test]
fn hydrostatic_two_layers() {
    let mut d = domain(0.01);
    d.resolution = [16, 16, 40];
    d.domain_max = [0.16, 0.16, 0.4];
    d.liquid.surface_tension = 0.;
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    for i in 0..2 {
        let z = i as f32 * 0.16;
        let phase = (i == 0).then_some(PhaseConfig {
            rest_density: Some(5000.),
            ..Default::default()
        });
        let mut e = block(
            &format!("layer{i}"),
            [0., 0., z],
            [0.16, 0.16, z + 0.16],
            phase,
        );
        e.particles_per_cell = 1;
        e.jitter = 0.;
        s.add_emitter(e).unwrap();
    }
    let mut high = 0_f32;
    for _ in 0..120 {
        s.step_frame().unwrap();
        let p = s.read_particles().unwrap();
        let speed = p
            .iter()
            .map(|m| m.vel_vol[..3].iter().map(|v| v * v).sum::<f32>().sqrt())
            .fold(0_f32, f32::max);
        high = high.max(speed);
    }
    eprintln!("120-frame hydrostatic peak={high:e} m/s");
    assert!(high < 1e-5);
}

#[test]
fn symmetric_shear_mirrors_the_phase_interface() {
    let mut results = vec![];
    for mirror in [false, true] {
        let mut d = domain(0.004);
        d.gravity = [0.; 3];
        d.liquid.pressure_iters = 0;
        d.liquid.surface_tension = 0.;
        d.liquid.viscosity_iters = 18;
        d.liquid.flip_ratio = 0.;
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        for i in 0..2 {
            let x = if (i == 1) ^ mirror { 0.064 } else { 0.032 };
            let mut e = block(
                &format!("layer{i}"),
                [x, 0.032, 0.048],
                [x + 0.032, 0.064, 0.08],
                (i == 1).then_some(PhaseConfig {
                    viscosity: Some(1.2),
                    ..Default::default()
                }),
            );
            e.particles_per_cell = 1;
            e.jitter = 0.;
            e.initial_velocity[1] = if i == 0 { 0.08 } else { -0.08 };
            s.add_emitter(e).unwrap();
        }
        s.step_frame().unwrap();
        let mut mean = [0_f64; 2];
        for p in s.read_particles().unwrap() {
            mean[usize::from(p.phase_fractions()[1] > 0.5)] += f64::from(p.vel_vol[1]) / 512.;
        }
        eprintln!("Mirror {mirror}: {mean:?}");
        assert!((mean[0] + mean[1]).abs() < 5e-6);
        results.push(mean);
    }
    for (left, right) in results[0].iter().zip(results[1]) {
        assert!((left - right).abs() < 1e-4);
    }
}

#[test]
fn exact_integer_dye_budget_120_frames() {
    let mut d = domain(0.01);
    d.liquid.mixing_rate = 8.;
    d.liquid.enable_morton_sort = true;
    d.gravity = [0.; 3];
    d.liquid.surface_tension = 0.;
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    for i in 0..4 {
        let x = 0.04 + i as f32 * 0.06;
        let phase = (i != 0).then_some(PhaseConfig {
            rest_density: Some(1000. + i as f32 * 750.),
            color: Some([0.25 * i as f32, 0.3, 0.34]),
            ..Default::default()
        });
        let mut e = block(
            &format!("stripe{i}"),
            [x, 0.05, 0.05],
            [x + 0.06, 0.18, 0.18],
            phase,
        );
        e.initial_velocity = [0., 0.04 * (i as f32 - 1.5), 0.];
        e.particles_per_cell = 2;
        s.add_emitter(e).unwrap();
    }
    let mut reference = None;
    let mut blended = false;
    for _ in 0..120 {
        s.step_frame().unwrap();
        let mut dye = [0_u64; 4];
        let mut mass = 0.;
        let ps = s.read_particles().unwrap();
        for p in &ps {
            assert_eq!(p.vel_vol[3], ps[0].vel_vol[3]);
            let x = p.phase_fractions();
            assert!(x.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!((x.iter().sum::<f32>() - 1.).abs() < 3e-7);
            let units = x.map(|v| (v * 1023.).round() as u64);
            assert_eq!(units.iter().sum::<u64>(), 1023);
            blended |= units.iter().filter(|v| **v > 0).count() > 1;
            for (total, v) in dye.iter_mut().zip(units) {
                *total += v;
            }
            mass += f64::from(p.pos_mass[3]);
        }
        let (first, initial_mass) = *reference.get_or_insert((dye, mass));
        assert_eq!(first, dye);
        assert!((mass / initial_mass - 1.).abs() < 2e-7);
    }
    assert!(blended);
}

#[test]
fn disabled_secondary_has_no_track_fields_or_resident_pool() {
    let mut sizes = vec![];
    for foam_switch in [false, true] {
        let mut d = domain(0.01);
        d.liquid.foam.enabled = foam_switch;
        d.liquid.whitewater.enabled = !foam_switch;
        d.liquid.whitewater.max_particles = if foam_switch { 128 } else { 400000 };
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        let mut e = block("impact", [0.02; 3], [0.12; 3], None);
        e.initial_velocity = [-2., -1., -3.];
        s.add_emitter(e).unwrap();
        let mut seq = Sequence::new(&s, 1, 1, Output::default()).unwrap();
        assert!(!seq.layers.contains_key(&Layer::Spray));
        assert!(seq.foam.is_none());
        let unmeshed = Sequence::new(
            &s,
            1,
            1,
            Output {
                no_mesh: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!unmeshed.embedded_spray());
        assert!(
            !seq.attributes(Layer::Liquid)
                .iter()
                .any(|a| a.contains("foam"))
        );
        assert_eq!(s.step_frame().unwrap().liquid.unwrap().whitewater_count, 0);
        assert!(s.read_whitewater().unwrap().is_empty());
        let dir = tempfile::tempdir().unwrap();
        let frame = seq
            .capture(&mut s, Layer::Liquid, 1, Some(dir.path()))
            .unwrap()
            .unwrap();
        assert!(frame.scalars.is_empty() && !frame.mesh.is_empty());
        assert!(!dir.path().join("frame_0001.scalars").exists());
        seq.seal(dir.path()).unwrap();
        Sequence::open(dir.path())
            .unwrap()
            .verify(dir.path(), None)
            .unwrap();
        sizes.push(s.liquid_live_bytes());
    }
    assert_eq!(sizes[0], sizes[1]);
}

#[test]
fn capillary_drift_moves_live_films_without_resizing_the_pool() {
    let run = |clumping| {
        let mut d = domain(0.01);
        d.liquid.whitewater.enabled = true;
        d.liquid.whitewater.max_particles = 30_000;
        d.liquid.whitewater.radius_max_m = 0.0018;
        d.liquid.foam.bubble_radius_mm = 1.8;
        d.liquid.foam.clumping = clumping;
        d.liquid.foam.trapped_air_rate = 60.;
        let mut session = FluidSession::new();
        session.init_domain(d).unwrap();
        session
            .add_emitter(block("pool", [0.001; 3], [0.319, 0.239, 0.078], None))
            .unwrap();
        let mut jet = block("breaker", [0.05, 0.045, 0.16], [0.12, 0.145, 0.26], None);
        jet.initial_velocity = [-1.5, -0.8, -3.4];
        session.add_emitter(jet).unwrap();
        for _ in 0..16 {
            session.step_frame().unwrap();
        }
        let mut films = std::collections::HashMap::new();
        for p in session.read_whitewater().unwrap() {
            if p.vel_kind[3] != 1. {
                continue;
            }
            assert!((0.000149..=0.001801).contains(&p.meta[0]));
            assert!(p.pos_life.iter().all(|v| v.is_finite()));
            films.insert((p.meta[3] as u32, p.meta[2].to_bits()), p);
        }
        (films, session.liquid_live_bytes())
    };
    let (free, bytes) = run(0.);
    let (raft, clustered_bytes) = run(1.);
    assert_eq!(bytes, clustered_bytes);
    // Compare surviving identities rather than array offsets after compaction.
    let displaced = raft
        .iter()
        .filter(|(id, p)| {
            free.get(id)
                .is_some_and(|q| (0..3).any(|a| (p.pos_life[a] - q.pos_life[a]).abs() > 1e-5))
        })
        .count();
    assert!(displaced > 100, "only {displaced} films shifted by >10 µm");
    assert!(raft.values().any(|p| p.meta[0] > 0.0015));
    assert!(raft.values().any(|p| p.meta[0] < 0.0002));
}

/// Four sub-voxel walls deliberately fall between SDF samples. Include
/// the rendered support and reconstruction halo in the witness, not
/// just the centres. Track optical changes in the moving particle frame.
#[test]
fn swept_glass_and_carried_optics() {
    use std::collections::HashMap;
    let mut d = domain(0.01);
    d.liquid.narrow_band = Some(true);
    d.liquid.surface_particles_per_cell = 4;
    d.liquid.whitewater.enabled = true;
    d.liquid.whitewater.max_particles = 24000;
    d.liquid.whitewater.lifetime_s = 0.19;
    d.liquid.whitewater.radius_max_m = 0.002;
    d.liquid.foam.nucleation_rate = 24.;
    d.liquid.foam.bubble_radius_mm = 2.;
    d.liquid.foam.trapped_air_rate = 64.;
    let pitch = d.liquid.foam.voxel_pitch(0.01);
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    let mut e = block("impact", [0.076, 0.068, 0.005], [0.16, 0.16, 0.125], None);
    e.initial_velocity = [3.9, 0.55, 0.];
    s.add_emitter(e).unwrap();
    for axis in 0..2 {
        for side in [-1., 1.] {
            let mut center = [0.16, 0.12, 0.16];
            let mut half = [0.16, 0.12, 0.16];
            center[axis] += side * 0.09;
            half[axis] = 0.0002;
            s.add_obstacle(serde_json::from_value(json!({
                "id":format!("wall{axis}{side}"),"shape":{"Box":{"center":center,"half_extents":half}},
                "sticky":true,"linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"enabled":true
            })).unwrap()).unwrap();
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let mut seq = Sequence::new(
        &s,
        1,
        36,
        Output {
            layers: Some(vec![Layer::Spray]),
            ..Default::default()
        },
    )
    .unwrap();
    let mut counts = [0usize; 4];
    let mut archived = HashMap::new();
    let mut active_fog = 0;
    let mut prev = HashMap::new();
    let mut raw = 0_f64;
    let mut filtered = 0_f64;
    let gap = |x: f32, y: f32| 0.0898 - (x - 0.16).abs().max((y - 0.12).abs());
    for f in 1..=36 {
        s.step_frame().unwrap();
        for p in s.read_particles().unwrap() {
            if p.c2_flags[3].to_bits() & 1 == 0 {
                continue;
            }
            assert!(
                gap(p.pos_mass[0], p.pos_mass[1]) >= 0.00149,
                "liquid F{f} {:?}",
                p.pos_mass
            );
            counts[0] += 1;
        }
        let drops = s.read_whitewater().unwrap();
        let view = seq
            .capture(&mut s, Layer::Spray, f, Some(dir.path()))
            .unwrap()
            .unwrap();
        let column = |key| &view.scalars.iter().find(|c| c.0 == key).unwrap().1;
        let stride = ba_fluid_gpu::sequence::Surface::DROPLET_VERTICES;
        let film = column("film_radius");
        let fog = column("fog_radius");
        assert_eq!(film.len(), drops.len() * stride);
        assert_eq!(fog.len(), drops.len() * stride);
        active_fog += fog.iter().step_by(stride).filter(|v| **v > 0.).count();
        if [3, 29, 36].contains(&f) {
            archived.insert(f, view.scalars.clone());
        }
        let mut next = HashMap::new();
        for (i, p) in drops.iter().enumerate() {
            let vi = i * stride;
            let clear = gap(p.pos_life[0], p.pos_life[1]);
            let r = p.meta[0];
            assert!(
                clear >= r && clear >= film[vi] && (fog[vi] == 0. || clear >= fog[vi] + 3. * pitch),
                "drop F{f} {p:?}"
            );
            counts[1 + p.vel_kind[3] as usize] += 1;
            let key = (p.meta[3] as u32, p.meta[2].to_bits());
            let (a, b) = prev.remove(&key).unwrap_or_default();
            raw += f64::from(r - a).powi(2);
            filtered += f64::from(film[vi] - b).powi(2);
            assert!(next.insert(key, (r, film[vi])).is_none());
        }
        for (a, b) in prev.into_values() {
            raw += f64::from(a).powi(2);
            filtered += f64::from(b).powi(2);
        }
        prev = next;
    }
    assert!(counts[0] > 10000 && counts[2] > 100 && counts[3] > 100);
    eprintln!(
        "glass 0/{} [liquid,spray,film,bubble]={counts:?}, radius first-difference energy {raw:.8} -> {filtered:.8} ({:.2}%)",
        counts.iter().sum::<usize>(),
        100. * (filtered / raw - 1.)
    );
    assert!(active_fog > 100, "no resolved fog: {active_fog}");
    assert!(filtered < raw * 0.65);
    seq.seal(dir.path()).unwrap();
    let replay = Sequence::open(dir.path()).unwrap();
    replay.verify(dir.path(), None).unwrap();
    for f in [36, 3, 29] {
        let drops = replay.load(dir.path(), Layer::Spray, f).unwrap();
        // Sparse young films can have zero volumetric support. A seek
        // must preserve even those samples, including slot and envelope.
        assert_eq!(drops.scalars, archived[&f]);
    }
    std::fs::write(dir.path().join("spray_0029.scalars"), [0; 20]).unwrap();
    assert!(replay.load(dir.path(), Layer::Spray, 29).is_err());
}

/// The collision proxy is finite: a jet above the lip must be able to
/// cross to the dry side and fall below the rim under gravity.
#[test]
fn open_lip_allows_overflow() {
    let mut d = domain(0.01);
    d.liquid.narrow_band = Some(true);
    d.liquid.whitewater.enabled = true;
    d.liquid.whitewater.max_particles = 8192;
    d.liquid.foam.nucleation_rate = 25.;
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    s.add_obstacle(serde_json::from_value(json!({
        "id":"lip","shape":{"Box":{"center":[0.16,0.12,0.06],"half_extents":[0.0002,0.12,0.06]}},
        "linear_velocity":[0,0,0],"angular_velocity":[0,0,0],"sticky":true,"enabled":true
    })).unwrap()).unwrap();
    let mut e = block("pour", [0.078, 0.06, 0.149], [0.148, 0.18, 0.194], None);
    e.initial_velocity = [0.82, 0., 0.];
    s.add_emitter(e).unwrap();
    let mut above = 0;
    let mut beyond = 0;
    let mut foam = 0;
    for _ in 0..28 {
        s.step_frame().unwrap();
        for p in s.read_particles().unwrap() {
            if p.c2_flags[3].to_bits() & 1 == 0 {
                continue;
            }
            let [x, _, z, _] = p.pos_mass;
            above += usize::from(x > 0.16 && z > 0.12);
            beyond += usize::from(x > 0.163 && z < 0.115);
        }
        for p in s.read_whitewater().unwrap() {
            foam +=
                usize::from(p.pos_life[0] > 0.163 && p.pos_life[2] < 0.115 && p.vel_kind[3] == 1.);
        }
    }
    eprintln!("Over lip: {above} above, {beyond} below on outer side, {foam} floating films");
    assert!(above > 100 && beyond > 100 && foam > 0);
}

/// In a narrow band it is incorrect to sum unweighted fractions:
/// surface markers split and the pure water core may retire to the grid.
#[test]
fn three_liquids_conserve_integer_dye_in_the_band() {
    let mut d = domain(0.01);
    d.liquid.narrow_band = Some(true);
    d.liquid.surface_particles_per_cell = 4;
    d.liquid.mixing_rate = 2.;
    d.liquid.whitewater.enabled = true;
    d.liquid.whitewater.max_particles = 8192;
    d.liquid.foam.nucleation_rate = 3.;
    let voxel = d.voxel_size().powi(3);
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    for (j, phase) in [
        None,
        Some(json!({"preset":"blood","viscosity":0.04})),
        Some(json!({"preset":"honey","viscosity":1.5,"shear_thinning_index":1,"yield_stress":0})),
    ]
    .into_iter()
    .enumerate()
    {
        let x = 0.01 + 0.1 * j as f32;
        let mut e = block(
            &format!("stripe{j}"),
            [x, 0.015, 0.005],
            [x + 0.1, 0.225, 0.15],
            phase.map(|v| serde_json::from_value(v).unwrap()),
        );
        e.initial_velocity = [0., if j == 1 { -0.4 } else { 0.4 }, 0.];
        e.particles_per_cell = 2;
        s.add_emitter(e).unwrap();
    }
    let mut initial = None;
    let mut mixed = 0;
    let mut spray = 0;
    for frame in 1..=120 {
        let step = s.step_frame().unwrap().liquid.unwrap();
        spray += step.whitewater_count;
        let mut dye = [0_u64; 2];
        for p in s.read_particles().unwrap() {
            let units = (p.vel_vol[3] / voxel * 196608.).round() as u64;
            let populations = p.phase_fractions().map(|x| (1023. * x).round() as u64);
            mixed += usize::from(populations.iter().filter(|v| **v != 0).count() > 1);
            for (n, q) in dye.iter_mut().zip(&populations[1..3]) {
                *n += q * units;
            }
        }
        let reference = *initial.get_or_insert(dye);
        assert_eq!(reference, dye, "F{frame}");
    }
    eprintln!(
        "water/crimson/honey: {initial:?} lots, {mixed} blended and {spray} secondary observations"
    );
    assert!(initial.unwrap().iter().all(|n| *n > 0) && mixed > 0 && spray > 0);
}

/// Exercise an odd-sized MAC grid (the last Morton brick is partial)
/// and a non-workgroup-aligned pool through ordinary capture and seek.
#[test]
fn packed_films_and_scattering_follow_their_phases() {
    let mut d = domain(0.002);
    d.resolution = [33, 25, 31];
    d.domain_max = [0.066, 0.05, 0.062];
    LiquidRecipe::resolve(
        None,
        json!({
            "preset":"water","rest_density":1005.,"viscosity":0.0018,"roughness":0.03,
            "base_color":[0.06,0.018,0.005,1.],"mixing_rate":2.0,
            "max_particles":130000, "narrow_band":true,"surface_particles_per_cell":4,
            "whitewater":{"enabled":true,"max_particles":12345,"radius_max_m":0.00045},
            "foam":{"nucleation_rate":22.,"bubble_radius_mm":0.45}
        }),
    )
    .unwrap()
    .apply(&mut d);
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    let milk: PhaseConfig = serde_json::from_value(json!({
        "preset":"milk","rest_density":930.,"viscosity":0.025,
        "color":[0.97,0.94,0.88],"roughness":0.14,"subsurface":0.36
    }))
    .unwrap();
    for (name, lo, hi, phase) in [
        ("coffee", 0.002, 0.033, None),
        ("milk", 0.033, 0.064, Some(milk)),
    ] {
        s.add_emitter(block(name, [lo, 0.002, 0.002], [hi, 0.048, 0.026], phase))
            .unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    let mut seq = Sequence::new(&s, 1, 1, Output::default()).unwrap();
    let mut persistent = 0;
    let mut last = std::collections::HashSet::new();
    let mut min_radius = f32::MAX;
    let mut max_radius = 0_f32;
    for _ in 0..14 {
        let count = s.step_frame().unwrap().liquid.unwrap().whitewater_count;
        let drops = s.read_whitewater().unwrap();
        assert_eq!(count as usize, drops.len());
        let mut keys = std::collections::HashSet::new();
        for p in drops {
            let key = (p.meta[3] as usize, p.meta[2].to_bits());
            assert!(key.0 < 12345 && keys.insert(key));
            persistent += usize::from(last.contains(&key));
            if p.vel_kind[3] != 0. {
                min_radius = min_radius.min(p.meta[0]);
                max_radius = max_radius.max(p.meta[0]);
            }
        }
        last = keys;
    }
    assert!(persistent > 1000);
    assert!((0.0000798..0.00009).contains(&min_radius));
    assert!((0.0004..=0.0004502).contains(&max_radius));
    let live = seq
        .capture(&mut s, Layer::Liquid, 1, Some(dir.path()))
        .unwrap()
        .unwrap();
    seq.capture(&mut s, Layer::Spray, 1, Some(dir.path()))
        .unwrap();
    seq.seal(dir.path()).unwrap();
    let seq = Sequence::open(dir.path()).unwrap();
    let surface = seq.load(dir.path(), Layer::Liquid, 1).unwrap();
    assert_eq!(live.scalars, surface.scalars);
    let field = |key| &surface.scalars.iter().find(|c| c.0 == key).unwrap().1;
    let sss = field("mix_subsurface");
    let red = field("mix_color_r");
    let blue = field("mix_color_b");
    assert!(sss.iter().any(|&v| v < 0.001) && sss.iter().any(|&v| v > 0.359));
    // The front must contain a warm intermediate, not additive grey.
    assert!(
        sss.iter()
            .enumerate()
            .any(|(i, &v)| (0.12..0.24).contains(&v)
                && red[i] > 2. * blue[i]
                && red[i] > 0.13
                && red[i] < 0.5)
    );
    eprintln!(
        "packed microbubble spectrum {:.4}..{:.4} mm, {persistent} continuous samples",
        min_radius * 1000.,
        max_radius * 1000.
    );
}

/// More vacancies than primary markers: a fixed group-to-slot mapping
/// would strand the last third of this pool even while rejecting births.
#[test]
#[ignore = "hardware capacity test: one million live records, not allocated slots"]
fn million_active_secondaries() {
    let mut d = DomainConfig {
        resolution: [160, 96, 48],
        domain_min: [-0.4, -0.24, 0.],
        domain_max: [0.4, 0.24, 0.24],
        fps: 120.,
        ..Default::default()
    };
    LiquidRecipe::resolve(None,json!({
        "preset":"water", "narrow_band":true, "max_particles":1_700_000,
        "surface_particles_per_cell":6,"viscosity_iters":2,"flip_ratio":0.55,
        "whitewater":{"enabled":true,"max_particles":1_000_000,"radius_max_m":0.0018,"velocity_threshold":2.1},
        "foam":{"enabled":true,"trapped_air_rate":380.,"nucleation_rate":750.,
          "bubble_radius_mm":0.45,"clumping":0.84,"crest_threshold":0.38,
          "edge_affinity":1.6,"edge_shear_threshold":0.52,"dissolve_rate_s":1.7}
    })).unwrap().apply(&mut d);
    let mut s = FluidSession::new();
    s.init_domain(d).unwrap();
    let mut pool = block("source0", [-0.39, -0.23, 0.003], [0.39, 0.23, 0.053], None);
    pool.jitter = 0.72;
    s.add_emitter(pool).unwrap();
    for _ in 0..45 {
        if s.step_frame().unwrap().liquid.unwrap().whitewater_count == 1_000_000 {
            let drops = s.read_whitewater().unwrap();
            assert_eq!(drops.len(), 1_000_000);
            for (slot, p) in drops.iter().enumerate() {
                assert_eq!(p.meta[3] as usize, slot);
                assert!(p.pos_life[3] > 0. && p.vel_kind.iter().all(|x| x.is_finite()));
            }
            return;
        }
    }
    panic!("one-million pool never filled");
}
