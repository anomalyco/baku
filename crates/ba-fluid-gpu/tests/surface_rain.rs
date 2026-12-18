//! Real-device receiver regressions. All lengths are metres except the cap
//! construction and the conserved (body + trail) volume, measured in mm³.
use ba_fluid_gpu::{
    gpu_context::GpuContext,
    precipitation::{
        Bead, Canopy, DropletMesher, PrecipitationField, RAIN_MANIFEST, RainConfig, RainSequence,
        SurfaceChart, SurfaceDrops, SurfaceSolver,
    },
    sequence::Surface,
};
use glam::Vec3;
use serde_json::json;
use std::{f32::consts::PI, fs};
use wgpu::util::DeviceExt;

fn pane(count: u32) -> SurfaceDrops {
    SurfaceDrops {
        origin: [0.; 3],
        width_m: 1.,
        height_m: 1.,
        count,
        sliding: 0,
        angle_deg: 60.,
        receding_deg: 20.,
        advancing_deg: 85.,
        mist: 0.,
        ..Default::default()
    }
}

fn cap(u: f32, v: f32, a: f32, h: f32) -> Bead {
    let volume = PI * h * (3. * a * a + h * h) / 6.;
    Bead {
        body: [u, v, volume, a * 0.001],
        trail: [u, v, 0., 0.],
        history: [u, v, 0., 0.],
        ..Default::default()
    }
}

fn volume(beads: &[Bead]) -> f64 {
    beads
        .iter()
        .map(|b| f64::from(b.body[2]) + f64::from(b.trail[2]))
        .sum()
}

#[test]
fn coalescence_retains_both_wakes_and_accepts_both_flight_slots() {
    let ctx = GpuContext::acquire().unwrap();
    let mut solver = SurfaceSolver::new(ctx.clone(), &pane(2), 11).unwrap();
    let mut pair = [cap(0.5, 0.5, 1., 0.58), cap(0.5005, 0.5, 0.8, 0.46)];
    for b in &mut pair {
        b.trail = [b.body[0], 0.51, 0.12, 0.0002];
        b.history[1] = 0.505;
    }
    solver.write(&pair).unwrap();
    solver.step(1. / 60., [0.; 2], None).unwrap();
    let merged = solver.read().unwrap();
    assert_eq!(merged.len(), 2);
    let mut live = merged.iter().filter(|b| b.body[2] > 0.);
    let [u, v, body, _] = live.next().unwrap().body;
    assert!(live.next().is_none() && body > pair[0].body[2]);
    assert!((volume(&merged) - volume(&pair)).abs() < 1e-5);

    // The same stream can cross two flight intervals in one frame.
    let slots = [[u, v, 0.25, 2.], [u, v, 0.5, 3.], [0.; 4], [0.; 4]];
    let hits = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("surface rain contacts"),
            contents: bytemuck::cast_slice(&slots),
            usage: wgpu::BufferUsages::STORAGE,
        });
    solver.step(1. / 60., [0.; 2], Some((&hits, 4))).unwrap();
    let after = solver.read().unwrap();
    assert!(
        (volume(&after) - volume(&pair) - 0.75).abs() < 1e-4,
        "{after:?}"
    );
}

#[test]
fn contact_angle_hysteresis_holds_the_same_vertical_bead_that_otherwise_slides() {
    let ctx = GpuContext::acquire().unwrap();
    let fall = |receding_deg, advancing_deg| {
        let cfg = SurfaceDrops {
            receding_deg,
            advancing_deg,
            ..pane(1)
        };
        let mut solver = SurfaceSolver::new(ctx.clone(), &cfg, 17).unwrap();
        let bead = cap(0.5, 0.75, 1.6, 0.924);
        solver.write(&[bead]).unwrap();
        for _ in 0..8 {
            solver.step(1. / 60., [0.; 2], None).unwrap();
        }
        let end = solver.read().unwrap();
        assert!((volume(&end) - volume(&[bead])).abs() < 1e-4);
        bead.body[1] - end[0].body[1]
    };
    assert!(fall(20., 85.).abs() < 1e-6);
    assert!(fall(59., 61.) > 1e-4);
}

fn folded_patch() -> SurfaceChart {
    SurfaceChart {
        resolution: [2, 2],
        points: vec![[0., 0., 1.], [1., 0., 1.], [0.2, 1., 1.], [1.2, 1., 1.5]],
    }
}

#[test]
fn receiver_validation_rejects_ambiguous_geometry_and_unbounded_requests() {
    let mut collapsed = folded_patch();
    collapsed.points[3] = collapsed.points[0];
    for bad in [
        json!({"puddle":{"road_z":7.99999}}),
        json!({"surface_drops":{"origin":[0.,20.,2.]}}),
        json!({"surface_drops":{"origin":[0.,8.9,0.],"curvature":-2.}}),
        json!({"puddle":{"preset":"asphalt"}}),
        json!({"puddle":{"depth_m":1}}),
        json!({"puddle":{"road_z":-1}}),
        json!({"puddle":{"loop_frames":7}}),
        json!({"surface_drops":{"count":65536, "subdivisions":64}}),
        json!({"surface_drops":{"receding_deg":75, "angle_deg":60}}),
        json!({"surface_drops":{"chart":collapsed}}),
        json!({"surface_drops":{"chart":folded_patch(), "curvature":1}}),
        json!({"surface_drops":{"chart":{"resolution":[u32::MAX,2],"points":[]}}}),
    ] {
        assert!(RainConfig::resolve(&bad).is_err(), "{bad}");
    }
}

#[test]
fn lens_on_skew_triangle_has_world_radius_outward_normals_and_pinned_volume() {
    let cfg = SurfaceDrops {
        origin: [0., 0., 1.],
        tangent_v: Vec3::Y.to_array(),
        chart: Some(folded_patch()),
        subdivisions: 48,
        ..pane(1)
    };
    let mesher = DropletMesher::new(GpuContext::acquire().unwrap(), &cfg).unwrap();
    // Deliberately not the equilibrium angle. A fixed-angle lens has the wrong mass.
    let bead = cap(0.25, 0.75, 2., 0.7);
    let mesh = mesher.mesh(&[bead]).unwrap();
    let center = Vec3::new(0.4, 0.75, 1.125);
    let normal = Vec3::new(-0.5, 0.1, 1.).normalize();
    assert_eq!(mesh.positions.len(), mesh.normals.len());
    assert_eq!(mesh.clear.len(), mesh.positions.len());
    assert!(mesh.clear.iter().all(|v| (0.0..=1.).contains(v)));
    assert_eq!(mesh.indices.len(), 3 * mesh.materials.len());
    assert!(mesh.materials.contains(&0) && mesh.materials.contains(&1));
    let mut signed_mm3 = 0.;
    let mut radius_mm = 0_f32;
    for (&face, &material) in mesh.indices.as_chunks::<3>().0.iter().zip(&mesh.materials) {
        assert!(matches!(material, 0 | 1));
        let [a, b, c] = face.map(|i| {
            let n = Vec3::from(mesh.normals[i as usize]);
            assert!((n.length() - 1.).abs() < 1e-3);
            assert!(if material == 0 {
                n.dot(normal) > 0.
            } else {
                n.dot(normal) < -0.99
            });
            let p = (Vec3::from(mesh.positions[i as usize]) - center) * 1000.;
            radius_mm = radius_mm.max(p.cross(normal).length());
            p
        });
        signed_mm3 += a.dot(b.cross(c)) / 6.;
    }
    assert!((radius_mm - 2.).abs() < 0.02, "{radius_mm} mm");
    assert!(
        (signed_mm3 / bead.body[2] - 1.).abs() < 0.04,
        "{signed_mm3} mm³"
    );
}

#[test]
fn swept_track_clears_only_local_mist_and_a_reused_mesher_can_seek_back() {
    let cfg = SurfaceDrops {
        width_m: 0.1,
        height_m: 0.1,
        mist: 0.8,
        ..pane(1)
    };
    let mesher = DropletMesher::new(GpuContext::acquire().unwrap(), &cfg).unwrap();
    let clean = cap(0.05, 0.025, 1., 0.58);
    let mut swept = clean;
    swept.trail = [0.05, 0.075, 0.25, 0.0004];
    swept.history = [0.05, 0.05, 0.004, 0.];
    let mesh = mesher.mesh(&[swept]).unwrap();
    assert!(mesh.materials.contains(&2) && mesh.materials.contains(&3));
    let mut center = false;
    for (face, &mat) in mesh.indices.as_chunks::<3>().0.iter().zip(&mesh.materials) {
        if mat != 3 {
            continue;
        }
        for &index in face {
            let i = index as usize;
            let [x, _, z] = mesh.positions[i];
            assert!((0.0..=1.).contains(&mesh.clear[i]));
            if (x - 0.05).abs() > 0.015 {
                assert_eq!(mesh.clear[i], 0.);
            }
            center |= (z - 0.05).abs() < 0.005 && mesh.clear[i] > 0.5;
        }
    }
    assert!(center);
    let before = mesher.mesh(&[clean]).unwrap();
    assert!(before.clear.iter().all(|&v| v == 0.));
}

#[test]
fn vertical_flights_stop_on_the_actual_signed_cylinder_or_chart() {
    let _device = GpuContext::acquire().unwrap();
    for curvature in [-1_f32, 0., 1.] {
        let drops = SurfaceDrops {
            origin: [0., 0., 1.],
            tangent_v: Vec3::Y.to_array(),
            curvature,
            chart: (curvature == 0.).then(folded_patch),
            ..pane(513)
        };
        let mut cfg = RainConfig {
            surface_drops: Some(drops),
            domain_min: [0.; 3],
            domain_max: [1.2, 1., 3.],
            drops: 4096,
            min_mm: 2.,
            max_mm: 2.,
            wind: [0.; 2],
            gust: 0.,
            shear: 0.,
            shutter_angle: 360.,
            splash: 0.,
            ..RainConfig::default()
        };
        let frame = PrecipitationField::new(cfg.clone())
            .unwrap()
            .frame(1)
            .unwrap();
        if curvature == 0. {
            // Visibility is independent of capture. A roof intercepts these
            // same flights before they can transfer any water to the chart.
            cfg.show_streaks = false;
            let hidden = PrecipitationField::new(cfg.clone())
                .unwrap()
                .frame(1)
                .unwrap();
            assert!(hidden.streaks.is_empty() && hidden.beads == frame.beads);
            cfg.canopies.push(Canopy {
                min: [0.; 2],
                max: [1.2, 1.],
                height: 2.,
            });
            let covered = PrecipitationField::new(cfg).unwrap().frame(1).unwrap();
            assert!(volume(&hidden.beads) > volume(&covered.beads));
        }
        let mut hits = 0;
        let mut misses = 0;
        for s in frame.streaks {
            let [x, y, z, _] = s.head;
            // On the skew chart u=x-0.2y. The raised corner contributes
            // min(u,v), not the bilinear product u*v, across the 00→11 split.
            let (inside, height) = if curvature == 0. {
                let u = x - 0.2 * y;
                ((0.0..=1.).contains(&u), 1. + 0.5 * u.min(y))
            } else {
                (
                    x <= 1_f32.sin(),
                    1. + curvature * (1. - (1. - x * x).max(0.).sqrt()),
                )
            };
            if inside {
                assert!(z >= height - 2e-5, "{curvature}: {s:?} below {height}");
                hits += usize::from((z - height).abs() < 2e-5);
            } else if z.abs() < 1e-5 {
                misses += 1;
            }
        }
        assert!(
            hits > 100 && misses > 10,
            "{curvature}: {hits} hits, {misses} misses"
        );
    }
}

fn scalar<'a>(s: &'a Surface, name: &str) -> &'a [f32] {
    let (_, values) = s.scalars.iter().find(|(k, _)| *k == name).unwrap();
    assert_eq!(values.len(), s.mesh.positions.len());
    assert!(values.iter().all(|v| v.is_finite()));
    values
}

#[test]
fn prewarmed_ripples_keep_the_same_wet_footprint_for_48_frames_and_cross_the_seam() {
    let cfg = RainConfig::resolve(&json!({
        "preset":"heavy_downpour", "drops":2048, "domain_min":[-2,-2,0], "domain_max":[2,2,3],
        "show_streaks":false, "puddle":{"center":[0,0], "radius":[1.2,0.9], "road_z":0,
            "resolution":64, "wet_rim_m":0.1, "preroll_frames":8, "loop_frames":48}
    }))
    .unwrap();
    let mut field = PrecipitationField::new(cfg.clone()).unwrap();
    let start = field.frame(1).unwrap();
    let first = start.water_surface(&cfg).unwrap();
    assert!(!first.mesh.is_empty());
    let wet = scalar(&first, "wet_mask");
    let rim = scalar(&first, "rain_rim");
    assert!(wet.iter().any(|&v| v > 0.));
    assert!(rim.iter().any(|&v| v > 0.5) && rim.iter().any(|&v| v < 0.1));
    // Check signed elevation rather than the bed profile: even a flat
    // surface has a shaped shore. Ripples must not add a net water column.
    let wave = &start.water[64 * 64..];
    let signed = wave.iter().map(|v| f64::from(v[0])).sum::<f64>();
    let total = wave.iter().map(|v| f64::from(v[0].abs())).sum::<f64>();
    assert!(
        total > 0. && signed.abs() < 1e-4 * total,
        "{signed} / {total}"
    );
    let mut previous = first.mesh.positions.clone();
    let mut largest_step = 0_f64;
    for n in 2..=49 {
        let frame = field.frame(n).unwrap();
        assert!(frame.water.iter().flatten().all(|v| v.is_finite()));
        let now = frame.water_surface(&cfg).unwrap();
        assert_eq!(scalar(&now, "wet_mask"), wet);
        assert_eq!(scalar(&now, "rain_rim"), rim);
        assert!(now.mesh.indices == first.mesh.indices);
        let mut delta = 0.;
        for (p, q) in now.mesh.positions.iter().zip(&previous) {
            assert_eq!(p[..2], q[..2]);
            assert!(p[2] >= 0.);
            delta += f64::from(p[2] - q[2]).powi(2);
        }
        let step = delta.sqrt();
        if n == 49 {
            assert!(frame.water == start.water);
            assert!(
                step > 0. && step < 3. * largest_step,
                "seam {step}, max {largest_step}"
            );
        }
        largest_step = largest_step.max(step);
        previous = now.mesh.positions;
    }
}

#[test]
fn cold_seek_rewind_and_partial_cache_preserve_both_receivers() {
    let cfg = RainConfig::resolve(&json!({
        "drops":513, "show_streaks":false, "wind":[0,3], "domain_min":[-2,-2,0], "domain_max":[2,2,3],
        "puddle":{"radius":[1,1], "center":[0,0], "resolution":32, "preroll_frames":5},
        "surface_drops":{"origin":[-1,0,0.2], "width_m":2, "height_m":2.5,
            "count":257, "sliding":23, "preroll_frames":2}
    })).unwrap();
    assert_eq!(cfg.preroll(), 5);
    assert!(cfg.shallow_water.is_none() && cfg.thin_film.is_none());
    let mut field = PrecipitationField::new(cfg.clone()).unwrap();
    let first = field.frame(1).unwrap();
    for n in 2..=30 {
        field.frame(n).unwrap();
    }
    let late = field.frame(31).unwrap();
    assert!(late.streaks.is_empty() && late.film.is_empty());
    assert_eq!(late.beads.len(), 257);
    assert!(late.beads != first.beads && late.water != first.water);
    assert!(
        PrecipitationField::new(cfg.clone())
            .unwrap()
            .frame(31)
            .unwrap()
            == late
    );
    assert!(field.frame(1).unwrap() == first);
    assert!(field.frame(31).unwrap() == late);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    RainSequence::bake(&cfg, 30, 31, dir, || false).unwrap();
    let cache = RainSequence::open(dir).unwrap();
    assert_eq!(cache.config, cfg);
    let layers = cache.summary();
    assert_eq!(layers["shallow_water"]["frames"], 2);
    assert_eq!(layers["surface_drops"]["bytes"], 2 * 257 * 64);
    assert!(layers.get("thin_film").is_none() && layers.get("puddle").is_none());
    assert!(cache.load(dir, 31).unwrap() == late);
    let path = dir.join("rain_0031.bin");
    let mut bytes = fs::read(&path).unwrap();
    assert_eq!(&bytes[..4], b"RN02");
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(path, bytes).unwrap();
    assert!(cache.load(dir, 31).is_err());
}

#[test]
fn looping_basin_preserves_the_other_receivers_absolute_clock() {
    let config = RainConfig::resolve(&json!({
        "drops":2048, "domain_min":[-3.,-3.,3.], "domain_max":[3.,6.,7.],
        "surface_drops":{"count":256,"sliding":32},
        "puddle":{"resolution":64,"loop_frames":8,"preroll_frames":6}
    }))
    .unwrap();
    assert_eq!(config.surface_drops.as_ref().unwrap().origin[2], 3.);
    let mut continuous = config.clone();
    continuous.puddle.as_mut().unwrap().loop_frames = 0;
    let mut field = PrecipitationField::new(config).unwrap();
    let first = field.frame(1).unwrap();
    let next = field.frame(9).unwrap();
    let reference = PrecipitationField::new(continuous)
        .unwrap()
        .frame(9)
        .unwrap();
    assert!(next.water == first.water);
    assert!(next.beads != first.beads && next.beads == reference.beads);
    assert!(next.streaks != first.streaks && next.streaks == reference.streaks);
}

#[test]
fn original_default_rn01_manifest_still_authenticates_without_v2_fields() {
    // Keep the original field order and f32 spelling independent of today's
    // serializer: the manifest digest covers the exact compact sequence JSON.
    let config = concat!(
        r#"{"preset":"steady_rain","drops":50000,"seed":42,"fps":24.0,"rate_mm_hr":8.0,"#,
        r#""min_mm":0.6,"max_mm":2.8,"shutter_angle":180.0,"wind":[0.45,1.4],"gust":0.65,"shear":0.2,"#,
        r#""domain_min":[-9.0,-8.0,0.0],"domain_max":[9.0,9.0,8.0],"camera":null,"canopies":[],"#,
        r#""shallow_water":null,"thin_film":null,"optics":{"tint":[0.75,0.87,1.0],"glint":7.5,"#,
        r#""width":1.85,"opacity":0.62,"roughness":0.09},"splash":0.35,"sleet":0.0}"#
    );
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut sample = [0_u8; 20];
    sample[..4].copy_from_slice(b"RN01");
    sample[4] = 1;
    fs::write(dir.join("rain_0001.bin"), sample).unwrap();
    let hash = blake3::hash(&sample);
    let sequence = format!(
        r#"{{"version":1,"config":{config},"first":1,"last":1,"samples":[{{"streaks":0,"blake3":"{hash}"}}]}}"#
    );
    let digest = blake3::hash(sequence.as_bytes());
    let manifest = format!(r#"{{"sequence":{sequence},"blake3":"{digest}"}}"#);
    fs::write(dir.join(RAIN_MANIFEST), manifest).unwrap();
    let cache = RainSequence::open(dir).unwrap();
    assert_eq!(cache.config, RainConfig::default());
    assert_eq!(serde_json::to_string(&cache.config).unwrap(), config);
    assert!(cache.load(dir, 1).unwrap().beads.is_empty());
}
