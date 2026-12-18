//! Standalone real-device regression tests for the public rain interface.
use ba_fluid_gpu::{
    FluidError,
    gpu_context::GpuContext,
    precipitation::{
        PrecipitationField, RAIN_MANIFEST, RainCamera, RainConfig, RainPreset, RainSequence,
    },
};
use glam::Vec3;
use serde_json::json;
use std::{cell::Cell, fs};

#[test]
fn preset_wire_names_overrides_and_strict_validation() {
    use RainPreset::*;
    assert_eq!(RainConfig::default(), SteadyRain.config());
    for (name, preset) in [
        ("light_drizzle", LightDrizzle),
        ("steady_rain", SteadyRain),
        ("heavy_downpour", HeavyDownpour),
        ("wind_storm", WindStorm),
        ("neon_noir", NeonNoir),
        ("blood_rain", BloodRain),
        ("freezing_sleet", FreezingSleet),
        ("tropical_monsoon", TropicalMonsoon),
        ("custom", Custom),
    ] {
        let config = RainConfig::resolve(&json!({"preset":name})).unwrap();
        assert_eq!(config, preset.config());
        let encoded = serde_json::to_vec(&config).unwrap();
        assert_eq!(
            serde_json::from_slice::<RainConfig>(&encoded).unwrap(),
            config
        );
    }
    let mut cfg = RainConfig::resolve(&json!({
        "preset":"neon_noir", "drops":1, "optics":{"width":2.5},
        "thin_film":{}, "shallow_water":{}
    }))
    .unwrap();
    assert_eq!(cfg.drops, 1);
    assert_eq!(cfg.optics.width, 2.5);
    assert_eq!(cfg.optics.tint, NeonNoir.config().optics.tint);
    assert!(cfg.shallow_water.as_ref().unwrap().capillary.is_some());
    let film = cfg.thin_film.as_ref().unwrap();
    assert!(film.capillary.is_some() && film.density == 1000.);
    cfg.wind[0] = f32::NAN;
    assert!(cfg.validate().is_err());
    for bad in [
        json!({"preset":"downpour"}),
        json!({"drops":250001}),
        json!({"fps":11}),
        json!({"min_mm":3,"max_mm":2}),
        json!({"camera":{"up":[0,1,0],"forward":[0,1,0]}}),
        json!({"optics":{"glow":2}}),
        json!({"thin_film":{"capillary":null}}),
        // The capillary sheet has tighter limits than either bulk solver.
        json!({"thin_film":{"resolution":[4096,4096]}}),
        json!({"shallow_water":{"resolution":[2048,2048]}}),
        json!({"shallow_water":{"capillary":{"driver":"blade"}}}),
    ] {
        assert!(RainConfig::resolve(&bad).is_err(), "{bad}");
    }
}

#[test]
fn terminal_speed_width_and_shutter_endpoints() {
    use RainPreset::*;
    let _device = GpuContext::acquire().unwrap();
    // Tabulated terminal speeds in m/s, with the blood and ice corrections.
    for (preset, mm, speed, ice) in [
        (LightDrizzle, 0.5, 2.02, 0.),
        (SteadyRain, 2., 6.55, 0.),
        (HeavyDownpour, 5., 9.14, 0.),
        (BloodRain, 2., 6.55 * 1.03, 0.),
        (FreezingSleet, 2., 6.55 * 0.83, 1.),
    ] {
        let cfg = RainConfig {
            drops: 513,
            min_mm: mm,
            max_mm: mm,
            sleet: ice,
            splash: 0.,
            wind: [2., -1.],
            gust: 0.,
            shear: 0.,
            shutter_angle: 180.,
            fps: 24.,
            ..preset.config()
        };
        let width = mm * 0.001 * cfg.optics.width;
        let mut field = PrecipitationField::new(cfg).unwrap();
        let shot = field.frame(1).unwrap();
        assert!(shot.streaks.len() > 400 && shot.water.is_empty() && shot.film.is_empty());
        for s in shot.streaks {
            assert_eq!(s.motion[3], ice);
            assert!((s.motion[2] + speed).abs() < 0.02, "{preset:?}: {s:?}");
            assert!((0.18..=1.5).contains(&s.tail[3]));
            assert!(s.head[2] >= -1e-5 && s.head[2] < s.tail[2]);
            if ice == 0. {
                assert!((s.head[3] - width).abs() < 1e-7);
                // Birth at the ceiling and impact at the floor each clip
                // the time the drop actually spent in the open shutter.
                if s.head[2] > 0.001 && s.tail[2] < 7.9999 {
                    let delta = Vec3::from_slice(&s.head) - Vec3::from_slice(&s.tail);
                    let expected = Vec3::new(2., -1., -speed) / 48.;
                    assert!(delta.distance(expected) < 0.0005, "{s:?}");
                }
            }
        }
    }
}

#[test]
fn camera_clips_both_endpoints_and_fades_only_nearby_drops() {
    let camera = RainCamera {
        origin: [0., 0., 4.],
        forward: [0., 1., 0.],
        up: [0., 0., 1.],
        fov_y_deg: 90.,
        aspect: 1.,
        near: 1.,
        far: 7.,
        fade_m: 3.,
    };
    let cfg = RainConfig {
        camera: Some(camera),
        drops: 8192,
        min_mm: 2.,
        max_mm: 2.,
        wind: [0.; 2],
        gust: 0.,
        shear: 0.,
        splash: 0.,
        ..RainConfig::default()
    };
    let width = 0.002 * cfg.optics.width;
    let shot = PrecipitationField::new(cfg).unwrap().frame(37).unwrap();
    assert!((1..8192).contains(&shot.streaks.len()));
    let mut faded = false;
    let mut full = false;
    for s in shot.streaks {
        for [x, depth, z, _] in [s.head, s.tail] {
            assert!((camera.near..=camera.far).contains(&depth));
            assert!(x.abs().max((z - 4.).abs()) <= depth + width + 1e-5);
        }
        let ratio = s.head[3] / width;
        if s.head[1] < 2.5 {
            assert!(ratio > 0. && ratio <= 0.501);
            faded = true;
        } else if s.head[1] >= 4. {
            assert!((ratio - 1.).abs() < 1e-5);
            full = true;
        }
    }
    assert!(faded && full);
}

#[test]
fn windy_roof_intercepts_drops_before_the_dry_collector() {
    let cfg = RainConfig::resolve(&json!({
        "drops":2048, "wind":[5,-3], "sleet":0.5, "splash":1,
        "domain_min":[-2,-2,0], "domain_max":[2,2,3],
        "canopies":[{"min":[-3,-3], "max":[3,3], "height":1.5}],
        "shallow_water":{"resolution":[16,16], "origin_xy":[-2,-2], "size_xy":[4,4],
            "surface_z":0.1, "base_depth_m":0}
    }))
    .unwrap();
    let frame = PrecipitationField::new(cfg).unwrap().frame(3).unwrap();
    assert!(frame.streaks.iter().any(|s| s.motion[3] < 2.));
    assert!(frame.streaks.iter().any(|s| s.motion[3] >= 2.));
    for s in frame.streaks.iter().filter(|s| s.motion[3] < 2.) {
        assert!(s.head[2] >= 1.5 && s.tail[2] >= 1.5, "{s:?}");
    }
    assert_eq!(frame.water.len(), 512);
    assert!(frame.water.iter().all(|s| s[..3] == [0.; 3]));
}

#[test]
fn coupled_seek_and_partial_bake_preserve_one_volume_budget() {
    // The wall bisects the lake. Each drop may feed the lake or
    // the window, never both. The wave half of either sheet adds no mass.
    let cfg = RainConfig::resolve(&json!({
        "drops":4096, "fps":24, "rate_mm_hr":120, "min_mm":2, "max_mm":2,
        "wind":[0,3], "gust":0, "shear":0, "domain_min":[-2,-2,0], "domain_max":[2,2,3],
        "shallow_water":{"resolution":[16,16], "origin_xy":[-2,-2], "size_xy":[4,4],
            "surface_z":0.1, "base_depth_m":0.002, "sponge_border":false},
        "thin_film":{"resolution":[16,12], "origin":[-2,0,0], "width_m":4,
            "height_m":3, "open_bottom":false}
    }))
    .unwrap();
    let mut field = PrecipitationField::new(cfg.clone()).unwrap();
    assert!(field.frame(0).is_err());
    let last = field.frame(6).unwrap();
    assert_eq!((last.water.len(), last.film.len()), (512, 384));
    assert!(
        last.water
            .iter()
            .chain(&last.film)
            .flatten()
            .all(|v| v.is_finite())
    );
    let water = last.water[..256]
        .iter()
        .map(|s| f64::from(s[0] - 0.002))
        .sum::<f64>();
    let film = last.film[..192]
        .iter()
        .map(|s| f64::from(s[0]))
        .sum::<f64>();
    assert!(water > 0. && film > 0.);
    let volume = (water + film) * 0.25_f64.powi(2);
    let expected = 16. * 120. / 3_600_000. * (6. / 24.);
    assert!(
        (volume / expected - 1.).abs() < 0.1,
        "{volume} vs {expected} m³"
    );
    assert!(!last.water_surface(&cfg).unwrap().mesh.is_empty());
    assert!(!last.film_surface(&cfg).unwrap().mesh.is_empty());
    let first = field.frame(3).unwrap();
    assert!(last == field.frame(6).unwrap());

    let tmp = tempfile::tempdir().unwrap();
    let dir = &tmp.path().join("shot");
    RainSequence::bake(&cfg, 3, 6, dir, || false).unwrap();
    assert!(RainSequence::bake(&cfg, 1, 2, dir, || false).is_err());
    let cache = RainSequence::open(dir).unwrap();
    assert_eq!((cache.first, cache.last), (3, 6));
    assert_eq!(cache.config, cfg);
    assert!(cache.load(dir, 6).unwrap() == last);
    assert!(cache.load(dir, 3).unwrap() == first);
    assert!(cache.load(dir, 2).is_err());
    let path = dir.join("rain_0003.bin");
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(path, bytes).unwrap();
    assert!(cache.load(dir, 3).is_err());
    fs::write(dir.join(RAIN_MANIFEST), b"{").unwrap();
    assert!(RainSequence::open(dir).is_err());
}

#[test]
fn cancellation_never_seals_and_unrelated_files_survive() {
    let cfg = RainConfig {
        drops: 64,
        ..RainConfig::default()
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let checks = Cell::new(0);
    let result = RainSequence::bake(&cfg, 1, 3, dir, || {
        checks.set(checks.get() + 1);
        checks.get() >= 3
    });
    assert!(matches!(result, Err(FluidError::Cancelled)));
    assert_eq!(fs::read_dir(dir).unwrap().count(), 0);
    assert!(!dir.join(RAIN_MANIFEST).exists());
    assert!(RainSequence::open(dir).is_err());
    let keep = dir.join("notes");
    fs::write(&keep, b"keep").unwrap();
    assert!(RainSequence::bake(&cfg, 1, 3, dir, || false).is_err());
    assert_eq!(fs::read(keep).unwrap(), b"keep");
}

#[test]
fn periodic_flights_cover_the_whole_shutter_and_cross_upwind_images() {
    let _device = GpuContext::acquire().unwrap();
    let mut request = json!({
        "domain_min":[0,0,0],"domain_max":[1,1,1],"wind":[0,12],"gust":0,
        "shear":0, "splash":0, "drops":4096, "fps":12, "min_mm":2, "max_mm":2,
        "rate_mm_hr":90,"shutter_angle":360
    });
    let sample = |r: &serde_json::Value, n| {
        PrecipitationField::new(RainConfig::resolve(r).unwrap())
            .unwrap()
            .frame(n)
            .unwrap()
    };
    let shot = sample(&request, 1_048_574);
    let mut bins = [0u32; 256];
    for s in &shot.streaks {
        bins[((s.head[2] * 256.) as usize).min(255)] += 1;
    }
    // A million-frame f32 clock collapses this to 16 occupied bins.
    assert!(bins.iter().all(|&n| n > 0));
    assert!(shot.streaks.len() > 6000);
    request["shallow_water"] = json!({
        "origin_xy":[0,0],"size_xy":[1,1],"surface_z":0.999,
        "base_depth_m":0.002,"resolution":[16,16],"sponge_border":false
    });
    let collected = sample(&request, 2);
    let added = collected.water[..256]
        .iter()
        .map(|s| f64::from(s[0] - 0.002))
        .sum::<f64>()
        / 256.;
    let expected = 90. / 3_600_000. * (2. / 12.);
    assert!(
        (added / expected - 1.).abs() < 0.02,
        "ceiling collector: {added} vs {expected}"
    );
    request["shallow_water"] = json!(null);
    request["thin_film"] = json!({
        "origin":[0,0,0],"width_m":1,"height_m":1,"resolution":[16,16],"open_bottom":false
    });
    let wrapped = sample(&request, 2);
    let film = wrapped.film[..256]
        .iter()
        .map(|s| f64::from(s[0]))
        .sum::<f64>()
        / 256.;
    assert!(
        (film / expected - 1.).abs() < 0.04,
        "upwind film: {film} vs {expected}"
    );
    request["canopies"] = json!([{"min":[0,0],"max":[1,1],"height":1}]);
    request["splash"] = json!(1);
    let roof = sample(&request, 1);
    assert!(roof.film[..256].iter().all(|s| s[0] == 0.));
    assert!(!roof.streaks.is_empty() && roof.streaks.iter().all(|s| s.motion[3] >= 2.));
}
