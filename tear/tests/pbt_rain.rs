//! Shrinkable rain shots and playback controls. The seek oracle is an
//! uninterrupted run on the same device, including both receiver sheets.
use ba_fluid_gpu::{
    gpu_context::{GpuContext, gpu_available},
    precipitation::{Canopy, PrecipitationField, RainConfig, RainPreset, RainSequence},
};
use serde_json::json;
use tear_pbt::prelude::*;

#[tear_pbt::test]
fn preset_overrides_round_trip_inclusive_limits() {
    let overrides = r#gen::tuple((
        r#gen::u32_range(1..=250_000),
        r#gen::u32_range(12..=240),
        r#gen::i32_range(-50..=50),
        r#gen::u32_range(0..=u32::MAX),
    ));
    property(overrides, |_, (drops, fps, wind, seed)| {
        let expected = RainConfig {
            drops,
            fps: fps as f32,
            wind: [wind as f32, -wind as f32],
            seed,
            ..RainPreset::WindStorm.config()
        };
        let mut request = json!({
            "preset":"wind_storm", "drops":drops, "fps":fps, "wind":[wind,-wind], "seed":seed
        });
        prop_assert_eq!(RainConfig::resolve(&request).unwrap(), expected);
        prop_assert_eq!(RainConfig::resolve(&json!(expected)).unwrap(), expected);
        request["drops"] = json!(250_000 + drops);
        prop_assert!(RainConfig::resolve(&request).is_err());
    })
    .example((1, 12, -50, 0))
    .example((250_000, 240, 50, u32::MAX))
    .property_id("P-RAIN-PRESET")
    .seed(0xBA71_0000)
    .check();
}

#[tear_pbt::test]
fn size_and_terminal_velocity_are_finite_and_bounded() {
    if !gpu_available() {
        return;
    }
    let _device = GpuContext::acquire().unwrap();
    let shots = r#gen::tuple((
        r#gen::u32_range(0..=u32::MAX),
        r#gen::u32_range(1..=1_000),
        r#gen::u32_range(12..=240),
    ));
    property(shots, |_, (seed, rate, fps)| {
        let cfg = RainConfig {
            seed,
            rate_mm_hr: rate as f32,
            drops: 1025,
            fps: fps as f32,
            min_mm: 0.5,
            max_mm: 5.,
            splash: 0.,
            ..RainConfig::default()
        };
        let width = cfg.optics.width;
        let sample = PrecipitationField::new(cfg).unwrap().frame(31).unwrap();
        prop_assert!(!sample.streaks.is_empty());
        for s in sample.streaks {
            let d = 1000. * s.head[3] / width;
            let speed = -s.motion[2];
            prop_assert!((0.49999..=5.00001).contains(&d));
            prop_assert!((2.0..=9.15).contains(&speed));
            prop_assert!((speed - (9.65 - 10.3 * (-0.6 * d).exp())).abs() < 1e-4);
        }
    })
    .runs(12)
    .property_id("P-RAIN-TERMINAL")
    .seed(0xBA71_0004)
    .check();
}

#[tear_pbt::test]
fn wind_never_carries_a_falling_endpoint_under_a_roof() {
    if !gpu_available() {
        return;
    }
    let _device = GpuContext::acquire().unwrap();
    let shots = r#gen::tuple((
        r#gen::u32_range(0..=u32::MAX),
        r#gen::u32_range(1..=1200),
        r#gen::i32_range(-7..=7),
        r#gen::i32_range(-7..=7),
        r#gen::u32_range(2..=6),
    ));
    property(shots, |_, (seed, frame, x, y, height)| {
        let roof = Canopy {
            min: [-3., -3.],
            max: [3., 3.],
            height: height as f32,
        };
        let config = RainConfig {
            seed,
            drops: 4097,
            wind: [x as f32, y as f32],
            shutter_angle: 360.,
            sleet: 0.4,
            splash: 1.,
            canopies: vec![roof],
            ..RainConfig::default()
        };
        let mut field = PrecipitationField::new(config.clone()).unwrap();
        let shot = field.frame(frame).unwrap();
        prop_assert!(shot.streaks.len() <= 5 * config.drops as usize);
        let mut kinds = [0; 4];
        let mut above = false;
        let mut below = false;
        for s in &shot.streaks {
            prop_assert!(
                [s.head, s.tail, s.motion]
                    .into_iter()
                    .flatten()
                    .all(f32::is_finite)
            );
            let kind = s.motion[3];
            prop_assert!([0., 1., 2., 3.].contains(&kind) && s.head[3] > 0.);
            kinds[kind as usize] += 1;
            if kind >= 2. {
                continue;
            }
            prop_assert!((1.6..9.3).contains(&-s.motion[2]));
            let fall = s.tail[2] - s.head[2];
            prop_assert!((0.0..=-s.motion[2] / config.fps + 1e-5).contains(&fall));
            for [x, y, z, _] in [s.head, s.tail] {
                let inside = (roof.min[0]..=roof.max[0]).contains(&x)
                    && (roof.min[1]..=roof.max[1]).contains(&y);
                prop_assert!(z >= -1e-5 && (!inside || z >= roof.height), "{s:?}");
                above |= inside;
                below |= z < roof.height;
            }
        }
        prop_assert!(above && below && kinds.into_iter().all(|count| count > 0));
        prop_assert!(field.frame(frame + 7).unwrap().streaks != shot.streaks);
        prop_assert!(field.frame(frame).unwrap() == shot);
    })
    .example((17, 1, 7, -6, 4))
    .runs(16)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-SHADOW")
    .seed(0xBA71_0001)
    .check();
}

#[tear_pbt::test]
fn closed_water_collects_the_authored_rate_across_sampling_budgets() {
    if !gpu_available() {
        return;
    }
    let _device = GpuContext::acquire().unwrap();
    let shots = r#gen::tuple((
        r#gen::u32_range(1024..=8192),
        r#gen::u32_range(24..=120),
        r#gen::u32_range(0..=u32::MAX),
    ));
    property(shots, |_, (drops, rate, seed)| {
        // Vertical, uniform-diameter rain and a full-width collector
        // isolate the physical flux from the number of visual samples.
        let cfg = RainConfig::resolve(&json!({
            "seed":seed, "drops":drops, "fps":24, "rate_mm_hr":rate,
            "min_mm":2, "max_mm":2, "wind":[0,0], "gust":0, "shear":0,
            "domain_min":[0,0,0], "domain_max":[4,4,3],
            "shallow_water":{"resolution":[16,16], "origin_xy":[0,0], "size_xy":[4,4],
                "surface_z":0.1, "base_depth_m":0.002, "sponge_border":false}
        }))
        .unwrap();
        let mut field = PrecipitationField::new(cfg).unwrap();
        let frame = field.frame(3).unwrap();
        prop_assert_eq!(frame.water.len(), 512);
        prop_assert!(frame.water.iter().flatten().all(|v| v.is_finite()));
        let (bulk, wave) = frame.water.split_at(256);
        let added = bulk.iter().map(|s| f64::from(s[0] - 0.002)).sum::<f64>() / 256.;
        let expected = f64::from(rate) * (3. / 24.) / 3_600_000.;
        prop_assert!(
            (added / expected - 1.).abs() < 0.05,
            "{added} vs {expected} m"
        );
        prop_assert!(
            bulk.iter()
                .all(|s| s[0] > 0. && s[1].hypot(s[2]) < 0.25 * s[0])
        );
        prop_assert!(wave.iter().any(|s| s[0] != 0. && s[1] != 0.));
        prop_assert!(wave.iter().all(|s| s[0].abs() < 0.001 && s[1].abs() < 0.8));
    })
    .runs(8)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-FLUX")
    .seed(0xBA71_0002)
    .check();
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Seek(u32),
    Repeat,
    Load(u32),
    Reopen,
}

#[tear_pbt::test]
fn live_and_baked_transport_share_one_absolute_clock() {
    use Action::*;
    if !gpu_available() {
        return;
    }
    let cfg = RainConfig::resolve(&json!({
        "drops":1024, "wind":[0,3], "domain_min":[-2,-2,0], "domain_max":[2,2,3],
        "shallow_water":{"resolution":[16,12], "origin_xy":[-2,-2], "size_xy":[4,4],
            "surface_z":0.05, "base_depth_m":0.01},
        "thin_film":{"resolution":[12,8], "origin":[-2,1,0], "width_m":4, "height_m":3,
            "tangent_u":[1,0,0], "tangent_v":[0,0,1]}
    }))
    .unwrap();
    let mut field = PrecipitationField::new(cfg.clone()).unwrap();
    let frames: Vec<_> = (1..=5).map(|n| field.frame(n).unwrap()).collect();
    assert!(frames[0].water != frames[4].water && frames[0].film != frames[4].film);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    RainSequence::bake(&cfg, 2, 5, dir, || false).unwrap();
    let action = r#gen::frequency([
        (4, r#gen::u32_range(0..=5).map(Seek)),
        (2, r#gen::constant(Repeat)),
        (3, r#gen::u32_range(0..=6).map(Load)),
        (1, r#gen::constant(Reopen)),
    ]);
    property(r#gen::vec(action, 3..=9), |cx, program| {
        let mut cache = RainSequence::open(dir).unwrap();
        let mut cursor = 1;
        for op in [Seek(1)].into_iter().chain(program).chain([Repeat]) {
            cx.collect(format!("{op:?}"));
            match op {
                Seek(0) => prop_assert!(field.frame(0).is_err()),
                Seek(n) => {
                    cursor = n;
                    prop_assert!(field.frame(n).unwrap() == frames[n as usize - 1]);
                }
                Repeat => prop_assert!(field.frame(cursor).unwrap() == frames[cursor as usize - 1]),
                Load(n) => {
                    let result = cache.load(dir, n);
                    if (2..=5).contains(&n) {
                        prop_assert!(result.unwrap() == frames[n as usize - 1]);
                    } else {
                        prop_assert!(result.is_err());
                    }
                }
                Reopen => cache = RainSequence::open(dir).unwrap(),
            }
        }
    })
    .example(vec![
        Seek(5),
        Seek(0),
        Repeat,
        Seek(2),
        Load(1),
        Reopen,
        Load(5),
        Seek(4),
    ])
    .runs(8)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("M-RAIN-CLOCK")
    .seed(0xBA71_0003)
    .check();
}
