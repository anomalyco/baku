//! Shrinkable receiver recipes and contested GPU contacts. No reference solver:
//! compare independent replays and account for all water still on the pane.
use ba_fluid_gpu::{
    gpu_context::{GpuContext, gpu_available},
    precipitation::{Bead, PuddlePreset, RainConfig, SurfaceDrops, SurfacePreset, SurfaceSolver},
};
use serde_json::json;
use tear_pbt::prelude::*;

#[tear_pbt::test]
fn independent_receiver_overrides_round_trip_and_reject_conflicts() {
    let recipes = r#gen::tuple((
        r#gen::u32_range(0..=14),
        r#gen::u32_range(1..=4096),
        r#gen::u32_range(1..=240),
        r#gen::i32_range(-300..=300),
    ));
    property(recipes, |_, (choice, count, warm, bend)| {
        let puddle = PuddlePreset::ALL[choice as usize / 5];
        let pane = SurfacePreset::ALL[choice as usize % 5];
        let request = json!({
            "puddle":{"preset":puddle, "resolution":32, "preroll_frames":warm},
            "surface_drops":{"preset":pane, "count":count, "sliding":count/2,
                "curvature":bend as f32 / 100., "glass_contact":true},
            "show_streaks":false
        });
        let cfg = RainConfig::resolve(&request).unwrap();
        let drops = cfg.surface_drops.as_ref().unwrap();
        prop_assert_eq!(drops.count, count);
        prop_assert_eq!(drops.sliding, count / 2);
        prop_assert_eq!(drops.tension, pane.config().tension);
        prop_assert!(drops.glass_contact && !cfg.show_streaks);
        prop_assert_eq!(
            cfg.puddle.as_ref().unwrap().depth_mm,
            puddle.config().depth_mm
        );
        prop_assert_eq!(cfg.preroll(), warm.max(drops.preroll_frames));
        let wire = json!(cfg);
        prop_assert!(wire["shallow_water"].is_null() && wire["thin_film"].is_null());
        prop_assert!(RainConfig::resolve(&wire).unwrap() == cfg);
        for key in ["shallow_water", "thin_film"] {
            let mut bad = request.clone();
            bad[key] = json!({});
            prop_assert!(RainConfig::resolve(&bad).is_err());
        }
        let mut bad = request;
        bad["surface_drops"]["sliding"] = json!(count + 1);
        prop_assert!(RainConfig::resolve(&bad).is_err());
    })
    .example((0, 1, 1, -300))
    .example((14, 4096, 240, 300))
    .property_id("P-RAIN-RECEIVERS")
    .seed(0xBA72_0001)
    .check();
}

fn volume(beads: &[Bead]) -> f64 {
    beads
        .iter()
        .map(|b| f64::from(b.body[2]) + f64::from(b.trail[2]))
        .sum()
}

#[tear_pbt::test]
fn contested_mergers_are_finite_conservative_and_replayable() {
    if !gpu_available() {
        return;
    }
    let ctx = GpuContext::acquire().unwrap();
    let cfg = SurfaceDrops {
        count: 257,
        sliding: 0,
        width_m: 1.,
        height_m: 1.,
        ..Default::default()
    };
    let cases = r#gen::tuple((
        r#gen::u32_range(0..=u32::MAX),
        r#gen::u32_range(30..=70),
        r#gen::vec(r#gen::u32_range(500..=1500), 3..=5),
    ));
    property(cases, |_, (seed, x, radii)| {
        // Competing neighbours straddle workgroups. Far from all four edges,
        // there is no outflow, even if an initially pinned drop breaks free.
        let mut initial = vec![Bead::default(); cfg.count as usize];
        for (i, &microns) in radii.iter().enumerate() {
            let a = microns as f32 * 0.001;
            let h = a * (0.5 * cfg.angle_rad()).tan();
            let mass = std::f32::consts::PI * h * (3. * a * a + h * h) / 6.;
            let u = x as f32 * 0.01 + i as f32 * 0.00015;
            initial[64 * i] = Bead {
                body: [u, 0.5, mass, a * 0.001],
                trail: [u, 0.51, mass * 0.05, 0.0002],
                history: [u, 0.505, 0.0004, 0.],
                ..Default::default()
            };
        }
        let run = || {
            let mut solver = SurfaceSolver::new(ctx.clone(), &cfg, seed).unwrap();
            solver.write(&initial).unwrap();
            for _ in 0..4 {
                solver.step(1. / 120., [0.; 2], None).unwrap();
            }
            solver.read().unwrap()
        };
        let result = run();
        prop_assert_eq!(result.len(), initial.len());
        // Shed satellites can occupy other slots, so live count is not
        // a reliable proxy for whether a merger took place.
        prop_assert!(result.iter().any(|b| b.history[3] >= 1. && b.body[2] > 0.));
        for b in &result {
            prop_assert!(
                [b.body, b.motion, b.trail, b.history]
                    .into_iter()
                    .flatten()
                    .all(f32::is_finite)
            );
            prop_assert!(b.body[2] >= 0. && b.body[3] >= 0. && b.trail[2] >= 0.);
            prop_assert!((b.body[2] == 0.) == (b.body[3] == 0.));
        }
        prop_assert!((volume(&result) / volume(&initial) - 1.).abs() < 1e-5);
        prop_assert!(result == run());
    })
    .example((0, 50, vec![1000; 5]))
    .runs(8)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-RAIN-MERGE")
    .seed(0xBA72_0002)
    .check();
}
