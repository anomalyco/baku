//! P-EDIT-GPU. Hardware tests require a real device; the reference properties
//! also run on headless hosts. All generated rasters include odd edge cases.
use ba_edit::{Grade, compositor::*};
use tear_pbt::prelude::*;

fn mono(x: f32) -> [f32; 4] {
    [x, x, x, 1.]
}
fn decode(x: u8) -> f32 {
    let v = x as f32 / 255.;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}
#[test]
fn identity_and_joins() {
    property(r#gen::u8_range(0..=255), |_, seed| {
        let a: Vec<_> = (0..=255u8).map(|i| mono(decode(i ^ seed))).collect();
        let b: Vec<_> = a.iter().copied().rev().collect();
        let plan = Plan::new([16, 16], [16, 16], Grade::default()).unwrap();
        let run = |blend| {
            plan.cpu(&Frame {
                a: &a,
                b: &b,
                blend,
            })
            .unwrap()
        };
        let left = run(Blend::Single);
        for (i, p) in left.pixels().enumerate() {
            assert_eq!(p.0, [i as u8 ^ seed; 3]);
        }
        for join in [Blend::Dip, Blend::Dissolve] {
            assert_eq!(left, run(join(0.)));
            assert_eq!(
                run(join(1.)),
                plan.cpu(&Frame {
                    a: &b,
                    b: &[],
                    blend: Blend::Single
                })
                .unwrap()
            );
        }
        assert!(run(Blend::Dip(0.5)).as_raw().iter().all(|&v| v == 0));
        assert!(plan.check_budget(1).is_err());
        assert!(
            plan.cpu(&Frame {
                a: &a,
                b: &[],
                blend: Blend::Over
            })
            .is_err()
        );
    })
    .property_id("P-EDIT-GPU-1")
    .title("sRGB round trip, exact join endpoints and preflight limits")
    .runs(12)
    .seed(0xbee1)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn tone_and_bloom() {
    property(
        r#gen::tuple((r#gen::u8_range(1..=6), r#gen::u8_range(1..=150))),
        |_, (radius, code)| {
            let size = [17, 13];
            let a = vec![mono(decode(code)); 221];
            let run = |bloom, ev| {
                Plan::new(
                    size,
                    size,
                    Grade {
                        bloom,
                        exposure_milli_ev: ev,
                        ..Default::default()
                    },
                )
                .unwrap()
                .cpu(&Frame {
                    a: &a,
                    b: &[],
                    blend: Blend::Single,
                })
                .unwrap()
            };
            let mut bloom = Bloom {
                radius: u32::from(radius),
                threshold: 2.,
                strength: 1.,
                ..Default::default()
            };
            assert_eq!(run(Some(bloom), 0), run(None, 0));
            bloom.threshold = 0.;
            assert_eq!(
                run(Some(bloom), 0),
                run(None, 1000),
                "normalized blur preserves DC gain"
            );
            let ramp: Vec<_> = (0..512)
                .map(|i| mono(2f32.powf(i as f32 / 16. - 16.)))
                .collect();
            let p = Plan::new(
                [512, 1],
                [512, 1],
                Grade {
                    look: Some(Look::Agx),
                    ..Default::default()
                },
            )
            .unwrap();
            let img = p
                .cpu(&Frame {
                    a: &ramp,
                    b: &[],
                    blend: Blend::Single,
                })
                .unwrap();
            assert!(
                img.as_raw()
                    .as_chunks::<3>()
                    .0
                    .windows(2)
                    .all(|w| (0..3).all(|i| w[0][i] <= w[1][i]))
            );
            assert_eq!(img.get_pixel(511, 0).0, [255; 3]);
        },
    )
    .property_id("P-EDIT-GPU-2")
    .title("AgX neutral monotonicity, clipping, bloom DC and threshold")
    .runs(12)
    .seed(0xbee2)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[test]
fn hardware() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let gpu = Gpu::new().expect("native GPU pipeline");
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=255),
            r#gen::u8_range(1..=31),
            r#gen::u8_range(1..=31),
        )),
        |_, (seed, w, h)| {
            let size = [u32::from(w), u32::from(h)];
            let a: Vec<_> = (0..usize::from(w) * usize::from(h))
                .map(|i| {
                    let x = i as u8 ^ seed;
                    [
                        decode(x),
                        decode(x.rotate_left(3)),
                        decode(255 - x) * 3.,
                        1.,
                    ]
                })
                .collect();
            let b = vec![[0.15, 0.1, 0.04, 0.25]; a.len()];
            let grade = Grade {
                look: [
                    None,
                    Some(Look::Agx),
                    Some(Look::AgxPunchy),
                    Some(Look::AgxMediumHighContrast),
                    Some(Look::Aces),
                ][seed as usize % 5],
                correction: Some(Correction {
                    dither: 1.,
                    vignette: 0.35,
                    gamma: [1.1, 0.97, 1.],
                    ..Default::default()
                }),
                filter: Some(if seed % 2 == 0 {
                    Filter::Mitchell
                } else {
                    Filter::Lanczos3
                }),
                bloom: Some(Bloom {
                    threshold: 0.3,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let p = Plan::new(size, [size[1], size[0]], grade).unwrap();
            let f = Frame {
                a: &a,
                b: &b,
                blend: [
                    Blend::Over,
                    Blend::Dissolve(0.45),
                    Blend::Dip(0.25),
                    Blend::Wipe(size[0] / 2),
                ][seed as usize % 4],
            };
            let g = Frame {
                a: &a,
                b: &[],
                blend: Blend::Single,
            };
            let cap = 32 << 20;
            assert!(gpu.submit(&p, &f, 1).is_err());
            let first = gpu.submit(&p, &f, cap).unwrap();
            let second = gpu.submit(&p, &g, cap).unwrap();
            assert!(gpu.submit(&p, &f, cap).is_err());
            let y = second.finish().unwrap().image;
            let x = first.finish().unwrap().image;
            for (frame, actual) in [(&f, &x), (&g, &y)] {
                let cpu = p.cpu(frame).unwrap();
                assert!(
                    cpu.as_raw()
                        .iter()
                        .zip(actual.as_raw())
                        .all(|(&v, &w)| v.abs_diff(w) <= 1)
                );
                assert_eq!(actual, &gpu.render(&p, frame, cap).unwrap().image);
            }
        },
    )
    .property_id("P-EDIT-GPU-3")
    .title("Two in-flight frames match CPU within one code and repeat exactly")
    .runs(32)
    .seed(0xbee3)
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}
