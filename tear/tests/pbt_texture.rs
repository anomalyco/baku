use ba_imaging::texture::{Bvh, Homography, Lighting, delight, inpaint, tile};
use glam::{Vec3, Vec4};
use image::{Rgba, RgbaImage};
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn rectification() {
    property(
        r#gen::tuple((
            r#gen::u32_range(1..=300),
            r#gen::u32_range(0..=1024),
            r#gen::u32_range(0..=1024),
        )),
        |_, (skew, x, y)| {
            let s = skew as f64;
            let corners = [[s, 0.], [1100., s], [970., 940.], [0., 800.]];
            let h = Homography::new(corners).unwrap();
            for (input, expected) in [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
                .into_iter()
                .zip(corners)
            {
                let p = h.map(input);
                assert!((p[0] - expected[0]).hypot(p[1] - expected[1]) < 0.5);
            }
            let p = [x as f64 / 1024., y as f64 / 1024.];
            let q = h.inverse().map(h.map(p));
            assert!((p[0] - q[0]).hypot(p[1] - q[1]) * 1024. < 0.5);
        },
    )
    .property_id("P-TEX-1")
    .title("projective corner and round-trip accuracy")
    .check();
}
#[tear_pbt::test(profile = "pr")]
fn seams_and_holes() {
    property(
        r#gen::tuple((
            r#gen::u32_range(5..=65),
            r#gen::u32_range(5..=65),
            r#gen::u32_range(1..=255),
        )),
        |_, (w, h, seed)| {
            let mut img = RgbaImage::from_fn(w, h, |x, y| {
                Rgba([(x * seed) as u8, (y * seed) as u8, (x * y) as u8, 255])
            });
            tile(&mut img);
            for x in 0..w {
                assert_eq!(img[(x, 0)], img[(x, h - 1)])
            }
            for y in 0..h {
                assert_eq!(img[(0, y)], img[(w - 1, y)])
            }
            let mut samples = vec![Vec4::ZERO; (w * h) as usize];
            let at = (seed % (w * h)) as usize;
            samples[at] = Vec4::new(0.2, 0.4, 0.8, 1.);
            for (i, c) in inpaint(w as usize, samples).unwrap().iter().enumerate() {
                assert!(c.is_finite() && c.truncate().distance(Vec3::new(0.2, 0.4, 0.8)) < 1e-4);
                assert_eq!(c.w, if i == at { 1. } else { 0. });
            }
        },
    )
    .property_id("P-TEX-2")
    .title("tile boundaries and sparse push-pull support")
    .check();
}
#[tear_pbt::test(profile = "pr")]
fn illumination() {
    property(r#gen::u32_range(50..=124), |_, slope| {
        let mut img = RgbaImage::from_fn(128, 32, |x, _| {
            let r = 60 + x * slope / 127;
            Rgba([r as u8, (r * 3 / 4) as u8, (r / 2) as u8, 255])
        });
        let range = |img: &RgbaImage| f32::from(img[(127, 16)][0]) - f32::from(img[(0, 16)][0]);
        let before = range(&img);
        delight(&mut img, Lighting::default());
        assert!(range(&img).abs() < before * 0.45);
        for p in img.pixels() {
            assert!((p[0] as f32 / p[2] as f32 - 2.).abs() < 0.1);
            assert!((p[1] as f32 / p[0] as f32 - 0.75).abs() < 0.04);
        }
    })
    .property_id("P-TEX-3")
    .title("illumination attenuation without hue shift")
    .check();
}
#[tear_pbt::test(profile = "pr")]
fn visibility() {
    property(
        r#gen::tuple((r#gen::u32_range(1..=99), r#gen::usize_range(7..=70))),
        |_, (depth, count)| {
            let z = depth as f32 / 100.;
            let tri = |x, z| {
                [
                    Vec3::new(x - 1., -1., z),
                    Vec3::new(x + 1., -1., z),
                    Vec3::new(x, 1., z),
                ]
            };
            let mut faces = vec![tri(0., z)];
            for i in 0..count {
                faces.push(tri(2. + i as f32, z * 0.5))
            }
            let bvh = Bvh::new(faces.clone());
            assert!(!bvh.blocked(Vec3::ZERO, Vec3::Z, z * 0.9, usize::MAX));
            assert!(bvh.blocked(Vec3::ZERO, Vec3::Z, 1., usize::MAX));
            assert!(!bvh.blocked(Vec3::ZERO, Vec3::Z, 1., 0));
            faces.push(tri(0., z * 0.8));
            assert!(Bvh::new(faces).blocked(Vec3::ZERO, Vec3::Z, 1., 0));
        },
    )
    .property_id("P-TEX-4")
    .title("segment visibility is monotone under adding blockers")
    .check();
}
