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
            let support = if seed % 2 == 0 { 1e-27 } else { 1. };
            samples[at] = Vec4::new(0.2, 0.4, 0.8, support);
            for (i, c) in inpaint(w as usize, samples).unwrap().iter().enumerate() {
                assert!(c.is_finite() && c.truncate().distance(Vec3::new(0.2, 0.4, 0.8)) < 1e-4);
                assert_eq!(c.w, if i == at { support } else { 0. });
            }
        },
    )
    .property_id("P-TEX-2")
    .title("tile boundaries and sparse push-pull support")
    .check();
}
#[tear_pbt::test(profile = "pr")]
fn illumination() {
    let linear = |v: u8| {
        let s = f64::from(v) / 255.;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let srgb = |v: f64| ((1.055 * v.powf(1. / 2.4) - 0.055) * 255.).round() as u8;
    property(r#gen::u32_range(50..=124), |_, slope| {
        let mut img = RgbaImage::from_fn(128, 32, |x, _| {
            let r = 0.12 + f64::from(x * slope) / (127. * 200.);
            Rgba([srgb(r), srgb(0.58 * r), srgb(0.28 * r), 255])
        });
        let range = |a: &RgbaImage| linear(a[(127, 16)][0]) - linear(a[(0, 16)][0]);
        let before = range(&img);
        delight(&mut img, Lighting::default());
        assert!(range(&img).abs() < 0.45 * before);
        for p in img.pixels() {
            assert!((linear(p[1]) / linear(p[0]) - 0.58).abs() < 0.04);
            assert!((linear(p[2]) / linear(p[0]) - 0.28).abs() < 0.03);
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

// Independent f64 plane intersection plus oriented edge half-space tests.
fn brute(tri: [Vec3; 3], origin: Vec3, dir: Vec3, limit: f32) -> bool {
    let [a, b, c] = tri.map(|v| v.as_dvec3());
    let n = (b - a).cross(c - a);
    let t = (a - origin.as_dvec3()).dot(n) / dir.as_dvec3().dot(n);
    let hit = origin.as_dvec3() + dir.as_dvec3() * t;
    t > 0.
        && t < f64::from(limit)
        && [(a, b), (b, c), (c, a)]
            .iter()
            .all(|&(u, v)| (v - u).cross(hit - u).dot(n) >= 0.)
}
#[tear_pbt::test(profile = "pr")]
fn differential() {
    property(r#gen::u32_range(1..=1_000_000), |_, seed| {
        let mut state = seed;
        let mut rand = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608. - 1.
        };
        let mut point = || Vec3::new(rand(), rand(), rand());
        let tris: Vec<_> = (0..48)
            .map(|_| {
                let c = point();
                [c, c + point() * 0.5, c + point() * 0.5]
            })
            .collect();
        let bvh = Bvh::new(tris.iter().copied());
        for i in 0..24 {
            let origin = point();
            let dir = point().normalize_or_zero();
            let limit = 1.5;
            let expected = tris
                .iter()
                .enumerate()
                .any(|(id, &t)| id != i && brute(t, origin, dir, limit));
            assert_eq!(bvh.blocked(origin, dir, limit, i), expected);
        }
    })
    .property_id("P-TEX-5")
    .title("BVH4 agrees with brute-force f64 ray segments")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn cut_continuity() {
    property(r#gen::u32_range(64..=144), |_, w| {
        let mut image = RgbaImage::from_fn(w, w, |x, y| {
            Rgba([(64 + 128 * x / w) as u8, (64 + 128 * y / w) as u8, 90, 255])
        });
        tile(&mut image);
        // Include the interior splice, not just duplicated endpoints.
        for i in 0..w {
            assert_eq!(image[(i, 0)], image[(i, w - 1)]);
            assert_eq!(image[(0, i)], image[(w - 1, i)]);
            for j in 1..w {
                assert!(image[(j, i)][0].abs_diff(image[(j - 1, i)][0]) < 40);
                assert!(image[(i, j)][1].abs_diff(image[(i, j - 1)][1]) < 40);
            }
        }
    })
    .property_id("P-TEX-6")
    .title("periodic cuts have no interior step on a ramp")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn tangent_normals() {
    property(r#gen::u32_range(2..=12), |_, step| {
        let img = RgbaImage::from_fn(8, 8, |x, y| {
            Rgba([
                80 + (step * y) as u8,
                70 + (step * y) as u8,
                80,
                if x == 0 { 0 } else { 255 },
            ])
        });
        let maps = ba_imaging::texture::png_maps(&img, None, true, false).unwrap();
        let normal = image::load_from_memory(&maps.iter().find(|m| m.0 == "normal.png").unwrap().1)
            .unwrap()
            .into_rgb8();
        for p in normal.pixels() {
            let n = Vec3::from_array(p.0.map(|v| v as f32 / 127.5 - 1.));
            assert!((n.length() - 1.).abs() < 0.01);
        }
        assert!(normal[(4, 4)][1] > 128);
        assert_eq!(normal[(1, 4)][0], 128);
        assert_eq!(normal[(0, 4)].0, [128, 128, 255]);
    })
    .property_id("P-TEX-7")
    .title("unit tangent normals with upward +Y and neutral alpha boundaries")
    .check();
}
