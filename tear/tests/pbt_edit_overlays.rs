//! Differential linear coverage, clipping and painter's order. Expected codes
//! use the analytic sRGB transfer, independent of the compositor's tables.
use ba_edit::{Grade, compositor::*};
use tear_pbt::prelude::*;

fn encode(v: f64) -> u8 {
    let code = if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    };
    (255. * code).round() as u8
}

#[test]
fn layer_order_and_coverage() {
    let gpu = ba_fluid_gpu::gpu_context::gpu_available().then(|| Gpu::new().unwrap());
    let size = [32, 16];
    let plan = Plan::new(size, size, Grade::default()).unwrap();
    let a = vec![[0., 0., 1., 1.]; 512];
    let frame = Frame {
        a: &a,
        b: &[],
        blend: Blend::Single,
    };
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=255),
            r#gen::u8_range(0..=63),
            r#gen::u8_range(0..=255),
        )),
        |_, (coverage, shift, mix)| {
            let red = f32::from(coverage) / 255.;
            let opacity = f32::from(mix) / 255.;
            let x = i32::from(shift) - 24;
            let first = Layer {
                pixels: vec![[red, 0., 0., red]; 16 * 16].into(),
                size: [16, 16],
                x,
                y: -2,
                scale: 1.,
                opacity: 1.,
            };
            let top = Layer {
                pixels: vec![[0., 1., 0., 1.]; 16 * 16].into(),
                x: 10,
                y: 2,
                opacity,
                ..first.clone()
            };
            let layers = [first, top];
            let cpu = plan.cpu_layers(&frame, &layers).unwrap();
            for (i, j, pixel) in cpu.enumerate_pixels() {
                let r = if (x..x + 16).contains(&(i as i32)) && j < 14 {
                    f64::from(coverage) / 255.
                } else {
                    0.
                };
                let g = if (10..26).contains(&i) && j >= 2 {
                    f64::from(mix) / 255.
                } else {
                    0.
                };
                let expected = [r * (1. - g), g, (1. - g) * (1. - r)].map(encode);
                for (actual, want) in pixel.0.into_iter().zip(expected) {
                    assert!(actual.abs_diff(want) <= 1);
                    if want == 0 || want == 255 {
                        assert_eq!(actual, want);
                    }
                }
            }
            if let Some(gpu) = &gpu {
                let image = gpu
                    .render_layers(&plan, &frame, 32 << 20, &layers)
                    .unwrap()
                    .image;
                for (actual, want) in image.as_raw().iter().zip(cpu.as_raw()) {
                    assert!(actual.abs_diff(*want) <= 1);
                    if *want == 0 || *want == 255 {
                        assert_eq!(actual, want);
                    }
                }
            }
        },
    )
    .property_id("P-EDIT-OVERLAY")
    .title("Clipped Porter-Duff over in linear light, exact endpoints and painter order")
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(32)
    .seed(0x0a1f)
    .example((0, 24, 0))
    .example((255, 24, 0))
    .example((128, 24, 128))
    .example((255, 24, 255))
    .check();
}

#[test]
fn formats_fades_and_clipping() {
    use ba_edit::Project;
    use image::{Rgb, RgbImage, Rgba, Rgba32FImage, RgbaImage};
    use serde_json::json;
    property(r#gen::tuple((r#gen::u8_range(0..=3),r#gen::u8_range(0..=255))),|_,(format,alpha)|{
        let ext=["png","webp","exr","jpg"][usize::from(format)];
        let d=tempfile::tempdir().unwrap();
        let p=Project::open(d.path()).unwrap().with_gpu(false);
        let a=if ext=="jpg" {1.} else {f32::from(alpha)/255.};
        for i in 1..=3 {
            let path=d.path().join(format!("image_{i:02}.{ext}"));
            match ext {
                "exr"=>Rgba32FImage::from_pixel(8,8,Rgba([a,a,a,a])).save(path).unwrap(),
                "jpg"=>RgbImage::from_pixel(8,8,Rgb([255;3])).save(path).unwrap(),
                _=>RgbaImage::from_pixel(8,8,Rgba([255,255,255,alpha])).save(path).unwrap()
            }
        }
        p.init(serde_json::from_value(json!({
            "schema":"baku.edit/1","canvas":[8,8],"rate":[24,1],
            "shots":{"s":{"pick":"a","takes":{"a":{"available":[0,3],"source":{"kind":"solid","rgb":[0,0,0]}}}}},
            "clips":[{"id":"c","shot":"s","at":[0,3]}],
            "overlays":[{"id":"front","at":[0,3],"path":format!("image_##.{ext}"),"first":1,"x":-2,"fade_in":2,"z":10},
                        {"id":"back","at":[0,3],"path":format!("image_01.{ext}"),"x":7,"opacity":0.5,"z":1}]
        })).unwrap()).unwrap();
        let dir=d.path().join("out");
        p.export_take(&dir,None).unwrap();
        for i in 0..3 {
            let img=image::open(dir.join(format!("join-{i}.exr"))).unwrap().into_rgba32f();
            for (x,want) in [(0,a*i as f32/2.),(5,a*i as f32/2.),(6,0.),(7,a*0.5)] {
                let got=img.get_pixel(x,4)[0];
                assert!((got-want).abs()<0.005,"{ext} alpha {alpha} frame {i} x {x}: {got} != {want}");
            }
        }
    }).property_id("P-EDIT-OVERLAY-FORMATS").title("Associated EXR, straight PNG/WebP and opaque JPEG: sequence, hold, fade and clip")
    .seed(0xad06).runs(8).suppress_health_check(HealthCheck::TooSlow)
    .example((0,0)).example((1,128)).example((2,128)).example((3,255)).check();
}
