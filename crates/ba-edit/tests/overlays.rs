use anyhow::{Result, ensure};
use ba_edit::{Grade, Project, Timeline, compositor::*};
use image::{Rgb, RgbImage};
use serde_json::json;

fn timeline() -> Result<Timeline> {
    Ok(serde_json::from_value(json!({
        "schema":"baku.edit/1","canvas":[96,64],"rate":[24,1],
        "shots":{"base":{"pick":"a","takes":{"a":{"available":[0,102],"source":{"kind":"solid","rgb":[0,0,0]}}}}},
        "clips":[{"id":"clip","shot":"base","at":[0,102]}]
    }))?)
}

#[test]
fn overlay_paths_and_op_contract() -> Result<()> {
    let d = tempfile::tempdir()?;
    let p = Project::open(d.path())?;
    p.init(timeline()?)?;
    let apply = |path: &str| {
        p.apply(
            0,
            "place",
            serde_json::from_value(json!([
                {"op":"overlay.set","id":"o","path":path,"at":[2,7]}
            ]))
            .unwrap(),
        )
    };
    for bad in [
        "../out.png",
        "/tmp/out.png",
        "C:/out.png",
        "./bad.png",
        "bad\\x.png",
        "missing.png",
    ] {
        assert!(apply(bad).is_err());
    }
    #[cfg(unix)]
    {
        let outside = tempfile::tempdir()?;
        let file = outside.path().join("x.png");
        RgbImage::new(4, 4).save(&file)?;
        std::os::unix::fs::symlink(file, d.path().join("file.png"))?;
        std::os::unix::fs::symlink(outside.path(), d.path().join("dir"))?;
        assert!(apply("file.png").is_err());
        assert!(apply("dir/x.png").is_err());
        assert!(
            serde_json::to_value(p.snapshot()?)?
                .get("overlays")
                .is_none()
        );
    }
    RgbImage::new(4, 4).save(d.path().join("ok.png"))?;
    apply("ok.png")?;
    let snapshot = p.snapshot()?;
    let o = &snapshot.overlays[0];
    assert_eq!((o.x, o.y, o.scale, o.opacity, o.z), (0, 0, 1., 1., 0));
    let count = |r| {
        snapshot
            .window(Some(r), None, None, 16)
            .unwrap()
            .items
            .iter()
            .filter(|item| matches!(item, ba_edit::Item::Overlay { .. }))
            .count()
    };
    assert_eq!([count([0, 2]), count([2, 7]), count([7, 8])], [0, 1, 0]);
    p.apply(
        1,
        "remove",
        serde_json::from_value(json!([{"op":"overlay.remove","id":"o"}]))?,
    )?;
    assert!(p.snapshot()?.overlays.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires bundled edit codec SDK"]
fn live_swap_across_a_gop_boundary() -> Result<()> {
    let d = tempfile::tempdir()?;
    let p = Project::open(d.path())?.with_gpu(false);
    p.init(timeline()?)?;
    let paint = |i: u32, c: u8| {
        RgbImage::from_pixel(96, 64, Rgb([c; 3])).save(d.path().join(format!("card_{i:02}.png")))
    };
    paint(1, 255)?;
    paint(2, 128)?;
    p.apply(
        0,
        "place",
        serde_json::from_value(json!([
            {"op":"overlay.set","id":"o","path":"card_##.png","first":1,"at":[47,49]}
        ]))?,
    )?;
    let before = p.build(None)?;
    paint(2, 192)?;
    assert!(p.verify(None).is_err());
    let dirty = p.build(None)?;
    p.verify(None)?;
    assert_eq!(
        dirty.movies[0]
            .segments
            .iter()
            .map(|s| s.encoded)
            .collect::<Vec<_>>(),
        [false, true, false]
    );
    assert_eq!(
        before.movies[0].segments[0].payload,
        dirty.movies[0].segments[0].payload
    );
    assert_ne!(
        before.movies[0].segments[1].payload,
        dirty.movies[0].segments[1].payload
    );
    assert_eq!(before.sound.aac, dirty.sound.aac);
    assert!(!dirty.aac_encoded);
    Ok(())
}

#[test]
#[ignore = "requires native wgpu hardware"]
fn native_layers() -> Result<()> {
    let gpu = Gpu::new()?;
    let size = [1920, 1080];
    let plan = Plan::new(size, size, Grade::default())?;
    let linear = |v: u32| {
        let s = (v % 256) as f32 / 255.;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let a: Vec<_> = (0..size[0] * size[1])
        .map(|i| {
            let x = i % size[0];
            [linear(x), linear(i / size[0]), linear(x * 7), 1.]
        })
        .collect();
    let frame = Frame {
        a: &a,
        b: &[],
        blend: Blend::Single,
    };
    let pixels: Vec<_> = (0..721 * 521)
        .map(|i| {
            let alpha = (i % 256) as f32 / 255.;
            [alpha, 0.17 * alpha, 0., alpha]
        })
        .collect();
    let layer = Layer {
        pixels: pixels.into(),
        size: [721, 521],
        scale: 1.25,
        x: -39,
        y: 59,
        opacity: 0.73,
    };
    let top = Layer {
        x: 750,
        y: 373,
        opacity: 1.,
        scale: 1.,
        ..layer.clone()
    };
    let layers = [layer, top];
    let cpu = plan.cpu_layers(&frame, &layers)?;
    let actual = gpu.render_layers(&plan, &frame, 1536 << 20, &layers)?.image;
    let mut squared = 0u64;
    let mut max = 0;
    let mut diff = actual.clone();
    for ((out, &x), &y) in diff
        .as_mut()
        .iter_mut()
        .zip(actual.as_raw())
        .zip(cpu.as_raw())
    {
        let delta = x.abs_diff(y);
        max = max.max(delta);
        squared += u64::from(delta).pow(2);
        *out = delta.saturating_mul(255);
    }
    let psnr = 10. * (255. * 255. * actual.as_raw().len() as f64 / squared as f64).log10();
    println!(
        "{} overlay PSNR {psnr:.6} dB max {max}, squared error {squared}",
        gpu.name
    );
    ensure!(max <= 1 && psnr >= 60.);
    for x in 0..1920 {
        assert_eq!(actual.get_pixel(x, 0).0, [x as u8, 0, (x * 7) as u8]);
    }
    for i in (0..721 * 521).step_by(256) {
        let (x, y) = (750 + i % 721, 373 + i / 721);
        if x >= 870 {
            assert_eq!(actual.get_pixel(x, y).0, [x as u8, y as u8, (x * 7) as u8]);
        }
    }
    if let Some(dir) = std::env::var_os("BA_OVERLAY_PROOF") {
        let dir = std::path::Path::new(&dir);
        cpu.save(dir.join("cpu.png"))?;
        actual.save(dir.join("gpu.png"))?;
        diff.save(dir.join("diff.png"))?;
    }
    Ok(())
}
