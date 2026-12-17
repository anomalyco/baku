use anyhow::Result;
use ba_edit::{Grade, compositor::*};

#[test]
fn defaults_and_invalid_grades() -> Result<()> {
    assert_eq!(
        serde_json::to_string(&Grade::default())?,
        r#"{"exposure_milli_ev":0}"#
    );
    for invalid in [
        r#"{"bloom":{"radius":0}}"#,
        r#"{"correction":{"gamma":[1,0,1]}}"#,
        r#"{"correction":{"dither":-1}}"#,
    ] {
        assert!(Plan::new([1, 1], [1, 1], serde_json::from_str(invalid)?).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires native wgpu hardware"]
fn native_compositor() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("{}", gpu.name);
    let a: Vec<_> = (0..256)
        .map(|i| {
            let code = i as f32 / 255.;
            let x = if code < 0.04045 {
                code / 12.92
            } else {
                ((code + 0.055) / 1.055).powf(2.4)
            };
            [x, x, x, 1.]
        })
        .collect();
    let single = Frame {
        a: &a,
        b: &[],
        blend: Blend::Single,
    };
    let cap = 32 << 20;
    let identity = Plan::new([16, 16], [16, 16], Grade::default())?;
    let out = gpu.render(&identity, &single, cap)?;
    for (i, v) in out.image.pixels().enumerate() {
        assert_eq!(v.0, [i as u8; 3]);
    }
    let overlay = [[0.5, 0., 0., 0.5]; 256];
    let frame = Frame {
        a: &a,
        b: &overlay,
        blend: Blend::Over,
    };
    let out = gpu.render(&identity, &frame, cap)?;
    assert_eq!(out.image.get_pixel(15, 15).0, [255, 188, 188]);
    for look in [
        Look::Agx,
        Look::AgxPunchy,
        Look::AgxMediumHighContrast,
        Look::Aces,
    ] {
        let plan = Plan::new(
            [16, 16],
            [35, 11],
            Grade {
                look: Some(look),
                filter: Some(Filter::Mitchell),
                bloom: Some(Bloom {
                    threshold: 0.35,
                    ..Default::default()
                }),
                correction: Some(Correction {
                    dither: 1.,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )?;
        let a = gpu.submit(&plan, &frame, cap)?;
        let b = gpu.submit(&plan, &single, cap)?;
        for (actual, source) in [(b.finish()?, &single), (a.finish()?, &frame)] {
            let cpu = plan.cpu(source)?;
            assert!(
                actual
                    .image
                    .as_raw()
                    .iter()
                    .zip(cpu.as_raw())
                    .all(|(&x, &y)| x.abs_diff(y) <= 1)
            );
            assert_eq!(actual.image, gpu.render(&plan, source, cap)?.image);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the bundled edit codec SDK"]
fn linear_master_preserves_sound_and_record_clock() -> Result<()> {
    use ba_edit::{Project, Timeline};
    use serde_json::json;
    let mut baseline = None;
    for gpu in [false, true] {
        let dir = tempfile::tempdir()?;
        let project = Project::open(dir.path())?.with_gpu(gpu);
        let mut wav = hound::WavWriter::create(
            dir.path().join("bed.wav"),
            hound::WavSpec {
                channels: 1,
                sample_rate: 48000,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        let mut state = 41u32;
        for _ in 0..48000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            wav.write_sample((state >> 16) as i16 / 8)?;
        }
        wav.finalize()?;
        image::Rgba32FImage::from_fn(96, 64, |x, y| {
            image::Rgba([x as f32 / 15., y as f32 / 90., 0.12, 1.])
        })
        .save(dir.path().join("light.exr"))?;
        let timeline: Timeline = serde_json::from_value(json!({
            "schema":"baku.edit/1","canvas":[96,64],"rate":[24,1],
            "shots":{"out":{"pick":"v1","takes":{"v1":{"available":[0,24],"source":{"kind":"solid","rgb":[28,16,140]}}}}},
            "clips":[{"id":"out","shot":"out","at":[0,12]}],
            "stems":[{"id":"bed","source":"bed.wav"}],
            "grade":{"look":"agx","bloom":{"threshold":0.6,"strength":0.25,"radius":6},"correction":{"dither":1.}}
        }))?;
        project.init(timeline)?;
        project.apply(0,"light",serde_json::from_value(json!([
            {"op":"media.set","id":"light","kind":"image","path":"light.exr"},
            {"op":"take.add","shot":"in","take":"v1","media":{"available":[-6,18],"source":{"kind":"image","media":"light"}}},
            {"op":"clip.set","clip":{"id":"in","shot":"in","at":[12,24],"transition":{"kind":"dissolve","left":6,"right":6}}}
        ]))?)?;
        project.build(Some(1))?;
        let build = project.verify(Some(1))?;
        let qa = &build.movies[0].qa;
        assert_eq!(qa.decoded_frames, 24);
        assert_eq!(qa.timing.audio_samples, 48000);
        let lag: Vec<_> = qa.alignment.iter().filter_map(|a| a.lag_samples).collect();
        assert!(!lag.is_empty() && lag.iter().all(|&n| n == 0));
        let sound = (
            build.sound.aac,
            qa.decoded_sound.lufs.unwrap(),
            qa.decoded_sound.true_peak_dbtp.unwrap(),
        );
        println!("gpu={gpu}: {sound:?}, lag={lag:?}");
        assert_eq!(baseline.get_or_insert_with(|| sound.clone()), &sound);
        let warm = project.build(Some(1))?;
        assert!(!warm.aac_encoded && warm.movies[0].segments.iter().all(|s| !s.encoded));
    }
    Ok(())
}
