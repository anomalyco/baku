//! Release CLI benchmark. Supply the ba executable and a NEW scratch directory.
//! Generates all media locally. A second project is the independent cold oracle.
use anyhow::{Context, Result, ensure};
use ba_edit::{Build, Profile, Project, Timeline, codec, color};
use font8x8::{BASIC_FONTS, UnicodeFonts};
use image::{Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command, time::Instant};

const W: u32 = 1920;
const H: u32 = 1080;
const FRAMES: u32 = 1890;
const SAMPLES: usize = 3_780_000;
const S4: [u32; 2] = [1410, 1560];

fn media(dir: &Path) -> Result<()> {
    // A sky and a receding grid; create all inputs with Rust encoders.
    let sky = RgbImage::from_fn(W, H, |x, y| {
        let u = x as f32 / 960. - 1.;
        let v = y as f32 / 540. - 1.;
        let dist = (u * u * 3.16 + (v + 0.26).powi(2)).sqrt();
        let halo = (-dist * 3.).exp();
        let ring = (-((dist - 0.43) * 135.).abs()).exp();
        let fog = (-((v - 0.15) * 5.).abs()).exp();
        let grid = if v > 0.16
            && ((u * 7. / (v - 0.14)).sin().abs() < 0.018 || (8. / (v - 0.14)).sin().abs() < 0.028)
        {
            0.44 * (v - 0.16)
        } else {
            0.
        };
        let light = halo + fog * 0.45 + ring;
        Rgb([
            (5. + light * 45. + grid * 30.) as u8,
            (10. + light * 143. + grid * 95.) as u8,
            (24. + light * 184. + grid * 140.) as u8,
        ])
    });
    sky.save(dir.join("darkline.png"))?;
    image::imageops::flip_horizontal(&sky).save(dir.join("s2.jpg"))?;
    image::imageops::flip_vertical(&sky).save(dir.join("s5.webp"))?;
    image::Rgb32FImage::from_fn(W, H, |x, y| {
        Rgb(sky.get_pixel(x, y).0.map(|c| (c as f32 / 255.).powf(2.2)))
    })
    .save(dir.join("s1.exr"))?;
    fs::create_dir(dir.join("anim"))?;
    // Keep motion in every GOP: a cold run must encode all 1,890 frames.
    for i in 0..FRAMES {
        let a = i as f32 * 0.041;
        let mark = RgbaImage::from_fn(240, 160, |x, y| {
            let dx = x as f32 * 4. - 480. - 232. * a.cos();
            let dy = y as f32 * 4. - 330. - 232. * a.sin();
            let r = (dx * dx + dy * dy).sqrt();
            Rgba([
                145,
                255,
                251,
                (255. * (12. - r).clamp(0., 1.) + 160. * (-r / 26.).exp()) as u8,
            ])
        });
        mark.save(dir.join(format!("anim/mark_{i:04}.png")))?;
    }
    RgbaImage::from_fn(1360, 340, |x, y| {
        let dx = (x as f32 - 680.).abs() - 654.;
        let dy = (y as f32 - 170.).abs() - 144.;
        let d = 26. - dx.max(0.).hypot(dy.max(0.));
        if d < 2. {
            Rgba([88, 203, 224, (d.max(0.) * 100.) as u8])
        } else {
            Rgba([8, 24, 42, 210])
        }
    })
    .save(dir.join("panel.png"))?;
    for (version, accent) in [(1, [100, 241, 244, 255]), (2, [255, 152, 84, 255])] {
        let mut text = RgbaImage::new(2560, 440);
        for (i, c) in format!("darkline.film/v{version}").chars().enumerate() {
            let glyph = BASIC_FONTS.get(c).unwrap();
            let color = if i < 13 { [240, 248, 255, 255] } else { accent };
            for (y, row) in glyph.into_iter().enumerate() {
                for x in 0..8 {
                    if row & (1 << x) != 0 {
                        for j in 0..17 {
                            for k in 0..17 {
                                text.put_pixel(
                                    135 + 145 * i as u32 + 17 * x + k,
                                    151 + 17 * y as u32 + j,
                                    Rgba(color),
                                );
                            }
                        }
                    }
                }
            }
        }
        // Supersample in associated alpha so the edge color stays straight.
        let text = RgbaImage::from_fn(1280, 220, |x, y| {
            let mut pixel = Rgba([0; 4]);
            let mut hits = 0;
            for dx in 0..2 {
                for dy in 0..2 {
                    let sample = text.get_pixel(x * 2 + dx, y * 2 + dy);
                    if sample[3] != 0 {
                        pixel = *sample;
                        hits += 1;
                    }
                }
            }
            pixel[3] = (255 * hits / 4) as u8;
            pixel
        });
        text.save(dir.join(format!("url-v{version}.png")))?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut wav = hound::WavWriter::create(dir.join("score.wav"), spec)?;
    let mut state = 10u32;
    for i in 0..SAMPLES {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let t = i as f64 / 48_000.;
        let beat = (-8. * (t % 0.5)).exp();
        let sample = (t * 1382.3).sin() * 2300.
            + beat * ((t * 345.6).sin() * 5500. + (state as i32 >> 20) as f64);
        wav.write_sample(sample as i16)?;
    }
    wav.finalize()?;
    Ok(())
}

fn url(version: u8) -> Value {
    json!({"op":"overlay.set","id":"url","at":S4,"path":format!("url-v{version}.png"),"x":320,"y":670,"fade_in":6,"fade_out":6,"z":10})
}

fn setup(dir: &Path, version: u8) -> Result<Project> {
    let p = Project::open(dir)?;
    let mut t: Timeline = serde_json::from_value(json!({
        "schema":"baku.edit/1","canvas":[W,H],"rate":[24,1],
        "stems":[{"id":"score","source":"score.wav","role":"music"}],
        "overlays":[
            {"id":"mark","at":[0,FRAMES],"path":"anim/mark_####.png","x":480,"y":70,"scale":4,"z":2},
            {"id":"panel","at":S4,"path":"panel.png","x":280,"y":610,"opacity":0.8,"fade_in":4,"fade_out":4,"z":5}
        ]
    }))?;
    let mut start = 0;
    for (i, (path, end)) in [
        ("s1.exr", 470),
        ("s2.jpg", 940),
        ("darkline.png", 1410),
        ("darkline.png", 1560),
        ("s5.webp", FRAMES),
    ]
    .into_iter()
    .enumerate()
    {
        let id = format!("s{}", i + 1);
        t.shots.insert(id.clone(),serde_json::from_value(json!({"pick":"a","takes":{"a":{"available":[0,end-start],"source":{"kind":"raster","path":path}}}}))?);
        t.clips.push(serde_json::from_value(
            json!({"id":id,"shot":id,"at":[start,end]}),
        )?);
        start = end;
    }
    p.init(t)?;
    p.apply(0, "place", vec![serde_json::from_value(url(version))?])?;
    Ok(p)
}

fn build(ba: &Path, dir: &Path, label: &str) -> Result<Build> {
    let now = Instant::now();
    let output = Command::new(ba)
        .args(["edit", "build", "--project"])
        .arg(dir)
        .output()?;
    let wall = now.elapsed();
    ensure!(
        output.status.success(),
        "{} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let value: Value = serde_json::from_slice(&output.stdout)?;
    let b: Build = serde_json::from_slice(&fs::read(value["proof"].as_str().context("proof")?)?)?;
    let m = &b.movies[0];
    let n: u32 = m
        .segments
        .iter()
        .filter(|s| s.encoded)
        .map(|s| s.at[1] - s.at[0])
        .sum();
    let lags: Vec<_> =
        m.qa.alignment
            .iter()
            .filter_map(|a| a.lag_samples)
            .collect();
    ensure!(!lags.is_empty() && lags.iter().all(|&l| l == 0));
    ensure!(m.qa.decoded_frames == FRAMES && m.qa.timing.audio_samples == SAMPLES as u64);
    println!(
        "{label} {wall:?}: {n} encoded, {} copied; {} zero-lag windows, {:?} LUFS {:?} dBTP",
        FRAMES - n,
        lags.len(),
        m.qa.decoded_sound.lufs,
        m.qa.decoded_sound.true_peak_dbtp
    );
    Ok(b)
}

fn decode(dir: &Path, b: &Build, saves: Option<(&Path, &str)>) -> Result<(blake3::Hash, Vec<f32>)> {
    let video = Profile::Sdr.video(&Project::open(dir)?.snapshot()?);
    let path = dir
        .join("masters")
        .join(&b.generation)
        .join(&b.movies[0].file);
    let mut hash = blake3::Hasher::new();
    let sound = codec::decode(&path, video, FRAMES, SAMPLES, |i, planes| {
        for plane in planes {
            hash.update(plane);
        }
        if let Some((folder, prefix)) = saves
            && [1410, 1413, 1416, 1485, 1554, 1557, 1559].contains(&i)
        {
            color::to_rgb(video.size, planes, false)?
                .save(folder.join(format!("{prefix}-{i}.png")))?;
        }
        Ok(())
    })?;
    Ok((hash.finalize(), sound))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(args.len() == 2, "usage: overlay_swap <ba> <new-dir>");
    let ba = Path::new(&args[0]);
    let root = Path::new(&args[1]);
    fs::create_dir(root)?;
    let dir = root.join("film");
    let cold = root.join("cold");
    for path in [&dir, &cold] {
        fs::create_dir(path)?;
        media(path)?;
    }
    let p = setup(&dir, 1)?;
    setup(&cold, 2)?;
    let before = build(ba, &dir, "cold v1")?;
    ensure!(before.movies[0].segments.iter().all(|s| s.encoded));
    p.apply(1, "swap", vec![serde_json::from_value(url(2))?])?;
    let dirty = build(ba, &dir, "dirty v2")?;
    let oracle = build(ba, &cold, "cold v2")?;
    ensure!(!dirty.aac_encoded && dirty.remixed.is_empty() && before.sound.aac == dirty.sound.aac);
    ensure!(dirty.movies[0].sha256 == oracle.movies[0].sha256);
    let mut encoded = 0;
    for (a, b) in before.movies[0]
        .segments
        .iter()
        .zip(&dirty.movies[0].segments)
    {
        ensure!(a.at == b.at);
        if b.encoded {
            ensure!(b.at[0] >= S4[0] && b.at[1] <= S4[1]);
            encoded += b.at[1] - b.at[0];
        } else {
            ensure!(a.payload == b.payload && a.recipe == b.recipe);
        }
    }
    ensure!(encoded == 150);
    let verify = Command::new(ba)
        .args(["edit", "verify", "--project"])
        .arg(&dir)
        .output()?;
    ensure!(
        verify.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let (_, v1) = decode(&dir, &before, Some((root, "v1")))?;
    let (hash, v2) = decode(&dir, &dirty, Some((root, "v2")))?;
    let (reference, audio) = decode(&cold, &oracle, None)?;
    ensure!(hash == reference && v1 == v2 && v2 == audio && audio.len() == 2 * SAMPLES);
    println!(
        "PASS: verified, identical decoded frames {hash}, exact stereo samples, master {}",
        dirty.movies[0].sha256
    );
    Ok(())
}
