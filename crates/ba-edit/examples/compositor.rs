//! cargo run -p ba-edit --release --example compositor -- [frames] [proof-directory]
//! Two held EXR plates: file generation and decoding are outside frame timing.
use anyhow::{Result, ensure};
use ba_edit::{Grade, compositor::*};
use image::{Rgba, Rgba32FImage};
use std::{fs, path::Path, time::Instant};

fn plate([w, h]: Size, night: bool) -> Rgba32FImage {
    Rgba32FImage::from_fn(w, h, |x, y| {
        let u = x as f32 / w as f32;
        let v = y as f32 / h as f32;
        let (sun, sky, hot) = if night {
            (0.68, [0.07, 0.34, 0.66], [0.36, 0.9, 1.])
        } else {
            (0.32, [0.99, 0.24, 0.08], [1., 0.56, 0.13])
        };
        let water = v > 0.68;
        let yy = if water { 1.36 - v } else { v };
        let ripple = if water {
            0.018 * (v * 470. + u * 22.).sin() + 0.009 * (v * 280. + u * 65.).cos()
        } else {
            0.
        };
        let r = ((u - sun + ripple) * 1.778).hypot(yy - 0.415);
        let mut rgb = [0.; 4];
        for i in 0..3 {
            let sky = sky[i] * (0.035 + yy.powi(3) * 3.) + 0.025 * (2 - i) as f32;
            rgb[i] = sky + hot[i] * (0.046 / (r + 0.018) + if r < 0.105 { 7. } else { 0. });
        }
        for j in 0..5 {
            let z = j as f32;
            let t = u * (9. + z * 2.7) + z * 2.1;
            let ridge = 0.43
                + 0.062 * z
                + 0.075 * t.sin()
                + 0.021 * (t * 2.8).cos()
                + 0.008 * (t * 6.7).sin()
                + 0.002 * (t * 32.).sin();
            if yy > ridge {
                for i in 0..3 {
                    rgb[i] = (0.008 + sky[i] * 0.15) * (1. - z * 0.205) + 0.002 * i as f32;
                }
            }
        }
        if water {
            for c in &mut rgb[..3] {
                *c *= 0.52 + ripple * 6.;
            }
        }
        rgb[3] = 1.;
        Rgba(rgb)
    })
}

fn main() -> Result<()> {
    let count = std::env::args()
        .nth(1)
        .map(|x| x.parse())
        .transpose()?
        .unwrap_or(120u32);
    ensure!(count >= 2, "need two frames");
    let proof = std::env::args().nth(2);
    let gpu = Gpu::new()?;
    println!("{}", gpu.name);
    let temp = tempfile::tempdir()?;
    for (src, dst) in [([3840, 2160], [1920, 1080]), ([1920, 1080], [3840, 2160])] {
        let load = |night| -> Result<Vec<f32>> {
            let path = temp.path().join("plate.exr");
            plate(src, night).save(&path)?;
            Ok(image::open(path)?.into_rgba32f().into_raw())
        };
        let a = load(false)?;
        let b = load(true)?;
        let plan = Plan::new(
            src,
            dst,
            Grade {
                look: Some(Look::Agx),
                bloom: Some(Bloom {
                    threshold: 0.7,
                    ..Default::default()
                }),
                correction: Some(Correction {
                    dither: 1.,
                    vignette: 0.3,
                    saturation: 1.12,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )?;
        let frame = |t| Frame {
            a: bytemuck::cast_slice(&a),
            b: bytemuck::cast_slice(&b),
            blend: Blend::Dissolve(t),
        };
        let render = |f: &Frame<'_>| gpu.render(&plan, f, 1536 << 20);
        let probe = render(&frame(0.25))?;
        ensure!(
            probe.image == render(&frame(0.25))?.image,
            "nondeterministic"
        );
        let mut cpu = 0.;
        let mut wall = 0.;
        let mut kernel = 0.;
        let mut samples = Vec::new();
        let mut max = 0;
        let mut err = 0u64;
        for first in (0..count).step_by(2) {
            let start = Instant::now();
            let range = first..count.min(first + 2);
            let batch = range
                .clone()
                .map(|i| gpu.submit(&plan, &frame(i as f32 / (count - 1) as f32), 1536 << 20))
                .collect::<Result<Vec<_>>>()?;
            let outputs = batch
                .into_iter()
                .map(Pending::finish)
                .collect::<Result<Vec<_>>>()?;
            wall += start.elapsed().as_secs_f64();
            for (i, out) in range.zip(outputs) {
                let f = frame(i as f32 / (count - 1) as f32);
                let start = Instant::now();
                let reference = plan.cpu(&f)?;
                cpu += start.elapsed().as_secs_f64();
                kernel += out.kernel_ms.unwrap_or(f64::NAN);
                samples.extend(out.kernel_ms);
                for (&x, &y) in reference.as_raw().iter().zip(out.image.as_raw()) {
                    let d = x.abs_diff(y);
                    max = max.max(d);
                    err += u64::from(d).pow(2);
                }
                if let Some(dir) = proof.as_deref() {
                    let root = Path::new(dir);
                    fs::create_dir_all(root)?;
                    if i == count / 4 {
                        out.image.save(root.join(format!("after-{}.png", dst[1])))?;
                        Plan::new(src, dst, Grade::default())?
                            .cpu(&f)?
                            .save(root.join(format!("before-{}.png", dst[1])))?;
                    }
                    if dst[1] == 1080 {
                        fs::write(root.join(format!("{i:03}.rgb")), out.image.as_raw())?;
                    }
                }
            }
        }
        let n = f64::from(count);
        let psnr = 10. * (255. * 255. * n * f64::from(dst[0] * dst[1] * 3) / err as f64).log10();
        println!(
            "{src:?} -> {dst:?} n={count} CPU {:.3}ms GPU {:.3}ms kernel {:.3}ms {:.2}fps speedup {:.2}x PSNR {psnr:.3} max={max} repeat=exact",
            cpu * 1000. / n,
            wall * 1000. / n,
            kernel / n,
            1000. * n / kernel,
            cpu / wall
        );
        if !samples.is_empty() {
            samples.sort_by(f64::total_cmp);
            let median = samples[samples.len() / 2];
            println!(
                "kernel p50 {median:.3} ms ({:.1} fps), p95 {:.3} ms",
                1000. / median,
                samples[samples.len() * 95 / 100]
            );
        }
        ensure!(max <= 1 && psnr > 55., "parity failed");
    }
    Ok(())
}
