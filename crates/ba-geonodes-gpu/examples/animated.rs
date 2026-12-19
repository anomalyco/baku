//! Fixed topology animation gate. Submit one input update and a complete
//! evaluation, wait for completion, and time the next frame independently.
//! `cargo run --release -p ba-geonodes-gpu --example animated -- stack`
#[path = "common/surface.rs"]
mod surface;
use ba_geonodes_gpu::*;
use std::time::Instant;

fn main() -> Result<()> {
    let case = std::env::args().nth(1).unwrap_or_else(|| "stack".into());
    ensure!(
        matches!(case.as_str(), "stack" | "scatter"),
        "expected stack or scatter"
    );
    let scatter = case == "scatter";
    let e = Engine::gpu()?;
    let n = if scatter { 32 } else { 101 };
    let base = MeshPrimitive::Grid {
        vertices: [n, n],
        size: Vec2::splat(2.),
    }
    .build(&e)?;
    let mut positions = e.download(&base.positions)?;
    let start = Instant::now();
    let mut batch = None;
    let program = e.prepare(|gpu| {
        let mesh = if scatter {
            base.clone()
        } else {
            Subsurf {
                levels: 3,
                simple: false,
            }
            .apply(gpu, &base)?
        };
        let mesh = if scatter {
            surface::surface(gpu, &mesh)?
        } else {
            Displace {
                texture: Texture::Noise {
                    scale: 2.,
                    detail: 2,
                    roughness: 0.5,
                },
                direction: Direction::Z,
                strength: 0.5,
                midlevel: 0.5,
            }
            .apply(gpu, &mesh)?
        };
        if scatter {
            let points = &batch
                .insert(scatter_density(gpu, &mesh, 22_822.213, 0, 100_000)?)
                .points;
            let cube = MeshPrimitive::Cube {
                size: Vec3::splat(0.1),
            }
            .build(gpu)?;
            realize(
                gpu,
                &instance_on_points(gpu, points, &cube, Mat4::IDENTITY)?,
            )
        } else {
            Mirror {
                axes: [true, false, false],
                bisect: false,
                merge: None,
            }
            .apply(gpu, &mesh)
        }
    })?;
    e.wait()?;
    let prepare_ms = start.elapsed().as_secs_f64() * 1e3;
    let mut times = Vec::new();
    for i in 1..=20 {
        let start = Instant::now();
        positions[0].z = i as f32 * 0.0001;
        e.update(&base.positions, &positions)?;
        program.run()?;
        e.wait()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    if let Some(batch) = batch {
        batch.check_count(&e)?;
    }
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    println!(
        "{} {case}: vertices={} prepare={prepare_ms:.3} ms mean={mean:.4} ms frames={times:.3?}",
        e.adapter_name(),
        program.output().vertex_count()
    );
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(peak) = status.lines().find(|s| s.starts_with("VmHWM:"))
    {
        println!("{peak}");
    }
    Ok(())
}
