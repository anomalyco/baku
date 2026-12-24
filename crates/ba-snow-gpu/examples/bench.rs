//! Shovel-through-deep-snow benchmark: `bench [cell_mm] [frames] [size_m]`.
//! `BA_SNOW_TIMINGS=1` adds GPU time per pass.
use ba_fluid_gpu::collider::{ColliderKeyframe, ColliderShape};
use ba_snow_gpu::*;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut next = |default: f32| args.next().map_or(Ok(default), |a| a.parse::<f32>());
    let (cell, frames, size) = (next(10.0)? * 1e-3, next(48.0)? as u32, next(1.6)?);
    let half = size * 0.5;
    let blade = SnowCollider::new(
        "blade",
        ColliderShape::Box {
            center: [0.0, -half - 0.1, 0.2],
            half_extents: [0.23, 0.012, 0.2],
        },
    )
    .keys(vec![
        ColliderKeyframe {
            frame: 0,
            translation: [0.0, 0.0, 0.08],
            rotation: [-0.2588, 0.0, 0.0, 0.9659],
        },
        ColliderKeyframe {
            frame: frames as i32,
            translation: [0.0, size * 0.8, 0.08],
            rotation: [-0.2588, 0.0, 0.0, 0.9659],
        },
    ])
    .grip(0.12, 10.0);
    let ground = SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    );
    let s = half + 0.4;
    let mut session = SnowSession::new(SnowSceneConfig {
        solver: SnowConfig {
            cell,
            min: [-s, -s, -0.1],
            max: [s, s, 1.4],
            colliders: vec![ground, blade],
            ..Default::default()
        },
        volumes: vec![Volume {
            shape: VolumeShape::Box {
                min: [-half, -half, 0.0],
                max: [half, half, 0.3],
            },
            velocity: [0.0; 3],
            material: 0,
            at_rest: true,
        }],
        powder: Some(PowderConfig::default()),
        ..Default::default()
    })?;
    println!("particles {}", session.solver().stats().blocks);
    let mut sum = std::collections::BTreeMap::new();
    let (mut sim, mut out, mut work) = (0.0, 0.0, 0.0);
    let start = Instant::now();
    for f in 1..=frames {
        let t = Instant::now();
        let mut stats = session.step()?;
        let a = t.elapsed().as_secs_f64() * 1e3;
        let frame = session.frame()?;
        let b = t.elapsed().as_secs_f64() * 1e3 - a;
        stats.timings = session.solver().stats().timings.clone();
        work += f64::from(stats.substeps) * f64::from(stats.active);
        sim += a;
        out += b;
        for (l, ms) in &stats.timings {
            *sum.entry(*l).or_insert(0.0) += ms;
        }
        if f % 8 == 0 || f == 1 {
            println!(
                "f{f} sim {a:.1} ms mesh+readback {b:.1} ms steps {} sorts {} points {} active {} blocks {}/{} grid {} vmax {:.2} limited {} tris {} air {}",
                stats.substeps,
                stats.sorts,
                stats.particles,
                stats.active,
                stats.active_blocks,
                stats.blocks,
                stats.grid_blocks,
                stats.max_speed,
                stats.limited,
                frame.mesh.indices.len() / 3,
                frame.air.len()
            );
        }
    }
    let n = f64::from(frames);
    println!(
        "mean sim {:.2} ms, mesh+readback {:.2} ms, wall {:.2} s for {frames} frames",
        sim / n,
        out / n,
        start.elapsed().as_secs_f64()
    );
    println!("{:.3} ns per moving point and step", sim * 1e6 / work);
    for (l, ms) in sum {
        println!("  {l:<10} {:.3} ms/frame", ms / n);
    }
    Ok(())
}
