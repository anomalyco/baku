//! Reproducible GPU bake timing, including preparation, pipelines and readback.
//! cargo run -p ba-rigid-gpu --release --example pile -- 1000 10000 50000
use ba_rigid_gpu::{Body, Settings, Shape, solve};
use glam::Vec3;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let (device, queue) = gpu();
    for arg in std::env::args().skip(1) {
        let n: usize = arg.parse()?;
        let width = (n as f64).cbrt().floor() as usize;
        let mut bodies = vec![Body::new(
            Shape::Box {
                half: Vec3::new(30., 30., 0.05),
            },
            Vec3::new(0., 0., -0.05),
            0.,
        )];
        for i in 0..n {
            let p = Vec3::new(
                (i % width) as f32,
                (i / width % width) as f32,
                (i / (width * width)) as f32,
            );
            bodies.push(Body::new(
                Shape::Box {
                    half: Vec3::splat(0.1),
                },
                p * 0.22 + Vec3::Z,
                1.,
            ));
        }
        let s = Settings::default();
        let start = Instant::now();
        let poses = solve(&device, &queue, &bodies, s)?;
        let elapsed = start.elapsed().as_secs_f64();
        let row = poses.last().unwrap();
        let low = row[1..]
            .iter()
            .map(|p| p.position.z)
            .fold(f32::INFINITY, f32::min);
        let high = row[1..]
            .iter()
            .map(|p| p.position.z)
            .fold(f32::NEG_INFINITY, f32::max);
        println!(
            "{n} boxes: {elapsed:.4} s / {} frames = {:.4} ms/frame, final z range {low:.4}..{high:.4}",
            s.frames,
            elapsed * 1000. / s.frames as f64
        );
    }
    Ok(())
}

#[path = "../tests/common/mod.rs"]
mod common;
use common::gpu;
