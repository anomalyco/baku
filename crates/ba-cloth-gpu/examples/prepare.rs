//! Time CPU topology preparation separately from device and pipeline creation.
//! cargo run --release -p ba-cloth-gpu --example prepare
use ba_cloth_gpu::{PRESETS, Topology};
use std::{hint::black_box, time::Instant};

fn main() {
    for (width, height) in [(128, 49), (200, 100)] {
        let mut rest = vec![];
        let mut pins = vec![];
        let mut triangles = vec![];
        let mut edges = vec![];
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                let j = y * width + (x + 1) % width;
                let t = y as f32 / (height - 1) as f32;
                let a = x as f32 * std::f32::consts::TAU / width as f32;
                let r = 0.185 + 0.105 * t + 0.011 * t * (12. * a).cos();
                rest.push([r * a.cos(), r * a.sin(), 1. - 0.46 * t]);
                pins.push(if y == 0 { 1. } else { 0. });
                edges.push([i, j]);
                if y + 1 < height {
                    edges.push([i, i + width]);
                    triangles.extend([[i, i + width, j + width], [i, j + width, j]]);
                }
            }
        }
        let prepare = || Topology::new(&rest, &triangles, &edges, &pins, PRESETS[2]).unwrap();
        let t = prepare();
        let mut samples = std::array::from_fn::<_, 21, _>(|_| {
            let now = Instant::now();
            let output = black_box(prepare());
            let ms = now.elapsed().as_secs_f64() * 1000.;
            drop(output);
            ms
        });
        samples.sort_by(f64::total_cmp);
        println!(
            "{} vertices, {} triangles, {} edges, {} hinges, {:?} colors: {:.3} ms median",
            rest.len(),
            triangles.len(),
            t.edges,
            t.hinges,
            t.colors(),
            samples[10]
        );
    }
}
