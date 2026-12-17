//! Moving platen on a 50k-tet muscle block, one readback per capture window.
//! cargo run -p ba-cloth-gpu --release --example indent
use ba_cloth_gpu::{
    Point, Settings,
    softbody::{Cage, PRESETS, SoftSolver},
};
use glam::Vec3;
use std::time::Instant;

fn platen(f: usize) -> [Point; 12] {
    let z = 0.28
        - 0.085
            * ((f as f32 - 60.).abs() / 40.)
                .clamp(0., 1.)
                .mul_add(-1., 1.);
    [
        [-1., -1., 0.],
        [1., -1., 0.],
        [1., 1., 0.],
        [-1., 1., 0.],
        [-0.075, -0.075, z],
        [0.075, -0.075, z],
        [0.075, 0.075, z],
        [-0.075, 0.075, z],
        [-0.075, -0.075, z + 0.2],
        [0.075, -0.075, z + 0.2],
        [0.075, 0.075, z + 0.2],
        [-0.075, 0.075, z + 0.2],
    ]
}
fn main() {
    let corners = [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ]
    .map(|[x, y, z]| {
        [
            (x as f32 - 0.5) * 0.38,
            (y as f32 - 0.5) * 0.339,
            0.003 + z as f32 * 0.259,
        ]
    });
    let faces = [
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let start = Instant::now();
    let cage = Cage::generate(&corners, &faces, 19).unwrap();
    println!(
        "{} nodes, {} tets; cage {:.3}ms",
        cage.nodes.len(),
        cage.tets.len(),
        start.elapsed().as_secs_f64() * 1000.
    );
    let rest = &cage.nodes;
    let volume = cage.volume();
    let run = || {
        let mut solver = SoftSolver::new(
            Cage::explicit(rest.clone(), cage.tets.clone()),
            rest,
            &vec![0.; rest.len()],
            PRESETS[1],
            Settings {
                iterations: 6,
                ..Default::default()
            },
            &platen(0),
            &[
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [4, 5, 9],
                [4, 9, 8],
                [5, 6, 10],
                [5, 10, 9],
                [6, 7, 11],
                [6, 11, 10],
                [7, 4, 8],
                [7, 8, 11],
                [8, 9, 10],
                [8, 10, 11],
            ],
        )
        .unwrap();
        let start = Instant::now();
        let mut samples = Vec::new();
        for f in 1..=120 {
            solver.enqueue(rest, &platen(f)).unwrap();
            if f % solver.capacity() == 0 || f == 120 {
                samples.extend(solver.drain().unwrap());
            }
        }
        println!(
            "{}: {:.3}ms/frame",
            solver.adapter(),
            start.elapsed().as_secs_f64() * 1000. / 120.
        );
        samples
    };
    let first = run();
    let second = run();
    let mut max_diff = 0f32;
    let mut min_gap = f32::INFINITY;
    let mut worst = 0f32;
    let mut min_j = f32::INFINITY;
    for (i, p) in first.iter().enumerate() {
        let height = platen(i + 1)[4][2];
        for (&a, &b) in p.iter().zip(&second[i]) {
            max_diff = max_diff.max(Vec3::from(a).distance(b.into()));
            min_gap = min_gap.min(a[2]);
            if a[0].abs() <= 0.075 && a[1].abs() <= 0.075 {
                min_gap = min_gap.min(height - a[2]);
            }
        }
        let v = cage
            .tets
            .iter()
            .map(|t| {
                let [a, b, c, d] = t.map(|id| Vec3::from(p[id as usize]));
                let dv = (b - a).cross(c - a).dot(d - a) / 6.;
                min_j = min_j.min(dv * cage.tets.len() as f32 / volume);
                f64::from(dv)
            })
            .sum::<f64>() as f32;
        let err = 100. * (v / volume - 1.).abs();
        worst = worst.max(err);
        if i == 59 || i == 119 {
            println!("f{} volume error {:.4}%", i + 1, err);
        }
    }
    println!(
        "worst volume error {worst:.3}%, min J {min_j:.4}, min gap {:.4}mm, repeat {:.6}mm",
        1000. * min_gap,
        1000. * max_diff
    );
    assert_eq!(max_diff, 0.);
    assert!(min_gap >= 0. && worst < 3. && min_j > 0.);
}
