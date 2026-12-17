//! `cargo run --release -p ba-eval-gpu --example batch`.
//! Warm steady state, including final readback. Compare per-frame submits
//! and one batched submit using the same precompiled topology and palettes.
use anyhow::Result;
use ba_eval_gpu::{Evaluator, Mesh, Modifier};
use glam::{Mat4, Vec3};
use std::{f32::consts::TAU, time::Instant};

fn torus() -> Mesh {
    let mut mesh = Mesh {
        positions: vec![],
        faces: vec![],
        edges: vec![],
    };
    for u in 0..100 {
        for v in 0..50 {
            let (s, c) = (TAU * u as f32 / 100.).sin_cos();
            let (t, d) = (TAU * v as f32 / 50.).sin_cos();
            let r = 1. + 0.25 * d;
            mesh.positions.push([r * c, r * s, 0.25 * t]);
            let a = u * 50 + v;
            let b = (u + 1) % 100 * 50 + v;
            let next = (v + 1) % 50;
            let e = u * 50 + next;
            mesh.edges.extend([[a, b], [a, e]]);
            mesh.faces.push(vec![a, b, (u + 1) % 100 * 50 + next, e]);
        }
    }
    mesh
}

fn compile(mesh: &Mesh, frames: usize) -> Result<Evaluator> {
    let weights = mesh
        .positions
        .iter()
        .map(|p| {
            let w = 0.5 + 0.5 * p[0] / p[0].hypot(p[1]);
            vec![(0, w), (1, 1. - w)]
        })
        .collect();
    let poses = (0..frames)
        .map(|i| {
            let a = 0.35 * (TAU * i as f32 / 100.).sin();
            vec![Mat4::from_rotation_y(-a), Mat4::from_rotation_y(a)]
        })
        .collect();
    Evaluator::new(
        mesh,
        &[
            Modifier::Armature {
                rig_to_mesh: vec![],
                weights,
                poses,
                preserve_volume: true,
            },
            Modifier::Subsurf {
                levels: 2,
                keep_corners: false,
                limit: false,
            },
            Modifier::Smooth {
                factor: 0.5,
                iterations: 2,
                axes: [true; 3],
                corrective: true,
                only_smooth: true,
            },
            Modifier::WeightedNormal {
                weight: 50,
                threshold: 0.01,
                mode: 0,
            },
        ],
        frames,
        768 << 20,
    )
}

fn main() -> Result<()> {
    let mesh = torus();
    let start = Instant::now();
    let mut batch = compile(&mesh, 100)?;
    let prepare = start.elapsed();
    let first = batch.run_frame(0)?;
    assert_eq!(first.positions.len(), 80_000);
    println!("{}; 5000 → 80000 vertices, 100 frames", first.adapter);
    let start = Instant::now();
    for i in 0..100 {
        std::hint::black_box(batch.run_frame(i)?);
    }
    let pass1 = start.elapsed();

    let sample = batch.run()?;
    assert_eq!(sample.positions[..80_000], first.positions);
    assert_eq!(sample.normals[..80_000], first.normals);
    assert!(
        Vec3::from_array(sample.positions[25 * 80_000 + 500])
            .distance(Vec3::from_array(first.positions[500]))
            > 1e-4
    );
    let mid = batch.run_frame(25)?;
    assert_eq!(sample.positions[25 * 80_000..26 * 80_000], mid.positions);
    assert_eq!(sample.normals[25 * 80_000..26 * 80_000], mid.normals);
    let start = Instant::now();
    let output = batch.run()?;
    let pass2 = start.elapsed();
    assert_eq!(output.positions, sample.positions);
    assert_eq!(output.normals, sample.normals);
    println!("single ×100: {pass1:?}, batch setup: {prepare:?}, batch: {pass2:?}, deterministic");
    Ok(())
}
