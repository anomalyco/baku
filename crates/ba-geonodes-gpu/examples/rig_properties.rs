//! Batch runner for the independent Tear workspace (see pbt_native_rigs.rs).
//!
//! Modes `curve`, `pose` and `malformed` run the P-AN-1, P-AN-2 and P-AN-4
//! cases from `cases.rs`. Mode `parity` (P-AN-3) compares a shaped mesh
//! deformed by a resident palette/program on a real hardware GPU against the
//! CPU backend for both LBS and DQS. There is no CPU fallback: if no hardware
//! adapter exists the runner prints an explicit skip marker and exits
//! successfully.

#[path = "rig_properties/cases.rs"]
mod cases;
use ba_geonodes_gpu::{Armature, Engine, Mat4, Mesh, Quat, Result, Topology, Vec3, anyhow, ensure};
use std::collections::HashMap;

const PARITY_TOLERANCE: f32 = 1e-5;

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn unit(state: &mut u64) -> f32 {
    ((splitmix(state) >> 40) as f32) / ((1u64 << 24) as f32)
}

fn range(state: &mut u64, low: f32, high: f32) -> f32 {
    low + (high - low) * unit(state)
}

fn checked_axis(state: &mut u64) -> Vec3 {
    loop {
        let v = Vec3::new(
            range(state, -1.0, 1.0),
            range(state, -1.0, 1.0),
            range(state, -1.0, 1.0),
        );
        if v.length_squared() > 1e-4 {
            return v.normalize();
        }
    }
}

struct Scene {
    basis: Vec<Vec3>,
    topology: Topology,
    deltas: Vec<Vec<Vec3>>,
    weights: Vec<Vec<(u32, f32)>>,
    bone_count: usize,
}

fn scene(seed: u64) -> Scene {
    let mut state = seed ^ 0x6a09_e667_f3bc_c909;
    let rows = 4 + (splitmix(&mut state) % 5) as usize;
    let cols = 5 + (splitmix(&mut state) % 5) as usize;
    let count = rows * cols;

    let mut basis = Vec::with_capacity(count);
    for row in 0..rows {
        let y = -1.0 + 2.0 * row as f32 / (rows - 1) as f32;
        for col in 0..cols {
            let angle = std::f32::consts::TAU * col as f32 / cols as f32;
            let radius = 0.75 + 0.18 * (state as u32 % 997) as f32 / 997.0;
            basis.push(Vec3::new(
                radius * angle.cos(),
                y + 0.05 * (angle * 2.0).sin(),
                radius * angle.sin(),
            ));
        }
    }

    let mut topology = Topology::default();
    for row in 0..rows - 1 {
        for col in 0..cols {
            let next = (col + 1) % cols;
            let a = (row * cols + col) as u32;
            let b = (row * cols + next) as u32;
            let c = ((row + 1) * cols + next) as u32;
            let d = ((row + 1) * cols + col) as u32;
            topology.push(&[a, b, c, d]);
        }
    }

    let shape_count = 1 + ((splitmix(&mut state) % 3) as usize);
    let mut deltas = Vec::with_capacity(shape_count);
    for key in 0..shape_count {
        let mut delta = Vec::with_capacity(count);
        for vertex in 0..count {
            let scale = 0.06 + 0.11 * unit(&mut state);
            let direction = if (vertex + key) % 5 == 0 {
                Vec3::new(scale, -scale * 0.4, scale * 0.7)
            } else {
                Vec3::new(
                    range(&mut state, -scale, scale),
                    range(&mut state, -scale, scale),
                    range(&mut state, -scale, scale),
                )
            };
            delta.push(direction);
        }
        deltas.push(delta);
    }

    let bone_count = 2 + ((splitmix(&mut state) % 3) as usize);
    let weights = (0..count)
        .map(|vertex| {
            if vertex % 11 == 0 {
                return Vec::new();
            }
            (0..bone_count)
                .map(|bone| (bone as u32, 0.1 + unit(&mut state)))
                .collect()
        })
        .collect();

    Scene {
        basis,
        topology,
        deltas,
        weights,
        bone_count,
    }
}

fn palette(state: &mut u64, bone_count: usize) -> Vec<Mat4> {
    (0..bone_count)
        .map(|_| {
            let axis = checked_axis(state);
            let angle = range(state, -2.2, 2.2);
            let translation = Vec3::new(
                range(state, -1.2, 1.2),
                range(state, -1.2, 1.2),
                range(state, -1.2, 1.2),
            );
            let scale = range(state, 0.75, 1.3);
            Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_axis_angle(axis, angle),
                translation,
            )
        })
        .collect()
}

fn coefficients(state: &mut u64, shape_count: usize) -> Vec<f32> {
    let mut coefficients: Vec<f32> = (0..shape_count).map(|_| range(state, -0.8, 1.4)).collect();
    if coefficients.iter().all(|value| value.abs() < 0.05) {
        coefficients[0] = 1.0;
    }
    coefficients
}

fn streams(e: &Engine, mesh: &Mesh) -> Result<(Vec<Vec3>, Vec<Vec3>)> {
    mesh.validate()?;
    let positions = e
        .download(&mesh.positions)?
        .into_iter()
        .map(|p| p.truncate())
        .collect();
    let normals = e
        .download(&mesh.normals)?
        .into_iter()
        .map(|n| n.truncate())
        .collect();
    Ok((positions, normals))
}

fn check_parity(
    cpu: &Engine,
    gpu: &Engine,
    expected: &Mesh,
    actual: &Mesh,
    seed: u64,
    dqs: bool,
    sample: usize,
) -> Result<()> {
    ensure!(
        expected.topology == actual.topology,
        "seed {seed} dqs={dqs} sample {sample}: topology mismatch"
    );
    let (want_pos, _) = streams(cpu, expected)?;
    let (got_pos, got_normals) = streams(gpu, actual)?;
    // With arbitrarily folded quads the normal's condition number is
    // unbounded. Test each stage against the CPU on identical inputs:
    // full skinning from the original basis, normals from the GPU positions.
    let reference = Mesh::new(cpu, &got_pos, (*expected.topology).clone(), &[])?;
    let (_, want_normals) = streams(cpu, &reference)?;
    ensure!(
        want_pos.len() == got_pos.len() && want_normals.len() == got_normals.len(),
        "seed {seed} dqs={dqs} sample {sample}: stream length mismatch"
    );
    let mut worst_position = 0.0f32;
    let mut worst_normal = 0.0f32;
    for (i, (a, b)) in want_pos.iter().zip(&got_pos).enumerate() {
        ensure!(
            a.is_finite() && b.is_finite(),
            "seed {seed} dqs={dqs} sample {sample}: non-finite position at vertex {i}: {a:?} vs {b:?}"
        );
        let error = a.distance(*b);
        ensure!(
            error < PARITY_TOLERANCE,
            "seed {seed} dqs={dqs} sample {sample}: position vertex {i} differs by {error:.9} (cpu {a:?}, gpu {b:?})"
        );
        worst_position = worst_position.max(error);
    }
    for (i, (a, b)) in want_normals.iter().zip(&got_normals).enumerate() {
        ensure!(
            a.is_finite() && b.is_finite(),
            "seed {seed} dqs={dqs} sample {sample}: non-finite normal at vertex {i}: {a:?} vs {b:?}"
        );
        let error = a.distance(*b);
        ensure!(
            error < PARITY_TOLERANCE,
            "seed {seed} dqs={dqs} sample {sample}: normal vertex {i} differs by {error:.9} (cpu {a:?}, gpu {b:?})"
        );
        worst_normal = worst_normal.max(error);
    }
    ensure!(
        worst_position < PARITY_TOLERANCE && worst_normal < PARITY_TOLERANCE,
        "seed {seed} dqs={dqs} sample {sample}: max position error {worst_position:.9}, max normal error {worst_normal:.9}"
    );
    Ok(())
}

fn run_parity(seed: u64, gpu: &Engine) -> Result<()> {
    let cpu = Engine::cpu();
    let scene = scene(seed);
    let cpu_mesh = Mesh::new(&cpu, &scene.basis, scene.topology.clone(), &[])?;
    let gpu_mesh = Mesh::new(gpu, &scene.basis, scene.topology.clone(), &[])?;

    let mut state = seed ^ 0xbb67_ae85_84ca_a73b;
    let samples = [
        (
            palette(&mut state, scene.bone_count),
            coefficients(&mut state, scene.deltas.len()),
        ),
        (
            palette(&mut state, scene.bone_count),
            coefficients(&mut state, scene.deltas.len()),
        ),
    ];

    for dqs in [false, true] {
        let armature = Armature {
            bones: vec![Mat4::IDENTITY; scene.bone_count],
            weights: scene.weights.clone(),
            dual_quaternion: dqs,
        };
        let mut cpu_program = armature.prepare_deform(&cpu, &cpu_mesh, &scene.deltas)?;
        let mut gpu_program = armature.prepare_deform(gpu, &gpu_mesh, &scene.deltas)?;
        let mut previous: Option<Vec<Vec3>> = None;
        for (sample, (bones, coefficients)) in samples.iter().enumerate() {
            let cpu_out = cpu_program.run(&cpu, bones, coefficients)?.to_owned();
            let gpu_out = gpu_program.run(gpu, bones, coefficients)?.to_owned();
            gpu.wait()?;
            check_parity(&cpu, gpu, &cpu_out, &gpu_out, seed, dqs, sample)?;
            let positions = cpu
                .download(&cpu_out.positions)?
                .into_iter()
                .map(|p| p.truncate())
                .collect::<Vec<_>>();
            if let Some(previous) = &previous {
                let moved = previous
                    .iter()
                    .zip(&positions)
                    .map(|(a, b)| (*a - *b).length())
                    .fold(0.0f32, f32::max);
                ensure!(
                    moved > 1e-4,
                    "seed {seed} dqs={dqs}: updated palette/coefficients did not change the mesh"
                );
            }
            previous = Some(positions);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or_else(|| anyhow!("missing property"))?;

    let mut seeds = Vec::new();
    for arg in args {
        seeds.push(arg.parse::<u64>()?);
    }
    ensure!(!seeds.is_empty(), "no seeds supplied");
    if mode != "parity" {
        let run: fn(u64) = match &mode[..] {
            "curve" => cases::curve,
            "pose" => cases::pose,
            "malformed" => cases::malformed,
            _ => return Err(anyhow!("unknown rig case")),
        };
        for seed in &seeds {
            run(*seed);
        }
        println!("ok {mode}: {}", seeds.len());
        return Ok(());
    }
    let gpu = match Engine::gpu() {
        Ok(engine) => engine,
        Err(error) => {
            println!("skip parity: hardware GPU unavailable: {error:#}");
            return Ok(());
        }
    };
    let mut errors = HashMap::new();
    for seed in &seeds {
        if let Err(error) = run_parity(*seed, &gpu) {
            errors.insert(*seed, format!("{error:#}"));
        }
    }
    ensure!(errors.is_empty(), "parity failures: {:?}", errors);
    println!("ok parity: {} ({})", seeds.len(), gpu.adapter_name());
    Ok(())
}
