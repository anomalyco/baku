//! Compare a saved .blend against a dev-77 reference, or benchmark a warm
//! 120-frame playback with a final GPU fence. See examples/rig_oracle/.
use anyhow::{Context, Result, ensure};
use ba_anim::rig::Rig;
use ba_data_abi::blend::Blend;
use ba_geonodes_gpu::{AnimatedRig, Engine, Vec3};
use serde::Deserialize;
use std::{collections::HashMap, env, fs, time::Instant};

#[derive(Deserialize)]
struct Oracle {
    armature: String,
    meshes: Vec<String>,
    frames: Vec<Sample>,
}
#[derive(Deserialize)]
struct Sample {
    frame: i32,
    bones: HashMap<String, [f32; 16]>,
    vertices: HashMap<String, Vec<f32>>,
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let path = args.next().context("expected .blend path")?;
    let reference = args
        .next()
        .context("expected oracle.json or --bench ARMATURE MESH...")?;
    let oracle = if reference == "--bench" {
        Oracle {
            armature: args.next().context("missing armature")?,
            meshes: args.collect(),
            frames: vec![],
        }
    } else {
        serde_json::from_slice(&fs::read(&reference)?)?
    };
    ensure!(!oracle.meshes.is_empty(), "no skinned mesh");
    let rig = {
        let bytes = fs::read(path)?;
        let file = Blend::parse(&bytes)?;
        Rig::read(
            &file,
            &oracle.armature,
            &oracle.meshes.iter().map(String::as_str).collect::<Vec<_>>(),
        )?
    };
    let engine = Engine::gpu()?;
    let mut player = AnimatedRig::prepare(&engine, rig)?;
    println!(
        "{} {} bones={} vertices={} shapes={}",
        engine.adapter_name(),
        oracle.armature,
        player.rig().pose().channels().len(),
        player
            .rig()
            .skins()
            .iter()
            .map(|s| s.basis.len())
            .sum::<usize>(),
        player
            .rig()
            .skins()
            .iter()
            .map(|s| s.deltas.len())
            .sum::<usize>()
    );
    if reference == "--bench" {
        let mut times = [0.0; 5];
        for elapsed in &mut times {
            player.evaluate(0.0)?;
            engine.wait()?;
            let start = Instant::now();
            for frame in 1..=120 {
                player.evaluate(frame as f32)?;
            }
            engine.wait()?;
            *elapsed = start.elapsed().as_secs_f64() * 1e3;
        }
        println!("120 frames (ms) {times:.3?}");
        times.sort_by(f64::total_cmp);
        println!("median {:.3} ms", times[2]);
        if let Ok(status) = fs::read_to_string("/proc/self/status")
            && let Some(line) = status.lines().find(|s| s.starts_with("VmHWM:"))
        {
            println!("{line}");
        }
        return Ok(());
    }

    ensure!(
        oracle
            .frames
            .iter()
            .map(|s| s.frame)
            .eq([1, 30, 60, 90, 120]),
        "missing required samples"
    );
    let mut max_bone = 0f32;
    let mut max_vert = 0f32;
    for sample in oracle.frames {
        let (frame, meshes) = player.evaluate(sample.frame as f32)?;
        ensure!(
            !frame.bones.is_empty() && frame.bones.len() == sample.bones.len(),
            "bone count"
        );
        let mut worst = ("", 0f32);
        for (bone, matrix) in player.rig().pose().armature().bones.iter().zip(frame.bones) {
            let expected = sample
                .bones
                .get(&bone.name)
                .context("missing oracle bone")?;
            ensure!(
                matrix.is_finite() && expected.iter().all(|x| x.is_finite()),
                "invalid bone"
            );
            let error = matrix
                .to_cols_array()
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            if error > worst.1 {
                worst = (&bone.name, error)
            }
            if error >= 1e-4 && env::var_os("RIG_VERBOSE").is_some() {
                eprintln!(
                    "{} err={error:.8} actual={:?} expected={expected:?}",
                    bone.name,
                    matrix.to_cols_array()
                );
            }
            max_bone = max_bone.max(error);
        }
        let mut worst_mesh = ("", 0f32);
        for (name, mesh) in oracle.meshes.iter().zip(meshes) {
            let expected = sample
                .vertices
                .get(name)
                .with_context(|| format!("missing oracle mesh {name}"))?;
            let positions = engine.download(&mesh.positions)?;
            ensure!(
                !positions.is_empty() && expected.len() == positions.len() * 3,
                "{name} expected {} vs {} vertices",
                expected.len() / 3,
                positions.len()
            );
            for (p, e) in positions.iter().zip(expected.as_chunks::<3>().0) {
                let error = p.truncate().distance(Vec3::from_slice(e));
                ensure!(error.is_finite(), "nonfinite vertex");
                if error > worst_mesh.1 {
                    worst_mesh = (name.as_str(), error);
                }
                max_vert = max_vert.max(error);
            }
        }
        println!(
            "frame={} worst bone={worst:?} mesh={worst_mesh:?}",
            sample.frame
        );
    }
    println!("max_bone_err={max_bone:.9} max_vert_err={max_vert:.9}");
    ensure!(
        max_bone < 1e-4 && max_vert < 1e-4,
        "native rig differential exceeded 1e-4"
    );
    Ok(())
}
