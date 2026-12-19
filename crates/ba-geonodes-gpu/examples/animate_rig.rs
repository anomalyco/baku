//! Streaming animated armature benchmark with a resident bone palette.
//! `cargo run -p ba-geonodes-gpu --example animate_rig -- dqs`
#[path = "common/rig.rs"]
mod rig;

use ba_geonodes_gpu::{Engine, Mat4, Result, Vec4, anyhow, ensure};
use std::time::Instant;

const FRAMES: usize = 100;

fn main() -> Result<()> {
    let mode = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow!("expected lbs or dqs"))?;
    let dqs = match mode.as_str() {
        "lbs" => false,
        "dqs" => true,
        other => return Err(anyhow!("unknown mode {other}; expected lbs or dqs")),
    };
    let e = Engine::gpu()?;
    let (base, armature) = rig::rig(&e, true, dqs)?;
    let prep_start = Instant::now();
    let (program, mut palette) = armature.prepare_animated(&e, &base)?;
    e.wait()?;
    let prepare_ms = prep_start.elapsed().as_secs_f64() * 1e3;

    let angle =
        |frame: usize| 0.35 * (std::f64::consts::TAU * (frame - 1) as f64 / FRAMES as f64).sin();
    let start = Instant::now();
    for frame in 1..=FRAMES {
        let a = angle(frame) as f32;
        palette.update(&e, &[Mat4::from_rotation_y(-a), Mat4::from_rotation_y(a)])?;
        program.run()?;
    }
    e.wait()?;
    let avg_ms = start.elapsed().as_secs_f64() * 1e3 / FRAMES as f64;

    let hwm = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|line| line.starts_with("VmHWM:"))
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "VmHWM: n/a".to_owned());
    println!(
        "{} mode={mode} vertices={} frames={FRAMES} prepare_ms={prepare_ms:.3} avg_frame_ms={avg_ms:.4}",
        e.adapter_name(),
        program.output().vertex_count()
    );
    println!("{hwm}");

    let mut sample = |frame: usize| -> Result<Vec<Vec4>> {
        let a = angle(frame) as f32;
        palette.update(&e, &[Mat4::from_rotation_y(-a), Mat4::from_rotation_y(a)])?;
        program.run()?;
        e.wait()?;
        e.download(&program.output().positions)
    };
    let plus = sample(26)?;
    let minus = sample(76)?;
    let max_delta = plus
        .iter()
        .zip(&minus)
        .map(|(a, b)| (*a - *b).truncate().length())
        .fold(0.0f32, f32::max);
    ensure!(max_delta > 1e-3, "animated poses did not diverge");
    println!(
        "proof frame26=({:.4},{:.4},{:.4}) frame76=({:.4},{:.4},{:.4}) max_delta={max_delta:.4}",
        plus[0].x, plus[0].y, plus[0].z, minus[0].x, minus[0].y, minus[0].z
    );
    Ok(())
}
