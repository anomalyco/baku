//! `cargo run --release -p ba-blend --example extract -- file.blend [--owned]`
//! One cold index + mesh extraction. Measure process RSS externally.
use ba_blend::Blend;
use std::{env, fs, hint::black_box, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args_os().nth(1).ok_or("provide a blend path")?;
    let owned = env::args_os().any(|arg| arg == "--owned");
    let start = Instant::now();
    let bytes = fs::read(path)?;
    let read = start.elapsed();
    let file = Blend::parse(&bytes)?;
    let index = start.elapsed() - read;
    let (mut meshes, mut vertices, mut corners) = (0, 0, 0);
    if owned {
        for mesh in file.meshes() {
            let mesh = black_box(mesh?);
            meshes += 1;
            vertices += mesh.positions.len();
            corners += mesh.corner_verts.len();
        }
    } else {
        for mesh in file.mesh_buffers() {
            let mesh = black_box(mesh?);
            meshes += 1;
            vertices += mesh.positions.len;
            corners += mesh.corner_verts.len;
        }
    }
    let elapsed = start.elapsed();
    println!(
        "{meshes} meshes, {vertices} vertices, {corners} corners; read {read:?}, index {index:?}, parse + extraction {:?}, total {elapsed:?}",
        elapsed - read
    );
    Ok(())
}
