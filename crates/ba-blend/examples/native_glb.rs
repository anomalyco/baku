//! `cargo run --release -p ba-blend --example native_glb -- input.blend output.glb`
use ba_blend::{Blend, glb};
use std::{env, fs::File, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let input = PathBuf::from(args.next().ok_or("missing input.blend")?).canonicalize()?;
    let dest = PathBuf::from(args.next().ok_or("missing output.glb")?);
    let blend = Blend::from_reader(File::open(&input)?, 2 << 30)?;
    let out = File::create_new(&dest)?;
    if let Err(e) = glb::write(&blend, input.parent(), out) {
        let _ = std::fs::remove_file(dest);
        return Err(e.into());
    }
    Ok(())
}
