//! A one-process native benchmark driver. Run under /usr/bin/time -l (macOS)
//! or -v (Linux) to include the VM, BSG build and .blend writer in peak RSS.
use anyhow::{Context, Result};
use serde_json::json;
use std::{env, path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let path = PathBuf::from(args.next().context("script.js required")?).canonicalize()?;
    let root = PathBuf::from(args.next().context("output directory required")?).canonicalize()?;
    let params = json!({"path":path,"root":root,"params":{"blend":root.join("scene.blend"),"glb":root.join("scene.glb"),"image":root.join("screen.png")}});
    let dir = tempfile::tempdir()?;
    let start = Instant::now();
    let mut result = ba_native_script::execute(dir.path(), "script.run", &params)?;
    result["wall_seconds"] = json!(start.elapsed().as_secs_f64());
    println!("{result}");
    Ok(())
}
