//! Names the garment solver by its sources, so cached frames of another one are stale.
use std::path::{Path, PathBuf};

fn main() {
    let dir = Path::new("src/garment");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("reading src/garment")
        .map(|entry| entry.expect("reading src/garment").path())
        .collect();
    files.sort();
    let mut hash = blake3::Hasher::new();
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
        let bytes = std::fs::read(&file).expect("reading a garment source");
        hash.update(file.file_name().unwrap().as_encoded_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    println!("cargo:rustc-env=GARMENT_REVISION={}", hash.finalize());
}
