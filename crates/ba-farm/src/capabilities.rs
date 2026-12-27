//! Compatibility fence for the standalone render lane.
use crate::Hash;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    pub bsg1_schema_hash: Hash,
    pub cycles_worker_version: u32,
    pub ocio_hash: Hash,
    /// Backend selected on this lane. The hardware profile is in the base Caps.
    pub gpu: String,
}

impl Capabilities {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.bsg1_schema_hash == crate::bsg::SCHEMA_HASH
                && self.cycles_worker_version == 1
                && self.ocio_hash != [0; 32]
                && matches!(self.gpu.as_str(), "OPTIX" | "METAL" | "CPU"),
            "incompatible BSG1 capabilities"
        );
        Ok(())
    }
}

/// Fingerprint the packaged config and LUTs independent of the install prefix.
pub fn ocio_hash(executable: &Path) -> Result<Hash> {
    let exe = executable.canonicalize()?;
    let root = exe
        .parent()
        .context("worker directory")?
        .join("colormanagement");
    ensure!(root.join("config.ocio").is_file(), "missing config.ocio");
    let mut hash = Sha256::new();
    hash.update(b"baku/ocio/1");
    let mut dirs = vec![root.clone()];
    let mut files = Vec::new();
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                dirs.push(entry.path());
            } else if kind.is_file() {
                let path = entry.path();
                let name = path
                    .strip_prefix(&root)?
                    .to_str()
                    .context("non-UTF8 LUT path")?
                    .replace('\\', "/");
                files.push((name, path));
            } else {
                anyhow::bail!("unexpected OCIO entry");
            }
        }
    }
    files.sort_unstable();
    let mut buf = [0u8; 64 * 1024];
    for (name, path) in files {
        use std::io::Read;
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        let mut file = std::fs::File::open(path)?;
        let mut file_hash = sha2::Sha256::new();
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file_hash.update(&buf[..n]);
        }
        hash.update(file_hash.finalize());
    }
    Ok(hash.finalize().into())
}
