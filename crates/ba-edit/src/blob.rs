//! Immutable, content-addressed media. Bytes are imported once under
//! `media/blobs/<blake3>` and never aliased to mutable originals.
use crate::*;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const DIR: &str = "media/blobs";

/// Verified location and digests of one imported media file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Blob {
    /// POSIX path relative to the project root: `media/blobs/<blake3>`.
    pub path: String,
    pub blake3: String,
    pub sha256: String,
    pub bytes: u64,
}

fn hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(crate) fn digest(path: &Path) -> Result<(String, String, u64)> {
    stream(
        File::open(path).with_context(|| format!("cannot open {}", path.display()))?,
        io::sink(),
    )
}

fn stream(mut file: impl Read, mut output: impl Write) -> Result<(String, String, u64)> {
    let mut b3 = blake3::Hasher::new();
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; 1 << 17];
    let mut bytes = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        b3.update(&buf[..n]);
        sha.update(&buf[..n]);
        output.write_all(&buf[..n])?;
        bytes += n as u64;
    }
    Ok((
        b3.finalize().to_hex().to_string(),
        format!("{:x}", sha.finalize()),
        bytes,
    ))
}

/// Canonical metadata key for generated ids; callers pass sorted maps.
pub(crate) fn content_id(value: &impl Serialize) -> Result<String> {
    let mut hash = blake3::Hasher::new();
    serde_json::to_writer(&mut hash, value)?;
    Ok(hash.finalize().to_hex().to_string())
}

impl Project {
    /// Stream one confined media file into the immutable store, deduplicating
    /// by content. The source is copied, never linked, so later edits are safe.
    pub(crate) fn ingest(&self, hint: &str) -> Result<Blob> {
        let source = self.media(hint)?;
        let mut temp = self.blob_temp()?;
        let (blake3, sha256, bytes) =
            self.with_file(&source, u64::MAX, |input| stream(input, temp.as_file_mut()))?;
        self.publish_blob(temp, blake3, sha256, bytes)
    }

    fn blob_temp(&self) -> Result<NamedTempFile> {
        let stage = self.local(self.state.join("blobs.tmp"))?;
        fs::create_dir_all(&stage)?;
        Ok(NamedTempFile::new_in(stage)?)
    }

    pub(crate) fn ingest_bytes(&self, data: &[u8]) -> Result<Blob> {
        let mut temp = self.blob_temp()?;
        let (blake3, sha256, bytes) = stream(data, temp.as_file_mut())?;
        self.publish_blob(temp, blake3, sha256, bytes)
    }

    fn publish_blob(
        &self,
        temp: NamedTempFile,
        blake3: String,
        sha256: String,
        bytes: u64,
    ) -> Result<Blob> {
        ensure!(bytes > 0, "refusing empty media");
        let blob = Blob {
            path: format!("{DIR}/{blake3}"),
            blake3,
            sha256,
            bytes,
        };
        let store = self.local(self.root.join(DIR))?;
        fs::create_dir_all(&store)?;
        let target = store.join(&blob.blake3);
        if fs::symlink_metadata(&target).is_ok() {
            self.check_blob(&blob).context("blob store conflict")?;
            return Ok(blob);
        }
        temp.as_file().sync_all()?;
        if let Err(err) = temp.persist_noclobber(&target) {
            if fs::symlink_metadata(&target).is_ok() {
                self.check_blob(&blob).context("blob store conflict")?;
                return Ok(blob);
            }
            return Err(err.error.into());
        }
        ba_data_abi::frames::sync_dir(&store)?;
        Ok(blob)
    }

    /// Look up a pinned media page by its asset hash, without consulting
    /// the current bin or reading pixels. This validates the locator only.
    pub fn asset_blob(&self, hash: &str) -> Result<Blob> {
        let asset: Asset = self.get_page("media", hash)?;
        Self::validate_locator(&asset.blob)?;
        Ok(asset.blob)
    }

    pub(crate) fn validate_locator(blob: &Blob) -> Result<()> {
        ensure!(
            hex64(&blob.blake3) && hex64(&blob.sha256),
            "invalid blob digest"
        );
        ensure!(blob.bytes > 0, "empty blob");
        ensure!(
            blob.path == format!("{DIR}/{}", blob.blake3),
            "mismatched blob locator"
        );
        Ok(())
    }

    /// Verify a locator against the stored bytes and return its canonical
    /// absolute path. Rejects empty, aliased, escaped or mismatched blobs.
    pub fn check_blob(&self, blob: &Blob) -> Result<PathBuf> {
        Self::validate_locator(blob)?;
        let path = self.root.join(&blob.path);
        let (b3, sha, bytes) = self
            .with_file(&path, blob.bytes, |input| stream(input, io::sink()))
            .with_context(|| format!("cannot verify blob {}", blob.path))?;
        ensure!(
            bytes == blob.bytes && b3 == blob.blake3 && sha == blob.sha256,
            "blob content mismatch"
        );
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_asset_uses_checked_metadata_and_scoped_bytes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = Project::open(dir.path())?;
        fs::write(dir.path().join("input"), b"art")?;
        let mut asset = Asset {
            kind: MediaKind::Image,
            origin: "input".into(),
            blob: p.ingest("input")?,
            revision: 0,
            duration_samples: None,
        };
        let hash = p.put_page("media", &asset)?;
        let blob = p.asset_blob(&hash)?;
        assert_eq!(p.read_scoped(&blob.path, 3)?, b"art");
        asset.blob.path = "input".into();
        assert!(p.asset_blob(&p.put_page("media", &asset)?).is_err());
        fs::write(dir.path().join(&blob.path), b"new")?;
        assert!(p.check_blob(&blob).is_err());
        #[cfg(unix)]
        {
            let path = dir.path().join(&blob.path);
            fs::remove_file(&path)?;
            std::os::unix::fs::symlink(dir.path().join("input"), path)?;
            assert!(p.check_blob(&blob).is_err());
            assert!(p.read_scoped(&blob.path, 3).is_err());
        }
        Ok(())
    }

    #[test]
    fn import_once_and_survive_mutation() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().canonicalize()?;
        fs::create_dir(root.join("media"))?;
        let source = root.join("media/take.mov");
        fs::write(&source, b"first take")?;
        let project = Project::open(&root)?;
        let first = project.ingest("media/take.mov")?;
        assert_eq!(first, project.ingest("media/take.mov")?);
        let stored = project.check_blob(&first)?;
        assert_eq!(stored, root.join(&first.path));
        fs::write(&source, b"mutated take")?;
        assert_eq!(fs::read(&stored)?.as_slice(), b"first take");
        assert_eq!(project.check_blob(&first)?, stored);
        assert_ne!(first, project.ingest("media/take.mov")?);
        assert_eq!(fs::read_dir(root.join(DIR))?.count(), 2);
        assert!(project.ingest("media").is_err());
        let mut wrong = first.clone();
        wrong.blake3 = "0".repeat(64);
        wrong.path = format!("{DIR}/{}", wrong.blake3);
        assert!(project.check_blob(&wrong).is_err());
        Ok(())
    }
}
