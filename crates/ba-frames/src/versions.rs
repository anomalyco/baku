//! Short-lived proof of which exact file versions passed content validation.
//! Scope the serialized set to the previously verified build. Never apply it
//! to unpinned renderer output.
use anyhow::{Result, ensure};
use std::{collections::HashSet, path::Path, sync::Mutex};

type Token = [u8; 32];

#[derive(Default)]
pub struct Versions {
    previous: HashSet<Token>,
    checked: Mutex<HashSet<Token>>,
}

impl Versions {
    pub(crate) fn has_previous(&self) -> bool {
        !self.previous.is_empty()
    }

    pub fn unchanged(&self, path: &Path, expected: &str) -> bool {
        token(path, path, expected).is_some_and(|v| self.previous.contains(&v))
    }

    /// Check that a previously verified input did not change during a
    /// private copy. An unknown version requires hashing the copy.
    pub fn copy(&self, source: &Path, stage: &Path, expected: &str) -> Result<bool> {
        let before = token(source, source, expected);
        let len = std::fs::copy(source, stage)?;
        ensure!(len == stage.metadata()?.len(), "short private copy");
        Ok(before.is_some_and(|v| self.previous.contains(&v))
            && before == token(source, source, expected))
    }

    /// Record a private staging file under its eventual name. Only the
    /// parent directory is renamed at publication, not the file itself.
    pub fn published(&self, stage: &Path, dest: &Path, expected: &str) {
        if let Some(v) = token(stage, dest, expected) {
            self.checked.lock().unwrap().insert(v);
        }
    }

    pub fn restore(bytes: &[u8]) -> Result<Self> {
        let (tokens, rest) = bytes.as_chunks::<32>();
        ensure!(rest.is_empty(), "truncated validation set");
        Ok(Self {
            previous: tokens.iter().copied().collect(),
            ..Default::default()
        })
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let mut values: Vec<_> = self.checked.lock().unwrap().iter().copied().collect();
        values.sort_unstable();
        values.into_flattened()
    }

    /// The expected digest comes from the caller's independent proof. A
    /// failed check or a change during I/O must never seed a later hit.
    pub fn verify(
        &self,
        path: &Path,
        expected: &str,
        check: impl Fn() -> Result<()>,
    ) -> Result<()> {
        // Several frames may restore the same missing blob in parallel.
        // Revalidate an atomic replacement instead of recording the old
        // version against the new bytes. Bound retries under active writes.
        for _ in 0..4 {
            let Some(before) = token(path, path, expected) else {
                return check();
            };
            if !self.previous.contains(&before) {
                check()?;
                if Some(before) != token(path, path, expected) {
                    continue;
                }
            }
            self.checked.lock().unwrap().insert(before);
            return Ok(());
        }
        anyhow::bail!("changed during verification: {}", path.display())
    }
}

#[cfg(unix)]
fn token(path: &Path, name: &Path, expected: &str) -> Option<Token> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::MetadataExt;
    let m = path.symlink_metadata().ok()?;
    // ctime changes on an in-place edit even if mtime is restored. Do not
    // use second-resolution metadata, symlinks or non-regular files.
    if !m.is_file() || m.ctime_nsec() == 0 || m.ino() == 0 {
        return None;
    }
    let mut hash = Sha256::new();
    hash.update(b"validated-file:v1");
    for v in [
        m.dev(),
        m.ino(),
        m.len(),
        m.mtime() as u64,
        m.mtime_nsec() as u64,
        m.ctime() as u64,
        m.ctime_nsec() as u64,
    ] {
        hash.update(v.to_le_bytes());
    }
    hash.update(expected.as_bytes());
    hash.update([0]);
    hash.update(name.as_os_str().as_encoded_bytes());
    Some(hash.finalize().into())
}

// std's Windows metadata exposes last-write time but not change time.
// Retain full content checks wherever the stronger identity is unavailable.
#[cfg(not(unix))]
fn token(_: &Path, _: &Path, _: &str) -> Option<Token> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, fs};

    #[test]
    fn concurrent_restore_never_memoizes_unchecked_bytes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("frame");
        fs::write(&file, b"original")?;
        let versions = Versions::default();
        let digest = crate::file_hash(&file)?;
        let once = Cell::new(false);
        versions.verify(&file, &digest, || {
            ensure!(crate::file_hash(&file)? == digest, "changed");
            if !once.replace(true) {
                crate::atomic(&file, b"original")?;
            }
            Ok(())
        })?;
        let warm = Versions::restore(&versions.snapshot())?;
        crate::atomic(&file, b"modified")?;
        assert!(
            warm.verify(&file, &digest, || {
                ensure!(crate::file_hash(&file)? == digest, "changed");
                Ok(())
            })
            .is_err()
        );
        Ok(())
    }
}
