//! Explicit maintenance of a dedicated frame store. Keep newest receipts
//! first, charging shared blobs only once. No walk on the render hot path.
use crate::{Store, binary, read_receipt_file};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    path::{Path, PathBuf},
};

fn entries(dir: &Path, suffix: &str) -> Result<Vec<PathBuf>> {
    if !dir.try_exists()? {
        return Ok(vec![]);
    }
    ensure!(
        !dir.is_symlink(),
        "linked frame store directory: {}",
        dir.display()
    );
    let mut paths = vec![];
    for file in fs::read_dir(dir)? {
        let file = file?;
        if file.file_type()?.is_file()
            && file
                .file_name()
                .to_str()
                .and_then(|s| s.strip_suffix(suffix))
                .is_some_and(|key| key.len() == 64 && key.bytes().all(|c| c.is_ascii_hexdigit()))
        {
            paths.push(file.path());
        }
    }
    Ok(paths)
}

impl Store {
    fn maintenance(&self) -> Result<File> {
        fs::create_dir_all(&self.root)?;
        Ok(File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.root.join(".ba-maintenance"))?)
    }

    /// Hold a shared lease while consuming blob paths outside `resolve`.
    pub fn pin(&self) -> Result<File> {
        let file = self.maintenance()?;
        file.lock_shared()?;
        Ok(file)
    }

    /// Trim this store's PNGs and receipts to `max_bytes`, returning bytes
    /// retained. Refuse to race a renderer, editor or another maintenance job.
    pub fn prune(&self, max_bytes: u64) -> Result<u64> {
        let lease = self.maintenance()?;
        lease
            .try_lock()
            .context("frame store in use; prune while idle")?;
        self.sweep();
        let blobs_dir = self.root.join("blobs");
        let mut blobs = entries(&blobs_dir, ".png")?;
        blobs.extend(entries(&blobs_dir, ".exr")?);
        let frames_dir = self.root.join("frames");
        let mut receipt_paths = entries(&frames_dir, ".json")?;
        receipt_paths.extend(entries(&frames_dir, &format!(".{}", binary::RECEIPT_EXT))?);
        let mut receipts = Vec::new();
        for path in receipt_paths {
            let meta = path.metadata()?;
            receipts.push((meta.modified()?, path, meta.len()));
        }
        receipts.sort_unstable();
        let mut keep = BTreeSet::new();
        let mut bytes = 0;
        for (_, path, len) in receipts.into_iter().rev() {
            let receipt = read_receipt_file(&path).ok();
            if let Some(r) = receipt
                && path.file_stem().and_then(|s| s.to_str()) == Some(&r.key)
                && let Ok(blob) = self.blob(&r)
                && blob
                    .symlink_metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == r.bytes)
            {
                let add = if keep.contains(&blob) { 0 } else { r.bytes };
                if let Some(next) = len.checked_add(add).and_then(|n| n.checked_add(bytes))
                    && next <= max_bytes
                {
                    bytes = next;
                    keep.insert(blob);
                    continue;
                }
            }
            fs::remove_file(path)?;
        }
        // Drop references first: interrupted pruning can only leave orphans.
        for path in blobs {
            if !keep.contains(&path) {
                fs::remove_file(path)?;
            }
        }
        for path in entries(&self.root.join("leases"), "")? {
            if path.metadata()?.len() == 0 {
                fs::remove_file(path)?;
            }
        }
        Ok(bytes)
    }
}
