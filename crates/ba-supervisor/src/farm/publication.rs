//! Home-only file publication. Staging, statistics and encoding finish before
//! any destination is replaced. A checksummed intent covers the unavoidable
//! interval between the first and last rename, including process death.
use crate::{durable, process::FileLock};
use ba_protocol::platform::replace_file;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

#[derive(Serialize, Deserialize)]
struct File {
    target: PathBuf,
    staged: PathBuf,
    backup: Option<PathBuf>,
    digest: [u8; 32],
}

#[derive(Default, Serialize, Deserialize)]
struct Intent {
    committed: bool,
    #[serde(default)]
    areas: Vec<PathBuf>,
    #[serde(default)]
    retired: Vec<(PathBuf, PathBuf)>,
    files: Vec<File>,
}

fn sync_parent(path: &Path) -> io::Result<()> {
    durable::sync_dir(path.parent().ok_or(io::ErrorKind::InvalidInput)?)
}

fn digest(path: &Path) -> io::Result<[u8; 32]> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(fs::File::open(path)?)?;
    Ok(*hasher.finalize().as_bytes())
}

fn temporary(parent: &Path, source: &Path) -> io::Result<tempfile::TempPath> {
    let mut file = tempfile::Builder::new()
        .prefix(".baku-publish-")
        .tempfile_in(parent)?;
    io::copy(&mut fs::File::open(source)?, file.as_file_mut())?;
    file.as_file().sync_all()?;
    Ok(file.into_temp_path())
}

impl Intent {
    fn persist(&self, path: &Path) -> io::Result<()> {
        let mut data = serde_json::to_vec(self)?;
        data.extend_from_slice(blake3::hash(&data).as_bytes());
        durable::write_atomic(path, &data)
    }

    fn recover(path: &Path) -> io::Result<()> {
        let data = match fs::read(path) {
            Ok(data) => data,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let Some((payload, checksum)) = data.split_at_checked(data.len().saturating_sub(32)) else {
            return Err(io::ErrorKind::InvalidData.into());
        };
        if blake3::hash(payload).as_bytes() != checksum {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid farm publication journal",
            ));
        }
        let intent: Self = serde_json::from_slice(payload)?;
        for file in intent.files.iter().rev() {
            // Removing the whole output directory also removes its private
            // staging area. There is then no mutation or directory to sync.
            if !file
                .target
                .parent()
                .ok_or(io::ErrorKind::InvalidData)?
                .try_exists()?
            {
                continue;
            }
            // An untouched staging name means the rename didn't happen.
            // Never undo a subsequent user edit at a former destination.
            if !intent.committed
                && !file.staged.try_exists()?
                && file.target.try_exists()?
                && !file.target.is_symlink()
                && digest(&file.target)? == file.digest
            {
                if let Some(backup) = &file.backup {
                    if backup.try_exists()? {
                        replace_file(backup, &file.target)?;
                    }
                } else {
                    fs::remove_file(&file.target)?;
                }
            }
            for private in [Some(&file.staged), file.backup.as_ref()]
                .into_iter()
                .flatten()
            {
                match fs::remove_file(private) {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
            sync_parent(&file.target)?;
        }
        if !intent.committed {
            for (target, backup) in &intent.retired {
                if backup.try_exists()? && !target.try_exists()? && !target.is_symlink() {
                    replace_file(backup, target)?;
                    sync_parent(target)?;
                }
            }
        }
        for area in &intent.areas {
            match fs::remove_dir_all(area) {
                Ok(()) => sync_parent(area)?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        durable::remove_file(path)
    }
}

/// Run after reaping a failed renderer. Another session may already be
/// finishing its own transaction; never inspect the journal without the lock.
pub fn recover(root: &Path) -> io::Result<()> {
    let dir = super::private_dir(root)?;
    let _guard = FileLock::acquire(&dir.join("finish.lock"))?;
    Intent::recover(&dir.join("finish.journal"))
}

/// Names come exclusively from the local actor. One short publication lock
/// also serializes overlapping sets across different logical session actors.
/// The optional movie must be the last entry.
pub fn publish(
    root: &Path,
    files: &[(PathBuf, PathBuf)],
    cancelled: impl Fn() -> bool,
) -> io::Result<()> {
    publish_with_retirement(root, files, || Ok(Vec::new()), cancelled)
}

/// Recognize old delivery metadata under the same lock as the PNGs. Move
/// those sidecars into the journaled staging area until commit or rollback.
pub fn publish_with_retirement(
    root: &Path,
    files: &[(PathBuf, PathBuf)],
    retire: impl FnOnce() -> io::Result<Vec<PathBuf>>,
    cancelled: impl Fn() -> bool,
) -> io::Result<()> {
    let dir = super::private_dir(root)?;
    let _guard = FileLock::acquire(&dir.join("finish.lock"))?;
    let path = dir.join("finish.journal");
    Intent::recover(&path)?;
    let mut intent = Intent::default();
    let mut destinations = BTreeSet::new();
    // Record the empty, exclusively created areas before the first byte is
    // copied. Until the full rename intent is durable recovery only removes
    // these areas; it must never interpret a partial copy as a published file.
    let mut areas = BTreeMap::new();
    for (_, target) in files {
        let parent = target
            .parent()
            .ok_or(io::ErrorKind::InvalidInput)?
            .canonicalize()?;
        if let std::collections::btree_map::Entry::Vacant(entry) = areas.entry(parent) {
            let area = tempfile::Builder::new()
                .prefix(".baku-publish-")
                .tempdir_in(entry.key())?;
            intent.areas.push(area.path().to_owned());
            entry.insert(area);
        }
    }
    intent.persist(&path)?;
    let mut private = Vec::new();
    for (source, target) in files {
        if cancelled() {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let parent = target
            .parent()
            .ok_or(io::ErrorKind::InvalidInput)?
            .canonicalize()?;
        let target = parent.join(target.file_name().ok_or(io::ErrorKind::InvalidInput)?);
        if !destinations.insert(target.clone()) || target.is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unsafe or conflicting render target",
            ));
        }
        let area = areas
            .get(&parent)
            .ok_or(io::ErrorKind::InvalidInput)?
            .path();
        let backup = if target.try_exists()? {
            if !target.is_file() {
                return Err(io::ErrorKind::InvalidInput.into());
            }
            let saved = temporary(area, &target)?;
            let name = saved.to_path_buf();
            private.push(saved);
            Some(name)
        } else {
            None
        };
        let staged = temporary(area, source)?;
        let digest = digest(&staged)?;
        durable::sync_dir(area)?;
        sync_parent(&target)?;
        intent.files.push(File {
            target,
            staged: staged.to_path_buf(),
            backup,
            digest,
        });
        private.push(staged);
    }
    for target in retire()? {
        let parent = target
            .parent()
            .ok_or(io::ErrorKind::InvalidInput)?
            .canonicalize()?;
        let target = parent.join(target.file_name().ok_or(io::ErrorKind::InvalidInput)?);
        if !destinations.insert(target.clone()) || !fs::symlink_metadata(&target)?.is_file() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let area = areas.get(&parent).ok_or(io::ErrorKind::InvalidInput)?;
        let backup = area
            .path()
            .join(format!("retired-{}", intent.retired.len()));
        intent.retired.push((target, backup));
    }
    intent.persist(&path)?;
    // From here recovery, rather than a destructor, owns every temporary.
    for area in areas.into_values() {
        let _ = area.keep();
    }
    for p in private {
        p.keep().map_err(|e| e.error)?;
    }
    let publish = (|| {
        for (target, backup) in &intent.retired {
            replace_file(target, backup)?;
            sync_parent(backup)?;
            sync_parent(target)?;
        }
        for file in &intent.files {
            if cancelled() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            replace_file(&file.staged, &file.target)?;
            sync_parent(&file.target)?;
        }
        intent.committed = true;
        intent.persist(&path)
    })();
    Intent::recover(&path)?;
    publish
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deleted_destination_does_not_poison_an_unrelated_take() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let gone = root.join("gone");
        let journal = super::super::private_dir(root)
            .unwrap()
            .join("finish.journal");
        Intent {
            files: vec![File {
                target: gone.join("old"),
                staged: gone.join("stage"),
                backup: None,
                digest: [1; 32],
            }],
            ..Default::default()
        }
        .persist(&journal)
        .unwrap();
        fs::write(root.join("src"), b"new").unwrap();
        publish(root, &[(root.join("src"), root.join("fresh"))], || false).unwrap();
        assert!(!journal.exists());
        assert_eq!(fs::read(root.join("fresh")).unwrap(), b"new");
    }

    #[test]
    fn sidecars_are_retired_under_lock_and_rolled_back_with_pngs() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let meta = root.join("frames.json");
        fs::write(&meta, b"valid").unwrap();
        fs::write(root.join("src"), b"new").unwrap();
        let files = [(root.join("src"), root.join("png"))];
        let recognize = || {
            assert!(FileLock::try_acquire(&root.join("farm/finish.lock"))?.is_none());
            Ok(vec![meta.clone()])
        };
        assert!(publish_with_retirement(root, &files, recognize, || !meta.exists()).is_err());
        assert_eq!(fs::read(&meta).unwrap(), b"valid");
        assert!(!root.join("png").exists());
        publish_with_retirement(root, &files, recognize, || false).unwrap();
        assert!(!meta.exists());
        fs::write(&meta, b"next").unwrap();
        recover(root).unwrap();
        assert_eq!(fs::read(&meta).unwrap(), b"next");
    }

    #[test]
    fn crash_during_staging_recovers_only_registered_areas() {
        const ROOT: &str = "BA_TEST_CRASH_DURING_PUBLISH";
        if let Some(dir) = std::env::var_os(ROOT) {
            let root = PathBuf::from(dir);
            let files = ["one", "two"].map(|name| (root.join("source"), root.join(name)));
            let first = std::cell::Cell::new(true);
            publish(&root, &files, || {
                if !first.replace(false) {
                    std::process::exit(42);
                }
                false
            })
            .unwrap();
            unreachable!()
        }
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join("source"), b"new").unwrap();
        fs::write(root.join("one"), b"old").unwrap();
        fs::write(root.join(".baku-publish-unrelated"), b"mine").unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("crash_during_staging_recovers_only_registered_areas")
            .env(ROOT, root)
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(42));
        let journal = root.join("farm/finish.journal");
        assert!(journal.is_file());
        Intent::recover(&journal).unwrap();
        assert_eq!(fs::read(root.join("one")).unwrap(), b"old");
        assert_eq!(
            fs::read(root.join(".baku-publish-unrelated")).unwrap(),
            b"mine"
        );
        assert_eq!(fs::read_dir(root).unwrap().count(), 4);
    }

    #[test]
    fn late_cancel_restores_previous_outputs_and_removes_only_new_files() {
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join("frame_0001.png");
        let new = dir.path().join("frame_0002.png");
        let video = dir.path().join("final.mp4");
        let src = dir.path().join("verified");
        fs::write(&old, b"old").unwrap();
        fs::write(&src, b"verified").unwrap();
        let files = [
            (src.clone(), old.clone()),
            (src.clone(), new.clone()),
            (src, video.clone()),
        ];
        let result = publish(dir.path(), &files, || new.exists());
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert_eq!(fs::read(&old).unwrap(), b"old");
        assert!(!new.exists() && !video.exists());
        publish(dir.path(), &files, || false).unwrap();
        assert_eq!(fs::read(&video).unwrap(), b"verified");
    }
}
