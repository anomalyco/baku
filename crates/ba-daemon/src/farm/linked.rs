//! Reconstruct the verified input under a fresh private job directory. This
//! parses only the bounded transfer index, never Blender data. No links,
//! permissions or directory records can be supplied by the sender.
use anyhow::{Context, Result};
use ba_protocol::farm::linked::Index;
use std::{collections::BTreeSet, fs, io::Write, path::Path};

fn extract(bytes: &[u8], root: &Path) -> Result<bool> {
    let Some(index) = Index::parse(bytes).map_err(anyhow::Error::msg)? else {
        return Ok(false);
    };
    fs::create_dir(root)?;
    let mut created = BTreeSet::new();
    let mut rest = bytes;
    for (name, len) in index.entries() {
        let (file, tail) = rest.split_at(len);
        create(root, name, &mut created)?.write_all(file)?;
        rest = tail;
    }
    Ok(true)
}

// These names have passed portable(). Resolve exactly one component at a
// time against the directory we opened; never traverse a substituted link.
#[cfg(unix)]
fn create(root: &Path, name: &str, created: &mut BTreeSet<std::path::PathBuf>) -> Result<fs::File> {
    use std::{
        ffi::CString,
        io,
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::fs::OpenOptionsExt,
        },
    };
    let flags = libc::O_CLOEXEC | libc::O_NOFOLLOW;
    let mut dir = fs::OpenOptions::new()
        .read(true)
        .custom_flags(flags | libc::O_DIRECTORY)
        .open(root)?;
    let mut path = std::path::PathBuf::new();
    let mut parts = name.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        let c = CString::new(part)?;
        let fd = dir.as_raw_fd();
        let is_dir = parts.peek().is_some();
        // SAFETY: fd and the single nul-terminated component are live
        // throughout both calls. A new file must not exist even as a link.
        if is_dir
            && created.insert(path.clone())
            && unsafe { libc::mkdirat(fd, c.as_ptr(), 0o700) } != 0
        {
            return Err(io::Error::last_os_error().into());
        }
        let mode = if is_dir {
            libc::O_RDONLY | libc::O_DIRECTORY
        } else {
            libc::O_EXCL | libc::O_WRONLY | libc::O_CREAT
        };
        // SAFETY: see above; variadic mode is promoted to an int.
        let next = unsafe { libc::openat(fd, c.as_ptr(), flags | mode, 0o600 as libc::c_int) };
        if next < 0 {
            return Err(io::Error::last_os_error().into());
        }
        // SAFETY: openat returned a new owned descriptor.
        dir = unsafe { fs::File::from_raw_fd(next) };
        if !is_dir {
            return Ok(dir);
        }
    }
    anyhow::bail!("missing asset name")
}

// Inside the private AppContainer, create each directory exactly once and
// reject reparse points even on a name seen earlier in the same bundle.
#[cfg(windows)]
fn create(root: &Path, name: &str, created: &mut BTreeSet<std::path::PathBuf>) -> Result<fs::File> {
    use std::os::windows::fs::MetadataExt;
    let mut path = root.to_owned();
    let mut parts = name.split('/').peekable();
    while let Some(part) = parts.next() {
        path.push(part);
        if parts.peek().is_some() {
            if created.insert(path.clone()) {
                fs::create_dir(&path)?;
            }
            let meta = fs::symlink_metadata(&path)?;
            anyhow::ensure!(
                meta.is_dir() && meta.file_attributes() & 0x400 == 0,
                "invalid input directory"
            );
        }
    }
    Ok(fs::File::create_new(path)?)
}

// On Unix large masters can exceed the render child's hard output size
// limit. Stage before launch and expose only this read-only tree. A retained
// Metal child has access to it from the first sealed task, never for writes.
#[cfg(unix)]
pub(super) async fn stage(input: &Path, job: &Path) -> Result<bool> {
    let input = fs::File::open(input)?;
    let root = job.join("linked");
    tokio::task::spawn_blocking(move || {
        // SAFETY: broker-owned immutable input, held through extraction.
        let bytes = unsafe { memmap2::Mmap::map(&input)? };
        extract(&bytes, &root)
    })
    .await?
}

pub(super) fn open(
    engine: &mut ba_commands::NativeEngine,
    bundle: &ba_commands::render_export::fluids::Bundle,
    input: &Path,
) -> Result<i32> {
    use super::child::Failure;
    use ba_farm::wire::Reason;
    let index = Index::parse(&bundle.bytes).map_err(anyhow::Error::msg)?;
    let (root, count) = if let Some(index) = index {
        #[cfg(unix)]
        let root = input
            .parent()
            .context("missing sandbox input directory")?
            .join("linked");
        #[cfg(windows)]
        let root = {
            let (_, output) = ba_farm::sandbox::windows::child_paths()?;
            let root = output.join("linked");
            extract(&bundle.bytes, &root)?;
            root
        };
        // Ordinary open intentionally ignores the author's recovery path.
        let count = engine
            .file_open(root.join(index.scene))
            .context(Failure(Reason::SceneOpen))?;
        (Some(root), count)
    } else {
        let count = engine
            .file_open_copy(input)
            .context(Failure(Reason::SceneOpen))?;
        (None, count)
    };
    bundle
        .recheck(engine, root.as_deref())
        .map_err(anyhow::Error::msg)
        .context(Failure(Reason::SceneIneligible))?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input(name: &str) -> Vec<u8> {
        let mut bytes = b"shotdata".to_vec();
        let body = serde_json::to_vec(&Index {
            scene: "shots/s1/main.blend".into(),
            scene_len: 4,
            files: vec![(name.into(), 4)],
        })
        .unwrap();
        bytes.extend_from_slice(&body);
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(ba_protocol::farm::linked::MAGIC);
        bytes
    }
    #[test]
    fn only_fresh_regular_files_inside_the_tree() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("linked");
        for bad in [
            "../escape",
            "a/../../b",
            "/etc/test",
            r"C:\data",
            r"\\share\test",
            "AUX.x",
            "a:name",
            "a./b",
            "shots/S1/MAIN.blend",
        ] {
            assert!(extract(&input(bad), &root).is_err(), "{bad}");
            assert!(!root.exists());
        }
        let good = input("cast/actor.blend");
        assert!(extract(&good, &root).unwrap());
        assert_eq!(fs::read(root.join("shots/s1/main.blend")).unwrap(), b"shot");
        assert_eq!(fs::read(root.join("cast/actor.blend")).unwrap(), b"data");
        assert!(extract(&good, &root).is_err());
        #[cfg(unix)]
        {
            let alias = temp.path().join("alias");
            std::os::unix::fs::symlink(&root, &alias).unwrap();
            assert!(extract(&input("new"), &alias).is_err());
            assert!(!root.join("new").exists());
        }
    }
}
