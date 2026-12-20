//! Only the broker owns the persistent snapshot. Each child gets a private
//! copy, never a writable mount of the host cache. Publish only the trusted
//! factory probe's output, before the first remote scene reaches the child.
use std::{
    fs, io,
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::Path,
};

pub const METAL: &str = "cycles-metal-cache";
pub const OPTIX: &str = "cycles-optix-cache";

struct CopyBudget {
    bytes: u64,
    entries: usize,
    metal: bool,
}

impl CopyBudget {
    fn tree(&mut self, from: &Path, to: &Path, depth: u8) -> io::Result<()> {
        if depth == 0 || !from.symlink_metadata()?.is_dir() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(to)?;
        for entry in fs::read_dir(from)? {
            self.entries = self
                .entries
                .checked_sub(1)
                .ok_or(io::ErrorKind::InvalidData)?;
            let entry = entry?;
            let src = entry.path();
            let dst = to.join(entry.file_name());
            let kind = entry.file_type()?;
            if kind.is_dir() {
                // Cycles can still be specializing the factory scene after
                // Done. Only generic pipelines are synchronous and reusable.
                if self.metal
                    && entry
                        .file_name()
                        .as_encoded_bytes()
                        .starts_with(b"PSO_SPECIALIZED")
                {
                    continue;
                }
                self.tree(&src, &dst, depth - 1)?;
            } else if kind.is_file() {
                if self.metal
                    && (from.file_name().is_none_or(|d| d != "PSO_GENERIC")
                        || src.extension().is_none_or(|e| e != "bin"))
                {
                    continue;
                }
                let mut input = fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NOFOLLOW)
                    .open(src)?;
                let meta = input.metadata()?;
                if !meta.is_file() || meta.nlink() != 1 || (self.metal && meta.len() == 0) {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                self.bytes = self
                    .bytes
                    .checked_sub(meta.len())
                    .ok_or(io::ErrorKind::InvalidData)?;
                #[cfg(target_os = "macos")]
                {
                    use std::os::{fd::AsRawFd, unix::ffi::OsStrExt};
                    let name = std::ffi::CString::new(dst.as_os_str().as_bytes())?;
                    // SAFETY: a valid no-follow fd and an absolute, NUL-terminated
                    // private destination. APFS clones have independent inodes.
                    if unsafe {
                        libc::fclonefileat(input.as_raw_fd(), libc::AT_FDCWD, name.as_ptr(), 0)
                    } == 0
                    {
                        continue;
                    }
                }
                let mut output = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(dst)?;
                if io::copy(&mut io::Read::take(&mut input, meta.len()), &mut output)? != meta.len()
                {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
            } else {
                return Err(io::ErrorKind::InvalidData.into());
            }
        }
        Ok(())
    }
}

// Different runtime directories can point at the same private state. Serialize
// snapshot exchanges with a nonblocking file lock. The staging name is fixed,
// so a SIGKILL never accumulates orphan generations.
fn locked<T>(state: &Path, f: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
    let run = || {
        let lock = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(state.join(".shader.lock"))?;
        lock.try_lock().map_err(io::Error::other)?;
        f()
    };
    // Broker runtimes are multi-threaded. Hand off the worker slot during
    // filesystem operations; synchronous fixtures have no reactor to starve.
    if tokio::runtime::Handle::try_current()
        .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    {
        tokio::task::block_in_place(run)
    } else {
        run()
    }
}

const STAGING: &str = ".shader-staging";

fn discard(path: &Path) -> io::Result<()> {
    match fs::remove_dir_all(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

pub(super) fn purge(state: &Path) -> io::Result<()> {
    locked(state, || {
        for bucket in [METAL, OPTIX, STAGING] {
            discard(&state.join(bucket))?;
        }
        Ok(())
    })
}

fn snapshot(
    state: &Path,
    scratch: &Path,
    bucket: &str,
    budget: u64,
    key: &[u8],
    save: bool,
) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    let persistent = state.join(bucket);
    let (from, to) = if save {
        (scratch, persistent.as_path())
    } else {
        let marker = persistent.join("version");
        if !persistent.symlink_metadata()?.is_dir()
            || !marker.symlink_metadata()?.is_file()
            || marker.metadata()?.len() != key.len() as u64
            || fs::read(marker)? != key
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        (persistent.as_path(), scratch)
    };
    // Always publish on the destination filesystem. On restore the
    // staging tree belongs to the new, still-private child scratch.
    let tmp = to
        .parent()
        .ok_or(io::ErrorKind::InvalidInput)?
        .join(STAGING);
    discard(&tmp)?;
    let cap = budget.min(512 << 20);
    let mut copy = CopyBudget {
        bytes: cap,
        entries: 4096,
        metal: bucket == METAL,
    };
    let source = if save {
        from.to_owned()
    } else {
        from.join("data")
    };
    let dest = if save { tmp.join("data") } else { tmp.clone() };
    copy.tree(&source, &dest, 8)?;
    if copy.bytes == cap {
        return Err(io::ErrorKind::InvalidData.into());
    }
    if save {
        fs::write(tmp.join("version"), key)?;
    }
    match to.symlink_metadata() {
        Ok(meta) if meta.is_dir() => {
            renameat_with(CWD, &tmp, CWD, to, RenameFlags::EXCHANGE)?;
            discard(&tmp)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => fs::rename(tmp, to),
        _ => Err(io::ErrorKind::InvalidData.into()),
    }
}

pub fn restore(state: &Path, scratch: &Path, bucket: &str, budget: u64, key: &[u8]) -> bool {
    budget > 0
        && locked(state, || {
            snapshot(state, scratch, bucket, budget, key, false)
        })
        .is_ok()
}

pub fn save_probe(state: &Path, scratch: &Path, bucket: &str, budget: u64, key: &[u8]) {
    if budget > 0 {
        let _ = locked(state, || {
            snapshot(state, scratch, bucket, budget, key, true)
        });
    }
}
