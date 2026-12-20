//! Only the broker owns the persistent snapshot. Each child gets a private
//! copy, never a writable mount of the host cache. Publish only the trusted
//! factory probe's output, before the first remote scene reaches the child.
use std::{
    fs, io,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
};

/// Keep both the traversal and the persistent footprint bounded, including
/// when the driver changes its on-disk layout. Cache misses are non-fatal.
fn copy_tree(
    from: &Path,
    to: &Path,
    depth: u8,
    left: &mut u64,
    entries: &mut usize,
) -> io::Result<()> {
    if depth == 0 || !from.symlink_metadata()?.is_dir() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        *entries = entries.checked_sub(1).ok_or(io::ErrorKind::InvalidData)?;
        let entry = entry?;
        let src = entry.path();
        let dst = to.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            copy_tree(&src, &dst, depth - 1, left, entries)?;
        } else if kind.is_file() {
            let mut input = fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(src)?;
            let meta = input.metadata()?;
            if !meta.is_file() || meta.nlink() != 1 {
                return Err(io::ErrorKind::InvalidData.into());
            }
            *left = left
                .checked_sub(meta.len())
                .ok_or(io::ErrorKind::InvalidData)?;
            let mut output = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(dst)?;
            if io::copy(&mut io::Read::take(&mut input, meta.len()), &mut output)? != meta.len() {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
        } else {
            return Err(io::ErrorKind::InvalidData.into());
        }
    }
    Ok(())
}

/// The broker's exclusive lifetime lock serializes probes. Copy into a
/// fresh sibling first so an interrupted copy is never loaded as a database.
fn snapshot(from: &Path, to: &Path, budget: u64) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    let parent = to.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let tmp = tempfile::Builder::new()
        .prefix(".shader-")
        .tempdir_in(parent)?;
    let mut left = budget.min(512 << 20);
    let mut entries = 4096;
    copy_tree(from, tmp.path(), 8, &mut left, &mut entries)?;
    if entries == 4096 {
        return Ok(());
    }
    if to.try_exists()? {
        // Swap the whole generation. Even SIGKILL between publication and
        // TempDir cleanup leaves the old or new complete generation usable.
        renameat_with(CWD, tmp.path(), CWD, to, RenameFlags::EXCHANGE)?;
    } else {
        fs::rename(tmp.path(), to)?;
    }
    Ok(())
}

pub fn restore(state: &Path, scratch: &Path, bucket: &str, budget: u64) {
    if budget > 0 {
        let _ = snapshot(&state.join(bucket), scratch, budget);
    }
}

pub fn save_probe(state: &Path, scratch: &Path, bucket: &str, budget: u64) {
    if budget > 0 {
        let _ = snapshot(scratch, &state.join(bucket), budget);
    }
}
