//! Persistent, version-keyed worker GPU kernel cache (`farm-kernels/<version>`)
//! plus the legacy snapshot helpers retained for fallback and probe tests.
use std::{
    fs, io,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
};
#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
use std::{
    io::{Read, Write},
    os::fd::AsRawFd,
    os::unix::fs::{FileExt, MetadataExt},
};

pub const METAL: &str = "cycles-metal-cache";
pub const OPTIX: &str = "cycles-optix-cache";
pub const KERNELS: &str = "farm-kernels";

fn sanitize_key_part(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        "dev".to_owned()
    } else {
        cleaned
    }
}

/// Version-keyed directory name for this Baku build's persistent worker kernel cache.
pub(super) fn kernel_cache_key() -> String {
    let version = sanitize_key_part(env!("CARGO_PKG_VERSION"));
    let commit_raw = env!("BA_FARM_COMMIT").trim();
    let short = commit_raw.get(..16).unwrap_or(commit_raw);
    let commit = sanitize_key_part(short);
    format!("{version}-{commit}")
}

/// Resolve the persistent, version-keyed worker kernel cache directory.
///
/// Uses `cfg.cache_dir` when explicitly configured (`BAKU_CACHE_DIR`), and
/// otherwise lives inside the worker's private `state` directory so `purge`
/// cleans it up and separate worker instances remain isolated.
pub(super) fn kernel_cache_dir(
    cfg: &ba_protocol::BaConfig,
    state: &Path,
    key: &str,
) -> PathBuf {
    let has_explicit = cfg
        .cache_dir
        .as_deref()
        .is_some_and(|dir| !dir.as_os_str().as_encoded_bytes().trim_ascii().is_empty());
    let base = if has_explicit {
        ba_supervisor::ShaderCache::resolve(cfg, state).root
    } else {
        state.to_path_buf()
    };
    base.join(KERNELS).join(sanitize_key_part(key))
}

/// Point a GPU render child at the worker's persistent, version-keyed kernel
/// cache (`XDG_CACHE_HOME`, `OPTIX_CACHE_PATH`, `CUDA_CACHE_PATH`, and driver
/// shader caches) while leaving all per-job scratch, input, and output paths
/// strictly isolated.
///
/// Returns `Some(root)` when the persistent cache was attached, or `None` when
/// the child stays on its per-job scratch cache (CPU device, zero budget, or
/// an unusable cache directory).
pub(super) fn apply_worker_kernel_cache(
    cmd: &mut std::process::Command,
    cfg: &ba_protocol::BaConfig,
    state: &Path,
    device: ba_farm::Device,
) -> Option<PathBuf> {
    apply_worker_kernel_cache_with_key(cmd, cfg, state, device, &kernel_cache_key())
}

pub(super) fn apply_worker_kernel_cache_with_key(
    cmd: &mut std::process::Command,
    cfg: &ba_protocol::BaConfig,
    state: &Path,
    device: ba_farm::Device,
    key: &str,
) -> Option<PathBuf> {
    if device == ba_farm::Device::Cpu {
        return None;
    }
    let nvidia = matches!(device, ba_farm::Device::Optix | ba_farm::Device::Cuda);
    if cfg.shader_cache_size == 0 {
        cmd.env("MESA_SHADER_CACHE_DISABLE", "true");
        if nvidia {
            cmd.env("__GL_SHADER_DISK_CACHE", "0")
                .env("OPTIX_CACHE_MAXSIZE", "0")
                .env("CUDA_CACHE_DISABLE", "1");
        }
        #[cfg(target_os = "macos")]
        cmd.env("CYCLES_METAL_DISABLE_BINARY_ARCHIVES", "1");
        return None;
    }
    let root = kernel_cache_dir(cfg, state, key);
    let cache = ba_supervisor::ShaderCache { root: root.clone() };
    if let Err(err) = cache.ensure() {
        eprintln!("ba-daemon: worker kernel cache unavailable ({err}); using per-job scratch");
        return None;
    }
    let cycles_kernels = root.join("cycles").join("kernels");
    if let Err(err) = fs::DirBuilder::new()
        .mode(0o700)
        .recursive(true)
        .create(&cycles_kernels)
    {
        eprintln!("ba-daemon: worker Cycles kernel dir unavailable ({err}); using per-job scratch");
        return None;
    }
    for (name, value) in crate::shader_cache_env(&root, cfg.shader_cache_size, nvidia) {
        cmd.env(name, value);
    }
    Some(root)
}

// Serialized MTLBinaryArchive files begin with this header and terminate
// with ENDT followed by zero padding. A specialized pipeline written in the
// background may not have reached ENDT yet; never publish that fragment.
#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
const METAL_ARCHIVE_MAGIC: [u8; 4] = [0xcb, 0xfe, 0xba, 0xbe];
#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
const METAL_ARCHIVE_END: &[u8] = b"ENDT";

#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
fn read_at_exact(file: &fs::File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let read = file.read_at(buf, offset)?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        offset += read as u64;
        buf = &mut buf[read..];
    }
    Ok(())
}

#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
fn metal_archive_complete(file: &fs::File, len: u64) -> io::Result<bool> {
    if len < 12 {
        return Ok(false);
    }
    let mut magic = [0u8; 4];
    read_at_exact(file, &mut magic, 0)?;
    if magic != METAL_ARCHIVE_MAGIC {
        return Ok(false);
    }
    let tail_len = len.min(64) as usize;
    let mut tail = vec![0u8; tail_len];
    read_at_exact(file, &mut tail, len - tail_len as u64)?;
    let Some(end) = tail
        .windows(METAL_ARCHIVE_END.len())
        .rposition(|window| window == METAL_ARCHIVE_END)
    else {
        return Ok(false);
    };
    Ok(tail[end + METAL_ARCHIVE_END.len()..]
        .iter()
        .all(|byte| *byte == 0))
}

#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
struct CopyBudget {
    bytes: u64,
    entries: usize,
    metal: bool,
}

#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
impl CopyBudget {
    fn tree(&mut self, from: &Path, to: &Path, depth: u8) -> io::Result<bool> {
        if depth == 0 || !from.symlink_metadata()?.is_dir() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(to)?;
        let mut any = false;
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
                if self.tree(&src, &dst, depth - 1)? {
                    any = true;
                }
            } else if kind.is_file() {
                let parent = from.file_name();
                let generic = parent.is_some_and(|name| name == "PSO_GENERIC");
                let specialized = parent
                    .is_some_and(|name| name.as_encoded_bytes().starts_with(b"PSO_SPECIALIZED"));
                if self.metal
                    && !((generic || specialized)
                        && src.extension().is_some_and(|ext| ext == "bin"))
                {
                    continue;
                }
                let mut input = fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_NOFOLLOW)
                    .open(&src)?;
                let meta = input.metadata()?;
                if !meta.is_file() || meta.nlink() != 1 {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                // An empty specialized archive is an unfinished background
                // compile, not a corrupt generation. Generic pipelines are
                // complete before Done, so an empty one still fails closed.
                if self.metal && meta.len() == 0 && !specialized {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                if specialized {
                    let complete = match metal_archive_complete(&input, meta.len()) {
                        Ok(complete) => complete,
                        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => false,
                        Err(error) => return Err(error),
                    };
                    if !complete {
                        continue;
                    }
                }
                if meta.len() > self.bytes {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                #[cfg(not(target_os = "macos"))]
                let cloned = false;
                #[cfg(target_os = "macos")]
                let mut cloned = false;
                #[cfg(target_os = "macos")]
                {
                    use std::os::unix::ffi::OsStrExt;
                    let name = std::ffi::CString::new(dst.as_os_str().as_bytes())?;
                    // SAFETY: a valid no-follow fd and an absolute, NUL-terminated
                    // private destination. APFS clones have independent inodes.
                    if unsafe {
                        libc::fclonefileat(input.as_raw_fd(), libc::AT_FDCWD, name.as_ptr(), 0)
                    } == 0
                    {
                        cloned = true;
                    }
                }
                if !cloned {
                    let mut output = fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .create_new(true)
                        .mode(0o600)
                        .custom_flags(libc::O_NOFOLLOW)
                        .open(&dst)?;
                    // SAFETY: a freshly created private file descriptor.
                    if unsafe { libc::fchmod(output.as_raw_fd(), 0o600) } != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    let copied =
                        io::copy(&mut io::Read::take(&mut input, meta.len()), &mut output)?;
                    if copied != meta.len() {
                        return Err(io::ErrorKind::UnexpectedEof.into());
                    }
                    if specialized {
                        let complete = match metal_archive_complete(&output, copied) {
                            Ok(complete) => complete,
                            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => false,
                            Err(error) => return Err(error),
                        };
                        if !complete {
                            drop(output);
                            fs::remove_file(&dst)?;
                            continue;
                        }
                    }
                } else {
                    let output = fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_NOFOLLOW)
                        .open(&dst)?;
                    let meta_out = output.metadata()?;
                    if !meta_out.is_file() || meta_out.nlink() != 1 || meta_out.len() != meta.len()
                    {
                        return Err(io::ErrorKind::InvalidData.into());
                    }
                    // Clonefile retains the source mode; make the private
                    // snapshot mode independent of what the child created.
                    // SAFETY: a valid private file descriptor.
                    if unsafe { libc::fchmod(output.as_raw_fd(), 0o600) } != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if specialized {
                        let complete = match metal_archive_complete(&output, meta_out.len()) {
                            Ok(complete) => complete,
                            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => false,
                            Err(error) => return Err(error),
                        };
                        if !complete {
                            drop(output);
                            fs::remove_file(&dst)?;
                            continue;
                        }
                    }
                }
                self.bytes -= meta.len();
                any = true;
            } else {
                return Err(io::ErrorKind::InvalidData.into());
            }
        }
        if !any {
            fs::remove_dir(to)?;
        }
        Ok(any)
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
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

pub(super) fn purge(state: &Path) -> io::Result<()> {
    locked(state, || {
        for bucket in [METAL, OPTIX, KERNELS, STAGING] {
            discard(&state.join(bucket))?;
        }
        Ok(())
    })
}

#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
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
        if !persistent.symlink_metadata()?.is_dir() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut marker = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(persistent.join("version"))?;
        let meta = marker.metadata()?;
        if !meta.is_file() || meta.nlink() != 1 || meta.len() != key.len() as u64 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut stored = vec![0u8; key.len()];
        marker.read_exact(&mut stored)?;
        if stored != key {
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
    let result = (|| {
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
        if save {
            fs::DirBuilder::new().mode(0o700).create(&tmp)?;
        }
        let copied = copy.tree(&source, &dest, 8)?;
        if !copied || copy.bytes == cap {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if save {
            let mut marker = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(tmp.join("version"))?;
            // SAFETY: a freshly created private file descriptor.
            if unsafe { libc::fchmod(marker.as_raw_fd(), 0o600) } != 0 {
                return Err(io::Error::last_os_error());
            }
            marker.write_all(key)?;
            marker.sync_all()?;
        }
        match to.symlink_metadata() {
            Ok(meta) if meta.is_dir() => {
                renameat_with(CWD, &tmp, CWD, to, RenameFlags::EXCHANGE)?;
                discard(&tmp)
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => fs::rename(&tmp, to),
            _ => Err(io::ErrorKind::InvalidData.into()),
        }
    })();
    if result.is_err() {
        let _ = discard(&tmp);
    }
    result
}

#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
pub fn restore(state: &Path, scratch: &Path, bucket: &str, budget: u64, key: &[u8]) -> bool {
    budget > 0
        && locked(state, || {
            snapshot(state, scratch, bucket, budget, key, false)
        })
        .is_ok()
}

#[cfg(any(target_os = "macos", feature = "test-hooks", test))]
pub(super) fn try_save_probe(
    state: &Path,
    scratch: &Path,
    bucket: &str,
    budget: u64,
    key: &[u8],
) -> bool {
    budget > 0
        && locked(state, || {
            snapshot(state, scratch, bucket, budget, key, true)
        })
        .is_ok()
}

#[cfg(feature = "test-hooks")]
pub fn save_probe(state: &Path, scratch: &Path, bucket: &str, budget: u64, key: &[u8]) {
    let _ = try_save_probe(state, scratch, bucket, budget, key);
}

/// Metal can finish a probe on specialized shaders even when the compiler
/// service aborted building a generic binary. Recover only those missing
/// generic archives whose GPU, source, OS and threadgroup key exactly match
/// the trusted factory probe. Never mount the local shader cache in a child.
#[cfg(target_os = "macos")]
pub(super) fn repair_metal(scratch: &Path, cache: &Path, budget: u64) -> io::Result<()> {
    use rustix::fs::{Mode, OFlags, openat};
    use std::ffi::OsStr;
    // SAFETY: geteuid has no arguments or failure return.
    let uid = unsafe { libc::geteuid() };
    let private = |f: &fs::File| -> io::Result<()> {
        let m = f.metadata()?;
        if m.uid() != uid || m.mode() & 0o022 != 0 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(())
    };
    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW;
    let dir = |base: &fs::File, name: &OsStr| -> io::Result<fs::File> {
        let f = fs::File::from(openat(
            base,
            name,
            flags | OFlags::DIRECTORY,
            Mode::empty(),
        )?);
        private(&f)?;
        Ok(f)
    };
    let root = fs::File::from(rustix::fs::open(
        cache,
        flags | OFlags::DIRECTORY,
        Mode::empty(),
    )?);
    private(&root)?;
    let kernels = dir(&dir(&root, OsStr::new("cycles"))?, OsStr::new("kernels"))?;
    let mut remaining = budget.min(512 << 20);
    for entry in fs::read_dir(scratch.join("kernels"))?.take(8) {
        let entry = entry?;
        let device = entry.path();
        let names = device.join("integrator_shade_background/PSO_GENERIC");
        let Ok(keys) = fs::read_dir(names) else {
            continue;
        };
        for key in keys.take(4) {
            let key = key?.file_name();
            if !key
                .to_str()
                .and_then(|n| n.strip_suffix(".bin"))
                .is_some_and(|n| n.len() == 32 && n.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                continue;
            }
            for shader in ["integrator_shade_shadow", "integrator_shade_surface"] {
                let target = device.join(shader).join("PSO_GENERIC");
                if target.join(&key).try_exists()? {
                    continue;
                }
                let gpu = dir(&kernels, &entry.file_name())?;
                let shader = dir(&gpu, OsStr::new(shader))?;
                let generic = dir(&shader, OsStr::new("PSO_GENERIC"))?;
                let Ok(fd) = openat(&generic, &key, flags | OFlags::NONBLOCK, Mode::empty()) else {
                    continue;
                };
                let input = fs::File::from(fd);
                private(&input)?;
                let m = input.metadata()?;
                if !m.is_file()
                    || m.nlink() != 1
                    || m.len() > remaining
                    || !metal_archive_complete(&input, m.len())?
                {
                    continue;
                }
                fs::DirBuilder::new()
                    .mode(0o700)
                    .recursive(true)
                    .create(&target)?;
                let mut tmp = tempfile::NamedTempFile::new_in(&target)?;
                if io::copy(&mut input.take(m.len()), tmp.as_file_mut())? == m.len()
                    && metal_archive_complete(tmp.as_file(), m.len())?
                {
                    tmp.persist_noclobber(target.join(&key))
                        .map_err(|e| e.error)?;
                    remaining -= m.len();
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn archive(tag: &[u8]) -> Vec<u8> {
        let mut bytes = METAL_ARCHIVE_MAGIC.to_vec();
        bytes.extend_from_slice(tag);
        bytes.extend_from_slice(METAL_ARCHIVE_END);
        bytes.extend_from_slice(&[0; 4]);
        bytes
    }

    fn write(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::DirBuilder::new()
                .mode(0o700)
                .recursive(true)
                .create(parent)
                .unwrap();
        }
        fs::write(path, bytes).unwrap();
    }

    fn mode(path: &Path) -> u32 {
        fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn metal_snapshot_roundtrips_complete_archives_and_skips_partials() {
        let tmp = tempfile::tempdir().unwrap();
        let state = tmp.path().join("state");
        let scratch = tmp.path().join("scratch");
        fs::create_dir_all(&state).unwrap();
        let kernels = scratch.join("kernels/Apple_M4");
        let generic = kernels.join("prefix_sum/PSO_GENERIC/probe.bin");
        let intersect = kernels.join("prefix_sum/PSO_SPECIALIZED_INTERSECT/special.bin");
        let shade = kernels.join("integrator_shade_shadow/PSO_SPECIALIZED_SHADE/shade.bin");
        let partial = kernels.join("integrator_shade_shadow/PSO_SPECIALIZED_SHADE/partial.bin");
        let empty = kernels.join("integrator_shade_surface/PSO_SPECIALIZED_SHADE/empty.bin");
        write(&generic, b"generic");
        let intersect_bytes = archive(b"intersect");
        let shade_bytes = archive(b"shade");
        write(&intersect, &intersect_bytes);
        write(&shade, &shade_bytes);
        write(&partial, b"partial");
        write(&empty, b"");
        // Child-generated modes must not leak into the private snapshot.
        fs::set_permissions(&shade, fs::Permissions::from_mode(0o644)).unwrap();

        assert!(try_save_probe(&state, &scratch, METAL, 4096, b"key-1"));
        let persistent = state.join(METAL).join("data/kernels/Apple_M4");
        assert_eq!(
            fs::read(persistent.join("prefix_sum/PSO_GENERIC/probe.bin")).unwrap(),
            b"generic"
        );
        assert_eq!(
            fs::read(persistent.join("prefix_sum/PSO_SPECIALIZED_INTERSECT/special.bin")).unwrap(),
            intersect_bytes
        );
        assert_eq!(
            fs::read(persistent.join("integrator_shade_shadow/PSO_SPECIALIZED_SHADE/shade.bin"))
                .unwrap(),
            shade_bytes
        );
        assert!(
            !persistent
                .join("integrator_shade_shadow/PSO_SPECIALIZED_SHADE/partial.bin")
                .exists()
        );
        assert!(!persistent.join("integrator_shade_surface").exists());
        assert_eq!(mode(&state.join(METAL)), 0o700);
        assert_eq!(mode(&state.join(METAL).join("version")), 0o600);
        assert_eq!(
            mode(&persistent.join("integrator_shade_shadow/PSO_SPECIALIZED_SHADE/shade.bin")),
            0o600
        );

        let restored = tmp.path().join("restored");
        fs::create_dir_all(&restored).unwrap();
        assert!(restore(&state, &restored, METAL, 4096, b"key-1"));
        assert_eq!(
            fs::read(restored.join("kernels/Apple_M4/prefix_sum/PSO_GENERIC/probe.bin")).unwrap(),
            b"generic"
        );
        assert_eq!(
            fs::read(
                restored.join("kernels/Apple_M4/prefix_sum/PSO_SPECIALIZED_INTERSECT/special.bin")
            )
            .unwrap(),
            intersect_bytes
        );
        assert_eq!(
            fs::read(
                restored.join(
                    "kernels/Apple_M4/integrator_shade_shadow/PSO_SPECIALIZED_SHADE/shade.bin"
                )
            )
            .unwrap(),
            shade_bytes
        );
        assert!(
            !restored
                .join("kernels/Apple_M4/integrator_shade_shadow/PSO_SPECIALIZED_SHADE/partial.bin")
                .exists()
        );
        assert!(
            !restored
                .join("kernels/Apple_M4/integrator_shade_surface")
                .exists()
        );
        assert_eq!(
            mode(
                &restored.join(
                    "kernels/Apple_M4/integrator_shade_shadow/PSO_SPECIALIZED_SHADE/shade.bin"
                )
            ),
            0o600
        );
        assert!(!restore(&state, &restored, METAL, 4096, b"key-2"));
    }

    #[test]
    fn metal_snapshot_discards_stale_staging_and_rejects_links() {
        let tmp = tempfile::tempdir().unwrap();
        let state = tmp.path().join("state");
        let scratch = tmp.path().join("scratch");
        fs::create_dir_all(&state).unwrap();
        let kernels = scratch.join("kernels/Apple_M4/prefix_sum/PSO_GENERIC");
        let file = kernels.join("probe.bin");
        write(&file, b"first");
        assert!(try_save_probe(&state, &scratch, METAL, 4096, b"key-1"));
        // A SIGKILL during staging can leave a file (or directory) here.
        fs::write(state.join(STAGING), b"stale").unwrap();
        write(&file, b"second");
        assert!(try_save_probe(&state, &scratch, METAL, 4096, b"key-2"));
        assert!(!state.join(STAGING).exists());
        let restored = tmp.path().join("restored");
        assert!(restore(&state, &restored, METAL, 4096, b"key-2"));
        assert_eq!(
            fs::read(restored.join("kernels/Apple_M4/prefix_sum/PSO_GENERIC/probe.bin")).unwrap(),
            b"second"
        );

        // A hard link or symlink in the probe tree never replaces a good
        // generation.
        let hard = kernels.join("hard.bin");
        fs::hard_link(&file, &hard).unwrap();
        write(&file, b"third");
        assert!(!try_save_probe(&state, &scratch, METAL, 4096, b"key-3"));
        fs::remove_file(&hard).unwrap();
        let link = kernels.join("link.bin");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert!(!try_save_probe(&state, &scratch, METAL, 4096, b"key-3"));
        fs::remove_file(&link).unwrap();
        assert!(restore(&state, &restored, METAL, 4096, b"key-2"));
        assert_eq!(
            fs::read(restored.join("kernels/Apple_M4/prefix_sum/PSO_GENERIC/probe.bin")).unwrap(),
            b"second"
        );
        assert!(!restore(&state, &restored, METAL, 4096, b"key-3"));
    }

    #[test]
    fn sequential_worker_jobs_share_persistent_kernel_cache_and_isolate_scratch() {
        use ba_farm::{Device, sandbox};
        use std::collections::HashMap;
        use std::ffi::OsStr;

        let tmp = tempfile::tempdir().unwrap();
        let state = tmp.path().join("state");
        fs::create_dir_all(&state).unwrap();

        let runtime = tmp.path().join("cycles");
        fs::create_dir_all(runtime.join("colormanagement")).unwrap();
        let worker_bin = runtime.join("ba-cycles-worker");
        fs::write(&worker_bin, b"#!/bin/sh\nexit 0\n").unwrap();
        fs::set_permissions(&worker_bin, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(
            runtime.join("colormanagement/config.ocio"),
            b"ocio_profile_version: 2\n",
        )
        .unwrap();

        // Fake render-child binary that records its runtime env, writes kernel
        // cache blobs on job 1, and verifies they survive into job 2 while
        // scratch/output/tmp remain empty and distinct.
        let exe = tmp.path().join("ba-daemon");
        fs::write(
            &exe,
            r#"#!/bin/sh
set -eu
mkdir -p "$BA_RENDER_SCRATCH" "$OPTIX_CACHE_PATH" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME/cycles/kernels"
if [ "${TEST_JOB_STEP}" = "1" ]; then
    printf 'optix-hair-sss-v1' > "$OPTIX_CACHE_PATH/optixcache.db"
    printf 'cuda-kernel-v1' > "$CUDA_CACHE_PATH/kernel.cubin"
    printf 'cycles-kernel-v1' > "$XDG_CACHE_HOME/cycles/kernels/kernel.bin"
    printf 'job1-scratch' > "$BA_RENDER_SCRATCH/marker"
    printf 'job1-tmp' > "$TMPDIR/marker"
    printf 'job1-home' > "$HOME/marker"
    printf 'job1-out' > "$BA_RENDER_OUTPUT/extra"
else
    test "$(cat "$OPTIX_CACHE_PATH/optixcache.db")" = "optix-hair-sss-v1"
    test "$(cat "$CUDA_CACHE_PATH/kernel.cubin")" = "cuda-kernel-v1"
    test "$(cat "$XDG_CACHE_HOME/cycles/kernels/kernel.bin")" = "cycles-kernel-v1"
    test ! -e "$BA_RENDER_SCRATCH/marker"
    test ! -e "$TMPDIR/marker"
    test ! -e "$HOME/marker"
    test ! -e "$BA_RENDER_OUTPUT/extra"
fi
"#,
        )
        .unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = ba_protocol::BaConfig::default();
        let launch_device = if sandbox::available(Device::Optix) {
            Device::Optix
        } else {
            Device::Cpu
        };

        // Job 1
        let scratch1 = super::super::scratch::create(&state).unwrap();
        let scene1 = scratch1.path().join("scene.blend");
        fs::write(&scene1, b"BLENDER-1").unwrap();
        let out1 = scratch1.path().join("out");
        let mut cmd1 =
            sandbox::command_with_tree(&exe, &runtime, &scene1, &out1, launch_device, false)
                .unwrap();
        let root1 = apply_worker_kernel_cache_with_key(
            &mut cmd1,
            &cfg,
            &state,
            Device::Optix,
            "0.0.0-build-a",
        )
        .expect("persistent kernel cache attached for job 1");
        let env1: HashMap<_, _> = cmd1
            .get_envs()
            .filter_map(|(k, v)| v.map(|val| (k.to_os_string(), val.to_os_string())))
            .collect();
        assert_eq!(env1[OsStr::new("OPTIX_CACHE_PATH")], root1.join("optix"));
        assert_eq!(env1[OsStr::new("CUDA_CACHE_PATH")], root1.join("cuda"));
        assert_eq!(env1[OsStr::new("XDG_CACHE_HOME")], root1);
        assert!(!root1.starts_with(scratch1.path()));
        cmd1.env("TEST_JOB_STEP", "1");
        assert!(cmd1.status().unwrap().success());
        let scratch1_path = scratch1.path().to_path_buf();
        drop(scratch1);
        assert!(!scratch1_path.exists());

        // Job 2 (fresh per-job scratch dir, same worker state and build key)
        let scratch2 = super::super::scratch::create(&state).unwrap();
        let scene2 = scratch2.path().join("scene.blend");
        fs::write(&scene2, b"BLENDER-2").unwrap();
        let out2 = scratch2.path().join("out");
        let mut cmd2 =
            sandbox::command_with_tree(&exe, &runtime, &scene2, &out2, launch_device, false)
                .unwrap();
        let root2 = apply_worker_kernel_cache_with_key(
            &mut cmd2,
            &cfg,
            &state,
            Device::Optix,
            "0.0.0-build-a",
        )
        .expect("persistent kernel cache attached for job 2");
        let env2: HashMap<_, _> = cmd2
            .get_envs()
            .filter_map(|(k, v)| v.map(|val| (k.to_os_string(), val.to_os_string())))
            .collect();
        assert_eq!(root1, root2);
        for shared in ["OPTIX_CACHE_PATH", "CUDA_CACHE_PATH", "XDG_CACHE_HOME"] {
            assert_eq!(env1[OsStr::new(shared)], env2[OsStr::new(shared)]);
        }
        for isolated in [
            "BA_RENDER_INPUT",
            "BA_RENDER_OUTPUT",
            "BA_RENDER_SCRATCH",
            "TMPDIR",
            "HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_RUNTIME_DIR",
        ] {
            assert_ne!(env1[OsStr::new(isolated)], env2[OsStr::new(isolated)]);
        }
        cmd2.env("TEST_JOB_STEP", "2");
        assert!(cmd2.status().unwrap().success());

        // A different build key gets a separate directory without stale kernels.
        let mut cmd3 = std::process::Command::new(&exe);
        let root3 = apply_worker_kernel_cache_with_key(
            &mut cmd3,
            &cfg,
            &state,
            Device::Optix,
            "0.0.0-build-b",
        )
        .expect("persistent kernel cache attached for build b");
        assert_ne!(root1, root3);
        assert!(!root3.join("optix/optixcache.db").exists());

        // Zero budget disables persistent caching and keeps per-job scratch.
        let zero_cfg = ba_protocol::BaConfig {
            shader_cache_size: 0,
            ..Default::default()
        };
        let mut cmd_off = std::process::Command::new(&exe);
        assert!(
            apply_worker_kernel_cache_with_key(
                &mut cmd_off,
                &zero_cfg,
                &state,
                Device::Optix,
                "0.0.0-build-a",
            )
            .is_none()
        );
        let env_off: HashMap<_, _> = cmd_off
            .get_envs()
            .filter_map(|(k, v)| v.map(|val| (k.to_os_string(), val.to_os_string())))
            .collect();
        assert_eq!(env_off[OsStr::new("OPTIX_CACHE_MAXSIZE")], "0");
        assert_eq!(env_off[OsStr::new("CUDA_CACHE_DISABLE")], "1");

        // CPU jobs do not attach the GPU kernel cache.
        let mut cmd_cpu = std::process::Command::new(&exe);
        assert!(
            apply_worker_kernel_cache_with_key(
                &mut cmd_cpu,
                &cfg,
                &state,
                Device::Cpu,
                "0.0.0-build-a",
            )
            .is_none()
        );

        // Purging worker shader state removes farm-kernels cleanly.
        assert!(state.join(KERNELS).is_dir());
        purge(&state).unwrap();
        assert!(!state.join(KERNELS).exists());
    }
}
