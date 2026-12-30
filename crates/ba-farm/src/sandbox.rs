//! Direct, cross-platform process runner for `ba-daemon --render-child`.
//!
//! Each render child runs directly as a subprocess with its own per-job working
//! and scratch directories, `RUST_BACKTRACE=1` (when unset), broker credentials
//! stripped from the environment, and clean teardown via a dedicated Unix
//! process group (plus `PR_SET_PDEATHSIG` on Linux) or a Windows kill-on-close
//! Job Object. No `bwrap`, `seccomp`, `Landlock`, `sandbox-exec`, AppContainer,
//! or artificial `RLIMIT_*` caps are applied.

use std::ffi::OsString;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};

use crate::Device;

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;

#[cfg(target_os = "linux")]
use linux as platform;
#[cfg(target_os = "macos")]
use macos as platform;
#[cfg(target_os = "windows")]
use windows as platform;

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
compile_error!("ba-farm render runner is only implemented for linux, macos and windows");

/// The single file name a render child produces in its output directory.
pub const FRAME_FILE: &str = "frame.png";

/// Maximum representable frame allocation on this target.
pub const MAX_OUTPUT_BYTES: u64 = crate::wire::MAX_RESULT_BYTES;

/// Environment variable naming the render child's input scene file.
pub const ENV_RENDER_INPUT: &str = "BA_RENDER_INPUT";
/// Environment variable naming the render child's output directory.
pub const ENV_RENDER_OUTPUT: &str = "BA_RENDER_OUTPUT";
/// Environment variable naming the render child's per-job scratch directory.
pub const ENV_RENDER_SCRATCH: &str = "BA_RENDER_SCRATCH";

/// Resolve the `(input_scene, output_dir)` paths inside `ba-daemon --render-child`.
pub fn child_paths() -> Result<(PathBuf, PathBuf)> {
    let input = std::env::var_os(ENV_RENDER_INPUT)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .context("missing BA_RENDER_INPUT for render child")?;
    let output = std::env::var_os(ENV_RENDER_OUTPUT)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .context("missing BA_RENDER_OUTPUT for render child")?;
    ensure!(input.is_absolute(), "render input must be absolute: {}", input.display());
    ensure!(output.is_absolute(), "render output must be absolute: {}", output.display());
    Ok((input, output))
}

/// Resolve the per-job scratch directory inside `ba-daemon --render-child`.
pub fn child_scratch(output: &Path) -> PathBuf {
    std::env::var_os(ENV_RENDER_SCRATCH)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| output.join("render"))
}

/// Validate the common launcher inputs (`exe`, `lib`, `scene`, `output`).
pub(crate) fn validate_inputs(
    exe: &Path,
    lib: &Path,
    scene: &Path,
    output: &Path,
) -> Result<(PathBuf, PathBuf, PathBuf, PathBuf)> {
    ensure!(exe.is_absolute(), "render executable must be absolute: {}", exe.display());
    ensure!(lib.is_absolute(), "Cycles runtime dir must be absolute: {}", lib.display());
    ensure!(scene.is_absolute(), "scene path must be absolute: {}", scene.display());
    ensure!(output.is_absolute(), "output dir must be absolute: {}", output.display());
    ensure!(exe.is_file(), "render executable not found: {}", exe.display());
    let worker_name = if cfg!(windows) {
        "ba-cycles-worker.exe"
    } else {
        "ba-cycles-worker"
    };
    let worker = lib.join(worker_name);
    ensure!(worker.is_file(), "Cycles runtime has no {worker_name}: {}", worker.display());
    let ocio = lib.join("colormanagement").join("config.ocio");
    ensure!(ocio.is_file(), "Cycles runtime has no config.ocio: {}", ocio.display());
    let scene_meta = std::fs::metadata(scene)
        .with_context(|| format!("inspecting scene {}", scene.display()))?;
    ensure!(
        scene_meta.is_file() && scene_meta.len() > 0,
        "scene is missing or empty: {}",
        scene.display()
    );
    Ok((
        exe.to_path_buf(),
        lib.to_path_buf(),
        scene.to_path_buf(),
        output.to_path_buf(),
    ))
}

/// Apply shared per-job environment settings, preserving host extension search
/// paths and `RUST_BACKTRACE` (defaulting to `1`), while removing broker
/// credentials (`BAKU_JOIN_TOKEN`, `BAKU_TOKEN`, `BAKU_*_API_KEY`).
pub(crate) fn configure_common_env(
    cmd: &mut Command,
    lib: &Path,
    scene: &Path,
    output: &Path,
    jobs: &Path,
    device: Device,
) {
    // Capture the host's default extension directory before redirecting HOME / XDG_DATA_HOME.
    let host_ext_dir = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(|xdg| PathBuf::from(xdg).join("baku").join("extensions"))
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|home| {
                    PathBuf::from(home)
                        .join(".local")
                        .join("share")
                        .join("baku")
                        .join("extensions")
                })
        })
        .filter(|p| p.is_dir());

    cmd.env_remove("BAKU_JOIN_TOKEN")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_REQUIRE_CHECKPOINT");
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy().to_ascii_uppercase();
        if key.starts_with("BAKU_") && key.ends_with("_API_KEY") {
            cmd.env_remove(name);
        }
    }

    let worker_name = if cfg!(windows) {
        "ba-cycles-worker.exe"
    } else {
        "ba-cycles-worker"
    };
    let tmp = jobs.join("tmp");
    cmd.env(ENV_RENDER_INPUT, scene)
        .env(ENV_RENDER_OUTPUT, output)
        .env(ENV_RENDER_SCRATCH, jobs.join("render"))
        .env("BA_CYCLES_WORKER", lib.join(worker_name))
        .env("OCIO", lib.join("colormanagement").join("config.ocio"))
        .env("BA_CYCLES_PRIVATE_SLOTS", "1")
        .env("HOME", jobs.join("home"))
        .env("TMPDIR", &tmp)
        .env("TMP", &tmp)
        .env("TEMP", &tmp)
        .env("XDG_CONFIG_HOME", jobs.join("config"))
        .env("XDG_CACHE_HOME", jobs.join("cache"))
        .env("XDG_DATA_HOME", jobs.join("data"))
        .env("XDG_RUNTIME_DIR", jobs.join("run"))
        .env(
            "RUST_BACKTRACE",
            std::env::var_os("RUST_BACKTRACE")
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| OsString::from("1")),
        );

    if let Some(default_ext) = host_ext_dir {
        let mut dirs: Vec<PathBuf> = std::env::var_os("BA_EXTENSIONS_DIR")
            .map(|v| std::env::split_paths(&v).collect())
            .unwrap_or_default();
        if !dirs.contains(&default_ext) {
            dirs.push(default_ext);
        }
        if let Ok(joined) = std::env::join_paths(dirs) {
            cmd.env("BA_EXTENSIONS_DIR", joined);
        }
    }

    if device == Device::Cpu {
        cmd.env("CUDA_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "")
            .env("ROCR_VISIBLE_DEVICES", "");
    }
}

/// Prepend farm-cached extension directories (for the active offer) to a
/// render child command's `BA_EXTENSIONS_DIR`, preserving any existing entries.
pub fn prepend_ext_dirs(cmd: &mut Command, extra: &[PathBuf]) {
    if extra.is_empty() {
        return;
    }
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(extra.len() + 2);
    for d in extra {
        if !d.as_os_str().is_empty() && !dirs.contains(d) {
            dirs.push(d.clone());
        }
    }
    let existing = cmd
        .get_envs()
        .find(|(k, _)| *k == "BA_EXTENSIONS_DIR")
        .and_then(|(_, v)| v.map(std::ffi::OsStr::to_os_string))
        .or_else(|| std::env::var_os("BA_EXTENSIONS_DIR"));
    if let Some(val) = existing {
        for p in std::env::split_paths(&val) {
            if !p.as_os_str().is_empty() && !dirs.contains(&p) {
                dirs.push(p);
            }
        }
    }
    if let Ok(joined) = std::env::join_paths(dirs) {
        cmd.env("BA_EXTENSIONS_DIR", joined);
    }
}

/// Create the standard per-job subdirectories under `jobs`.
pub(crate) fn create_job_dirs(jobs: &Path) -> Result<()> {
    for sub in ["", "home", "tmp", "config", "cache", "data", "run"] {
        let dir = if sub.is_empty() {
            jobs.to_path_buf()
        } else {
            jobs.join(sub)
        };
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("creating job dir {}", dir.display()))?;
    }
    Ok(())
}

/// Build the direct command for one `ba-daemon --render-child`.
#[cfg(unix)]
pub fn command(
    exe: &Path,
    lib: &Path,
    scene: &Path,
    output: &Path,
    device: Device,
) -> Result<Command> {
    command_with_tree(exe, lib, scene, output, device, false)
}

/// Build the direct command for one `ba-daemon --render-child` (with optional
/// sibling `linked/` directory already staged next to `output`).
#[cfg(unix)]
pub fn command_with_tree(
    exe: &Path,
    lib: &Path,
    scene: &Path,
    output: &Path,
    device: Device,
    linked: bool,
) -> Result<Command> {
    let _ = linked;
    #[cfg(target_os = "linux")]
    return platform::command(exe, lib, scene, output, device);
    #[cfg(target_os = "macos")]
    return platform::command(exe, lib, scene, output, device, false);
}

/// Whether this host supports launching a render child for `device`.
pub fn available(device: Device) -> bool {
    platform::available(device)
}

/// Reads the child's `frame.png` from `output` through an anchored, no-follow
/// handle (on Unix) or a verified regular file (on Windows).
pub fn read_output(output: &Path) -> Result<Vec<u8>> {
    if !output.is_absolute() {
        bail!("output directory must be absolute: {}", output.display());
    }
    let (file, size) = open_frame(output)?;
    if size == 0 || size > MAX_OUTPUT_BYTES {
        bail!("frame has an invalid size: {size} bytes");
    }
    let mut bytes = Vec::with_capacity(size as usize);
    std::io::Read::take(file, size + 1)
        .read_to_end(&mut bytes)
        .context("reading frame")?;
    if bytes.len() as u64 != size {
        bail!("frame length changed");
    }
    check_frame(&bytes)?;
    Ok(bytes)
}

/// Truncates `frame.png` back to 0 bytes before the next unit on a warm Linux
/// render child.
#[cfg(target_os = "linux")]
pub fn reset_output(output: &Path) -> Result<()> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;

    if !output.is_absolute() {
        bail!("output directory must be absolute: {}", output.display());
    }
    let dir = CString::new(output.as_os_str().as_bytes())
        .with_context(|| format!("output path contains NUL: {}", output.display()))?;
    // SAFETY: plain libc call on a valid, NUL-terminated path.
    let dir_fd = unsafe {
        libc::open(
            dir.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
        )
    };
    if dir_fd < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("opening output directory {}", output.display()));
    }
    // SAFETY: the descriptor is owned from here on.
    let dir_fd = unsafe { OwnedFd::from_raw_fd(dir_fd) };
    let name = CString::new(FRAME_FILE).expect("frame name is static");
    // SAFETY: dir_fd is live and name is NUL-terminated.
    let fd = unsafe {
        libc::openat(
            dir_fd.as_raw_fd(),
            name.as_ptr(),
            libc::O_WRONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("opening {FRAME_FILE} in {}", output.display()));
    }
    // SAFETY: the descriptor is owned from here on.
    let file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    let meta = file.metadata().context("inspecting frame handle")?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        bail!("{FRAME_FILE} is not a single-link regular file");
    }
    file.set_len(0).context("truncating frame handle")?;
    Ok(())
}

/// Cheap header check before the home-side decoder runs: accepts PNG and
/// OpenEXR frames.
fn check_frame(bytes: &[u8]) -> Result<()> {
    if bytes.starts_with(&crate::png::EXR_MAGIC) {
        return crate::png::validate_exr_header(bytes, None);
    }
    check_png(bytes)
}

fn check_png(bytes: &[u8]) -> Result<()> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    if bytes.len() < 33 || bytes[..8] != SIGNATURE {
        bail!("output is not a PNG or OpenEXR frame");
    }
    if u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) != 13
        || &bytes[12..16] != b"IHDR"
    {
        bail!("PNG does not start with IHDR");
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as u64;
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as u64;
    if width == 0 || height == 0 || width > i32::MAX as u64 || height > i32::MAX as u64 {
        bail!("PNG dimensions are out of range: {width}x{height}");
    }
    let (depth, color, compression, filter, interlace) =
        (bytes[24], bytes[25], bytes[26], bytes[27], bytes[28]);
    if !matches!(depth, 8 | 16)
        || !matches!(color, 0 | 2 | 4 | 6)
        || compression != 0
        || filter != 0
        || interlace > 1
    {
        bail!("unsupported PNG header");
    }
    Ok(())
}

#[cfg(unix)]
fn open_frame(output: &Path) -> Result<(std::fs::File, u64)> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;

    let dir = CString::new(output.as_os_str().as_bytes())
        .with_context(|| format!("output path contains NUL: {}", output.display()))?;
    // SAFETY: plain libc call on a valid, NUL-terminated path.
    let dir_fd = unsafe {
        libc::open(
            dir.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
        )
    };
    if dir_fd < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("opening output directory {}", output.display()));
    }
    // SAFETY: the descriptor is owned from here on.
    let dir_fd = unsafe { OwnedFd::from_raw_fd(dir_fd) };
    let name = CString::new(FRAME_FILE).expect("frame name is static");
    // SAFETY: dir_fd is live and name is NUL-terminated.
    let fd = unsafe {
        libc::openat(
            dir_fd.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("opening {FRAME_FILE} in {}", output.display()));
    }
    // SAFETY: the descriptor is owned from here on.
    let file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(fd) });
    let meta = file.metadata().context("inspecting frame handle")?;
    if !meta.file_type().is_file() {
        bail!("{FRAME_FILE} is not a regular file");
    }
    if meta.nlink() != 1 {
        bail!("{FRAME_FILE} is not a single-link regular file");
    }
    let size = meta.len();
    Ok((file, size))
}

#[cfg(windows)]
use windows::open_frame;

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(33);
        bytes.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        bytes.extend_from_slice(&13u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&[8, 6, 0, 0, 0]);
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes
    }

    #[test]
    fn reads_a_plain_frame() {
        let dir = tempfile::tempdir().expect("tempdir");
        let frame = png(4, 2);
        std::fs::write(dir.path().join(FRAME_FILE), &frame).expect("frame");
        assert_eq!(read_output(dir.path()).expect("read"), frame);
    }

    #[test]
    fn rejects_relative_and_missing() {
        assert!(read_output(Path::new("out")).is_err());
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(read_output(dir.path()).is_err());
    }

    #[test]
    fn rejects_non_png_payloads() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(FRAME_FILE), b"<html>").expect("frame");
        assert!(read_output(dir.path()).is_err());

        let huge = png(u32::MAX, u32::MAX);
        std::fs::write(dir.path().join(FRAME_FILE), &huge).expect("frame");
        assert!(read_output(dir.path()).is_err());

        let mut bad = png(4, 2);
        bad[24] = 1;
        std::fs::write(dir.path().join(FRAME_FILE), &bad).expect("frame");
        assert!(read_output(dir.path()).is_err());
    }

    #[test]
    fn rejects_empty_frames() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::File::create(dir.path().join(FRAME_FILE)).expect("frame");
        assert!(read_output(dir.path()).is_err());
    }

    fn exr(width: u32, height: u32) -> Vec<u8> {
        use exr::prelude::{
            AnyChannel, AnyChannels, Encoding, FlatSamples, Image, ImageAttributes, IntegerBounds,
            Layer, LayerAttributes, SmallVec, Text, WritableImage,
        };
        let count = (width as usize) * (height as usize);
        let mut chans: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
        for channel in ["B", "G", "R"] {
            chans.push(AnyChannel::new(
                Text::from(channel),
                FlatSamples::F32(vec![0.5; count]),
            ));
        }
        let layer = Layer::new(
            (width as usize, height as usize),
            LayerAttributes::default(),
            Encoding::FAST_LOSSLESS,
            AnyChannels::sort(chans),
        );
        let image = Image {
            attributes: ImageAttributes::new(IntegerBounds::from_dimensions((
                width as usize,
                height as usize,
            ))),
            layer_data: layer,
        };
        let mut buf = std::io::Cursor::new(Vec::new());
        image.write().to_buffered(&mut buf).unwrap();
        buf.into_inner()
    }

    #[test]
    fn accepts_valid_exr_and_rejects_corrupt_one() {
        let valid = exr(4, 2);
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(FRAME_FILE), &valid).expect("frame");
        assert_eq!(read_output(dir.path()).expect("read"), valid);

        let mut bad_version = valid.clone();
        bad_version[4] = 3;
        std::fs::write(dir.path().join(FRAME_FILE), &bad_version).expect("frame");
        assert!(read_output(dir.path()).is_err());

        std::fs::write(dir.path().join(FRAME_FILE), &valid[..12]).expect("frame");
        assert!(read_output(dir.path()).is_err());

        std::fs::write(dir.path().join(FRAME_FILE), b"garbage").expect("frame");
        assert!(read_output(dir.path()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_links_and_directories() {
        let dir = tempfile::tempdir().expect("tempdir");
        let real = dir.path().join("real.png");
        std::fs::write(&real, png(4, 2)).expect("real");
        std::os::unix::fs::symlink(&real, dir.path().join(FRAME_FILE)).expect("link");
        assert!(read_output(dir.path()).is_err());

        std::fs::remove_file(dir.path().join(FRAME_FILE)).expect("unlink");
        std::fs::create_dir(dir.path().join(FRAME_FILE)).expect("dir");
        assert!(read_output(dir.path()).is_err());

        std::fs::remove_dir(dir.path().join(FRAME_FILE)).expect("rmdir");
        std::fs::write(dir.path().join("real.png"), png(4, 2)).unwrap();
        std::fs::hard_link(&real, dir.path().join(FRAME_FILE)).expect("hard link");
        assert!(read_output(dir.path()).is_err());
    }
}
