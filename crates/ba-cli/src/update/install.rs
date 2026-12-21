use super::{
    Options, receipt,
    release::{Fetch, Verified},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    fs::{self, File},
    io::{self, Seek},
    path::{Path, PathBuf},
    process::Command,
};

fn binary(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

fn present(path: &Path) -> io::Result<bool> {
    match path.symlink_metadata() {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn plain_dir(path: &Path) -> Result<()> {
    let m = path.symlink_metadata()?;
    ensure!(
        m.is_dir() && !m.is_symlink(),
        "Expected directory: {}",
        path.display()
    );
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        ensure!(
            m.file_attributes() & 0x400 == 0,
            "Unexpected junction: {}",
            path.display()
        );
    }
    Ok(())
}

pub(super) fn current(prefix: &Path) -> Result<Option<String>> {
    let current = prefix.join("current");
    if !present(&current)? {
        return Ok(None);
    }
    #[cfg(unix)]
    let target = prefix.join(fs::read_link(&current).context("current is not a symlink")?);
    #[cfg(windows)]
    let target = junction::get_target(&current).context("current is not a junction")?;
    if !target.join("bin").join(binary("ba")).is_file() {
        return Ok(None);
    }
    Ok(target.file_name().and_then(|n| n.to_str()).map(|name| {
        name.split_once('~')
            .map_or(name, |(version, _)| version)
            .to_owned()
    }))
}

#[cfg(unix)]
fn extract(file: File, dest: &Path, release: &Verified) -> Result<PathBuf> {
    let reader = io::BufReader::new(file);
    #[cfg(target_os = "linux")]
    let reader =
        ruzstd::decoding::StreamingDecoder::new(reader).context("Invalid Zstandard archive")?;
    #[cfg(target_os = "macos")]
    let reader = lzma_rust2::XzReader::new(reader, true);
    // Only signed release archives reach here. tar::unpack confines paths to dest.
    tar::Archive::new(reader).unpack(dest)?;
    Ok(dest.join(format!("baku-{}-{}", release.version, release.platform)))
}

#[cfg(windows)]
fn extract(file: File, dest: &Path, release: &Verified) -> Result<PathBuf> {
    let mut archive = zip::ZipArchive::new(io::BufReader::new(file))?;
    archive.extract(dest)?;
    if dest.join("bin/ba.exe").is_file() {
        Ok(dest.to_owned())
    } else {
        Ok(dest.join(format!("baku-{}-{}", release.version, release.platform)))
    }
}

/// A package renders through its Cycles worker. One from before the worker carries the
/// engine library and its data directory instead, and one in between may carry both.
fn validate(root: &Path, version: &str) -> Result<()> {
    plain_dir(root)?;
    for d in ["bin", "skills/baku"] {
        plain_dir(&root.join(d)).with_context(|| format!("Missing {d}"))?;
    }
    let cli = root.join("bin").join(binary("ba"));
    let worker = root.join("lib/cycles").join(binary("ba-cycles-worker"));
    let mut files = vec![
        cli.clone(),
        root.join("bin").join(binary("ba-daemon")),
        root.join("LICENSE"),
        root.join("skills/baku/SKILL.md"),
    ];
    let library = root.join("lib/5.3");
    if present(&library)? {
        plain_dir(&library)?;
        #[cfg(windows)]
        ensure!(root.join("bin/baku.dll").is_file(), "Missing bin/baku.dll");
    }
    if present(&worker)? || !present(&library)? {
        for d in ["lib", "lib/cycles"] {
            plain_dir(&root.join(d)).with_context(|| format!("Missing {d}"))?;
        }
        files.push(worker.clone());
    }
    for path in files {
        let m = path
            .symlink_metadata()
            .with_context(|| format!("Missing {}", path.display()))?;
        ensure!(m.is_file() && m.len() > 0, "Invalid {}", path.display());
        #[cfg(unix)]
        if path.parent() == cli.parent() || path == worker {
            use std::os::unix::fs::PermissionsExt;
            ensure!(
                m.permissions().mode() & 0o111 != 0,
                "Not executable: {}",
                path.display()
            );
        }
    }
    let probe = Command::new(&cli)
        .arg("--version")
        .output()
        .context("Checking staged ba")?;
    let text = String::from_utf8_lossy(&probe.stdout);
    ensure!(
        probe.status.success() && text.split_whitespace().take(2).eq(["ba", version]),
        "Staged ba did not report {version}"
    );
    Ok(())
}

#[cfg(unix)]
fn command_link(options: &Options, name: &str, stage: &Path) -> Result<Option<(PathBuf, PathBuf)>> {
    let path = options.bin.join(name);
    let dest = options.prefix.join("current/bin").join(name);
    if present(&path)? {
        let existing = fs::read_link(&path)
            .with_context(|| format!("Refusing to replace {}", path.display()))?;
        let existing = options.bin.join(existing);
        if existing == dest {
            return Ok(None);
        }
        ensure!(
            existing.starts_with(&options.prefix)
                && existing.ends_with(Path::new("bin").join(name)),
            "Unrelated command link: {}",
            path.display()
        );
    }
    let tmp = stage.join(name);
    std::os::unix::fs::symlink(dest, &tmp)?;
    Ok(Some((tmp, path)))
}

#[cfg(any(windows, test))]
fn windows_shim(root: &str, name: &str) -> String {
    format!("@echo off\r\n\"{root}\\current\\bin\\{name}.exe\" %*\r\nexit /b %ERRORLEVEL%\r\n")
}

#[cfg(any(windows, test))]
fn matches_shim(text: &str, root: &str, name: &str, default_bin: bool) -> bool {
    let matches = |path: &str| text.lines().eq(windows_shim(path, name).lines());
    if default_bin && matches(r"%~dp0..") {
        return true;
    }
    let verbatim = match root.strip_prefix(r"\\") {
        Some(share) => format!(r"\\?\UNC\{share}"),
        None => format!(r"\\?\{root}"),
    };
    matches(root) || matches(&verbatim)
}

#[cfg(windows)]
fn command_link(options: &Options, name: &str, stage: &Path) -> Result<Option<(PathBuf, PathBuf)>> {
    use ba_supervisor::paths::display_path;
    let path = options.bin.join(format!("{name}.cmd"));
    // installed_prefix canonicalizes the executable (\\?\...), but install.json stores plain paths.
    let prefix = display_path(&options.prefix);
    let default_bin = Path::new(&display_path(&options.bin)) == Path::new(&prefix).join("bin");
    ensure!(
        default_bin || (prefix.is_ascii() && !prefix.contains(['"', '\n', '\r'])),
        "Use the default command directory with a non-ASCII prefix"
    );
    let root = prefix.replace('%', "%%");
    if present(&path)? {
        ensure!(
            matches_shim(&fs::read_to_string(&path)?, &root, name, default_bin),
            "Unrelated command: {}",
            path.display()
        );
        return Ok(None);
    }
    let tmp = stage.join(format!("{name}.cmd"));
    fs::write(
        &tmp,
        windows_shim(if default_bin { r"%~dp0.." } else { &root }, name),
    )?;
    Ok(Some((tmp, path)))
}

#[cfg(unix)]
pub fn point(prefix: &Path, version: &str, stage: &Path) -> Result<()> {
    let link = stage.join("current");
    std::os::unix::fs::symlink(Path::new("versions").join(version), &link)?;
    fs::rename(link, prefix.join("current"))?;
    Ok(())
}

#[cfg(windows)]
pub fn point(prefix: &Path, version: &str, stage: &Path) -> Result<()> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::{
        Storage::FileSystem::{FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT},
        System::{
            IO::DeviceIoControl,
            Ioctl::{FSCTL_GET_REPARSE_POINT, FSCTL_SET_REPARSE_POINT},
        },
    };
    let link = stage.join("current");
    junction::create(prefix.join("versions").join(version), &link)?;
    let current = prefix.join("current");
    if !present(&current)? {
        fs::rename(link, current)?;
        return Ok(());
    }
    junction::get_target(&current).context("Refusing to replace a non-junction current")?;
    // Retarget the existing junction in a single filesystem operation rather
    // than deleting the live name first. Copy the prepared mount point verbatim.
    let open = |p: &Path, write| {
        File::options()
            .read(true)
            .write(write)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(p)
    };
    let src = open(&link, false)?;
    let dst = open(&current, true)?;
    let mut data = [0u8; 16384];
    let mut size = 0;
    let mut written = 0;
    // SAFETY: synchronous calls; both handles and buffers live until return.
    unsafe {
        if DeviceIoControl(
            src.as_raw_handle(),
            FSCTL_GET_REPARSE_POINT,
            std::ptr::null(),
            0,
            data.as_mut_ptr().cast(),
            data.len() as u32,
            &mut size,
            std::ptr::null_mut(),
        ) == 0
            || DeviceIoControl(
                dst.as_raw_handle(),
                FSCTL_SET_REPARSE_POINT,
                data.as_ptr().cast(),
                size,
                std::ptr::null_mut(),
                0,
                &mut written,
                std::ptr::null_mut(),
            ) == 0
        {
            return Err(io::Error::last_os_error().into());
        }
    }
    Ok(())
}

// Keep one stable alias so switching current publishes the binaries and skill together.
pub(super) fn skills_link(prefix: &Path) -> Result<()> {
    let path = prefix.join("skills");
    #[cfg(unix)]
    let target = Path::new("current/skills");
    // Resolve aliases of the prefix, but never resolve current to a specific version.
    #[cfg(windows)]
    let target = PathBuf::from(ba_supervisor::paths::display_path(&prefix.canonicalize()?))
        .join("current/skills");
    if present(&path)? {
        #[cfg(unix)]
        let existing = fs::read_link(&path);
        #[cfg(windows)]
        let existing = junction::get_target(&path);
        ensure!(
            existing.is_ok_and(|link| link == target),
            "Refusing to replace unrelated {}",
            path.display()
        );
        return Ok(());
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, path)?;
    #[cfg(windows)]
    {
        let stage = tempfile::tempdir_in(prefix)?;
        let link = stage.path().join("skills");
        junction::create(target, &link)?;
        fs::rename(link, path)?;
    }
    Ok(())
}

/// Published trees are immutable: a broker may still spawn its verifier
/// and children from the old generation until its last receipt is durable.
/// '~' is outside the release version alphabet. The private staging nonce
/// distinguishes repairs without changing the logical version in receipts.
fn activate(prefix: &Path, version: &str, managed: bool, new: &Path, stage: &Path) -> Result<()> {
    let versions = prefix.join("versions");
    let target = versions.join(version);
    let generation = if present(&target)? {
        plain_dir(&target)?;
        ensure!(
            managed && target.join("bin").join(binary("ba")).is_file(),
            "Refusing to replace an unrelated version directory"
        );
        let nonce = stage
            .file_name()
            .and_then(|s| s.to_str())
            .context("invalid update generation")?;
        format!("{version}~{nonce}")
    } else {
        version.to_owned()
    };
    let destination = versions.join(&generation);
    ensure!(
        !present(&destination)?,
        "installation generation already exists"
    );
    skills_link(prefix)?;
    fs::rename(new, destination)?;
    point(prefix, &generation, stage)
}

pub(super) fn cleanup(_prefix: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        let old = _prefix.join("versions/ba.exe.old");
        if old.is_file() {
            fs::remove_file(old).context("Previous updater is still in use")?;
        }
    }
    Ok(())
}

pub(super) fn apply(
    options: &Options,
    release: &Verified,
    fetch: &Fetch<'_>,
    previous: Option<&str>,
) -> Result<Vec<super::Entry<String>>> {
    let prefix = &options.prefix;
    let versions = prefix.join("versions");
    let managed = receipt(prefix)?.is_some();
    if present(&versions)? {
        plain_dir(&versions)?;
    }
    if !managed {
        ensure!(
            !present(&prefix.join("current"))?
                && (!versions.exists() || versions.read_dir()?.next().is_none()),
            "Refusing unmanaged Baku installation at {}",
            prefix.display()
        );
    }
    fs::create_dir_all(&versions)?;
    let stage = tempfile::Builder::new()
        .prefix(".update-")
        .tempdir_in(&versions)?;
    let mut archive = tempfile::tempfile_in(stage.path())?;
    release.download(fetch, &mut archive)?;
    archive.rewind()?;
    let unpacked = stage.path().join("unpacked");
    fs::create_dir(&unpacked)?;
    let new = extract(archive, &unpacked, release).context("Extracting verified release")?;
    validate(&new, &release.version)?;
    let notes = super::release_notes(
        &new.join("bin").join(binary("ba")),
        previous,
        &release.version,
    );
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(prefix.join(".update.lock"))?;
    lock.try_lock().context("Another update is installing")?;
    cleanup(prefix)?;
    fs::create_dir_all(&options.bin)?;
    let commands = tempfile::tempdir_in(&options.bin)?;
    let mut links = Vec::new();
    for name in ["ba", "ba-daemon"] {
        if let Some(pair) = command_link(options, name, commands.path())? {
            links.push(pair);
        }
    }
    let receipt = stage.path().join("install.json");
    let mut text=json!({"app":"baku","artifact":"cli","channel":options.channel,"method":"direct",
        "root":ba_supervisor::paths::display_path(prefix),"install_dir":ba_supervisor::paths::display_path(&options.bin)}).to_string();
    text.push('\n');
    fs::write(&receipt, text)?;
    activate(prefix, &release.version, managed, &new, stage.path())?;
    fs::rename(receipt, prefix.join("install.json"))?;
    for (tmp, path) in links {
        fs::rename(tmp, path)?;
    }
    Ok(notes)
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
