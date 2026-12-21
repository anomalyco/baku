//! File authority of the native commands.
//!
//! A host decides which paths a command may read and write and records what it
//! replaces. [`DirectFiles`] is the caller's own filesystem: absolute paths, a
//! link followed to its target, and a publication that replaces every
//! destination or none.
use super::{failed, invalid};
use ba_protocol::{CommandError, ErrorCode};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub enum Payload {
    Bytes(Vec<u8>),
    /// A finished file on the destination's filesystem.
    Staged(tempfile::TempPath),
}

pub struct Output {
    pub path: PathBuf,
    pub data: Payload,
}

impl Output {
    pub fn bytes(path: impl Into<PathBuf>, data: Vec<u8>) -> Self {
        Self {
            path: path.into(),
            data: Payload::Bytes(data),
        }
    }
}

pub trait FileHost {
    /// The absolute path a name stands for, its links unfollowed: where a
    /// relative path is rooted is the host's to say.
    fn locate(&self, path: &Path) -> Result<PathBuf, CommandError>;
    /// The absolute path a command may read.
    fn source(&self, path: &Path) -> Result<PathBuf, CommandError>;
    fn read(&self, path: &Path) -> Result<Vec<u8>, CommandError>;
    /// The absolute file a write to `path` replaces.
    fn destination(&self, path: &Path) -> Result<PathBuf, CommandError>;
    /// Replace every destination, or leave all of them as they were.
    fn publish(&mut self, outputs: Vec<Output>) -> Result<(), CommandError>;
}

#[derive(Default)]
pub struct DirectFiles;

/// The path made absolute, without touching the filesystem.
pub fn absolute(path: &Path) -> Result<PathBuf, CommandError> {
    if path.as_os_str().is_empty() {
        return Err(invalid("Empty path", "Pass a file path."));
    }
    // `.` and `..` go by the path's text, so a directory that is still to
    // be made is never asked what its parent is.
    std::path::absolute(path)
        .map(|path| normalized(&path))
        .map_err(|e| {
            invalid(
                format!("Invalid path '{}': {e}", path.display()),
                "Pass an absolute path.",
            )
        })
}

/// Remove `.`, `..` and a trailing separator from a path by its text.
pub fn normalized(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// A directory as the filesystem resolves it, links and `..` in order, for
/// as far as it exists; what is still to be made follows by its text.
fn real_directory(path: &Path) -> PathBuf {
    let mut real = PathBuf::new();
    for part in path.components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                real.pop();
            }
            std::path::Component::Normal(name) => {
                let next = real.join(name);
                real = std::fs::canonicalize(&next).unwrap_or(next);
            }
            other => real.push(other),
        }
    }
    real
}

/// Follow a chain of links at the leaf, so the target is replaced and the link kept.
fn resolve_leaf(path: PathBuf) -> Result<PathBuf, CommandError> {
    let mut current = path;
    let mut followed = false;
    for _ in 0..32 {
        match std::fs::read_link(&current) {
            Ok(target) => {
                // A link's target is the filesystem's to resolve, `..` included.
                followed = true;
                current = match current.parent() {
                    Some(parent) if target.is_relative() => parent.join(target),
                    _ => target,
                };
            }
            Err(_) => {
                // Where a link led is named by its real directory, so the path
                // means the same file however it is taken apart again.
                if followed
                    && let (Some(parent), Some(name)) = (current.parent(), current.file_name())
                {
                    current = real_directory(parent).join(name);
                }
                return Ok(current);
            }
        }
    }
    Err(invalid(
        format!("'{}' is a loop of symbolic links", current.display()),
        "Pass a path whose links resolve.",
    ))
}

/// An empty file near `destination`, deleted unless it is published: in its
/// directory, or in the nearest ancestor that exists when that is still to be made.
pub fn stage_beside(destination: &Path) -> Result<tempfile::TempPath, CommandError> {
    let dir = destination
        .ancestors()
        .skip(1)
        .find(|dir| !dir.as_os_str().is_empty() && dir.is_dir())
        .unwrap_or(Path::new("."));
    let suffix = destination
        .extension()
        .map(|ext| format!(".{}", ext.to_string_lossy()))
        .unwrap_or_default();
    tempfile::Builder::new()
        .prefix(".ba-export-")
        .suffix(&suffix)
        .tempfile_in(dir)
        .map(tempfile::NamedTempFile::into_temp_path)
        .map_err(|e| failed(format!("Cannot stage a file in '{}': {e}", dir.display())))
}

/// The largest file a command reads whole (4 GiB).
const MAX_READ: u64 = 4 << 30;

impl FileHost for DirectFiles {
    fn locate(&self, path: &Path) -> Result<PathBuf, CommandError> {
        absolute(path)
    }

    fn source(&self, path: &Path) -> Result<PathBuf, CommandError> {
        absolute(path)
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, CommandError> {
        let error = |e: std::io::Error| {
            let code = if e.kind() == std::io::ErrorKind::NotFound {
                ErrorCode::NotFound
            } else {
                ErrorCode::BlenderError
            };
            CommandError::new(code, format!("Cannot read '{}': {e}", path.display()))
                .with_hint("Check that the file exists and is readable.")
        };
        // A device or a pipe has no end to read to, and a pipe not even a
        // beginning: ask what the path is before opening it.
        if !std::fs::metadata(path).map_err(error)?.is_file() {
            return Err(invalid(
                format!("'{}' is not a regular file", path.display()),
                "Pass the path of a file.",
            ));
        }
        let file = std::fs::File::open(path).map_err(error)?;
        let metadata = file.metadata().map_err(error)?;
        if !metadata.is_file() {
            return Err(invalid(
                format!("'{}' is not a regular file", path.display()),
                "Pass the path of a file.",
            ));
        }
        if metadata.len() > MAX_READ {
            return Err(invalid(
                format!("'{}' is larger than 4 GiB", path.display()),
                "Split the asset or reduce its resources.",
            ));
        }
        let mut data = Vec::with_capacity(metadata.len() as usize);
        file.take(MAX_READ + 1)
            .read_to_end(&mut data)
            .map_err(error)?;
        if data.len() as u64 > MAX_READ {
            return Err(invalid(
                format!("'{}' is larger than 4 GiB", path.display()),
                "Split the asset or reduce its resources.",
            ));
        }
        Ok(data)
    }

    fn destination(&self, path: &Path) -> Result<PathBuf, CommandError> {
        let path = resolve_leaf(absolute(path)?)?;
        if path.exists() && !path.is_file() {
            return Err(invalid(
                format!("'{}' is not a regular file", path.display()),
                "Pass a file path, not a directory.",
            ));
        }
        Ok(path)
    }

    fn publish(&mut self, outputs: Vec<Output>) -> Result<(), CommandError> {
        let mut created = Vec::new();
        let result = publish_all(outputs, &mut created);
        if result.is_err() {
            // Deepest first; a directory something else filled stays.
            for dir in created.iter().rev() {
                let _ = std::fs::remove_dir(dir);
            }
        }
        result
    }
}

fn create_parents(path: &Path, created: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let Some(parent) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) else {
        return Ok(());
    };
    let mut missing = Vec::new();
    let mut dir = Some(parent);
    while let Some(current) = dir.filter(|dir| !dir.exists()) {
        missing.push(current.to_owned());
        dir = current.parent();
    }
    for dir in missing.into_iter().rev() {
        match std::fs::create_dir(&dir) {
            Ok(()) => created.push(dir),
            // Another writer, or a `..` that names a directory just made.
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// The file a destination names, for telling two outputs of one batch apart.
fn identity(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default();
    let parent = path.parent().unwrap_or(Path::new("."));
    let parent = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_owned());
    let file = parent.join(name);
    // Names differing only in case are one file where the filesystem folds case.
    if cfg!(any(windows, target_os = "macos")) {
        PathBuf::from(file.to_string_lossy().to_lowercase())
    } else {
        file
    }
}

/// Whether two destinations are one file, however each was spelled.
pub fn same_file(a: &Path, b: &Path) -> bool {
    identity(a) == identity(b)
}

/// A second name for `path`'s current file, so it can be put back.
fn keep_previous(path: &Path) -> std::io::Result<tempfile::TempPath> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let aside = tempfile::Builder::new()
        .prefix(".ba-previous-")
        .tempfile_in(dir)?
        .into_temp_path();
    // The reserved name is kept: the copy goes into the file it already is.
    let mut from = std::fs::File::open(path)?;
    let mut to = std::fs::OpenOptions::new().write(true).open(&aside)?;
    std::io::copy(&mut from, &mut to)?;
    to.flush()?;
    Ok(aside)
}

fn publish_all(outputs: Vec<Output>, created: &mut Vec<PathBuf>) -> Result<(), CommandError> {
    let io =
        |path: &Path, e: std::io::Error| failed(format!("Cannot write '{}': {e}", path.display()));
    let mut seen = std::collections::HashSet::new();
    // Stage everything before the first destination changes.
    let mut staged = Vec::with_capacity(outputs.len());
    for output in outputs {
        create_parents(&output.path, created).map_err(|e| io(&output.path, e))?;
        if !seen.insert(identity(&output.path)) {
            return Err(invalid(
                format!("Two outputs name '{}'", output.path.display()),
                "Remove the link that makes one output file another's name.",
            ));
        }
        let file = match output.data {
            Payload::Staged(file) => file,
            Payload::Bytes(data) => {
                let dir = output.path.parent().unwrap_or(Path::new("."));
                let mut tmp = tempfile::Builder::new()
                    .prefix(".ba-export-")
                    .tempfile_in(dir)
                    .map_err(|e| io(&output.path, e))?;
                tmp.write_all(&data).map_err(|e| io(&output.path, e))?;
                tmp.flush().map_err(|e| io(&output.path, e))?;
                tmp.into_temp_path()
            }
        };
        staged.push((output.path, file));
    }
    // Each rename replaces its destination in one step, so a reader sees the
    // old file or the new one. A batch keeps the old files to undo itself.
    let batch = staged.len() > 1;
    let mut done: Vec<(PathBuf, Option<tempfile::TempPath>)> = Vec::new();
    let mut failure = None;
    for (path, file) in staged {
        let step = (|| -> std::io::Result<Option<tempfile::TempPath>> {
            let previous = if batch && path.exists() {
                Some(keep_previous(&path)?)
            } else {
                None
            };
            ba_protocol::platform::replace_file(&file, &path)?;
            Ok(previous)
        })();
        match step {
            Ok(previous) => {
                // The staged name is gone: nothing left for its guard to delete.
                let _ = file.keep();
                done.push((path, previous));
            }
            Err(e) => {
                failure = Some(io(&path, e));
                break;
            }
        }
    }
    let Some(error) = failure else {
        return Ok(());
    };
    let mut lost = Vec::new();
    for (path, previous) in done.into_iter().rev() {
        match previous {
            None => {
                let _ = std::fs::remove_file(&path);
            }
            Some(aside) => match ba_protocol::platform::replace_file(&aside, &path) {
                Ok(()) => {
                    let _ = aside.keep();
                }
                // Keep the old file under its other name rather than lose it.
                Err(_) => lost.push(aside.keep().unwrap_or_else(|e| e.path.to_path_buf())),
            },
        }
    }
    if lost.is_empty() {
        return Err(error);
    }
    Err(CommandError::new(
        ErrorCode::InvalidState,
        format!("{}; previous files could not be put back", error.message),
    )
    .with_details(serde_json::json!({"previous": lost})))
}
