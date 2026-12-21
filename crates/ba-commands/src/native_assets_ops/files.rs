//! File authority of the native commands.
//!
//! A host decides which paths a command may read and write and records what it
//! replaces. [`DirectFiles`] is the caller's own filesystem: absolute paths, a
//! link followed to its target, and a publication that replaces every
//! destination or none.
use super::{failed, invalid};
use ba_protocol::CommandError;
use std::{
    io::Write,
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

fn absolute(path: &Path) -> Result<PathBuf, CommandError> {
    if path.as_os_str().is_empty() {
        return Err(invalid("Empty path", "Pass a file path."));
    }
    std::path::absolute(path).map_err(|e| {
        invalid(
            format!("Invalid path '{}': {e}", path.display()),
            "Pass an absolute path.",
        )
    })
}

/// Follow a chain of links at the leaf, so the target is replaced and the link kept.
fn resolve_leaf(path: PathBuf) -> Result<PathBuf, CommandError> {
    let mut current = path;
    for _ in 0..32 {
        match std::fs::read_link(&current) {
            Ok(target) => {
                current = match current.parent() {
                    Some(parent) if target.is_relative() => parent.join(target),
                    _ => target,
                };
            }
            Err(_) => return Ok(current),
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

impl FileHost for DirectFiles {
    fn source(&self, path: &Path) -> Result<PathBuf, CommandError> {
        absolute(path)
    }

    fn read(&self, path: &Path) -> Result<Vec<u8>, CommandError> {
        std::fs::read(path).map_err(|e| {
            CommandError::new(
                ba_protocol::ErrorCode::NotFound,
                format!("Cannot read '{}': {e}", path.display()),
            )
            .with_hint("Check that the file exists and is readable.")
        })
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
        std::fs::create_dir(&dir)?;
        created.push(dir);
    }
    Ok(())
}

fn publish_all(outputs: Vec<Output>, created: &mut Vec<PathBuf>) -> Result<(), CommandError> {
    let io =
        |path: &Path, e: std::io::Error| failed(format!("Cannot write '{}': {e}", path.display()));
    // Stage everything before the first destination changes.
    let mut staged = Vec::with_capacity(outputs.len());
    for output in outputs {
        create_parents(&output.path, created).map_err(|e| io(&output.path, e))?;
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
    // Move each previous file aside, then the new one in; undo in reverse on failure.
    let mut done: Vec<(PathBuf, Option<tempfile::TempPath>)> = Vec::new();
    let mut failure = None;
    for (path, file) in staged {
        let step = (|| -> std::io::Result<Option<tempfile::TempPath>> {
            let previous = if path.exists() {
                let dir = path.parent().unwrap_or(Path::new("."));
                let aside = tempfile::Builder::new()
                    .prefix(".ba-previous-")
                    .tempfile_in(dir)?
                    .into_temp_path();
                std::fs::rename(&path, &aside)?;
                Some(aside)
            } else {
                None
            };
            if let Err(e) = std::fs::rename(&file, &path) {
                if let Some(aside) = &previous {
                    let _ = std::fs::rename(aside, &path);
                }
                return Err(e);
            }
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
    for (path, previous) in done.into_iter().rev() {
        let _ = std::fs::remove_file(&path);
        if let Some(aside) = previous
            && std::fs::rename(&aside, &path).is_ok()
        {
            let _ = aside.keep();
        }
    }
    Err(error)
}
