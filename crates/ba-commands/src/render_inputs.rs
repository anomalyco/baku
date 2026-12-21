//! A .blend stores paths, not the loaded contents of external files.
//! A render runs in another process and reads those files itself, so a file
//! that changed after the session read it would render bytes the author never
//! saw. Stamp every external input when the session loads it: [`Inputs::loaded`]
//! for a file a program read; the walk that stamps the files of a scene that was
//! just opened is `render_inputs/scan.rs`. A refresh never blesses a path it has
//! not seen; an input without a load-time stamp fails closed.
mod scan;

#[cfg(feature = "farm")]
pub(crate) use scan::{library_chain, record_path, resolve_export_path};
pub use scan::library_owners;

use crate::file_rollback;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    path::{Path, PathBuf},
    time::SystemTime,
};

/// A pattern naming more files than this fails closed instead of turning every
/// render into thousands of stat calls.
const MAX_PATTERN_FILES: usize = 8192;
/// A cache directory with more entries than this fails closed.
const MAX_DIR_ENTRIES: usize = 8192;

#[derive(Debug, Default, Clone)]
pub struct Inputs {
    /// A warm renderer can reuse already-loaded linked IDs. Size and mtime
    /// alone cannot prove that it would see the same master on a cold open.
    libraries: BTreeMap<PathBuf, Option<String>>,
    /// Ordinary inputs by path: images sharing one file cost one stamp.
    /// A path without a load-time stamp is unverified.
    files: BTreeMap<PathBuf, State>,
    /// A numbered image or volume can become a sequence on the next script line.
    /// Its sibling receipts belong to that Image or Volume session_uid, not to the
    /// global file table: they never authorize another ID or filepath.
    sequences: BTreeMap<i64, Sequence>,
    /// The id that names each path, so an error points at the scene.
    labels: BTreeMap<PathBuf, String>,
    /// External kinds that exist but name no file we can check (fail closed).
    unverified: BTreeSet<String>,
    has_cache: bool,
    live_cache: Option<String>,
    /// The .blend relative paths resolve against, when the session has one.
    blend: Option<PathBuf>,
    inspection_error: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stamp {
    len: u64,
    mtime: SystemTime,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    /// The size and modification time read when the session loaded the file.
    Loaded(Stamp),
    /// The file did not exist at load; a render reads the same nothing.
    Absent,
    /// First seen by a refresh: no way to know what the session read.
    Unverified,
    /// A cache or bake directory, by the files it held at load.
    Dir(Vec<(OsString, Stamp)>),
}

#[derive(Debug, PartialEq, Eq, Clone)]
struct Frame {
    identity: (u64, u64, u64),
    stamp: file_rollback::Stamp,
}

impl Frame {
    fn read(path: &Path) -> Option<Self> {
        // Both checks reject symbolic links. Identity also catches a
        // replacement that preserves bytes and modification time.
        let identity = file_rollback::file_identity(path)?;
        let stamp = file_rollback::stamp(path).ok()?;
        (file_rollback::file_identity(path)? == identity).then_some(Self { identity, stamp })
    }
}

#[derive(Debug, Clone)]
struct Sequence {
    anchor: PathBuf,
    directory: PathBuf,
    frames: std::sync::Arc<BTreeMap<PathBuf, Option<Frame>>>,
    /// Only set during sequence playback. A still reads just its anchor.
    active: Option<(String, i64)>,
}

impl Sequence {
    fn verify(&self) -> Result<(), CommandError> {
        let Some((label, duration)) = &self.active else {
            return Ok(());
        };
        if self
            .anchor
            .parent()
            .and_then(|p| p.canonicalize().ok())
            .as_ref()
            != Some(&self.directory)
        {
            return Err(input_error(
                label,
                &self.anchor,
                "sequence directory changed",
            ));
        }
        // A warm worker can skip the RNA scan. Check membership here too;
        // Blender often reports duration 1 even for a longer sequence.
        let paths = expand_path(&self.anchor, *duration, true)
            .ok_or_else(|| invalid(format!("{label}: cannot verify an external input")))?;
        for path in paths {
            if !self.frames.contains_key(&path) {
                return Err(input_error(label, &path, "unverified file or path change"));
            }
        }
        // Walk the original list, not only today's directory entries: a
        // deleted or renamed sibling must not disappear from verification.
        for (path, before) in self.frames.iter() {
            if before.is_none() || Frame::read(path) != *before {
                return Err(input_error(
                    label,
                    path,
                    "sequence frame changed, missing or unreadable",
                ));
            }
        }
        Ok(())
    }
}

fn input_error(label: &str, path: &Path, reason: &str) -> CommandError {
    let name = if label.is_empty() {
        path.display().to_string()
    } else {
        format!("{label}: {}", path.display())
    };
    invalid(format!("{name}: {reason}"))
        .with_details(json!({"inputs":[{"path":path,"reason":reason,"id":label}]}))
}

fn invalid(reason: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, reason)
        .with_hint("Reload the changed input or reopen the scene before rendering.")
}

/// What the path holds now. Only a regular file (or a directory for a cache)
/// is a stamp; anything unreadable is never blessed.
fn load(path: &Path) -> State {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_dir() => dir_stamp(path),
        Ok(meta) if meta.is_file() => match meta.modified() {
            Ok(mtime) => State::Loaded(Stamp {
                len: meta.len(),
                mtime,
            }),
            Err(_) => State::Unverified,
        },
        Ok(_) => State::Unverified,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => State::Absent,
        Err(_) => State::Unverified,
    }
}

/// A geometry-nodes bake may split metadata and blobs into subfolders.
/// Fail closed on links, unreadable entries, or an unbounded walk.
fn dir_stamp(path: &Path) -> State {
    fn walk(
        base: &Path,
        path: &Path,
        out: &mut Vec<(OsString, Stamp)>,
        depth: usize,
    ) -> Option<()> {
        if depth > 16 {
            return None;
        }
        for entry in std::fs::read_dir(path).ok()? {
            let entry = entry.ok()?;
            if out.len() >= MAX_DIR_ENTRIES || entry.file_type().ok()?.is_symlink() {
                return None;
            }
            let meta = entry.metadata().ok()?;
            let file = entry.path();
            let name = file.strip_prefix(base).ok()?.as_os_str().to_owned();
            out.push((
                name,
                Stamp {
                    len: meta.len(),
                    mtime: meta.modified().ok()?,
                },
            ));
            if meta.is_dir() {
                walk(base, &file, out, depth + 1)?
            }
        }
        Some(())
    }
    let mut stamps = Vec::new();
    if walk(path, path, &mut stamps, 0).is_none() {
        return State::Unverified;
    }
    stamps.sort_by(|a, b| a.0.cmp(&b.0));
    State::Dir(stamps)
}

impl Inputs {
    pub fn inspection_error(&self) -> Option<&str> {
        self.inspection_error
            .as_deref()
            .or(self.live_cache.as_deref())
    }
    /// A program read this file (or this cache directory). Stamp it now so a
    /// later `fs.write` is not blessed by a refresh. Paths are absolute or
    /// start with `//` against the session's .blend; call it when the read
    /// happens, before the program can write the file.
    pub fn loaded(&mut self, path: &Path) {
        let path = self.resolve_loaded(path);
        let mut member = false;
        for sequence in self.sequences.values_mut() {
            if sequence.active.is_some()
                && let Some(frame) = std::sync::Arc::make_mut(&mut sequence.frames).get_mut(&path)
            {
                *frame = Frame::read(&path);
                member = true;
            }
        }
        if !member || self.files.contains_key(&path) {
            self.files.insert(path.clone(), load(&path));
        }
    }

    fn resolve_loaded(&self, path: &Path) -> PathBuf {
        let text = path.to_string_lossy();
        let Some(rest) = text.strip_prefix("//") else {
            return normalize(path.to_owned());
        };
        normalize(
            self.blend
                .as_ref()
                .and_then(|blend| blend.parent())
                .unwrap_or(Path::new(""))
                .join(rest),
        )
    }
    pub fn verify(&self) -> Result<(), CommandError> {
        if let Some(e) = &self.inspection_error {
            return Err(invalid(e));
        }
        if let Some(label) = self.unverified.first() {
            return Err(invalid(format!("{label}: cannot verify an external input")));
        }
        for (path, state) in &self.files {
            let reason = match state {
                State::Loaded(before) => match std::fs::metadata(path) {
                    Ok(meta) if meta.is_file() => {
                        let now = meta.modified().ok().map(|mtime| Stamp {
                            len: meta.len(),
                            mtime,
                        });
                        match now {
                            Some(now) if now == *before => continue,
                            Some(now) if now.len != before.len => "changed size",
                            Some(_) => "changed modification time",
                            None => "missing or unreadable",
                        }
                    }
                    _ => "missing or unreadable",
                },
                State::Absent => match std::fs::metadata(path) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    _ => "appeared after the session read its inputs",
                },
                State::Unverified => "unverified file or path change",
                State::Dir(before) => match dir_stamp(path) {
                    State::Dir(now) if now == *before => continue,
                    State::Absent => "cache was removed",
                    State::Dir(_) => "cache changed",
                    _ => "cache is unreadable",
                },
            };
            let label = self
                .labels
                .get(path)
                .map(String::as_str)
                .unwrap_or_default();
            return Err(input_error(label, path, reason));
        }
        for sequence in self.sequences.values() {
            sequence.verify()?;
        }
        Ok(())
    }

    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        self.files
            .keys()
            .chain(
                self.sequences
                    .values()
                    .filter(|sequence| sequence.active.is_some())
                    .flat_map(|sequence| sequence.frames.keys()),
            )
            .map(PathBuf::as_path)
            .collect::<BTreeSet<_>>()
            .into_iter()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty() && self.unverified.is_empty()
    }
}

fn expand_path(path: &Path, frames: i64, numbered_image: bool) -> Option<Vec<PathBuf>> {
    let text = path.to_string_lossy();
    if frames > MAX_PATTERN_FILES as i64 {
        return None;
    }
    let (hash, digits, first) = if let Some(hash) = text.find('#') {
        (
            hash,
            text[hash..].chars().take_while(|c| *c == '#').count(),
            1,
        )
    } else if frames > 0 {
        // Most Blender sequences name an actual numbered frame, not a
        // template (smoke.0100.vdb or diffuse_0001.png).
        let stem = path.file_stem()?.to_str()?;
        let digits = stem.bytes().rev().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            return None;
        }
        let offset = stem.len() - digits;
        (
            text.len() - path.file_name()?.to_str()?.len() + offset,
            digits,
            stem[offset..].parse::<i64>().ok()?,
        )
    } else {
        return Some(vec![path.to_owned()]);
    };
    if digits > 18 {
        return None;
    }
    let prefix = &text[..hash];
    let suffix = &text[hash + digits..];
    let directory = path.parent().unwrap_or(Path::new("."));
    let stem = prefix.rsplit(std::path::is_separator).next()?;
    let mut paths = BTreeSet::new();
    let entries = std::fs::read_dir(directory);
    if numbered_image && entries.is_err() {
        return None;
    }
    if let Ok(entries) = entries {
        for entry in entries {
            let entry = entry.ok()?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with(stem) || !name.ends_with(suffix) {
                continue;
            }
            if name.len() < stem.len() + suffix.len() {
                continue;
            }
            let middle = &name[stem.len()..name.len() - suffix.len()];
            // e.g. f_0001.png can reach f_10000.png but never f_2.png
            // or f_00002.png. Do not even open unrelated numbered stills.
            if numbered_image
                && (middle.len() < digits || (middle.len() > digits && middle.starts_with('0')))
            {
                continue;
            }
            if !middle.is_empty() && middle.bytes().all(|b| b.is_ascii_digit()) {
                paths.insert(directory.join(&name));
                if paths.len() > MAX_PATTERN_FILES {
                    return None;
                }
            }
        }
    }
    for frame in first..first.checked_add(frames.max(0))? {
        paths.insert(PathBuf::from(format!(
            "{prefix}{frame:0width$}{suffix}",
            width = digits
        )));
    }
    (paths.len() <= MAX_PATTERN_FILES).then(|| paths.into_iter().collect())
}

/// Lexically remove `.` and `..` so one file has one path across scans (a save
/// may rewrite a path as relative through its parent).
fn normalize(path: PathBuf) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(name)) if name != ".." => {
                    out.pop();
                }
                _ => {
                    if !out.has_root() {
                        out.push("..");
                    }
                }
            },
            other => out.push(other.as_os_str()),
        }
    }
    out
}
