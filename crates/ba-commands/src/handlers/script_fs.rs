//! script.run's fs: files under the run's root (read and write) and its module paths
//! (read only). A path is relative to the base, or absolute inside it (the paths commands
//! return are absolute); anything outside, '..' above a base and symlinks (a Windows junction
//! too) leading out are refused, as for imports, and so are the Windows forms that are no file
//! under the base at all: a device name and an NTFS alternate data stream. Text (UTF-8) and binary,
//! each transfer at most config.script_max_source_bytes; writes go to a temporary file renamed over
//! the target, through a symbolic link to its target, and in place into a file with more than one
//! name (hard links), so every name sees the bytes: that write is staged beside the file but not
//! atomic, the final copy into it can be interrupted.
//!
//! Names are names: [`Roots::list`], [`Roots::exists`] and [`Roots::stat`] see every file, a
//! .blend included. Use `read_bytes` for data that is not UTF-8.

use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ba_protocol::{CommandError, ErrorCode};

fn io_error(op: &str, path: &str, error: std::io::Error) -> CommandError {
    let code = match error.kind() {
        std::io::ErrorKind::NotFound => ErrorCode::NotFound,
        _ => ErrorCode::ValidationError,
    };
    CommandError::new(code, format!("fs.{op} '{path}': {error}"))
}

fn invalid(message: String) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}

/// Check whether a canonical/resolved path names `baku.extensions.lock` or lives inside `.baku/extensions`.
fn is_extension_store_path(p: &Path) -> bool {
    let comps: Vec<String> = p
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    let lock_lower = ba_ext::LOCKFILE_NAME.to_ascii_lowercase();
    if let Some(last) = comps.last()
        && (*last == lock_lower || last.starts_with(&format!(".{lock_lower}.")))
    {
        return true;
    }
    comps
        .windows(2)
        .any(|w| w[0] == ".baku" && w[1] == "extensions")
}

/// Check if `(dev, ino)` (or Windows `(vol, file_index)`) matches any file inside `dir` recursively.
fn dir_contains_identity(dir: &Path, target_dev: u64, target_ino: u64) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if dir_contains_identity(&p, target_dev, target_ino) {
                return true;
            }
        } else if meta.is_file()
            && let Some((d, i, _)) = crate::file_rollback::file_identity(&p)
            && d == target_dev
            && i == target_ino
        {
            return true;
        }
    }
    false
}

/// Refuse any `fs.write` targeting Baku's extension lockfile (`baku.extensions.lock`) or
/// extension store (`.baku/extensions/...`), including through directory symlinks, file symlinks,
/// and hard links (comparing resolved `file_key` + OS `(dev, ino)` / Windows file index).
fn refuse_extension_store_write(
    op: &str,
    path: &str,
    full: &Path,
    root: &Path,
    ext_project: Option<&Path>,
) -> Result<(), CommandError> {
    let key = crate::file_rollback::file_key(full)
        .map_err(|e| invalid(format!("fs.{op} '{path}': {e}")))?;
    for candidate in [full, key.as_path()] {
        if ba_edit::lineage::managed(candidate).map_err(super::source::error)? {
            return Err(invalid(format!(
                "fs.{op} '{path}': edit sources and project state are managed; use session.save or ba edit."
            )));
        }
    }

    // 1. Check both lexical path and fully resolved target path (catches directory symlinks
    //    like `store -> .baku/extensions` and leaf symlinks to `baku.extensions.lock`).
    if is_extension_store_path(full) || is_extension_store_path(&key) {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!(
                "fs.{op} '{path}': refused write to Baku's extension lockfile or store (.baku/extensions is read-only to scripts)"
            ),
        )
        .with_hint("Manage extensions only via `ba extension install|remove|verify`."));
    }

    // 2. If the target already exists and has multiple hard links (nlink > 1), verify its OS
    //    file identity `(dev, ino)` / `(vol, index)` does NOT alias `baku.extensions.lock` or
    //    any file inside `.baku/extensions` under `root`, ancestor dirs up to `root`, or
    //    the explicitly bound `ext_project`.
    if let Some((dev, ino, nlink)) = crate::file_rollback::file_identity(&key)
        && nlink > 1
    {
        let mut bases: Vec<PathBuf> = vec![root.to_path_buf()];
        if let Some(ext_p) = ext_project {
            let canon = std::fs::canonicalize(ext_p).unwrap_or_else(|_| ext_p.to_path_buf());
            if !bases.contains(&canon) {
                bases.push(canon);
            }
        }
        let mut cur = key.parent();
        while let Some(d) = cur {
            if !bases.iter().any(|b| b == d) {
                bases.push(d.to_path_buf());
            }
            if d == root {
                break;
            }
            cur = d.parent();
        }
        for base in &bases {
            let lock = base.join(ba_ext::LOCKFILE_NAME);
            if let Some((ld, li, _)) = crate::file_rollback::file_identity(&lock)
                && ld == dev
                && li == ino
            {
                return Err(CommandError::new(
                    ErrorCode::ValidationError,
                    format!(
                        "fs.{op} '{path}': refused write to hard link targeting '{}' (the extension lockfile is read-only to scripts)",
                        ba_ext::LOCKFILE_NAME
                    ),
                )
                .with_hint("Manage extensions only via `ba extension install|remove|verify`."));
            }
            let store = base.join(".baku").join("extensions");
            if store.is_dir() && dir_contains_identity(&store, dev, ino) {
                return Err(CommandError::new(
                    ErrorCode::ValidationError,
                    format!(
                        "fs.{op} '{path}': refused write to hard link targeting '.baku/extensions' (the extension store is read-only to scripts)"
                    ),
                )
                .with_hint("Manage extensions only via `ba extension install|remove|verify`."));
            }
        }
    }
    Ok(())
}

/// Where a run's fs may read and write.
#[derive(Clone, Debug, Default)]
pub struct Roots {
    /// The production root: read and write.
    pub root: Option<PathBuf>,
    /// Module paths: read only.
    pub modules: Vec<PathBuf>,
    pub max_bytes: u64,
    /// Optional bound extensions project whose lockfile and `.baku/extensions` store are
    /// protected against `fs.write` (including via directory symlinks and hard links).
    pub ext_project: Option<PathBuf>,
    /// Exact typed views issued by ctx.asset in this run, not a directory grant.
    pub(super) asset_views:
        std::sync::Arc<std::sync::Mutex<std::collections::HashMap<PathBuf, ba_ext::AssetSpec>>>,
}

impl Roots {
    /// The root from script.run's root param: an existing directory, canonicalised.
    pub fn root_param(path: &str) -> Result<PathBuf, String> {
        let path = Path::new(path);
        if !path.is_absolute() {
            return Err(format!(
                "root '{}' must be an absolute path",
                path.display()
            ));
        }
        let canonical =
            std::fs::canonicalize(path).map_err(|e| format!("root '{}': {e}", path.display()))?;
        if !canonical.is_dir() {
            return Err(format!("root '{}' is not a directory", path.display()));
        }
        Ok(canonical)
    }

    /// The bases named for an error message: "the root /work" or "the root and module paths".
    fn bases_text(&self, write: bool) -> String {
        match (&self.root, write || self.modules.is_empty()) {
            (Some(root), true) => format!("the root {}", root.display()),
            (Some(root), false) => format!("the root {} and the module paths", root.display()),
            (None, _) => "the module paths".to_string(),
        }
    }

    fn bases(&self, write: bool) -> Vec<&PathBuf> {
        let mut bases: Vec<&PathBuf> = self.root.iter().collect();
        if !write {
            bases.extend(self.modules.iter());
        }
        bases
    }

    /// The file a path names: under the root, else (reading) the first module path holding it.
    /// A relative path is taken under each base; an absolute path must already be inside one.
    /// Checks the result stays under that base, symlinks resolved.
    pub fn resolve(&self, op: &str, path: &str, write: bool) -> Result<PathBuf, String> {
        if !write
            && matches!(op, "read" | "read_bytes" | "stat" | "exists")
            && let Some(dir) = &self.ext_project
            && let Some(spec) = self
                .asset_views
                .lock()
                .unwrap()
                .get(Path::new(path))
                .cloned()
        {
            let view =
                ba_ext::assets::verify_asset_blob(dir, "view", &spec).map_err(|e| e.to_string())?;
            if view == Path::new(path) {
                return Ok(view);
            }
            return Err(format!("fs.{op}: stale asset view"));
        }
        let bases = self.bases(write);
        if bases.is_empty() {
            return Err(if write {
                format!(
                    "fs.{op} '{path}': no root was given, so fs writes nowhere; pass script.run root (the directory fs writes under; a relative path resolves under it)"
                )
            } else {
                format!(
                    "fs.{op} '{path}': no root or module paths; pass script.run root or module_paths"
                )
            });
        }
        let raw = Path::new(path);
        // An absolute path inside a base names the same file as the relative path under it, so
        // a path a command returned can be passed straight back.
        let (bases, rel) = if raw.is_absolute() || path.starts_with('/') || path.starts_with('\\') {
            let real = resolved_prefix(raw);
            match bases.iter().find_map(|base| {
                real.strip_prefix(base)
                    .ok()
                    .map(|rel| (*base, rel.to_owned()))
            }) {
                Some((base, rel)) => (vec![base], rel),
                None => {
                    return Err(format!(
                        "fs.{op} '{path}': outside {} and refused; fs {} only under {}: a relative path resolves under it, an absolute one must be inside it (to write elsewhere, pass that directory as script.run root)",
                        self.bases_text(write),
                        if write { "writes" } else { "reads" },
                        self.bases_text(write)
                    ));
                }
            }
        } else {
            (bases, raw.to_owned())
        };
        let mut parts = PathBuf::new();
        for component in rel.components() {
            match component {
                Component::Normal(part) => {
                    refuse_windows_name(op, path, part)?;
                    parts.push(part)
                }
                Component::CurDir => {}
                Component::ParentDir if parts.pop() => {}
                _ => {
                    return Err(format!(
                        "fs.{op} '{path}' leaves {} and is refused",
                        self.bases_text(write)
                    ));
                }
            }
        }
        let mut first = None;
        for base in bases {
            let full = base.join(&parts);
            confined(op, path, base, &full, self.root.as_ref() == Some(base))?;
            if full.exists() {
                return Ok(full);
            }
            first.get_or_insert(full);
        }
        Ok(first.expect("a base"))
    }

    /// Native cache writers publish generated filenames by rename. Their
    /// directory must respect the same read-only store as a text write.
    pub(super) fn check_cache_dir(&self, path: &str, full: &Path) -> Result<(), CommandError> {
        let root = self
            .root
            .as_deref()
            .ok_or_else(|| invalid("missing script root".into()))?;
        refuse_extension_store_write("write", path, full, root, self.ext_project.as_deref())
    }

    pub fn read(&self, path: &str) -> Result<String, CommandError> {
        use std::io::Read;
        let full = self.resolve("read", path, false).map_err(invalid)?;
        let meta = std::fs::metadata(&full).map_err(|e| io_error("read", path, e))?;
        if !meta.is_file() {
            return Err(invalid(format!("fs.read '{path}' is not a file")));
        }
        if meta.len() > self.max_bytes {
            return Err(invalid(format!(
                "fs.read '{path}' is {} bytes, over config.script_max_source_bytes ({})",
                meta.len(),
                self.max_bytes
            )));
        }
        // The metadata check bounds the normal case; the stream bounds the file that grows between
        // the check and the read (or whose size is not what it reports), so no read can allocate
        // past the cap before the byte check.
        let file = std::fs::File::open(&full).map_err(|e| io_error("read", path, e))?;
        let mut bytes = Vec::new();
        file.take(self.max_bytes + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| io_error("read", path, e))?;
        if bytes.len() as u64 > self.max_bytes {
            return Err(invalid(format!(
                "fs.read '{path}' is over config.script_max_source_bytes ({} bytes)",
                self.max_bytes
            )));
        }
        String::from_utf8(bytes).map_err(|_| {
            invalid(format!(
                "fs.read '{path}' is not UTF-8 text: fs.read handles text files only; use fs.read_bytes for binary data. Open a .blend with session.open; fs.list and fs.exists work for any file."
            ))
        })
    }

    /// Read an exact range into the buffer that will become the JS array.
    /// A short solver frame is an error, never a partially initialized mesh.
    pub(super) fn read_bytes(
        &self,
        path: &str,
        offset: u64,
        length: Option<u64>,
        max_array_length: u64,
        max_heap_bytes: u64,
    ) -> Result<Vec<u8>, CommandError> {
        use std::io::{Read, Seek, SeekFrom};

        let full = self.resolve("read_bytes", path, false).map_err(invalid)?;
        let io = |e| io_error("read_bytes", path, e);
        let bad = |why: &str| invalid(format!("fs.read_bytes '{path}': {why}"));
        if !std::fs::metadata(&full).map_err(io)?.is_file() {
            return Err(bad("not a file"));
        }
        let mut file = std::fs::File::open(full).map_err(io)?;
        let size = file.metadata().map_err(io)?.len();
        let available = size
            .checked_sub(offset)
            .ok_or_else(|| bad("offset past end of file"))?;
        let count = length.unwrap_or(available);
        if count > available {
            return Err(bad("requested range extends past end of file"));
        }
        for (limit, name) in [
            (self.max_bytes, "config.script_max_source_bytes"),
            (max_array_length, "max_array_length"),
            (max_heap_bytes, "max_heap_mb"),
        ] {
            if count > limit {
                return Err(bad(&format!(
                    "{count} bytes exceeds {name} ({limit} bytes)"
                )));
            }
        }
        if offset != 0 {
            file.seek(SeekFrom::Start(offset)).map_err(io)?;
        }
        let len = usize::try_from(count).map_err(|_| bad("range too large"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| bad("cannot allocate byte buffer"))?;
        data.resize(len, 0);
        file.read_exact(&mut data).map_err(io)?;
        Ok(data)
    }

    pub fn write(
        &self,
        path: &str,
        text: &str,
        before: &mut dyn FnMut(&Path) -> Result<(), CommandError>,
    ) -> Result<PathBuf, CommandError> {
        self.write_data("write", path, text.as_bytes(), before)
    }

    /// Write text or bytes atomically (a temporary file renamed over the target), creating parent
    /// directories. `before` sees the target once it is resolved and confined, before anything
    /// is created; its error refuses the write. Returns the file's absolute path.
    pub(super) fn write_data(
        &self,
        op: &str,
        path: &str,
        mut data: &[u8],
        before: &mut dyn FnMut(&Path) -> Result<(), CommandError>,
    ) -> Result<PathBuf, CommandError> {
        if data.len() as u64 > self.max_bytes {
            return Err(invalid(format!(
                "fs.{op} '{path}': {} bytes, over config.script_max_source_bytes ({})",
                data.len(),
                self.max_bytes
            )));
        }
        let full = self.resolve(op, path, true).map_err(invalid)?;
        // Through a symbolic link, the write goes to its target (inside the root too): the link
        // itself is never replaced.
        let full = crate::file_rollback::resolve_link(&full)
            .map_err(|e| invalid(format!("fs.{op} '{path}': {e}")))?;
        if full.is_dir() {
            return Err(invalid(format!("fs.{op} '{path}' is a directory")));
        }
        let root = self.root.as_ref().expect("resolve checked the root");
        confined(op, path, root, &full, true).map_err(invalid)?;
        refuse_extension_store_write(op, path, &full, root, self.ext_project.as_deref())?;
        before(&full)?;
        let dir = full
            .parent()
            .ok_or_else(|| invalid(format!("fs.{op} '{path}': no file name")))?;
        std::fs::create_dir_all(dir).map_err(|e| io_error(op, path, e))?;
        // A directory created through a symlink would have escaped: check again.
        confined(op, path, root, &full, true).map_err(invalid)?;
        refuse_extension_store_write(op, path, &full, root, self.ext_project.as_deref())?;
        // A file with more than one name (hard links) is written in place, so every name sees the
        // data; a rename over this name would leave the others as they were. Not atomic: the data
        // is staged beside it first, so only the final copy into the file can be interrupted.
        if crate::file_rollback::in_place(&full) {
            crate::file_rollback::copy_in_place(&full, &mut data).map_err(|(e, staged)| {
                if let Some(staged) = staged {
                    let _ = std::fs::remove_file(staged);
                }
                invalid(format!("fs.{op} '{path}': {e}"))
            })?;
            return Ok(full);
        }
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let name = full.file_name().and_then(|n| n.to_str()).unwrap_or("file");
        let tmp = dir.join(format!(
            ".{name}.{}-{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let mut staging = std::fs::File::create_new(&tmp).map_err(|e| io_error(op, path, e))?;
        let written = std::io::Write::write_all(&mut staging, data);
        drop(staging);
        let written = written.and_then(|()| ba_protocol::platform::replace_file(&tmp, &full));
        if let Err(e) = written {
            // The write's own error is the one to report; a temporary file that is already
            // gone needs no removal.
            let _ = std::fs::remove_file(&tmp);
            return Err(io_error(op, path, e));
        }
        Ok(full)
    }

    /// Entries of a directory, sorted, directories ending in '/'.
    pub fn list(&self, path: &str) -> Result<Vec<String>, CommandError> {
        let full = self.resolve("list", path, false).map_err(invalid)?;
        let entries = std::fs::read_dir(&full).map_err(|e| io_error("list", path, e))?;
        let mut names: Vec<String> = entries
            .filter_map(Result::ok)
            .map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                if entry.path().is_dir() {
                    format!("{name}/")
                } else {
                    name
                }
            })
            .collect();
        names.sort();
        Ok(names)
    }

    pub fn exists(&self, path: &str) -> Result<bool, CommandError> {
        Ok(self
            .resolve("exists", path, false)
            .map_err(invalid)?
            .exists())
    }

    /// What a path is, for any file (a .blend included): its absolute path, kind ("file" or
    /// "dir"), bytes (null for a directory) and modification time in epoch seconds.
    pub fn stat(&self, path: &str) -> Result<serde_json::Value, CommandError> {
        let full = self.resolve("stat", path, false).map_err(invalid)?;
        let meta = std::fs::metadata(&full).map_err(|e| io_error("stat", path, e))?;
        let modified = meta
            .modified()
            .ok()
            .and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|since| (since.as_secs_f64() * 1000.0).round() / 1000.0);
        Ok(serde_json::json!({
            "path": full.to_string_lossy(),
            "kind": if meta.is_dir() { "dir" } else { "file" },
            "bytes": if meta.is_dir() { serde_json::Value::Null } else { serde_json::json!(meta.len()) },
            "modified_at": modified,
        }))
    }
}

/// `path` with its existing leading part canonicalised, so a path through a symlinked
/// directory (/tmp -> /private/tmp) still matches a canonical base.
pub(super) fn resolved_prefix(path: &Path) -> PathBuf {
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    let mut current = path;
    loop {
        if let Ok(real) = std::fs::canonicalize(current) {
            let mut out = real;
            out.extend(rest.iter().rev());
            return out;
        }
        match (current.parent(), current.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_owned());
                current = parent;
            }
            _ => return path.to_owned(),
        }
    }
}

/// Windows opens a device (`CON`, `NUL`, `COM1`) wherever its name appears in a path, and a
/// name with ':' writes an alternate data stream beside the file: neither is a text file under
/// the base, so both are refused.
#[cfg(windows)]
fn refuse_windows_name(op: &str, path: &str, part: &std::ffi::OsStr) -> Result<(), String> {
    let name = part.to_string_lossy();
    if name.contains(':') {
        return Err(format!(
            "fs.{op} '{path}': ':' in a file name names an NTFS alternate data stream, not a text file, and is refused"
        ));
    }
    if !crate::state::plain_file_name(&name) {
        return Err(format!(
            "fs.{op} '{path}' names a Windows device or invalid file name and is refused"
        ));
    }
    Ok(())
}

#[cfg(not(windows))]
fn refuse_windows_name(_op: &str, _path: &str, _part: &std::ffi::OsStr) -> Result<(), String> {
    Ok(())
}

/// full (lexically under base) must also be under base once its existing part is resolved,
/// so a symlink inside base cannot lead out.
fn confined(op: &str, path: &str, base: &Path, full: &Path, root: bool) -> Result<(), String> {
    let mut existing = full;
    while !existing.exists() {
        match existing.parent() {
            Some(parent) => existing = parent,
            None => break,
        }
    }
    let resolved = std::fs::canonicalize(existing).map_err(|e| format!("fs.{op} '{path}': {e}"))?;
    if resolved.starts_with(base) {
        Ok(())
    } else {
        Err(format!(
            "fs.{op} '{path}' resolves through a symlink outside the {} {} and is refused",
            if root { "root" } else { "module path" },
            base.display()
        ))
    }
}

#[test]
fn binary_ranges_are_exact_and_bounded_before_allocation() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("data"), [1, 2, 0xff, 0, 5, 6]).unwrap();
    let roots = Roots {
        root: Some(dir.path().canonicalize().unwrap()),
        max_bytes: 4,
        ..Roots::default()
    };
    let read = |offset, length| roots.read_bytes("data", offset, length, 4, 4);
    assert_eq!(read(2, None).unwrap(), [0xff, 0, 5, 6]);
    assert_eq!(read(1, Some(2)).unwrap(), [2, 0xff]);
    assert!(read(6, Some(0)).unwrap().is_empty());
    for error in [
        read(0, None),
        read(5, Some(2)),
        read(7, None),
        read(1, Some(u64::MAX)),
        roots.read_bytes("data", 2, None, 3, 4),
        roots.read_bytes("data", 2, None, 4, 3),
    ] {
        assert_eq!(error.unwrap_err().code, ErrorCode::ValidationError);
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn windows_names_refuse_devices_and_streams() {
        let dir = std::env::temp_dir().join(format!("ba-fs-devices-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let roots = Roots {
            root: Some(std::fs::canonicalize(&dir).unwrap()),
            modules: Vec::new(),
            max_bytes: 1024,
            ext_project: None,
            asset_views: Default::default(),
        };
        for name in ["NUL", "con.txt", "COM1", "aux.log"] {
            let err = roots.write(name, "x", &mut |_| Ok(())).expect_err(name);
            assert!(err.message.contains("device"), "{name}: {err:?}");
        }
        for name in ["notes.txt:stream", "x.txt:"] {
            let err = roots.write(name, "x", &mut |_| Ok(())).expect_err(name);
            assert!(
                err.message.contains("alternate data stream"),
                "{name}: {err:?}"
            );
        }
        // A real file still reads and writes.
        roots.write("notes.txt", "text", &mut |_| Ok(())).unwrap();
        assert_eq!(roots.read("notes.txt").unwrap(), "text");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn windows_absolute_paths_confine_with_the_filesystems_case() {
        let dir = std::env::temp_dir().join(format!("ba-fs-case-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("Data")).unwrap();
        std::fs::write(dir.join("Data/x.txt"), "case").unwrap();
        let roots = Roots {
            root: Some(std::fs::canonicalize(&dir).unwrap()),
            modules: Vec::new(),
            max_bytes: 1024,
            ext_project: None,
            asset_views: Default::default(),
        };
        // NTFS is case-insensitive: another spelling of the same path is the same file.
        let other_case = dir.join("data").join("x.txt");
        assert_eq!(roots.read(&other_case.to_string_lossy()).unwrap(), "case");
        // Another root, or another drive, is outside, however the path is written.
        let elsewhere = dir.with_extension("outside");
        std::fs::create_dir_all(&elsewhere).unwrap();
        std::fs::write(elsewhere.join("y.txt"), "no").unwrap();
        let err = roots
            .read(&elsewhere.join("y.txt").to_string_lossy())
            .expect_err("outside");
        assert!(err.message.contains("outside the root"), "{err:?}");
        let err = roots
            .write(r"D:\outside.txt", "x", &mut |_| Ok(()))
            .expect_err("another drive");
        assert!(err.message.contains("outside the root"), "{err:?}");
        // A drive-relative path is not the relative path it looks like.
        let err = roots
            .write("C:relative.txt", "x", &mut |_| Ok(()))
            .expect_err("drive-relative");
        assert!(err.message.contains("leaves the root"), "{err:?}");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&elsewhere);
    }
}
