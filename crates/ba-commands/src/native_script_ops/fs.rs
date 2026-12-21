//! The run's file access: one root it reads and writes under, module paths it reads, and nothing
//! else. A path is relative to a base or absolute inside it; `..` above a base, a symbolic link
//! leading out, and (on Windows) a device name or an alternate data stream are refused before
//! anything is opened. Writes go to a temporary file renamed over the target, through a symbolic
//! link to its target, and are journaled so an atomic run that fails puts every file back.

use crate::file_rollback::{self, FileJournal, Restored};
use ba_protocol::{CommandError, ErrorCode};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

fn invalid(message: String) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}

fn io_error(op: &str, path: &str, error: std::io::Error) -> CommandError {
    let code = match error.kind() {
        std::io::ErrorKind::NotFound => ErrorCode::NotFound,
        _ => ErrorCode::ValidationError,
    };
    CommandError::new(code, format!("fs.{op} '{path}': {error}"))
}

/// `path` with its existing leading part canonicalised, so a path through a symlinked directory
/// (/tmp -> /private/tmp) still matches a canonical base, and one through a link leading out of a
/// base does not.
fn resolved_prefix(path: &Path) -> PathBuf {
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

/// Windows opens a device (`CON`, `NUL`, `COM1`) wherever its name appears in a path, and a colon
/// names an alternate data stream: neither is a file under the base.
fn refuse_special_name(op: &str, path: &str, part: &std::ffi::OsStr) -> Result<(), String> {
    if !cfg!(windows) {
        return Ok(());
    }
    let name = part.to_string_lossy();
    if name.contains(':') {
        return Err(format!(
            "fs.{op} '{path}': '{name}' names an alternate data stream and is refused"
        ));
    }
    let stem = name
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.as_bytes()[3].is_ascii_digit()
            && stem.as_bytes()[3] != b'0');
    if device || name.ends_with('.') || name.ends_with(' ') {
        return Err(format!(
            "fs.{op} '{path}': '{name}' is a device or reserved name and is refused"
        ));
    }
    Ok(())
}

/// Where a run's fs may read and write.
#[derive(Clone, Debug, Default)]
pub struct Jail {
    /// The production root: read and write. Canonical.
    pub root: Option<PathBuf>,
    /// Module paths: read only. Canonical.
    pub modules: Vec<PathBuf>,
    /// The most bytes one read or write transfers.
    pub max_bytes: u64,
}

impl Jail {
    pub fn new(root: Option<PathBuf>, modules: Vec<PathBuf>, max_bytes: u64) -> Self {
        Self {
            root,
            modules,
            max_bytes,
        }
    }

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

    /// Whether `full`, with every link in it followed, is still under `base`.
    fn inside(base: &Path, full: &Path) -> bool {
        resolved_prefix(full).starts_with(base)
    }

    /// The file a path names: under the root, else (reading) the first module path holding it.
    /// A relative path is taken under each base; an absolute path must already be inside one.
    /// The result stays under that base with symbolic links resolved.
    pub fn resolve(&self, op: &str, path: &str, write: bool) -> Result<PathBuf, String> {
        if path.contains('\0') {
            return Err(format!("fs.{op}: a path holds no NUL byte"));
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
                    refuse_special_name(op, path, part)?;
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
            if !Self::inside(base, &full) {
                return Err(format!(
                    "fs.{op} '{path}' leaves {} through a symbolic link and is refused",
                    self.bases_text(write)
                ));
            }
            if full.exists() {
                return Ok(full);
            }
            first.get_or_insert(full);
        }
        first.ok_or_else(|| format!("fs.{op} '{path}': no base to resolve under"))
    }

    pub fn read(&self, path: &str) -> Result<String, CommandError> {
        let bytes = self.read_bytes("read", path, 0, None, u64::MAX, u64::MAX)?;
        String::from_utf8(bytes).map_err(|_| {
            invalid(format!(
                "fs.read '{path}' is not UTF-8 text: fs.read handles text files only; use fs.read_bytes for binary data. Open a .blend with session.open; fs.list and fs.exists work for any file."
            ))
        })
    }

    /// Read an exact byte range: a short file is an error, never a partial buffer.
    pub fn read_bytes(
        &self,
        op: &str,
        path: &str,
        offset: u64,
        length: Option<u64>,
        max_array_length: u64,
        max_heap_bytes: u64,
    ) -> Result<Vec<u8>, CommandError> {
        use std::io::{Read, Seek, SeekFrom};

        let full = self.resolve(op, path, false).map_err(invalid)?;
        let io = |e| io_error(op, path, e);
        let bad = |why: &str| invalid(format!("fs.{op} '{path}': {why}"));
        if !std::fs::metadata(&full).map_err(io)?.is_file() {
            return Err(invalid(format!("fs.{op} '{path}' is not a file")));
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

    /// Write text or bytes atomically (a temporary file renamed over the target), creating parent
    /// directories. `before` sees the target once it is resolved and confined, before anything is
    /// created; its error refuses the write. Returns the file's absolute path.
    pub fn write(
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
        // Through a symbolic link the write goes to its target, which must be inside the root too.
        let full = file_rollback::resolve_link(&full)
            .map_err(|e| invalid(format!("fs.{op} '{path}': {e}")))?;
        if full.is_dir() {
            return Err(invalid(format!("fs.{op} '{path}' is a directory")));
        }
        let Some(root) = self.root.as_ref() else {
            return Err(invalid(format!("fs.{op} '{path}': no root was given")));
        };
        let leaves = || {
            invalid(format!(
                "fs.{op} '{path}' leaves {} through a symbolic link and is refused",
                self.bases_text(true)
            ))
        };
        if !Self::inside(root, &full) {
            return Err(leaves());
        }
        before(&full)?;
        let dir = full
            .parent()
            .ok_or_else(|| invalid(format!("fs.{op} '{path}': no file name")))?;
        std::fs::create_dir_all(dir).map_err(|e| io_error(op, path, e))?;
        // A directory made through a link would have escaped: check again.
        if !Self::inside(root, &full) {
            return Err(leaves());
        }
        // A file with more than one name is written in place, so every name sees the data.
        if file_rollback::in_place(&full) {
            file_rollback::copy_in_place(&full, &mut data).map_err(|(e, staged)| {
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

    /// What a path is: its absolute path, kind ("file" or "dir"), bytes (null for a directory)
    /// and modification time in epoch seconds.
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

/// The run's side of the session's file journal: an atomic run is a restore point, and every
/// write it makes keeps what the file held so a failed run puts it back.
pub struct Tracker<'a> {
    journal: &'a mut FileJournal,
    store: PathBuf,
    /// The journal's position when the atomic run started; None for a run that is not atomic.
    point: Option<u64>,
    cap: u64,
}

impl<'a> Tracker<'a> {
    pub fn new(journal: &'a mut FileJournal, scratch_dir: &Path, atomic: bool, cap: u64) -> Self {
        let point = atomic.then(|| journal.next_seq());
        Self {
            journal,
            store: scratch_dir.join(file_rollback::STORE_DIR),
            point,
            cap,
        }
    }

    /// Before the run writes `path`: keep its state. Returns the journal key to hand to
    /// [`Self::after_write`], or None when the run is not atomic.
    pub fn before_write(&mut self, path: &Path) -> Result<Option<PathBuf>, CommandError> {
        let Some(point) = self.point else {
            return Ok(None);
        };
        let key = file_rollback::file_key(path).map_err(|reason| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("Did not write '{}': {reason}", path.display()),
            )
            .with_hint("Write to a path that resolves, or pass script.run atomic: false.")
        })?;
        self.journal
            .before_write(&self.store, &key, point, true, self.cap)
            .map(Some)
    }

    pub fn after_write(&mut self, key: &Path) {
        self.journal.after_write(key);
    }

    /// Whether the run journaled a write.
    pub fn touched(&self) -> bool {
        self.point
            .is_some_and(|point| self.journal.touched_since(point))
    }

    /// Put back every file the run wrote: restore what it replaced, remove what it made.
    pub fn rollback(&mut self) -> Result<Restored, CommandError> {
        let Some(point) = self.point else {
            return Ok(Restored::default());
        };
        if !self.journal.touched_since(point) && !self.journal.has_stuck() {
            return Ok(Restored::default());
        }
        let plan = self
            .journal
            .plan(&self.store, point, point, true, false, self.cap)?;
        Ok(self.journal.apply(&self.store, plan))
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn jail() -> (tempfile::TempDir, Jail) {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let (root, modules) = (base.join("root"), base.join("modules"));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&modules).unwrap();
        std::fs::write(base.join("secret.txt"), "secret").unwrap();
        std::fs::write(modules.join("lib.js"), "export {}").unwrap();
        (dir, Jail::new(Some(root), vec![modules], 64))
    }

    #[test]
    fn a_path_resolves_under_a_base_or_is_refused() {
        let (dir, jail) = jail();
        let base = dir.path().canonicalize().unwrap();
        let root = base.join("root");
        for (path, write, expected) in [
            ("a.txt", true, Some(root.join("a.txt"))),
            ("./a/../b/c.txt", true, Some(root.join("b").join("c.txt"))),
            ("lib.js", false, Some(base.join("modules").join("lib.js"))),
            // Reading finds the module; writing never leaves the root.
            ("lib.js", true, Some(root.join("lib.js"))),
            ("..", false, None),
            ("../secret.txt", false, None),
            ("a/../../secret.txt", true, None),
            ("a\0b", false, None),
        ] {
            let got = jail.resolve("read", path, write);
            match expected {
                Some(full) => assert_eq!(got.as_deref(), Ok(full.as_path()), "{path}"),
                None => assert!(got.is_err(), "{path}: {got:?}"),
            }
        }
        let inside = root.join("deep").join("x.txt");
        assert_eq!(
            jail.resolve("write", &inside.to_string_lossy(), true),
            Ok(inside)
        );
        for outside in [base.join("secret.txt"), base.join("modules").join("lib.js")] {
            let error = jail
                .resolve("write", &outside.to_string_lossy(), true)
                .unwrap_err();
            assert!(error.contains("outside the root"), "{error}");
        }
        assert!(Jail::default().resolve("read", "a.txt", false).is_err());
        assert!(Jail::root_param("relative").is_err());
        assert!(Jail::root_param(&base.join("secret.txt").to_string_lossy()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_out_of_the_root_is_not_followed() {
        let (dir, jail) = jail();
        let base = dir.path().canonicalize().unwrap();
        let root = base.join("root");
        std::os::unix::fs::symlink(&base, root.join("up")).unwrap();
        std::os::unix::fs::symlink(base.join("secret.txt"), root.join("leak.txt")).unwrap();
        std::os::unix::fs::symlink(base.join("new.txt"), root.join("dangling.txt")).unwrap();
        std::os::unix::fs::symlink(root.join("real.txt"), root.join("alias.txt")).unwrap();
        for path in ["up/secret.txt", "up/x.txt", "leak.txt"] {
            assert!(jail.read(path).is_err(), "{path}");
            assert!(
                jail.write("write", path, b"x", &mut |_| Ok(())).is_err(),
                "{path}"
            );
        }
        // A link whose target does not exist yet would be created outside.
        assert!(
            jail.write("write", "dangling.txt", b"x", &mut |_| Ok(()))
                .is_err()
        );
        assert!(!base.join("new.txt").exists() && !base.join("x.txt").exists());
        assert_eq!(
            std::fs::read_to_string(base.join("secret.txt")).unwrap(),
            "secret"
        );
        // A link inside the root is written through, to its target.
        let written = jail
            .write("write", "alias.txt", b"hi", &mut |_| Ok(()))
            .unwrap();
        assert_eq!(written, root.join("real.txt"));
        assert!(root.join("alias.txt").is_symlink());
        assert_eq!(jail.read("alias.txt").unwrap(), "hi");
    }

    #[test]
    fn reads_and_writes_are_bounded_and_whole() {
        let (dir, jail) = jail();
        let root = dir.path().canonicalize().unwrap().join("root");
        let mut seen = Vec::new();
        let path = jail
            .write("write", "a/b.bin", &[1, 2, 3, 4], &mut |full| {
                seen.push(full.to_owned());
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, std::slice::from_ref(&path));
        assert_eq!(path, root.join("a").join("b.bin"));
        assert_eq!(
            jail.read_bytes("read_bytes", "a/b.bin", 1, Some(2), u64::MAX, u64::MAX)
                .unwrap(),
            [2, 3]
        );
        assert_eq!(jail.list("a").unwrap(), ["b.bin"]);
        assert_eq!(jail.list(".").unwrap(), ["a/"]);
        assert_eq!(jail.stat("a/b.bin").unwrap()["bytes"], 4);
        assert!(jail.exists("a").unwrap() && !jail.exists("nope").unwrap());
        for (offset, length, array) in [(5, None, u64::MAX), (1, Some(4), u64::MAX), (0, None, 3)] {
            assert!(
                jail.read_bytes("read_bytes", "a/b.bin", offset, length, array, u64::MAX)
                    .is_err()
            );
        }
        assert!(jail.read("a/b.bin").is_ok());
        std::fs::write(root.join("bad.txt"), [0xff, 0xfe]).unwrap();
        assert!(
            jail.read("bad.txt")
                .unwrap_err()
                .message
                .contains("not UTF-8")
        );
        assert!(
            jail.write("write", "big.txt", &[0; 65], &mut |_| Ok(()))
                .is_err()
        );
        assert!(
            jail.write("write", "a", b"x", &mut |_| Ok(()))
                .unwrap_err()
                .message
                .contains("is a directory")
        );
        // A refusal from the hook stops the write before anything is created.
        let refused = jail.write("write", "new/x.txt", b"x", &mut |_| {
            Err(CommandError::new(ErrorCode::InvalidState, "no"))
        });
        assert!(refused.is_err() && !root.join("new").exists());
    }

    #[test]
    fn an_atomic_run_s_writes_are_put_back() {
        let (dir, jail) = jail();
        let base = dir.path().canonicalize().unwrap();
        let root = base.join("root");
        std::fs::write(root.join("kept.txt"), "before").unwrap();
        let mut journal = FileJournal::default();
        let mut tracker = Tracker::new(&mut journal, &base.join("scratch"), true, u64::MAX);
        assert!(!tracker.touched());
        for (path, data) in [
            ("kept.txt", "after"),
            ("made/new.txt", "x"),
            ("kept.txt", "again"),
        ] {
            let mut key = None;
            jail.write("write", path, data.as_bytes(), &mut |full| {
                key = tracker.before_write(full)?;
                Ok(())
            })
            .unwrap();
            tracker.after_write(&key.unwrap());
        }
        assert!(tracker.touched());
        let restored = tracker.rollback().unwrap();
        assert_eq!((restored.restored.len(), restored.removed.len()), (1, 1));
        assert_eq!(
            std::fs::read_to_string(root.join("kept.txt")).unwrap(),
            "before"
        );
        assert!(!root.join("made").exists());
        // A run that is not atomic keeps nothing and puts nothing back.
        let mut journal = FileJournal::default();
        let mut tracker = Tracker::new(&mut journal, &base.join("scratch"), false, u64::MAX);
        assert_eq!(tracker.before_write(&root.join("kept.txt")).unwrap(), None);
        assert!(tracker.rollback().unwrap().is_empty());
    }
}
