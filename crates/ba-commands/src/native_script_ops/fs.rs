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

/// The most symbolic links one path may pass through.
const MAX_LINKS: u32 = 40;

/// `path` as the filesystem resolves it, whether or not it exists yet: every symbolic link in it
/// followed (a dangling one to where it points), every `..` applied to the directory it is
/// reached in. The part that does not exist yet holds no link, so it is taken as written.
pub(super) fn real_path(path: &Path) -> Option<PathBuf> {
    real_path_verbatim(path).map(plain)
}

/// Windows' canonical paths carry the verbatim prefix (`\\?\C:\`, `\\?\UNC\`), which a program
/// cannot join a forward slash onto: every path this host resolves is in its plain form.
pub(super) fn plain(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix(r"\\?\")
            && rest.as_bytes().get(1) == Some(&b':')
        {
            return PathBuf::from(rest);
        }
    }
    path
}

fn real_path_verbatim(path: &Path) -> Option<PathBuf> {
    fn walk(path: &Path, links: &mut u32) -> Option<PathBuf> {
        let mut real = PathBuf::new();
        // Whether `real` names something that does not exist: below it nothing can be a link.
        let mut missing = false;
        for component in path.components() {
            match component {
                Component::Prefix(_) | Component::RootDir => real.push(component),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !real.pop() {
                        return None;
                    }
                    missing = missing && std::fs::symlink_metadata(&real).is_err();
                }
                Component::Normal(name) => {
                    real.push(name);
                    if missing {
                        continue;
                    }
                    match std::fs::symlink_metadata(&real) {
                        Err(_) => missing = true,
                        Ok(meta) if meta.is_symlink() => {
                            *links += 1;
                            if *links > MAX_LINKS {
                                return None;
                            }
                            let target = std::fs::read_link(&real).ok()?;
                            real.pop();
                            real = walk(&real.join(target), links)?;
                            missing = std::fs::symlink_metadata(&real).is_err();
                        }
                        Ok(_) => {}
                    }
                }
            }
        }
        Some(real)
    }
    // An existing path's canonical form also folds case and short names where the filesystem
    // does; the walk is for what does not exist yet.
    if let Ok(real) = std::fs::canonicalize(path) {
        return Some(real);
    }
    let mut links = 0;
    let walked = walk(path, &mut links)?;
    // The existing part in its canonical spelling, the missing rest as written.
    let mut existing = walked.as_path();
    let mut rest = Vec::new();
    loop {
        if let Ok(real) = std::fs::canonicalize(existing) {
            let mut out = real;
            out.extend(rest.iter().rev());
            return Some(out);
        }
        rest.push(existing.file_name()?.to_owned());
        existing = existing.parent()?;
    }
}

/// Whether a path names Baku's extension lockfile or lives in its extension store.
fn is_extension_store_path(path: &Path) -> bool {
    let parts: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    let lock = ba_ext::LOCKFILE_NAME.to_ascii_lowercase();
    if let Some(last) = parts.last()
        && (*last == lock || last.starts_with(&format!(".{lock}.")))
    {
        return true;
    }
    parts
        .windows(2)
        .any(|w| w[0] == ".baku" && w[1] == "extensions")
}

/// Whether a file of this identity is anywhere under `dir`.
fn dir_holds(dir: &Path, device: u64, inode: u64) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        match std::fs::symlink_metadata(&path) {
            Ok(meta) if meta.is_dir() => dir_holds(&path, device, inode),
            Ok(meta) if meta.is_file() => file_rollback::file_identity(&path)
                .is_some_and(|(d, i, _)| d == device && i == inode),
            _ => false,
        }
    })
}

/// What a file is when a program's write may not stand in for the session's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Protected {
    /// An edit source or project state: written by a save or a project commit.
    Managed,
    /// The extension lockfile or a file of the extension store, under any name (a hard link
    /// to one of them included): written by an extension install.
    ExtensionStore,
}

/// Whether `full` is a file a program may not write. A hard link is followed to the stores of
/// the directories from the file up to `root`.
pub(super) fn protected(full: &Path, root: &Path) -> Result<Option<Protected>, String> {
    if ba_edit::lineage::managed(full).map_err(|e| e.to_string())? {
        return Ok(Some(Protected::Managed));
    }
    if is_extension_store_path(full) {
        return Ok(Some(Protected::ExtensionStore));
    }
    if let Some((device, inode, names)) = file_rollback::file_identity(full)
        && names > 1
    {
        let mut dir = full.parent();
        while let Some(base) = dir {
            let lock = base.join(ba_ext::LOCKFILE_NAME);
            let aliases_lock = file_rollback::file_identity(&lock)
                .is_some_and(|(d, i, _)| d == device && i == inode);
            let extensions = base.join(".baku").join("extensions");
            if aliases_lock || (extensions.is_dir() && dir_holds(&extensions, device, inode)) {
                return Ok(Some(Protected::ExtensionStore));
            }
            if base == root {
                break;
            }
            dir = base.parent();
        }
    }
    Ok(None)
}

/// A program's write may not stand in for a save, a project commit or an extension install:
/// managed scene files, the extension lockfile and the extension store are read-only to it,
/// under any name (a hard link to one of them included).
pub(super) fn refuse_protected_write(
    op: &str,
    path: &str,
    full: &Path,
    root: &Path,
) -> Result<(), CommandError> {
    match protected(full, root).map_err(|e| invalid(format!("fs.{op} '{path}': {e}")))? {
        None => Ok(()),
        Some(Protected::Managed) => Err(invalid(format!(
            "fs.{op} '{path}': edit sources and project state are managed; use session.save or ba edit."
        ))),
        Some(Protected::ExtensionStore) => Err(invalid(format!(
            "fs.{op} '{path}': refused write to Baku's extension lockfile or store (.baku/extensions is read-only to scripts)"
        ))
        .with_hint("Manage extensions only via `ba extension install|remove|verify`.")),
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
    /// The session's extension project, and the verified asset files of it this run was
    /// handed: each readable as that one file, not as a directory.
    ext_project: Option<PathBuf>,
    asset_views: std::sync::Arc<std::sync::Mutex<AssetViews>>,
}

type AssetViews = std::collections::HashMap<PathBuf, ba_ext::AssetSpec>;

impl Jail {
    pub fn new(root: Option<PathBuf>, modules: Vec<PathBuf>, max_bytes: u64) -> Self {
        // In the plain form every path this jail resolves is compared in.
        Self {
            root: root.map(plain),
            modules: modules.into_iter().map(plain).collect(),
            max_bytes,
            ext_project: None,
            asset_views: Default::default(),
        }
    }

    /// The jail of a run in a session bound to an extension project.
    pub fn with_extensions(mut self, project: Option<PathBuf>) -> Self {
        self.ext_project = project;
        self
    }

    /// Let the run read `path`, an asset the extension store verified against `spec`.
    #[cfg(feature = "script")]
    pub(super) fn grant_asset(&self, path: PathBuf, spec: ba_ext::AssetSpec) {
        self.asset_views
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(path, spec);
    }

    /// The root from script.run's root param: an existing directory, canonicalised.
    pub fn root_param(path: &str) -> Result<PathBuf, String> {
        // `//` is the open .blend's folder until it is expanded; taken as written it would be
        // the filesystem's root.
        if path.starts_with("//") && !cfg!(windows) {
            return Err(format!(
                "root '{path}' is relative to the open .blend and was not expanded"
            ));
        }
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
        Ok(plain(canonical))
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
        real_path(full).is_some_and(|real| real.starts_with(base))
    }

    /// The file a path names: under the root, else (reading) the first module path holding it.
    /// A relative path is taken under each base; an absolute path must already be inside one.
    /// The result stays under that base with symbolic links resolved.
    pub fn resolve(&self, op: &str, path: &str, write: bool) -> Result<PathBuf, String> {
        if path.contains('\0') {
            return Err(format!("fs.{op}: a path holds no NUL byte"));
        }
        // A verified asset is read by the exact path the store gave, checked again now.
        if !write
            && matches!(op, "read" | "read_bytes" | "stat" | "exists")
            && let Some(dir) = &self.ext_project
            && let Some(spec) = self
                .asset_views
                .lock()
                .unwrap_or_else(|e| e.into_inner())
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
        let (bases, rel) = if raw.is_absolute() || path.starts_with('/') || path.starts_with('\\') {
            let real = real_path(raw).unwrap_or_else(|| raw.to_owned());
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
        data: &[u8],
        before: &mut dyn FnMut(&Path) -> Result<(), CommandError>,
    ) -> Result<PathBuf, CommandError> {
        if data.len() as u64 > self.max_bytes {
            return Err(invalid(format!(
                "fs.{op} '{path}': {} bytes, over config.script_max_source_bytes ({})",
                data.len(),
                self.max_bytes
            )));
        }
        let Some(root) = self.root.as_ref() else {
            return Err(invalid(format!(
                "fs.{op} '{path}': no root was given, so fs writes nowhere; pass script.run root (the directory fs writes under; a relative path resolves under it)"
            )));
        };
        let leaves = || {
            invalid(format!(
                "fs.{op} '{path}' leaves {} through a symbolic link and is refused",
                self.bases_text(true)
            ))
        };
        let named = self.resolve(op, path, true).map_err(invalid)?;
        // Through a symbolic link the write goes to its target: the file the path really names,
        // with no link and no `..` left in it, which must be inside the root too.
        let full = real_path(&named).ok_or_else(leaves)?;
        if !full.starts_with(root) || full == *root {
            return Err(leaves());
        }
        if full.is_dir() {
            return Err(invalid(format!("fs.{op} '{path}' is a directory")));
        }
        refuse_protected_write(op, path, &full, root)?;
        let linked = || {
            invalid(format!(
                "fs.{op} '{path}': the file has more than one name (a hard link); this host does not write through one"
            ))
        };
        // A file with more than one name may have one outside the root, and writing it in
        // place would change that one too: refused before anything is kept for a rollback.
        if file_rollback::in_place(&full) {
            return Err(linked());
        }
        before(&full)?;
        let dir = full
            .parent()
            .ok_or_else(|| invalid(format!("fs.{op} '{path}': no file name")))?;
        std::fs::create_dir_all(dir).map_err(|e| io_error(op, path, e))?;
        // A link made meanwhile would lead the write elsewhere: check again.
        if real_path(&full).as_deref() != Some(full.as_path()) {
            return Err(leaves());
        }
        refuse_protected_write(op, path, &full, root)?;
        // A second name made meanwhile is refused as one that was there.
        if file_rollback::in_place(&full) {
            return Err(linked());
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

    /// The file a command the program calls may replace at `path`: confined as [`Self::write`]
    /// confines its target, a symbolic link followed to the file it names, and never a file a
    /// program's write may not stand in for.
    pub fn destination(&self, op: &str, path: &str) -> Result<PathBuf, CommandError> {
        let full = self.output(op, path)?;
        if Some(&full) == self.root.as_ref() {
            return Err(invalid(format!(
                "fs.{op} '{path}' names the root itself, not a file under it"
            )));
        }
        Ok(full)
    }

    /// The file or directory a command the program calls may write at `path`: as
    /// [`Self::destination`], and the root itself for a command that names its own files in
    /// the directory it is given.
    pub fn output(&self, op: &str, path: &str) -> Result<PathBuf, CommandError> {
        let Some(root) = self.root.as_ref() else {
            return Err(invalid(format!(
                "fs.{op} '{path}': no root was given, so fs writes nowhere; pass script.run root (the directory fs writes under; a relative path resolves under it)"
            )));
        };
        let leaves = || {
            invalid(format!(
                "fs.{op} '{path}' leaves {} through a symbolic link and is refused",
                self.bases_text(true)
            ))
        };
        let named = self.resolve(op, path, true).map_err(invalid)?;
        let full = real_path(&named).ok_or_else(leaves)?;
        if !full.starts_with(root) {
            return Err(leaves());
        }
        refuse_protected_write(op, path, &full, root)?;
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

/// The file journal a run writes through: the program's `fs.write` and the session's own
/// tracked writes alike, so a run that fails puts every one of them back.
///
/// A session that keeps restore points of its own (snapshots) implements this over its journal,
/// so a write of a run that is not atomic still keeps what a snapshot needs.
pub trait FileTracking {
    /// The run starts. An atomic run is a restore point.
    fn begin(&mut self, atomic: bool);
    /// Before a tracked write of `path`: keep its state when a restore point needs it. Returns
    /// the journal key to hand to [`Self::after_write`], or None when nothing was kept.
    fn before_write(&mut self, path: &Path) -> Result<Option<PathBuf>, CommandError>;
    /// After the write was made: what the file holds now is the session's.
    fn after_write(&mut self, key: &Path);
    /// Where the journal is now, for [`Self::abandon_since`].
    fn position(&self) -> u64;
    /// The writes announced since `position` failed: a file none of them changed is no
    /// longer journaled for them, and what it holds is not taken for the session's.
    fn abandon_since(&mut self, position: u64);
    /// Put back every file written since the run began: restore what it replaced, remove what
    /// it made. Nothing for a run that is not atomic.
    fn rollback(&mut self) -> Result<Restored, CommandError>;
    /// The run is over: its restore point is gone, and what only it needed can be dropped.
    fn end(&mut self);
}

/// A journal of its own, for a session with no other restore points.
pub struct RunFiles {
    journal: FileJournal,
    store: PathBuf,
    /// The journal's position when the atomic run started.
    point: Option<u64>,
    cap: u64,
}

impl RunFiles {
    /// A journal keeping file states under `scratch_dir`, at most `cap` bytes of them.
    pub fn new(scratch_dir: &Path, cap: u64) -> Self {
        Self {
            journal: FileJournal::default(),
            store: scratch_dir.join(file_rollback::STORE_DIR),
            point: None,
            cap,
        }
    }

    /// Whether the running atomic run journaled a write.
    pub fn touched(&self) -> bool {
        self.point
            .is_some_and(|point| self.journal.touched_since(point))
    }
}

impl FileTracking for RunFiles {
    fn begin(&mut self, atomic: bool) {
        self.point = atomic.then(|| self.journal.next_seq());
    }

    fn before_write(&mut self, path: &Path) -> Result<Option<PathBuf>, CommandError> {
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

    fn after_write(&mut self, key: &Path) {
        self.journal.after_write(key);
    }

    fn position(&self) -> u64 {
        self.journal.next_seq()
    }

    fn abandon_since(&mut self, position: u64) {
        self.journal.abandon_since(&self.store, position);
    }

    fn rollback(&mut self) -> Result<Restored, CommandError> {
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

    fn end(&mut self) {
        self.point = None;
        if !self.journal.is_empty() {
            self.journal.forget_before(&self.store, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jail() -> (tempfile::TempDir, Jail) {
        let dir = tempfile::tempdir().unwrap();
        let base = plain(dir.path().canonicalize().unwrap());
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
        let base = plain(dir.path().canonicalize().unwrap());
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
        let base = plain(dir.path().canonicalize().unwrap());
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
        let root = plain(dir.path().canonicalize().unwrap()).join("root");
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
        let base = plain(dir.path().canonicalize().unwrap());
        let root = base.join("root");
        std::fs::write(root.join("kept.txt"), "before").unwrap();
        let mut files = RunFiles::new(&base.join("scratch"), u64::MAX);
        let write = |files: &mut RunFiles, path: &str, data: &str| {
            let mut key = None;
            jail.write("write", path, data.as_bytes(), &mut |full| {
                key = files.before_write(full)?;
                Ok(())
            })
            .unwrap();
            if let Some(key) = key {
                files.after_write(&key);
            }
        };
        files.begin(true);
        assert!(!files.touched());
        for (path, data) in [
            ("kept.txt", "after"),
            ("made/new.txt", "x"),
            ("kept.txt", "again"),
        ] {
            write(&mut files, path, data);
        }
        assert!(files.touched());
        let restored = files.rollback().unwrap();
        files.end();
        assert_eq!((restored.restored.len(), restored.removed.len()), (1, 1));
        assert_eq!(
            std::fs::read_to_string(root.join("kept.txt")).unwrap(),
            "before"
        );
        assert!(!root.join("made").exists());
        // What a finished run kept is dropped with it.
        files.begin(true);
        write(&mut files, "kept.txt", "committed");
        files.end();
        let kept = std::fs::read_dir(base.join("scratch").join(file_rollback::STORE_DIR))
            .map_or(0, |entries| entries.count());
        assert_eq!(kept, 0);
        // A run that is not atomic keeps nothing and puts nothing back.
        files.begin(false);
        assert_eq!(files.before_write(&root.join("kept.txt")).unwrap(), None);
        assert!(files.rollback().unwrap().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_cannot_make_a_folder_outside_the_root() {
        let (dir, jail) = jail();
        let base = plain(dir.path().canonicalize().unwrap());
        let root = base.join("root");
        // A link whose target climbs out through a folder that does not exist yet.
        std::os::unix::fs::symlink("missing/../../outside/sub/file.txt", root.join("link"))
            .unwrap();
        std::os::unix::fs::symlink("../secret.txt", root.join("relative")).unwrap();
        std::os::unix::fs::symlink(root.join("loop"), root.join("loop")).unwrap();
        for path in ["link", "relative", "loop", "loop/x.txt"] {
            assert!(
                jail.write("write", path, b"x", &mut |_| Ok(())).is_err(),
                "{path}"
            );
            assert!(jail.resolve("read", path, false).is_err(), "{path}");
            assert!(jail.exists(path).is_err(), "{path}");
        }
        assert!(!base.join("outside").exists() && !root.join("missing").exists());
        assert_eq!(
            std::fs::read_to_string(base.join("secret.txt")).unwrap(),
            "secret"
        );
    }

    #[test]
    fn the_extension_store_is_read_only() {
        let (dir, jail) = jail();
        let root = plain(dir.path().canonicalize().unwrap()).join("root");
        std::fs::create_dir_all(root.join(".baku").join("extensions")).unwrap();
        std::fs::write(root.join(".baku").join("extensions").join("blob"), "pinned").unwrap();
        std::fs::write(root.join(ba_ext::LOCKFILE_NAME), "lock").unwrap();
        let mut refused = vec![
            ba_ext::LOCKFILE_NAME.to_owned(),
            ".baku/extensions/blob".to_owned(),
            ".baku/extensions/new".to_owned(),
        ];
        if std::fs::hard_link(root.join(ba_ext::LOCKFILE_NAME), root.join("alias.lock")).is_ok() {
            std::fs::hard_link(
                root.join(".baku").join("extensions").join("blob"),
                root.join("alias.blob"),
            )
            .unwrap();
            refused.extend(["alias.lock".to_owned(), "alias.blob".to_owned()]);
        }
        for path in refused {
            let error = jail
                .write("write", &path, b"x", &mut |_| Ok(()))
                .unwrap_err();
            assert!(
                error.message.contains("extension"),
                "{path}: {}",
                error.message
            );
        }
        assert_eq!(
            std::fs::read_to_string(root.join(ba_ext::LOCKFILE_NAME)).unwrap(),
            "lock"
        );
        assert_eq!(
            std::fs::read_to_string(root.join(".baku").join("extensions").join("blob")).unwrap(),
            "pinned"
        );
    }
}
