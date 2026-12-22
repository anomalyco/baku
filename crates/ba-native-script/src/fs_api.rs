//! The script `fs` global outside the daemon: a root it reads and writes under,
//! module paths it reads, and nothing else. Paths follow symbolic links before
//! confinement is checked, and writes are journaled so a failed or fallen-back run
//! restores every file it touched.

use anyhow::Result;
use psychoscript::{HostError, HostFunction, HostValue, TypedArray, TypedKind};
use serde_json::json;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub(crate) const MAX_TRANSFER: u64 = 4 << 20;
const MAX_LINKS: u32 = 40;
const EXTENSION_LOCK: &str = "baku.extensions.lock";

fn invalid(message: impl Into<String>) -> String {
    message.into()
}

fn io_error(op: &str, path: &str, error: std::io::Error) -> String {
    format!("fs.{op} '{path}': {error}")
}

fn plain(path: PathBuf) -> PathBuf {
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

/// The path as the filesystem resolves it, whether or not it exists yet.
fn real_path_verbatim(path: &Path) -> Option<PathBuf> {
    fn walk(path: &Path, links: &mut u32) -> Option<PathBuf> {
        let mut real = PathBuf::new();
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
    if let Ok(real) = std::fs::canonicalize(path) {
        return Some(real);
    }
    let mut links = 0;
    let walked = walk(path, &mut links)?;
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

fn real_path(path: &Path) -> Option<PathBuf> {
    real_path_verbatim(path).map(plain)
}

const DEFAULT_HINT: &str = "fs reads and writes UTF-8 text or binary data under script.run root (module paths read only); fs.list, fs.exists and fs.stat work for any file. Paths are relative to the root, or absolute inside it.";

fn thrown(op: &str, message: String) -> HostValue {
    let hint = if message.contains("extension lockfile or store") {
        "Manage extensions only via `ba extension install|remove|verify`."
    } else {
        DEFAULT_HINT
    };
    HostValue::Error(Box::new(
        HostError::new(message)
            .with_field("code", "ValidationError")
            .with_field("command", format!("fs.{op}"))
            .with_field("retryable", false)
            .with_field("fix_hint", hint),
    ))
}

enum JournalEntry {
    Existing { path: PathBuf, bytes: Vec<u8> },
    Created { path: PathBuf, dirs: Vec<PathBuf> },
}

/// The file access and write journal of one run.
pub(crate) struct Fs {
    root: Option<PathBuf>,
    modules: Vec<PathBuf>,
    max_bytes: u64,
    journal: Vec<JournalEntry>,
}

impl Fs {
    pub(crate) fn new(root: Option<PathBuf>, modules: Vec<PathBuf>, max_bytes: u64) -> Self {
        Self {
            root: root.map(plain),
            modules: modules.into_iter().map(plain).collect(),
            max_bytes,
            journal: Vec::new(),
        }
    }

    /// Restore every journaled write, newest first: at most one transfer per write.
    pub(crate) fn rollback(&mut self) {
        for entry in self.journal.drain(..).rev() {
            match entry {
                JournalEntry::Existing { path, bytes } => {
                    let _ = std::fs::write(&path, bytes);
                }
                JournalEntry::Created { path, dirs } => {
                    let _ = std::fs::remove_file(&path);
                    for dir in dirs {
                        let _ = std::fs::remove_dir(&dir);
                    }
                }
            }
        }
    }

    pub(crate) fn commit(&mut self) {
        self.journal.clear();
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

    fn inside(base: &Path, full: &Path) -> bool {
        real_path(full).is_some_and(|real| real.starts_with(base))
    }

    fn resolve(&self, op: &str, path: &str, write: bool) -> Result<PathBuf, String> {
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

    fn read(&self, path: &str) -> Result<String, String> {
        let bytes = self.read_bytes("read", path, 0, None)?;
        String::from_utf8(bytes).map_err(|_| {
            invalid(format!(
                "fs.read '{path}' is not UTF-8 text: fs.read handles text files only; use fs.read_bytes for binary data. Open a .blend with session.open; fs.list and fs.exists work for any file."
            ))
        })
    }

    fn read_bytes(
        &self,
        op: &str,
        path: &str,
        offset: u64,
        length: Option<u64>,
    ) -> Result<Vec<u8>, String> {
        use std::io::{Read, Seek, SeekFrom};

        let full = self.resolve(op, path, false)?;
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
        if count > self.max_bytes {
            return Err(bad(&format!(
                "{count} bytes exceeds script_max_source_bytes ({} bytes)",
                self.max_bytes
            )));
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

    fn journal_write(&mut self, full: &Path, op: &str, path: &str) -> Result<(), String> {
        if full.exists() {
            let bytes = std::fs::read(full).map_err(|e| io_error(op, path, e))?;
            self.journal.push(JournalEntry::Existing {
                path: full.to_path_buf(),
                bytes,
            });
        } else {
            let mut dirs = Vec::new();
            let mut dir = full.parent();
            while let Some(current) = dir {
                if current.exists() {
                    break;
                }
                dirs.push(current.to_path_buf());
                dir = current.parent();
            }
            self.journal.push(JournalEntry::Created {
                path: full.to_path_buf(),
                dirs,
            });
        }
        Ok(())
    }

    fn write(&mut self, op: &str, path: &str, data: &[u8]) -> Result<PathBuf, String> {
        if data.len() as u64 > self.max_bytes {
            return Err(invalid(format!(
                "fs.{op} '{path}': {} bytes, over script_max_source_bytes ({})",
                data.len(),
                self.max_bytes
            )));
        }
        let Some(root) = self.root.clone() else {
            return Err(invalid(format!(
                "fs.{op} '{path}': no root was given, so fs writes nowhere; pass script.run root (the directory fs writes under; a relative path resolves under it)"
            )));
        };
        let root_text = self.bases_text(true);
        let leaves = || {
            invalid(format!(
                "fs.{op} '{path}' leaves {root_text} through a symbolic link and is refused"
            ))
        };
        let named = self.resolve(op, path, true)?;
        let full = real_path(&named).ok_or_else(leaves)?;
        if !full.starts_with(&root) || full == root {
            return Err(leaves());
        }
        if full.is_dir() {
            return Err(invalid(format!("fs.{op} '{path}' is a directory")));
        }
        refuse_protected_write(op, path, &full)?;
        if in_place(&full) {
            return Err(invalid(format!(
                "fs.{op} '{path}': the file has more than one name (a hard link); this host does not write through one"
            )));
        }
        self.journal_write(&full, op, path)?;
        let dir = full
            .parent()
            .ok_or_else(|| invalid(format!("fs.{op} '{path}': no file name")))?;
        std::fs::create_dir_all(dir).map_err(|e| io_error(op, path, e))?;
        if real_path(&full).as_deref() != Some(full.as_path()) {
            return Err(leaves());
        }
        refuse_protected_write(op, path, &full)?;
        if in_place(&full) {
            return Err(invalid(format!(
                "fs.{op} '{path}': the file has more than one name (a hard link); this host does not write through one"
            )));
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
        let written = written.and_then(|()| replace_file(&tmp, &full));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(io_error(op, path, e));
        }
        Ok(full)
    }

    fn list(&self, path: &str) -> Result<Vec<String>, String> {
        let full = self.resolve("list", path, false)?;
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

    fn exists(&self, path: &str) -> Result<bool, String> {
        Ok(self.resolve("exists", path, false)?.exists())
    }

    fn stat(&self, path: &str) -> Result<serde_json::Value, String> {
        let full = self.resolve("stat", path, false)?;
        let meta = std::fs::metadata(&full).map_err(|e| io_error("stat", path, e))?;
        let modified = meta
            .modified()
            .ok()
            .and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|since| (since.as_secs_f64() * 1000.0).round() / 1000.0);
        Ok(json!({
            "path": full.to_string_lossy(),
            "kind": if meta.is_dir() { "dir" } else { "file" },
            "bytes": if meta.is_dir() { serde_json::Value::Null } else { json!(meta.len()) },
            "modified_at": modified,
        }))
    }
}

fn replace_file(tmp: &Path, full: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        match std::fs::rename(tmp, full) {
            Ok(()) => Ok(()),
            Err(_error) if full.exists() => {
                std::fs::remove_file(full)?;
                std::fs::rename(tmp, full)
            }
            Err(error) => Err(error),
        }
    }
    #[cfg(not(windows))]
    {
        std::fs::rename(tmp, full)
    }
}

fn is_extension_store_path(path: &Path) -> bool {
    let parts: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    let lock = EXTENSION_LOCK.to_ascii_lowercase();
    if let Some(last) = parts.last()
        && (*last == lock || *last == "baku.lock" || last.starts_with(&format!(".{lock}.")))
    {
        return true;
    }
    parts
        .windows(2)
        .any(|w| w[0] == ".baku" && w[1] == "extensions")
}

fn refuse_protected_write(op: &str, path: &str, full: &Path) -> Result<(), String> {
    if is_extension_store_path(full) {
        return Err(invalid(format!(
            "fs.{op} '{path}': refused write to Baku's extension lockfile or store (.baku/extensions is read-only to scripts)"
        )));
    }
    Ok(())
}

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

fn in_place(full: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::symlink_metadata(full)
            .map(|meta| meta.is_file() && meta.nlink() > 1)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        let _ = full;
        false
    }
}

fn fs_call<F>(state: Arc<Mutex<Fs>>, op: &'static str, f: F) -> HostValue
where
    F: Fn(&mut Fs, &[HostValue]) -> Result<HostValue, String> + Send + Sync + 'static,
{
    HostValue::Function(HostFunction::new(move |args, _| {
        let mut current = state.lock().unwrap_or_else(|e| e.into_inner());
        match f(&mut current, &args) {
            Ok(value) => Ok(value),
            Err(message) => Err(thrown(op, message)),
        }
    }))
}

fn fs_path(op: &str, args: &[HostValue], default: Option<&str>) -> Result<String, String> {
    match args.first() {
        Some(HostValue::String(path)) => Ok(path.to_string_lossy().into_owned()),
        None | Some(HostValue::Undefined) if default.is_some() => {
            Ok(default.unwrap_or_default().to_owned())
        }
        _ => Err(invalid(format!("fs.{op}(path): path is a string"))),
    }
}

pub(crate) fn object(state: Arc<Mutex<Fs>>) -> HostValue {
    HostValue::object([
        (
            "read",
            fs_call(state.clone(), "read", |fs, args| {
                let path = fs_path("read", args, None)?;
                fs.read(&path).map(HostValue::from)
            }),
        ),
        (
            "write",
            fs_call(state.clone(), "write", |fs, args| {
                let path = fs_path("write", args, None)?;
                let Some(HostValue::String(text)) = args.get(1) else {
                    return Err(invalid(format!(
                        "fs.write('{path}', text): text is a string; JSON.stringify data first"
                    )));
                };
                let text = text.to_string_lossy();
                let full = fs.write("write", &path, text.as_bytes())?;
                Ok(HostValue::from(full.to_string_lossy().into_owned()))
            }),
        ),
        (
            "read_bytes",
            fs_call(state.clone(), "read_bytes", |fs, args| {
                let path = fs_path("read_bytes", args, None)?;
                let bad = |message: &str| invalid(format!("fs.read_bytes '{path}': {message}"));
                let (mut offset, mut length) = (0, None);
                match args.get(1) {
                    None | Some(HostValue::Undefined) => {}
                    Some(HostValue::Object(options)) => {
                        for (name, value) in options {
                            let n = match value {
                                HostValue::Undefined => continue,
                                HostValue::Number(n)
                                    if (0.0..=9_007_199_254_740_991.).contains(n)
                                        && n.fract() == 0. =>
                                {
                                    *n as u64
                                }
                                _ => {
                                    return Err(bad(
                                        "offset and length must be non-negative safe integers",
                                    ));
                                }
                            };
                            match name.to_string_lossy().as_ref() {
                                "offset" => offset = n,
                                "length" => length = Some(n),
                                _ => return Err(bad("expected only offset and length")),
                            }
                        }
                    }
                    _ => return Err(bad("expected an options object with offset and/or length")),
                }
                let bytes = fs.read_bytes("read_bytes", &path, offset, length)?;
                Ok(HostValue::TypedArray(
                    TypedArray::new(TypedKind::U8, bytes).expect("byte array"),
                ))
            }),
        ),
        (
            "write_bytes",
            fs_call(state.clone(), "write_bytes", |fs, args| {
                let path = fs_path("write_bytes", args, None)?;
                let data = match args.get(1) {
                    Some(HostValue::TypedArray(array)) => array.to_vec(),
                    Some(HostValue::Bytes(bytes) | HostValue::Buffer(bytes)) => bytes.clone(),
                    Some(HostValue::Array(items)) => {
                        let mut bytes = Vec::with_capacity(items.len());
                        for item in items {
                            match item {
                                Some(HostValue::Number(n))
                                    if (0.0..=255.0).contains(n) && n.fract() == 0. =>
                                {
                                    bytes.push(*n as u8);
                                }
                                _ => {
                                    return Err(invalid(format!(
                                        "fs.write_bytes('{path}', data): expected an ArrayBuffer or typed array view"
                                    )));
                                }
                            }
                        }
                        bytes
                    }
                    _ => {
                        return Err(invalid(format!(
                            "fs.write_bytes('{path}', data): expected an ArrayBuffer or typed array view"
                        )));
                    }
                };
                let full = fs.write("write_bytes", &path, &data)?;
                Ok(HostValue::from(full.to_string_lossy().into_owned()))
            }),
        ),
        (
            "list",
            fs_call(state.clone(), "list", |fs, args| {
                let path = fs_path("list", args, Some("."))?;
                fs.list(&path)
                    .map(|names| HostValue::from_json(&json!(names)))
            }),
        ),
        (
            "exists",
            fs_call(state.clone(), "exists", |fs, args| {
                let path = fs_path("exists", args, None)?;
                fs.exists(&path).map(HostValue::Bool)
            }),
        ),
        (
            "stat",
            fs_call(state, "stat", |fs, args| {
                let path = fs_path("stat", args, None)?;
                fs.stat(&path).map(|value| HostValue::from_json(&value))
            }),
        ),
    ])
}
