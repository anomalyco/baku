//! The files `post` publishes for the caller: a fresh copy of the scene, its review image and
//! one row of a log. A save remaps relative assets, so it is staged in the destination
//! directory and linked into place when it is whole: no second copy of the scene, and no
//! overwrite even if the name was taken during the edit.

use super::fs::Jail;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

fn invalid(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message)
}

fn io_error(path: &Path, error: impl std::fmt::Display) -> CommandError {
    invalid(format!("{}: {error}", path.display()))
}

fn cancelled() -> CommandError {
    CommandError::new(ErrorCode::JobCancelled, "Post step cancelled")
}

/// `.` and `..` resolved by name alone, as a `//` path is.
fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => out.push(".."),
            },
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// `path` with its existing leading part canonicalised, so a path through a linked directory
/// (/tmp on macOS) still matches a canonical base.
fn resolved_prefix(path: &Path) -> PathBuf {
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    let mut current = path;
    loop {
        if let Ok(real) = fs::canonicalize(current) {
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

/// The directories of a destination pinned to what they are now, aliases included. The file
/// itself is never canonicalised: a link there, even a dangling one, must fail. A destination
/// outside the script root stays available as it is to session.save; one addressed inside the
/// root must not follow a redirect out of it.
fn destination(path: &Path, root: Option<&str>) -> Result<PathBuf, CommandError> {
    let path = lexical(path);
    let leaf = path
        .file_name()
        .ok_or_else(|| invalid("expected a file name"))?;
    let parent = path
        .parent()
        .ok_or_else(|| invalid("expected a file name"))?;
    let pinned = resolved_prefix(parent).join(leaf);
    if let Some(root) = root {
        let real = Jail::root_param(root).map_err(invalid)?;
        if (path_key(&path).starts_with(path_key(Path::new(root)))
            || path_key(&path).starts_with(path_key(&real)))
            && !path_key(&pinned).starts_with(path_key(&real))
        {
            return Err(io_error(
                &path,
                "post path resolves outside the script root",
            ));
        }
    }
    Ok(pinned)
}

/// The pinned path as it is on disk, checked at admission and again at publication: no link
/// may have replaced a checked directory during the edit. Missing directories are made only
/// after the commit.
fn check(path: &Path) -> Result<Option<Metadata>, CommandError> {
    let mut found = None;
    for part in path.ancestors() {
        if let Some(name) = part.file_name()
            && !crate::state::plain_file_name(&name.to_string_lossy())
        {
            return Err(io_error(part, "invalid file name"));
        }
        match fs::symlink_metadata(part) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_error(part, e)),
            Ok(m) if m.is_symlink() => return Err(io_error(part, "symlinks are refused")),
            Ok(m) if part == path && m.is_file() => found = Some(m),
            Ok(m) if part != path && m.is_dir() => {}
            Ok(_) => return Err(io_error(part, "expected a regular file under a directory")),
        }
    }
    Ok(found)
}

// Canonical Windows roots carry a verbatim prefix, and default Windows and Mac volumes ignore
// case: paths are compared in one spelling before anything is written.
fn path_key(path: &Path) -> std::borrow::Cow<'_, Path> {
    #[cfg(any(windows, target_os = "macos"))]
    return PathBuf::from(ba_supervisor::paths::display_path(path).to_lowercase()).into();
    #[cfg(not(any(windows, target_os = "macos")))]
    path.into()
}

fn separate(path: &Path, other: &Path) -> Result<(), CommandError> {
    let (a, b) = (path_key(path), path_key(other));
    if a.starts_with(&b) || b.starts_with(&a) {
        return Err(invalid(format!(
            "Conflicting post paths: {} and {}",
            path.display(),
            other.display()
        )));
    }
    Ok(())
}

/// The session's own files in its scratch directory: snapshots own the .blend names there, and
/// the run and the renderer write theirs. A result file must not replace the log.
fn check_scratch(path: &Path, scratch: &Path) -> Result<(), CommandError> {
    if let Ok(rel) = path_key(path).strip_prefix(path_key(&resolved_prefix(scratch))) {
        let name = rel.iter().next().unwrap_or_default().to_string_lossy();
        if name.starts_with("script-")
            || name.starts_with("preview-")
            || matches!(
                name.as_ref(),
                ".render-pixels"
                    | ".baked-pixels"
                    | "shader-cache"
                    | crate::file_rollback::STORE_DIR
            )
            || name.ends_with(".blend")
        {
            return Err(io_error(
                path,
                "choose a path outside the session's private scratch files",
            ));
        }
    }
    Ok(())
}

fn fresh(path: &Path) -> Result<(), CommandError> {
    if check(path)?.is_some() {
        return Err(io_error(path, "already exists; choose a new path"));
    }
    Ok(())
}

fn unique(path: &Path, ext: &str) -> Result<PathBuf, CommandError> {
    let id = getrandom::u64().map_err(|e| io_error(path, e))?;
    Ok(path.with_file_name(format!(".ba-{id:016x}.{ext}")))
}

/// A file `post.save` or `post.preview` publishes: where the caller finds it, and the private
/// name beside it the command writes.
pub(super) struct Output {
    pub(super) path: PathBuf,
    stage: PathBuf,
}

/// The review image of a posted take in the scratch directory: the session keeps one, in
/// `slot`, and the one before it is removed. A trial's image and the saved full image are
/// never retired here.
pub(super) fn keep_review(slot: &mut Option<PathBuf>, scratch: &Path, value: &Value) {
    let Some(path) = value["preview"]["path"].as_str().map(Path::new) else {
        return;
    };
    if path.parent() != Some(scratch)
        || !path
            .file_name()
            .is_some_and(|s| s.to_string_lossy().starts_with("preview-"))
    {
        return;
    }
    if let Some(old) = slot.replace(path.to_owned())
        && old != path
        && let Err(error) = fs::remove_file(&old)
        && error.kind() != io::ErrorKind::NotFound
    {
        eprintln!("[baku] remove {}: {error}", old.display());
    }
}

/// A post step publishes no file a program's own write may not stand in for: the extension
/// lockfile and store, under any name, and with `managed` an edit project's sources and
/// state. `post.save` writes a scene through the session's save, which owns that check.
pub(super) fn unprotected(
    path: &Path,
    root: Option<&str>,
    managed: bool,
) -> Result<(), CommandError> {
    use super::fs::Protected;
    let root = root.map(Path::new).unwrap_or(Path::new(""));
    match super::fs::protected(path, root).map_err(|e| io_error(path, e))? {
        Some(Protected::ExtensionStore) => Err(io_error(
            path,
            "Baku's extension lockfile and store are read-only to scripts",
        )
        .with_hint("Manage extensions only via `ba extension install|remove|verify`.")),
        Some(Protected::Managed) if managed => Err(io_error(
            path,
            "edit sources and project state are managed; use session.save or ba edit",
        )),
        _ => Ok(()),
    }
}

/// A preview that is not staged is rendered straight to the file its `path` names. Every
/// file that render can write is checked as the filesystem resolves it, a link followed and
/// its directories taken where they lead: none may be a file a program's write may not stand
/// in for, and one addressed inside the script root must not lead out of it.
pub(super) fn rendered_in_place(
    engine: &ba_core::dom::NativeEngine,
    args: &Value,
    root: Option<&str>,
    scratch: &Path,
) -> Result<(), CommandError> {
    for output in crate::handlers::render::frame_outputs(engine, args, scratch)? {
        let named = lexical(&output);
        let real = super::fs::real_path(&named)
            .ok_or_else(|| io_error(&named, "the path does not resolve"))?;
        if let Some(root) = root {
            let base = Jail::root_param(root).map_err(invalid)?;
            if (path_key(&named).starts_with(path_key(Path::new(root)))
                || path_key(&named).starts_with(path_key(&base)))
                && !path_key(&real).starts_with(path_key(&base))
            {
                return Err(io_error(
                    &named,
                    "post path resolves outside the script root",
                ));
            }
        }
        unprotected(&real, root, true)?;
    }
    Ok(())
}

impl Output {
    /// Check the destination of `key` ("save" or "preview") and put the private name in the
    /// command's `args`. The paths in `args` are already expanded.
    pub(super) fn prepare(
        key: &str,
        args: &mut Value,
        save: Option<&Path>,
        root: Option<&str>,
        logged: bool,
        scratch: &Path,
    ) -> Result<Self, CommandError> {
        let preview = key == "preview";
        let derived = preview && args.get("path").is_none();
        let mut path = if derived {
            save.ok_or_else(|| invalid("provide a preview path or save before logging an image"))?
                .with_extension("png")
        } else {
            let raw = args["path"]
                .as_str()
                .filter(|s| !s.trim().is_empty() && !s.ends_with(['/', '\\']))
                .ok_or_else(|| invalid("expected a file path"))?;
            let absolute = std::path::absolute(raw).map_err(|e| io_error(Path::new(raw), e))?;
            // The edit project's boundary, before the destination's aliases are resolved.
            if !preview {
                ba_edit::lineage::Scene::find(&absolute).map_err(|error| {
                    CommandError::new(ErrorCode::InvalidState, format!("Edit source: {error}"))
                        .with_hint(
                            "Use session.open --path SHOT_ID or ba edit verify to check the project's sources.",
                        )
                })?;
            }
            destination(&absolute, root)?
        };
        if preview {
            if let Some(reference) = args["reference"].as_str() {
                let reference = Path::new(reference);
                if !reference.is_file() {
                    return Err(io_error(reference, "expected a reference image"));
                }
                ba_imaging::image_dimensions(reference).map_err(invalid)?;
            }
            let scene = args.get("preset").is_none_or(|v| v == "scene");
            if !scene && (args.get("engine").is_some() || args.get("file_format").is_some()) {
                return Err(invalid("engine and file_format require preset scene"));
            }
            // A staged image is in the format its public name promises, also when the edit
            // itself changes the scene's default format.
            if path.extension().is_none() {
                fresh(&path)?;
                path.set_extension(match args["file_format"].as_str() {
                    Some("JPEG") => "jpg",
                    Some("OPEN_EXR") => "exr",
                    _ => "png",
                });
            }
            let format = match path
                .extension()
                .unwrap_or_default()
                .to_ascii_lowercase()
                .to_str()
            {
                Some("png") => "PNG",
                Some("jpg" | "jpeg") => "JPEG",
                Some("exr") => "OPEN_EXR",
                _ => return Err(invalid("expected a .png, .jpg or .exr preview path")),
            };
            // A JPEG or EXR still's writer expands frame markers, which would write another
            // name than the one checked here.
            if format != "PNG" && path.as_os_str().as_encoded_bytes().contains(&b'#') {
                return Err(invalid("JPEG and EXR still paths cannot contain '#'.")
                    .with_hint("Use a literal frame number or render.sequence."));
            }
            if (!scene && format != "PNG") || args.get("file_format").is_some_and(|v| v != format) {
                return Err(invalid(
                    "preview format must match its extension and preset",
                ));
            }
            if scene {
                args["file_format"] = json!(format);
            }
            if let Some(blend) = save {
                separate(&path, blend)?;
            }
        }
        let ext = path
            .extension()
            .and_then(|v| v.to_str())
            .unwrap_or_default()
            .to_owned();
        if !preview && !ext.eq_ignore_ascii_case("blend") {
            return Err(invalid("expected a new .blend path"));
        }
        if preview && logged && !ext.eq_ignore_ascii_case("png") {
            return Err(invalid("a logged preview needs a .png path"));
        }
        check_scratch(&path, scratch)?;
        unprotected(&path, root, preview)?;
        fresh(&path)?;
        let stage = unique(&path, &ext)?;
        args["path"] = json!(stage);
        Ok(Self { path, stage })
    }

    /// Make the destination's directory and check that both names are still free: what runs
    /// before the command writes the private name.
    pub(super) fn begin(&self) -> Result<(), CommandError> {
        fresh(&self.path)?;
        let parent = self
            .path
            .parent()
            .ok_or_else(|| invalid("expected a file name"))?;
        fs::create_dir_all(parent).map_err(|e| io_error(&self.path, e))?;
        // The command gets a fresh sibling, not an existing file to overwrite; the link in
        // `link` publishes it without replacing a competing writer's file.
        fresh(&self.stage)
    }

    /// Link the private name the command wrote into place and name the public path in its
    /// result.
    pub(super) fn link(
        &self,
        mut value: Value,
        cancelled_now: &dyn Fn() -> bool,
    ) -> Result<Value, CommandError> {
        if cancelled_now() {
            return Err(cancelled());
        }
        let io = |err| io_error(&self.path, err);
        let meta = fs::symlink_metadata(&self.stage).map_err(io)?;
        if !meta.is_file() || meta.len() == 0 || value["bytes"] != meta.len() {
            return Err(io_error(&self.path, "incomplete output"));
        }
        fs::hard_link(&self.stage, &self.path).map_err(|e| {
            io_error(&self.path, e)
                .with_hint("Choose a fresh path on a filesystem supporting hard links.")
        })?;
        value["path"] = json!(ba_supervisor::paths::display_path(&self.path));
        Ok(value)
    }

    /// Remove the private name, whether or not it was published.
    pub(super) fn end(&self) {
        if let Err(e) = fs::remove_file(&self.stage)
            && e.kind() != io::ErrorKind::NotFound
        {
            eprintln!("[baku] remove {}: {e}", self.stage.display());
        }
    }

    fn publish(
        self,
        cancelled_now: &dyn Fn() -> bool,
        write: impl FnOnce(&Path) -> Result<Value, CommandError>,
    ) -> Result<Value, CommandError> {
        let result = self
            .begin()
            .and_then(|()| write(&self.stage))
            .and_then(|value| self.link(value, cancelled_now));
        self.end();
        result
    }
}

/// The row `post.log` appends once every other step succeeded.
pub(super) struct Log {
    path: PathBuf,
    line: String,
    existing: Option<(File, Metadata)>,
}

impl Log {
    /// Check the log and read the row's entry. `root` is script.run's root, expanded; `blend`
    /// and `png` are the files the run's other steps publish.
    pub(super) fn prepare(
        log: &Value,
        root: Option<&str>,
        max_bytes: u64,
        scratch: &Path,
        blend: Option<&Path>,
        png: Option<&Path>,
    ) -> Result<Self, CommandError> {
        let root = root.ok_or_else(|| invalid("requires script.run root"))?;
        let raw = log["path"]
            .as_str()
            .ok_or_else(|| invalid("expected a log path"))?;
        // Resolving can canonicalise the last component of an absolute path: the leaf as it
        // was given is checked as well as the result under the root.
        let literal = Path::new(root).join(raw);
        let jail = Jail::new(
            Some(Jail::root_param(root).map_err(invalid)?),
            Vec::new(),
            max_bytes,
        );
        let resolved = jail.resolve("log", raw, true).map_err(invalid)?;
        let path = destination(&resolved, Some(root))?;
        check_scratch(&path, scratch)?;
        unprotected(&path, Some(root), true)?;
        if literal != resolved && path_key(&destination(&literal, Some(root))?) != path_key(&path) {
            return Err(io_error(&literal, "log must not be a symlink"));
        }
        if raw.trim().is_empty() || raw.ends_with(['/', '\\']) {
            return Err(invalid("expected a log file path"));
        }
        let mut entry = log["entry"].clone();
        if !entry.is_object() {
            return Err(invalid("entry: expected an object, the row's own fields"));
        }
        for (key, output) in [("blend", blend), ("png", png)] {
            if entry.get(key).is_some() {
                return Err(invalid(format!("entry.{key} is set by the step")));
            }
            if let Some(output) = output {
                separate(&path, output)?;
                entry[key] = json!(ba_supervisor::paths::display_path(output));
            }
        }
        let line = format!("{entry}\n");
        let before = check(&path)?;
        if before
            .as_ref()
            .map_or(0, Metadata::len)
            .saturating_add(line.len() as u64)
            > max_bytes
        {
            return Err(io_error(
                &path,
                "log exceeds config.script_max_source_bytes",
            ));
        }
        let existing = if let Some(meta) = before {
            let mut opts = OpenOptions::new();
            opts.read(true).append(true);
            #[cfg(unix)]
            std::os::unix::fs::OpenOptionsExt::custom_flags(
                &mut opts,
                libc::O_NOFOLLOW | libc::O_NONBLOCK,
            );
            let file = opts.open(&path).map_err(|e| io_error(&path, e))?;
            same_log(&file, &meta, &path)?;
            let mut text = String::new();
            (&file)
                .take(meta.len() + 1)
                .read_to_string(&mut text)
                .map_err(|e| io_error(&path, e))?;
            if text.len() as u64 != meta.len()
                || !text.is_empty() && !text.ends_with('\n')
                || text
                    .lines()
                    .any(|line| !serde_json::from_str::<Value>(line).is_ok_and(|v| v.is_object()))
            {
                return Err(io_error(
                    &path,
                    "expected complete, newline-terminated JSONL objects",
                ));
            }
            Some((file, meta))
        } else {
            None
        };
        Ok(Self {
            path,
            line,
            existing,
        })
    }

    pub(super) fn receipt(&self) -> Value {
        json!({"path": ba_supervisor::paths::display_path(&self.path), "bytes": self.line.len()})
    }

    pub(super) fn append(self, cancelled_now: &dyn Fn() -> bool) -> Result<(), CommandError> {
        let Self {
            path,
            line,
            existing,
        } = self;
        let Some((mut file, before)) = existing else {
            let stage = unique(&path, "tmp")?;
            let out = Output { path, stage };
            return out
                .publish(cancelled_now, |stage| {
                    File::create_new(stage)
                        .and_then(|mut file| file.write_all(line.as_bytes()))
                        .map_err(|e| io_error(stage, e))?;
                    Ok(json!({"bytes": line.len()}))
                })
                .map(|_| ());
        };
        // The ledger is never rewritten from the copy read before a render that may have been
        // long: the row is appended to the descriptor opened then, and only if it still names
        // that unchanged file.
        file.try_lock().map_err(|e| io_error(&path, e))?;
        check(&path)?;
        same_log(&file, &before, &path)?;
        let n = file
            .write(line.as_bytes())
            .map_err(|e| io_error(&path, e))?;
        if n != line.len() {
            if file
                .metadata()
                .is_ok_and(|m| m.len() == before.len() + n as u64)
            {
                file.set_len(before.len())
                    .map_err(|e| io_error(&path, format!("partial log entry: {e}")))?;
            }
            return Err(io_error(
                &path,
                "short write appending log; check free space",
            ));
        }
        Ok(())
    }
}

fn same_log(file: &File, expected: &Metadata, path: &Path) -> Result<(), CommandError> {
    let actual = file.metadata().map_err(|e| io_error(path, e))?;
    #[cfg(unix)]
    let single = std::os::unix::fs::MetadataExt::nlink(&actual) == 1;
    #[cfg(windows)]
    let single = ba_supervisor::liveness::link_count(file).map_err(|e| io_error(path, e))? == 1;
    if !single {
        return Err(io_error(path, "log must not have other links"));
    }
    if !actual.is_file()
        || !ba_supervisor::liveness::locked_at(file, path)
        || actual.len() != expected.len()
        || actual.modified().ok() != expected.modified().ok()
    {
        return Err(io_error(path, "log changed during the run"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_published_file_and_a_log_receipt_name_plain_paths() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = fs::canonicalize(dir.path()).unwrap();
        let path = canonical.join("take01.blend");
        let out = Output {
            path: path.clone(),
            stage: canonical.join(".ba-stage.blend"),
        };
        let published = out
            .publish(&|| false, |staged| {
                fs::write(staged, b"blend").unwrap();
                Ok(json!({"bytes": 5}))
            })
            .unwrap();
        let expected = ba_supervisor::paths::display_path(&path);
        assert_eq!(published["path"], json!(expected));
        assert!(!expected.starts_with(r"\\?\"));
        assert!(path.is_file() && !canonical.join(".ba-stage.blend").exists());

        let log = Log {
            path: canonical.join("takes.jsonl"),
            line: "{\"round\":1}\n".into(),
            existing: None,
        };
        let receipt = log.receipt();
        let expected_log = ba_supervisor::paths::display_path(&log.path);
        assert_eq!(receipt["path"], json!(expected_log));
        assert!(!expected_log.starts_with(r"\\?\"));
    }
}
