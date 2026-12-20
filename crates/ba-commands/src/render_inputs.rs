//! A .blend stores paths, not the loaded contents of external files.
//! A render runs in another process and reads those files itself, so a file
//! that changed after the session read it would render bytes the author never
//! saw. Stamp every external input when the session loads it: [`Inputs::rebase`]
//! for a scene that was just opened, and [`Inputs::loaded`] for a file a program
//! read. A refresh never blesses a path it has not seen; an input without a
//! load-time stamp fails closed.
use crate::eligibility::{self, Rna};
use crate::file_rollback;
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::{BlenderEngine, rna};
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Boundary {
    Import,
    ScriptLoad(Option<i64>),
    Refresh,
    Reload(i64),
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
    fn capture(anchor: PathBuf) -> Option<Self> {
        let directory = anchor.parent()?.canonicalize().ok()?;
        let paths = expand_path(&anchor, 1, true)?;
        let frames = paths
            .into_iter()
            .map(|path| {
                let receipt = Frame::read(&path);
                (path, receipt)
            })
            .collect();
        Some(Self {
            anchor,
            directory,
            frames: std::sync::Arc::new(frames),
            active: None,
        })
    }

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

/// Blender assigns new session UIDs on reopening an atomic preimage.
/// Match by full ID name *only* at that boundary, never during an edit.
/// Keep the original frame hashes: reopening must not bless changed bytes.
#[cfg(feature = "script")]
pub(crate) struct InputSnapshot {
    inputs: Inputs,
    names: BTreeMap<String, i64>,
}

#[cfg(feature = "script")]
impl InputSnapshot {
    fn sequence_ids() -> Result<BTreeMap<String, i64>, CommandError> {
        let data = rna::root(0).map_err(|e| invalid(e.message))?;
        let mut r = Rna::default();
        let mut ids = BTreeMap::new();
        for collection in ["images", "volumes"] {
            for id in r.items(data, collection).map_err(invalid)? {
                let name = r.text(id, "name_full").map_err(invalid)?;
                ids.insert(
                    format!("{collection}:{name}"),
                    r.int(id, "session_uid").map_err(invalid)?,
                );
            }
        }
        Ok(ids)
    }

    pub(crate) fn restore(mut self) -> Result<Inputs, CommandError> {
        if self.inputs.sequences.is_empty() {
            return Ok(self.inputs);
        }
        let mut original = std::mem::take(&mut self.inputs.sequences);
        for (name, uid) in Self::sequence_ids()? {
            if let Some(old) = self.names.get(&name)
                && let Some(sequence) = original.remove(old)
            {
                self.inputs.sequences.insert(uid, sequence);
            }
        }
        Ok(self.inputs)
    }
}

impl Inputs {
    #[cfg(feature = "script")]
    pub(crate) fn checkpoint(&self) -> Result<InputSnapshot, CommandError> {
        // Even an empty preimage matters: the failed program can be the
        // first command to load a file into this session.
        Ok(InputSnapshot {
            inputs: self.clone(),
            names: if self.sequences.is_empty() {
                BTreeMap::new()
            } else {
                InputSnapshot::sequence_ids()?
            },
        })
    }

    /// Only the load boundary can introduce a verified path. A later
    /// scan sees file names, but cannot know which bytes Blender read.
    pub fn rebase(&mut self, eng: &BlenderEngine) -> Result<(), CommandError> {
        self.libraries.clear();
        self.files.clear();
        self.sequences.clear();
        self.imported(eng)
    }
    pub fn imported(&mut self, eng: &BlenderEngine) -> Result<(), CommandError> {
        self.rescan(eng, Boundary::Import)
    }
    /// An RNA load scans the whole scene. Only its return value tells us
    /// which image the script loaded; another may just have had its path set.
    #[cfg(feature = "script")]
    pub(crate) fn rna_loaded(
        &mut self,
        eng: &BlenderEngine,
        value: &rna::Value,
    ) -> Result<(), CommandError> {
        let image = if value.tag == rna::HANDLE
            && crate::mirror::descriptor(value.num).is_some_and(|ty| ty["name"] == "Image")
        {
            Some(
                Rna::default()
                    .int(value.num, "session_uid")
                    .map_err(invalid)?,
            )
        } else {
            None
        };
        self.rescan(eng, Boundary::ScriptLoad(image))
    }
    /// A volume import returns operator status rather than an RNA handle.
    /// Only the new IDs are load boundaries. Never adopt unrelated path edits.
    #[cfg(feature = "script")]
    pub(crate) fn volumes(eng: &BlenderEngine) -> Result<BTreeMap<i64, PathBuf>, CommandError> {
        let data = rna::root(0).map_err(|e| invalid(e.message))?;
        let mut r = Rna::default();
        let mut volumes = BTreeMap::new();
        for id in r.items(data, "volumes").map_err(invalid)? {
            let raw = r.text(id, "filepath").map_err(invalid)?;
            if let Some(path) = resolve(&raw, Path::new(&eng.file_path())) {
                volumes.insert(r.int(id, "session_uid").map_err(invalid)?, path);
            }
        }
        Ok(volumes)
    }

    pub(crate) fn volume_loaded(&mut self, uid: i64, anchor: PathBuf) {
        let anchor = normalize(anchor);
        self.files.insert(anchor.clone(), load(&anchor));
        self.sequences.remove(&uid);
        if anchor.is_absolute()
            && anchor
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("vdb"))
            && !anchor.to_string_lossy().contains('#')
            && let Some(sequence) = Sequence::capture(anchor)
        {
            self.sequences.insert(uid, sequence);
        }
    }

    pub fn refresh(&mut self, eng: &BlenderEngine) -> Result<(), CommandError> {
        self.rescan(eng, Boundary::Refresh)
    }
    fn rescan(&mut self, eng: &BlenderEngine, boundary: Boundary) -> Result<(), CommandError> {
        let blend = PathBuf::from(eng.file_path());
        self.inspection_error = Some("Could not resolve external render inputs".into());
        let found = crate::mirror::with_scope(|| scan(&blend, self).map_err(invalid))
            .inspect_err(|e| self.inspection_error = Some(e.message.clone()))?;
        self.adopt(blend, found, boundary);
        self.inspection_error = None;
        Ok(())
    }
    pub fn inspection_error(&self) -> Option<&str> {
        self.inspection_error
            .as_deref()
            .or(self.live_cache.as_deref())
    }

    pub(crate) fn has_cache(&self) -> bool {
        self.has_cache
    }
    pub(crate) fn verify_render(&self) -> Result<(), CommandError> {
        if let Some(label) = &self.live_cache {
            return Err(CommandError::new(ErrorCode::InvalidState,format!("Cannot copy {label}: unbaked or unverified simulation state"))
                .with_hint("Bake the simulation to a portable cache or render locally with Cycles CPU. Live simulation buffers cannot be copied to a GPU worker.")
                .with_details(json!({"simulation":label})));
        }
        self.verify()
    }

    /// Only the explicitly staged, resident FILE target is supplied by
    /// memory instead of its path. Rescan on a private copy so another
    /// consumer of the same path still needs its original receipt and no
    /// subsequent render inherits the exception.
    pub(crate) fn verify_bake(
        &self,
        engine: &BlenderEngine,
        targets: &serde_json::Value,
    ) -> Result<(), CommandError> {
        if self.verify_render().is_ok() {
            return Ok(());
        }
        let blend = PathBuf::from(engine.file_path());
        let found =
            crate::mirror::with_scope(|| scan_except(&blend, self, targets).map_err(invalid))?;
        let mut inputs = self.clone();
        inputs.adopt(blend, found, Boundary::Refresh);
        inputs.verify_render()
    }

    /// Library paths may be edited directly through RNA. Reconcile them even
    /// for CPU renders and warm mirrors, without walking every mesh modifier.
    pub(crate) fn refresh_libraries(&mut self, eng: &BlenderEngine) -> Result<(), CommandError> {
        let blend = PathBuf::from(eng.file_path());
        let found = crate::mirror::with_scope(|| scan_libraries(&blend).map_err(invalid))?;
        self.adopt_libraries(found.libraries, Boundary::Refresh);
        Ok(())
    }

    fn adopt_libraries(&mut self, paths: BTreeSet<PathBuf>, boundary: Boundary) {
        self.libraries.retain(|path, _| paths.contains(path));
        for path in paths {
            self.libraries.entry(path.clone()).or_insert_with(|| {
                if boundary == Boundary::Import {
                    library_hash(&path)
                } else {
                    None
                }
            });
        }
    }

    fn adopt(&mut self, blend: PathBuf, mut found: Found, boundary: Boundary) {
        self.adopt_libraries(found.libraries, boundary);
        let mut sequences = BTreeMap::new();
        for image in found.numbered {
            let receipt = if boundary == Boundary::Reload(image.uid)
                || (boundary == Boundary::ScriptLoad(Some(image.uid))
                    && !self.sequences.contains_key(&image.uid))
            {
                Sequence::capture(image.anchor)
            } else {
                self.sequences.remove(&image.uid)
            };
            if let Some(mut sequence) = receipt {
                sequence.active = image.active;
                sequences.insert(image.uid, sequence);
            } else if let Some((label, _)) = image.active {
                found.unverified.insert(label);
            }
        }
        self.sequences = sequences;
        self.blend = (!blend.as_os_str().is_empty()).then_some(blend);
        let mut files = BTreeMap::new();
        let mut labels = BTreeMap::new();
        for (label, path) in found.files.into_iter().chain(found.dirs) {
            let image = found.image_ids.get(&label).copied();
            if let Boundary::Reload(uid) = boundary
                && image == Some(uid)
            {
                files.insert(path.clone(), load(&path));
            } else {
                let state = self.files.remove(&path).unwrap_or_else(|| match boundary {
                    Boundary::Import => load(&path),
                    Boundary::ScriptLoad(target) if image == target => load(&path),
                    _ => State::Unverified,
                });
                files.entry(path.clone()).or_insert(state);
            }
            labels.entry(path).or_insert(label);
        }
        self.files = files;
        self.labels = labels;
        self.unverified = found.unverified;
        self.has_cache = found.has_cache;
        self.live_cache = found.live_cache;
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

    /// `Image.reload` re-reads the image now, so its files are loaded again.
    /// Other RNA functions and bulk writes leave the stamps alone.
    #[cfg(feature = "script")]
    pub(crate) fn reloaded(&mut self, h: f64, func: u32) {
        let Some(ty) = crate::mirror::descriptor(h) else {
            return;
        };
        let function = ty["funcs"]
            .get(func as usize)
            .and_then(|f| f.get(0))
            .and_then(|v| v.as_str());
        if ty["name"] != "Image" || function != Some("reload") {
            return;
        }
        let blend = self.blend.clone().unwrap_or_default();
        let inspected = crate::mirror::with_scope(|| {
            let uid = Rna::default().int(h, "session_uid").map_err(invalid)?;
            Ok((uid, scan(&blend, self).map_err(invalid)?))
        });
        match inspected {
            Ok((uid, found)) => self.adopt(blend, found, Boundary::Reload(uid)),
            Err(e) => self.inspection_error = Some(e.message),
        }
    }

    pub(crate) fn library_receipts(&self) -> &BTreeMap<PathBuf, Option<String>> {
        &self.libraries
    }

    pub(crate) fn verify_libraries(&self) -> Result<(), CommandError> {
        for (path, before) in &self.libraries {
            let label = self
                .labels
                .get(path)
                .map(String::as_str)
                .unwrap_or("linked library");
            let Some(hash) = before else {
                return Err(input_error(
                    label,
                    path,
                    "missing or unverified linked library",
                ));
            };
            if library_hash(path).as_ref() != Some(hash) {
                return Err(input_error(
                    label,
                    path,
                    "linked library changed or missing; reopen the shot",
                ));
            }
        }
        Ok(())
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

// --------------------------------------------------------------------------- //
// The dependency walk
// --------------------------------------------------------------------------- //

struct NumberedImage {
    uid: i64,
    anchor: PathBuf,
    active: Option<(String, i64)>,
}

#[derive(Default)]
struct Found {
    libraries: BTreeSet<PathBuf>,
    numbered: Vec<NumberedImage>,
    image_ids: BTreeMap<String, i64>,
    files: Vec<(String, PathBuf)>,
    dirs: Vec<(String, PathBuf)>,
    unverified: BTreeSet<String>,
    has_cache: bool,
    live_cache: Option<String>,
}

impl Found {
    fn file(&mut self, label: &str, path: PathBuf) {
        self.files.push((label.to_owned(), path));
    }
    fn dir(&mut self, label: &str, path: PathBuf) {
        self.dirs.push((label.to_owned(), path));
    }
    fn unknown(&mut self, label: impl Into<String>) {
        self.unverified.insert(label.into());
    }
}

/// Collect dependencies in the same RNA scope as the author. A property
/// absent by design is not an RNA read failure: only explicitly optional
/// properties use the optional accessors. Never adopt a partial scan.
fn scan(blend: &Path, inputs: &Inputs) -> Result<Found, String> {
    scan_except(blend, inputs, &serde_json::Value::Null)
}

// Blender implicitly links these on mode changes, outside any file-load
// operator. Trust only regular files shipped beside the loaded Blender binary,
// never a project library with a matching basename or a redirected leaf.
pub(crate) fn bundled_brush(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|v| v.to_str()) else {
        return false;
    };
    if !name.starts_with("essentials_brushes-") || !name.ends_with(".blend") {
        return false;
    }
    let lib = blender_sys::loaded_lib_path();
    let Some(base) = lib.parent() else {
        return false;
    };
    #[cfg(windows)]
    let base = if base.join("5.3").is_dir() {
        base.to_owned()
    } else {
        let Some(root) = base.parent() else {
            return false;
        };
        root.join("lib")
    };
    let dir = base.join("5.3/datafiles/assets/brushes");
    let (Ok(root), Ok(actual)) = (dir.canonicalize(), path.canonicalize()) else {
        return false;
    };
    let lexical = normalize(path.to_owned());
    std::fs::symlink_metadata(path).is_ok_and(|m| m.is_file())
        && (lexical == normalize(dir.join(name)) || lexical == root.join(name))
        && actual == root.join(name)
        && actual.is_file()
}

fn library_hash(path: &Path) -> Option<String> {
    match file_rollback::stamp(path).ok()? {
        file_rollback::Stamp::File { hash, .. } => Some(hash),
        file_rollback::Stamp::Absent => None,
    }
}

fn scan_libraries(blend: &Path) -> Result<Found, String> {
    let data = rna::root(0).map_err(|e| e.message)?;
    let mut r = Rna::default();
    let mut found = Found::default();
    for library in r.items(data, "libraries")? {
        if r.pointer(library, "packed_file")?.is_none() {
            let label = format!("library {}", r.text(library, "name")?);
            let path = library_file(&mut r, library, blend)?;
            if !bundled_brush(&path) {
                found.libraries.insert(path.clone());
                found.file(&label, path);
            }
        }
    }
    Ok(found)
}

/// A private, single-user emitter in an inactive scene's private collection
/// cannot supply particles to the rendered scene. Only accept a direct child
/// of an inactive root: each single user is accounted for by that parent.
/// Instances, shared subtrees, linked IDs and unknown membership fail closed.
pub(crate) fn inactive_particle_objects(
    r: &mut Rna,
    data: f64,
) -> Result<BTreeSet<String>, String> {
    let mut names = BTreeSet::new();
    let scenes = r.items(data, "scenes")?;
    if scenes.len() <= 1 {
        return Ok(names);
    }
    let context = rna::root(1).map_err(|e| e.message)?;
    let Some(active) = r.pointer(context, "scene")? else {
        return Ok(names);
    };
    let Some(render) = r.pointer(active, "render")? else {
        return Ok(names);
    };
    if r.optional_flag(render, "use_compositing")? != Some(false)
        || r.optional_pointer(active, "background_set")?.is_some()
        || r.optional_pointer(active, "sequence_editor")?.is_some()
    {
        return Ok(names);
    }
    let uid = r.int(active, "session_uid")?;
    for scene in scenes {
        if r.int(scene, "session_uid")? == uid {
            continue;
        }
        let Some(root) = r.pointer(scene, "collection")? else {
            continue;
        };
        for collection in r.items(root, "children")? {
            if r.int(collection, "users")? != 1 || r.pointer(collection, "library")?.is_some() {
                continue;
            }
            for object in r.items(collection, "objects")? {
                if r.optional_items(object, "particle_systems")?.is_empty()
                    || r.int(object, "users")? != 1
                    || r.pointer(object, "library")?.is_some()
                    || r.optional_pointer(object, "override_library")?.is_some()
                {
                    continue;
                }
                // Only embedded, baked emitters. A real external cache must
                // still be checked even when its scene isn't rendered.
                let mut embedded = true;
                for system in r.items(object, "particle_systems")? {
                    let (Some(cache), Some(settings)) = (
                        r.pointer(system, "point_cache")?,
                        r.pointer(system, "settings")?,
                    ) else {
                        embedded = false;
                        break;
                    };
                    if r.text(settings, "type")? != "EMITTER"
                        || !r.flag(cache, "is_baked")?
                        || r.flag(cache, "use_external")?
                        || r.flag(cache, "use_disk_cache")?
                    {
                        embedded = false;
                        break;
                    }
                }
                if embedded {
                    names.insert(r.text(object, "name_full")?);
                }
            }
        }
    }
    // Explicitly check membership too: never infer visibility from a name.
    if !names.is_empty() {
        for object in r.items(active, "objects")? {
            names.remove(&r.text(object, "name_full")?);
        }
    }
    Ok(names)
}

fn scan_except(
    blend: &Path,
    inputs: &Inputs,
    targets: &serde_json::Value,
) -> Result<Found, String> {
    let mut found = scan_libraries(blend)?;
    let data = rna::root(0).map_err(|e| e.message)?;
    let mut r = Rna::default();
    let inactive_particles = inactive_particle_objects(&mut r, data)?;
    for image in r.items(data, "images")? {
        let name = r.text(image, "name_full")?;
        let label = format!("image {name}");
        let source = r.text(image, "source")?;
        if source == "FILE" && targets.get(&name).is_some() && r.flag(image, "has_data")? {
            continue;
        }
        if matches!(source.as_str(), "GENERATED" | "VIEWER") {
            continue;
        }
        let Some(base) = origin(&mut r, image, blend)? else {
            continue;
        };
        let raw = r.text(image, "filepath")?;
        if raw.is_empty() {
            continue;
        }
        let packed = r.items(image, "packed_files")?;
        if packed.is_empty() && r.pointer(image, "packed_file")?.is_some() {
            continue;
        }
        let uid = r.int(image, "session_uid")?;
        found.image_ids.insert(label.clone(), uid);
        match source.as_str() {
            "TILED" => {
                let packed = packed
                    .into_iter()
                    .map(|f| r.int(f, "tile_number"))
                    .collect::<Result<BTreeSet<_>, _>>()?;
                let tiles = r.items(image, "tiles")?;
                if !raw.contains("<UDIM>") && !raw.contains("<UVTILE>") && tiles.len() > 1 {
                    found.unknown(label);
                    continue;
                }
                for tile in tiles {
                    let number = r.int(tile, "number")?;
                    if packed.contains(&number) {
                        continue;
                    }
                    let uv = number - 1001;
                    let name = raw
                        .replace("<UDIM>", &number.to_string())
                        .replace("<UVTILE>", &format!("u{}_v{}", uv % 10 + 1, uv / 10 + 1));
                    found.path(&label, &name, &base, false)?;
                }
            }
            "FILE" if !packed.is_empty() => {}
            "FILE" | "SEQUENCE" | "MOVIE" => {
                let packed = packed
                    .into_iter()
                    .map(|f| file(&r.text(f, "filepath")?, &base))
                    .collect::<Result<BTreeSet<_>, _>>()?;
                let frames = if source == "SEQUENCE" {
                    r.int(image, "frame_duration")?
                } else {
                    0
                };
                let path = file(&raw, &base)?;
                let previous = inputs.sequences.get(&uid);
                if packed.is_empty()
                    && previous.is_none_or(|s| s.anchor == path)
                    && matches!(source.as_str(), "FILE" | "SEQUENCE")
                    && path.is_absolute()
                    && !path.to_string_lossy().contains('#')
                    && path
                        .file_stem()
                        .and_then(|s| s.as_encoded_bytes().last())
                        .is_some_and(u8::is_ascii_digit)
                {
                    let active = (source == "SEQUENCE").then(|| (label.clone(), frames));
                    if active.is_none() || previous.is_some() {
                        found.file(&label, path.clone());
                        found.numbered.push(NumberedImage {
                            uid,
                            anchor: path,
                            active,
                        });
                        continue;
                    }
                }
                found.series(&label, &raw, &base, frames, &packed);
            }
            _ => found.unknown(format!("{label}: source {source}")),
        }
    }
    for (collection, kind) in [
        ("volumes", "volume"),
        ("cache_files", "cache"),
        ("fonts", "font"),
        ("movieclips", "movie clip"),
        ("sounds", "sound"),
    ] {
        for id in r.items(data, collection)? {
            let Some(base) = origin(&mut r, id, blend)? else {
                continue;
            };
            if r.optional_pointer(id, "packed_file")?.is_some() {
                continue;
            }
            let raw = r.text(id, "filepath")?;
            if raw.is_empty() || raw == "<builtin>" {
                continue;
            }
            let label = format!("{kind} {}", r.text(id, "name")?);
            let sequence = r.optional_flag(id, "is_sequence")? == Some(true)
                || r.optional_text(id, "source")?.as_deref() == Some("SEQUENCE");
            // Some cache-file types only have a sequence flag. In that
            // case expand also enumerates matching files on disk.
            let frames = if sequence {
                r.optional_int(id, "frame_duration")?.unwrap_or(1)
            } else {
                0
            };
            if collection == "volumes" {
                let uid = r.int(id, "session_uid")?;
                let path = file(&raw, &base)?;
                if let Some(receipt) = inputs.sequences.get(&uid) {
                    if receipt.anchor != path {
                        found.unknown(label);
                        continue;
                    }
                    found.file(&label, path.clone());
                    found.numbered.push(NumberedImage {
                        uid,
                        anchor: path,
                        // Duration is a timeline span, not a file count: strided
                        // gas bakes hold a sample across multiple frames. The
                        // directory walk verifies all actual members, including
                        // additions and removals on a warm lane.
                        active: sequence.then_some((label, 1)),
                    });
                    continue;
                }
            }
            found.series(&label, &raw, &base, frames, &BTreeSet::new());
        }
    }
    for object in r.items(data, "objects")? {
        let skip_particles = !inactive_particles.is_empty()
            && inactive_particles.contains(&r.text(object, "name_full")?);
        for modifier in r.items(object, "modifiers")? {
            let kind = r.text(modifier, "type")?;
            if kind != "NODES" && !eligibility::is_simulation_modifier(&kind) {
                continue;
            }
            if skip_particles && kind == "PARTICLE_SYSTEM" {
                continue;
            }
            let label = format!("object '{}' {kind}", r.text(object, "name")?);
            // A packed library does not make a live simulation portable.
            let base = origin(&mut r, object, blend)?.unwrap_or_else(|| blend.to_owned());
            match kind.as_str() {
                "OCEAN" if r.procedural_ocean(modifier)? => {}
                "MESH_CACHE" => {
                    let raw = r.text(modifier, "filepath")?;
                    if !raw.is_empty() {
                        found.series(&label, &raw, &base, 0, &BTreeSet::new())
                    }
                }
                "MESH_SEQUENCE_CACHE" => {} // bpy.data.cache_files above
                "NODES" => found.bakes(&mut r, modifier, &label, &base)?,
                "CLOTH" | "SOFT_BODY" => found.point_cache(&mut r, modifier, &label, &base)?,
                "PARTICLE_SYSTEM" => {
                    if let Some(ps) = r.pointer(modifier, "particle_system")? {
                        found.point_cache(&mut r, ps, &label, &base)?;
                    } else {
                        found.live(&label)
                    }
                }
                "DYNAMIC_PAINT" => {
                    if let Some(canvas) = r.pointer(modifier, "canvas_settings")? {
                        for surface in r.items(canvas, "canvas_surfaces")? {
                            found.point_cache(&mut r, surface, &label, &base)?;
                        }
                    }
                }
                // Other simulation modifiers have no portable point-cache
                // receipt. As for parking, refuse rather than guess.
                _ => found.live(&label),
            }
        }
        if !skip_particles {
            for ps in r.items(object, "particle_systems")? {
                let label = format!("object '{}' particles", r.text(object, "name")?);
                found.point_cache(&mut r, ps, &label, blend)?;
            }
        }
    }
    for scene in r.items(data, "scenes")? {
        let name = r.text(scene, "name")?;
        let base = origin(&mut r, scene, blend)?.unwrap_or_else(|| blend.to_owned());
        if let Some(world) = r.pointer(scene, "rigidbody_world")? {
            found.point_cache(&mut r, world, &format!("scene '{name}' rigid body"), &base)?;
        }
        if let Some(editor) = r.pointer(scene, "sequence_editor")? {
            found.strips(&mut r, editor, &format!("scene {name} strip"), &base, 0)?;
        }
    }
    for (kind, collection) in [
        ("material", "materials"),
        ("world", "worlds"),
        ("light", "lights"),
        ("node group", "node_groups"),
    ] {
        for id in r.items(data, collection)? {
            if r.int(id, "users")? == 0 {
                continue;
            }
            let tree = if collection == "node_groups" {
                id
            } else {
                if !r.flag(id, "use_nodes")? {
                    continue;
                }
                let Some(tree) = r.pointer(id, "node_tree")? else {
                    continue;
                };
                tree
            };
            let label = format!("{kind} {}", r.text(id, "name")?);
            let base = origin(&mut r, id, blend)?;
            for node in r.items(tree, "nodes")? {
                let node_kind = r.text(node, "bl_idname")?;
                // A simulation zone can exist before the modifier lists
                // a bake. RNA exposes the target, not proof it is baked.
                if eligibility::is_simulation_node(&node_kind) {
                    found.live(&format!("{label} {node_kind}"));
                }
                if matches!(node_kind.as_str(), "ShaderNodeTexIES" | "ShaderNodeScript")
                    && r.text(node, "mode")? == "EXTERNAL"
                    && let Some(base) = base.as_deref()
                {
                    let raw = r.text(node, "filepath")?;
                    found.path(&format!("{label} {node_kind}"), &raw, base, false)?;
                }
            }
        }
    }
    Ok(found)
}

impl Found {
    fn path(&mut self, label: &str, raw: &str, base: &Path, dir: bool) -> Result<(), String> {
        let path = file(raw, base)?;
        if dir {
            self.dir(label, path)
        } else {
            self.file(label, path)
        }
        Ok(())
    }
    fn series(
        &mut self,
        label: &str,
        raw: &str,
        base: &Path,
        frames: i64,
        packed: &BTreeSet<PathBuf>,
    ) {
        if let Some(paths) = expand(raw, base, frames) {
            for path in paths {
                if !packed.contains(&path) {
                    self.file(label, path)
                }
            }
        } else {
            self.unknown(label)
        }
    }
    fn live(&mut self, label: &str) {
        self.has_cache = true;
        self.live_cache.get_or_insert_with(|| label.to_owned());
    }
    fn point_cache(
        &mut self,
        r: &mut Rna,
        owner: f64,
        label: &str,
        base: &Path,
    ) -> Result<(), String> {
        self.has_cache = true;
        let Some(cache) = r.pointer(owner, "point_cache")? else {
            self.live(label);
            return Ok(());
        };
        if !r.cache_is_portable(cache)? {
            self.live(label)
        }
        if !r.flag(cache, "use_disk_cache")? {
            return Ok(());
        }
        let raw = r.text(cache, "filepath")?;
        if raw.is_empty() {
            if let (Some(dir), Some(stem)) = (base.parent(), base.file_stem()) {
                self.dir(
                    label,
                    dir.join(format!("blendcache_{}", stem.to_string_lossy())),
                );
            } else {
                self.unknown(format!("{label} (disk cache with no path)"))
            }
        } else {
            self.path(label, &raw, base, true)?
        }
        Ok(())
    }
    fn bakes(
        &mut self,
        r: &mut Rna,
        modifier: f64,
        label: &str,
        base: &Path,
    ) -> Result<(), String> {
        for bake in r.items(modifier, "bakes")? {
            let target = match r.text(bake, "bake_target")?.as_str() {
                "DISK" => true,
                "PACKED" => false,
                "INHERIT" => r.text(modifier, "bake_target")? == "DISK",
                other => return Err(format!("unrecognized {label} bake target: {other}")),
            };
            if !target {
                continue;
            }
            let dir = if r.flag(bake, "use_custom_path")? {
                r.text(bake, "directory")?
            } else {
                r.text(modifier, "bake_directory")?
            };
            self.path(label, &dir, base, true)?;
        }
        Ok(())
    }
    fn strips(
        &mut self,
        r: &mut Rna,
        holder: f64,
        label: &str,
        base: &Path,
        depth: usize,
    ) -> Result<(), String> {
        if depth > 16 {
            return Err(format!("too many nested {label}s"));
        }
        for strip in r.items(holder, "strips")? {
            match r.text(strip, "type")?.as_str() {
                "MOVIE" => self.path(label, &r.text(strip, "filepath")?, base, false)?,
                "IMAGE" => {
                    let dir = r.text(strip, "directory")?;
                    for item in r.items(strip, "elements")? {
                        let name = r.text(item, "filename")?;
                        let path = Path::new(&dir).join(name);
                        self.path(label, &path.to_string_lossy(), base, false)?;
                    }
                }
                "META" => self.strips(r, strip, label, base, depth + 1)?,
                _ => {}
            }
        }
        Ok(())
    }
}

fn file(raw: &str, base: &Path) -> Result<PathBuf, String> {
    resolve(raw, base).ok_or_else(|| format!("unresolved input path in '{}'", base.display()))
}

fn origin(r: &mut Rna, id: f64, blend: &Path) -> Result<Option<PathBuf>, String> {
    let Some(lib) = r.pointer(id, "library")? else {
        return Ok(Some(blend.to_owned()));
    };
    if r.pointer(lib, "packed_file")?.is_some() {
        return Ok(None);
    }
    library_file(r, lib, blend).map(Some)
}

/// Blender exposes the loaded dependency closure, not necessarily a tree:
/// a direct link can also be used by several indirect libraries. Resolve
/// owner-relative edges in order and stop on repeated library identities.
pub(crate) fn library_chain(r: &mut Rna, library: f64) -> Result<Vec<String>, String> {
    library_owners(library, |lib| {
        Ok((
            r.int(lib, "session_uid")?,
            r.text(lib, "filepath")?,
            r.pointer(lib, "parent")?,
        ))
    })
}

/// Resolve ownership without retaining evaluated RNA handles or opening files.
pub fn library_owners<T>(
    mut library: T,
    mut read: impl FnMut(T) -> Result<(i64, String, Option<T>), String>,
) -> Result<Vec<String>, String> {
    let mut visited = BTreeSet::new();
    let mut chain = Vec::new();
    loop {
        let (uid, raw, owner) = read(library)?;
        if !visited.insert(uid) || visited.len() > 256 {
            return Err(format!(
                "circular or excessively deep library chain at {raw}"
            ));
        }
        chain.push(raw);
        let Some(owner) = owner else {
            break;
        };
        library = owner;
    }
    chain.reverse();
    Ok(chain)
}

pub(crate) fn library_file(r: &mut Rna, library: f64, blend: &Path) -> Result<PathBuf, String> {
    library_chain(r, library)?
        .into_iter()
        .try_fold(blend.to_owned(), |base, raw| file(&raw, &base))
}

/// The files a name can read: the numbered frames it names plus the existing
/// files that match its `#` pattern, so a sequence starting at frame 100 is
/// still stamped. `frames` is the sequence length, 0 for a single file.
fn expand(raw: &str, base: &Path, frames: i64) -> Option<Vec<PathBuf>> {
    expand_path(&resolve(raw, base)?, frames, false)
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

// --------------------------------------------------------------------------- //
fn resolve(raw: &str, base: &Path) -> Option<PathBuf> {
    if raw.is_empty() {
        return None;
    }
    let path = match raw.strip_prefix("//") {
        Some(rest) => base.parent().unwrap_or(Path::new("")).join(rest),
        None => PathBuf::from(raw),
    };
    Some(normalize(path))
}

/// The farm's export check resolves a dependency name exactly as a render
/// would (a leading `//` against the owning file's folder, lexically
/// normalized) but never stats, opens or copies the result. The caller then
/// decides whether the path is inside an authorized root.
#[cfg(feature = "farm")]
pub(crate) fn resolve_export_path(raw: &str, base: &Path) -> Option<PathBuf> {
    resolve(raw, base)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(unix)]
    fn a_project_alias_of_a_bundled_brush_is_not_trusted() {
        let lib = blender_sys::loaded_lib_path();
        let brushes = lib.parent().unwrap().join("5.3/datafiles/assets/brushes");
        let name = "essentials_brushes-mesh_weight.blend";
        let real = brushes.join(name);
        assert!(bundled_brush(&real), "{real:?}");
        let root = tempfile::tempdir().unwrap();
        for (src, dst) in [
            (&real, root.path().join(name)),
            (&brushes, root.path().join("brushes")),
        ] {
            std::os::unix::fs::symlink(src, &dst).unwrap();
            let alias = if src == &brushes { dst.join(name) } else { dst };
            assert!(!bundled_brush(&alias), "{alias:?}");
        }
    }

    #[test]
    fn missing_or_unreadable_cache_fields_are_not_empty_collections() {
        blender_sys::shared_engine(|_| {
            crate::mirror::with_scope(|| {
                let mut r = Rna::default();
                let data = rna::root(0).unwrap();
                // Supply a real RNA owner without those required fields:
                // an adapter/schema mismatch must abort the scan.
                let mut found = Found::default();
                assert!(
                    found
                        .point_cache(&mut r, data, "cache", Path::new(""))
                        .is_err()
                );
                assert!(found.bakes(&mut r, data, "GN", Path::new("")).is_err());
                assert!(
                    found
                        .strips(&mut r, data, "sequence", Path::new(""), 0)
                        .is_err()
                );
                assert!(r.items(data, "filepath").is_err());
                assert!(r.flag(data, "filepath").is_err());
                Ok(())
            })
            .unwrap();
        });
    }
}
