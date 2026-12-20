//! Recursive, bounded resolution of linked libraries and library overrides.
//!
//! This module is a pure read-only analysis layer over [`Blend`]. It never
//! opens files: every external library is requested through a
//! [`LibraryProvider`] callback, while packed library payloads already stored
//! in the blend are parsed directly. Paths are resolved lexically against the
//! declaring blend's path (including Blender's leading `//` relative form); no
//! filesystem canonicalization is performed.
//!
//! The resulting [`LinkedGraph`] is an owned snapshot. It records every loaded
//! file, its Library blocks (with load status, cycle and limit markers), every
//! ID block with its ultimate defining file/old address, and all local
//! `IDOverrideLibrary` data: referenced ID, hierarchy root, properties and
//! their operations. Malformed lists, dangling pointers, duplicate IDs and
//! corrupt packed payloads are reported in [`LinkedGraph::warnings`] without
//! panicking or looping forever.

use crate::library::Library;
use crate::{Blend, Value};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Library flag: library is a virtual archive containing embedded IDs.
pub const LIBRARY_FLAG_IS_ARCHIVE: u16 = 1 << 0;
/// Library flag: library is a virtual external (non-blend) archive.
pub const LIBRARY_FLAG_IS_EXTERNAL: u16 = 1 << 1;

/// Default maximum library nesting depth (the root file is depth zero).
pub const DEFAULT_MAX_DEPTH: usize = 16;
/// Default maximum number of files in a resolved graph, including the root.
pub const DEFAULT_MAX_FILES: usize = 256;
/// Maximum number of override properties parsed from one `IDOverrideLibrary`.
pub const MAX_OVERRIDE_PROPERTIES: usize = 4096;
/// Maximum number of operations parsed from one override property.
pub const MAX_OVERRIDE_OPERATIONS: usize = 4096;
/// Maximum number of top-level IDs retained per file.
pub const MAX_IDS_PER_FILE: usize = 1_000_000;

/// Index of a file in a [`LinkedGraph`]. The root file is always index zero.
pub type FileId = usize;

/// Identity of an ID datablock: its two-character code and unprefixed name.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IdKey {
    /// Two-letter Blender ID code (`OB`, `AR`, `ME`, `IM`, ...).
    pub code: String,
    /// Name with the two-character code removed.
    pub name: String,
}

impl IdKey {
    /// Construct a key from its code and unprefixed name.
    pub fn new(code: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            name: name.into(),
        }
    }
}

impl fmt::Display for IdKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.code, self.name)
    }
}

/// A resolved ID address inside one file of the graph.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IdLocation {
    /// File containing the ID block.
    pub file: FileId,
    /// Block address (`BHead.old`) in that file.
    pub old: u64,
    /// ID code and name at that address.
    pub key: IdKey,
}

/// A persisted ID pointer plus its resolution within the file that stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdPointer {
    /// Raw pointer value from DNA. Zero means null.
    pub pointer: u64,
    /// ID block in the same file addressed by `pointer`, when it exists.
    pub id: Option<IdLocation>,
    /// Ultimate defining ID after following library links, when resolved.
    pub original: Option<IdLocation>,
}

impl IdPointer {
    fn new(pointer: u64) -> Self {
        Self {
            pointer,
            id: None,
            original: None,
        }
    }

    /// Whether the raw pointer is null.
    pub fn is_null(&self) -> bool {
        self.pointer == 0
    }
}

/// One property operation in an `IDOverrideLibraryProperty`.
///
/// `operation`, `flag` and `tag` are the raw Blender `eID_OverrideLib_*`
/// values; numeric fields are preserved even for versions adding new values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverrideOperation {
    /// Raw `eID_OverrideLib_Op` value.
    pub operation: i16,
    /// Raw `eID_OverrideLib_OpFlag` value.
    pub flag: i16,
    /// Raw runtime/property tag value.
    pub tag: i16,
    /// Optional reference collection/array item name.
    pub subitem_reference_name: Option<String>,
    /// Optional local collection/array item name.
    pub subitem_local_name: Option<String>,
    /// Reference item index (`-1` when unset in Blender).
    pub subitem_reference_index: i32,
    /// Local item index (`-1` when unset in Blender).
    pub subitem_local_index: i32,
    /// Optional ID used to disambiguate the reference subitem.
    pub subitem_reference_id: IdPointer,
    /// Optional ID used to disambiguate the local subitem.
    pub subitem_local_id: IdPointer,
    /// Optional UI label.
    pub label: Option<String>,
    /// Optional UI tooltip.
    pub tooltip: Option<String>,
}

impl OverrideOperation {
    /// Raw operation value for a no-op.
    pub const NOOP: i16 = 0;
    /// Raw operation value for a replacement.
    pub const REPLACE: i16 = 1;
    /// Raw operation value for an addition.
    pub const ADD: i16 = 2;
    /// Raw operation value for a subtraction.
    pub const SUBTRACT: i16 = 3;
    /// Raw operation value for a multiplication.
    pub const MULTIPLY: i16 = 4;
    /// Raw operation value for insertion after a reference item.
    pub const INSERT_AFTER: i16 = 5;
    /// Raw operation value for insertion before a reference item.
    pub const INSERT_BEFORE: i16 = 6;
    /// Raw operation value for moving an item.
    pub const MOVE: i16 = 7;
    /// Raw operation value for removing an item.
    pub const REMOVE: i16 = 8;

    /// Whether this operation inserts a collection item.
    pub fn is_insert(&self) -> bool {
        matches!(self.operation, Self::INSERT_AFTER | Self::INSERT_BEFORE)
    }

    /// Whether this operation removes a collection item.
    pub fn is_remove(&self) -> bool {
        self.operation == Self::REMOVE
    }
}

/// One `IDOverrideLibraryProperty` and its parsed operation list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverrideProperty {
    /// RNA path from the overridden ID to the property.
    pub rna_path: String,
    /// Raw `rna_prop_type` value.
    pub rna_prop_type: i32,
    /// Raw property tag.
    pub tag: i16,
    /// Parsed operations in list order.
    pub operations: Vec<OverrideOperation>,
    /// True if the operation list was truncated by a cycle, type mismatch,
    /// or the operation limit; details are in graph warnings.
    pub operations_truncated: bool,
}

/// Parsed `IDOverrideLibrary` data retained on a local override ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdOverride {
    /// Linked ID reference overridden by this local ID.
    pub reference: IdPointer,
    /// Override hierarchy root ID.
    pub hierarchy_root: IdPointer,
    /// Raw `IDOverrideLibrary.flag`.
    pub flag: i32,
    /// Parsed properties in list order.
    pub properties: Vec<OverrideProperty>,
    /// True if the property list was truncated by a cycle, type mismatch,
    /// or the property limit; details are in graph warnings.
    pub properties_truncated: bool,
}

/// Why a linked ID could not be resolved to its defining file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnresolvedReason {
    /// `id.lib` does not address a Library block in the same file.
    BadLibrary,
    /// The Library provider reported the file missing (`Ok(None)`).
    MissingLibrary,
    /// The Library was not loaded because of depth/file limits.
    LimitedLibrary,
    /// The Library has an empty path, corrupt packed payload, or other
    /// unavailable representation.
    UnavailableLibrary,
    /// The referenced file loaded, but has no ID with this code and name.
    NotFound,
    /// Following library/ID links revisited an ID already in the chain.
    Cycle,
}

/// How an ID block relates to the file that defines its data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdResolution {
    /// Local ID (`id.lib == null`); data lives in this file.
    Local,
    /// Linked ID whose defining ID was found in another file.
    Resolved,
    /// Linked to a virtual archive/external library; data stays embedded in
    /// the file containing this ID block.
    Embedded,
    /// Link could not be resolved.
    Unresolved(UnresolvedReason),
}

/// One ID block discovered in a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedIdInfo {
    /// Block address (`BHead.old`) in this file.
    pub old: u64,
    /// ID code and unprefixed name.
    pub key: IdKey,
    /// True when `id.lib` is null.
    pub local: bool,
    /// Raw `id.lib` Library block address, zero for local IDs.
    pub library: u64,
    /// Resolution of this ID to its defining file.
    pub resolution: IdResolution,
    /// Defining ID location when resolved (always present for local IDs).
    pub original: Option<IdLocation>,
    /// Persisted `id.orig_id` pointer and its local/original resolution.
    pub orig_id: IdPointer,
    /// Local override data when `id.override_library` is non-null.
    pub override_library: Option<IdOverride>,
}

impl LinkedIdInfo {
    /// Whether this record is a local override with retained override data.
    pub fn is_local_override(&self) -> bool {
        self.local && self.override_library.is_some()
    }

    /// Whether the ID's defining data was found.
    pub fn is_resolved(&self) -> bool {
        !matches!(self.resolution, IdResolution::Unresolved(_))
    }
}

/// Outcome of following one Library datablock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryStatus {
    /// Loaded, or reused an already-loaded file; contains the target file.
    Loaded(FileId),
    /// Points back to an ancestor currently being expanded; not revisited.
    Cycle(FileId),
    /// Virtual archive/external library with embedded IDs; no file loaded.
    Virtual,
    /// Provider returned `Ok(None)` (or the same path was already missing).
    Missing,
    /// Non-packed library has an empty path.
    EmptyPath,
    /// Not loaded because `depth` would exceed `ResolveOptions::max_depth`.
    DepthLimited,
    /// Not loaded because `max_files` would be exceeded.
    FileLimit,
    /// Packed library payload is missing, empty, or unreadable.
    InvalidPacked,
}

impl LibraryStatus {
    /// Target file for `Loaded` and `Cycle` outcomes.
    pub fn target(self) -> Option<FileId> {
        match self {
            Self::Loaded(target) | Self::Cycle(target) => Some(target),
            _ => None,
        }
    }

    /// Whether a file is available behind this outcome.
    pub fn is_available(self) -> bool {
        matches!(self, Self::Loaded(_) | Self::Cycle(_) | Self::Virtual)
    }
}

/// One Library (`LI`) datablock in a file and its resolution outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryLink {
    /// File containing this Library block.
    pub file: FileId,
    /// Library block address in that file.
    pub old: u64,
    /// Library ID name with the `LI` prefix removed.
    pub name: String,
    /// Raw path stored in the blend.
    pub raw_path: String,
    /// Lexically resolved path used as the provider/cache key.
    pub resolved_path: String,
    /// Raw `LibraryFlag` bits.
    pub flag: u16,
    /// Parent archive Library address, zero for regular libraries.
    pub archive_parent: u64,
    /// Whether this Library carries a packed blend payload.
    pub packed: bool,
    /// Load/cycle/limit outcome.
    pub status: LibraryStatus,
}

impl LibraryLink {
    /// Whether this is a virtual archive Library.
    pub fn is_archive(&self) -> bool {
        self.flag & LIBRARY_FLAG_IS_ARCHIVE != 0 || self.archive_parent != 0
    }

    /// Whether this is a virtual external Library.
    pub fn is_external(&self) -> bool {
        self.flag & LIBRARY_FLAG_IS_EXTERNAL != 0
    }

    /// Target file for loaded or cyclic edges.
    pub fn target(&self) -> Option<FileId> {
        self.status.target()
    }
}

/// Non-fatal issue found while snapshotting or resolving a graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkedWarningKind {
    /// A library path points to an ancestor file; recursion stopped.
    Cycle { path: String, target: FileId },
    /// Library nesting exceeded `max_depth`.
    DepthLimit { path: String, limit: usize },
    /// File count exceeded `max_files`.
    FileLimit { path: String, limit: usize },
    /// Provider returned `Ok(None)` for a library path.
    MissingLibrary { path: String },
    /// A non-packed Library has an empty filepath.
    EmptyLibraryPath,
    /// A packed Library payload is unreadable or empty.
    InvalidPackedLibrary { path: String },
    /// A linked ID could not be resolved; see the reason.
    UnresolvedId {
        key: IdKey,
        reason: UnresolvedReason,
    },
    /// An ID block had a missing or malformed name (code plus nonempty name).
    InvalidIdName { name: String },
    /// A second ID with the same code and name in one file was ignored.
    DuplicateId { key: IdKey },
    /// The per-file ID cap was reached; remaining IDs were ignored.
    TooManyIds { limit: usize },
    /// An `override_library` pointer was null-checked but did not address an
    /// `IDOverrideLibrary` struct.
    InvalidOverridePointer { pointer: u64 },
    /// A list entry had an unexpected DNA struct type.
    InvalidListEntry {
        expected: &'static str,
        found: String,
    },
    /// A bounded list reached its item cap.
    TruncatedList { list: &'static str, limit: usize },
    /// A linked list revisited an item address.
    CyclicList { list: &'static str },
    /// A persisted ID pointer did not address an ID in the same file.
    DanglingIdPointer { pointer: u64, context: &'static str },
    /// A ListBase first/next pointer did not address a readable item.
    DanglingListLink { pointer: u64 },
}

/// A non-fatal resolution diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedWarning {
    /// File where the issue was found.
    pub file: FileId,
    /// Owning ID key, when the issue belongs to one ID.
    pub id: Option<IdKey>,
    /// Diagnostic details.
    pub kind: LinkedWarningKind,
}

/// One file in a [`LinkedGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedFile {
    /// Graph file index (equals its position in `LinkedGraph::files`).
    pub id: FileId,
    /// Lexically normalized path; empty only when the root has no path.
    pub path: String,
    /// File that linked this file, or `None` for the root.
    pub parent: Option<FileId>,
    /// Library nesting depth; root is zero.
    pub depth: usize,
    /// Library blocks in this file.
    pub libraries: Vec<LibraryLink>,
    /// Top-level ID blocks in block/file order.
    pub ids: Vec<LinkedIdInfo>,
}

/// Fatal resolution error. Missing libraries, cycles, limits, and malformed
/// internal lists are non-fatal and reported through graph status/warnings;
/// explicit provider failures and invalid blend bytes are fatal.
#[derive(Debug, thiserror::Error)]
pub enum LinkedError {
    /// Provider returned `Err(message)` for a library path.
    #[error("library provider failed for '{path}': {message}")]
    Provider {
        /// Resolved library path.
        path: String,
        /// Provider error text.
        message: String,
    },
    /// Provider bytes for a linked file could not be parsed as a blend.
    #[error("invalid linked blend '{path}': {source}")]
    Blend {
        /// Resolved library path.
        path: String,
        /// Underlying parse error.
        #[source]
        source: crate::Error,
    },
}

/// Library load result returned by a [`LibraryProvider`].
pub type ProviderResult = std::result::Result<Option<Vec<u8>>, String>;

/// Information passed to a [`LibraryProvider`] for one external library.
#[derive(Debug, Clone)]
pub struct LibraryRequest<'a> {
    /// File index containing the Library block.
    pub from_file: FileId,
    /// Address of the Library block.
    pub library_old: u64,
    /// Raw `Library.filepath`.
    pub raw_path: &'a str,
    /// Path of the declaring blend file, if known.
    pub declaring_path: Option<&'a str>,
    /// Lexically resolved provider/cache path.
    pub resolved_path: String,
    /// Depth the loaded file will have (declaring depth + 1).
    pub depth: usize,
    /// Raw `Library.flag`.
    pub flag: u16,
}

/// Callback source for linked blend bytes. Implementations are responsible for
/// all filesystem or archive access; this module never reads files itself.
pub trait LibraryProvider {
    /// Return `Ok(Some(bytes))` for a readable blend, `Ok(None)` when the
    /// library is unavailable, or `Err(message)` for a hard provider failure.
    fn load(&mut self, request: &LibraryRequest<'_>) -> ProviderResult;
}

impl<F> LibraryProvider for F
where
    F: FnMut(&LibraryRequest<'_>) -> ProviderResult,
{
    fn load(&mut self, request: &LibraryRequest<'_>) -> ProviderResult {
        self(request)
    }
}

impl LibraryProvider for HashMap<String, Vec<u8>> {
    fn load(&mut self, request: &LibraryRequest<'_>) -> ProviderResult {
        if let Some(bytes) = self.get(&request.resolved_path) {
            return Ok(Some(bytes.clone()));
        }
        Ok(self.get(request.raw_path).cloned())
    }
}

/// Bounds and root path for recursive resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolveOptions {
    /// Known path of the root blend, used to resolve `//`-relative libraries
    /// and to detect a library cycle back to the root. `None` leaves relative
    /// paths unresolved and means the root has no cache key.
    pub root_path: Option<String>,
    /// Maximum library nesting depth (hard cap 64); root is depth zero. Zero disables
    /// loading any linked file.
    pub max_depth: usize,
    /// Maximum number of files including the root. Values below one behave
    /// as one.
    pub max_files: usize,
}

impl Default for ResolveOptions {
    fn default() -> Self {
        Self {
            root_path: None,
            max_depth: DEFAULT_MAX_DEPTH,
            max_files: DEFAULT_MAX_FILES,
        }
    }
}

impl ResolveOptions {
    /// Options with a root path and otherwise default limits.
    pub fn with_root(root_path: impl Into<String>) -> Self {
        Self {
            root_path: Some(root_path.into()),
            ..Self::default()
        }
    }
}

/// Result of recursive Library and override resolution.
#[derive(Debug, Clone)]
pub struct LinkedGraph {
    /// All loaded files; index zero is always the root.
    pub files: Vec<LinkedFile>,
    /// Non-fatal diagnostics collected during resolution.
    pub warnings: Vec<LinkedWarning>,
    old_maps: Vec<HashMap<u64, usize>>,
    key_maps: Vec<HashMap<IdKey, usize>>,
}

impl LinkedGraph {
    /// Resolve the root blend and its linked libraries recursively.
    ///
    /// Cycles mark the edge with [`LibraryStatus::Cycle`] and are not
    /// revisited. Missing libraries, depth/file limits, corrupt packed
    /// payloads, and malformed override lists are recorded as status/warnings.
    /// Only provider errors and unparseable linked blend bytes return `Err`.
    pub fn resolve<P: LibraryProvider + ?Sized>(
        blend: &Blend<'_>,
        options: ResolveOptions,
        provider: &mut P,
    ) -> Result<Self, LinkedError> {
        Self::resolve_inner(blend, options, provider, None)
    }

    pub(crate) fn resolve_inner<P: LibraryProvider + ?Sized>(
        blend: &Blend<'_>,
        options: ResolveOptions,
        provider: &mut P,
        retain: Option<&mut FileViews>,
    ) -> Result<Self, LinkedError> {
        let anonymous_root =
            (retain.is_some() && options.root_path.is_none()).then(|| blend.as_bytes());
        let builder = Builder {
            anonymous_root,
            options,
            provider,
            retain,
            files: Vec::new(),
            known: HashMap::new(),
            missing: HashSet::new(),
            active: Vec::new(),
            warnings: Vec::new(),
        };
        builder.resolve_root(blend)
    }

    /// The root file (always present for a successfully resolved graph).
    pub fn root(&self) -> &LinkedFile {
        &self.files[0]
    }

    /// Look up a file by graph index.
    pub fn file(&self, file: FileId) -> Option<&LinkedFile> {
        self.files.get(file)
    }

    /// Look up an ID record by file and block address.
    pub fn id(&self, file: FileId, old: u64) -> Option<&LinkedIdInfo> {
        let index = *self.old_maps.get(file)?.get(&old)?;
        self.files.get(file)?.ids.get(index)
    }

    /// Look up the preferred ID record in a file by code and name.
    ///
    /// A local ID takes precedence over linked placeholders with the same
    /// name (as in a local override shadowing its linked reference).
    pub fn find_id(&self, file: FileId, key: &IdKey) -> Option<&LinkedIdInfo> {
        let index = *self.key_maps.get(file)?.get(key)?;
        self.files.get(file)?.ids.get(index)
    }

    /// Iterate every ID in a file with the given code and name, including
    /// linked placeholders from multiple libraries and a same-named local ID.
    pub fn ids_for_key<'a>(
        &'a self,
        file: FileId,
        key: &'a IdKey,
    ) -> impl Iterator<Item = &'a LinkedIdInfo> {
        self.files
            .get(file)
            .into_iter()
            .flat_map(move |f| f.ids.iter().filter(move |id| &id.key == key))
    }

    /// Look up an ID record in a file by two-letter code and unprefixed name.
    pub fn find_id_by_name(&self, file: FileId, code: &str, name: &str) -> Option<&LinkedIdInfo> {
        let key = IdKey::new(code, name);
        self.find_id(file, &key)
    }

    /// Look up the ID record at a resolved location, checking key and address.
    pub fn id_at(&self, location: &IdLocation) -> Option<&LinkedIdInfo> {
        let id = self.id(location.file, location.old)?;
        (id.key == location.key && id.old == location.old).then_some(id)
    }

    /// Iterate local overrides in one file, in block order.
    pub fn local_overrides(&self, file: FileId) -> impl Iterator<Item = &LinkedIdInfo> {
        self.files
            .get(file)
            .into_iter()
            .flat_map(|f| f.ids.iter().filter(|id| id.is_local_override()))
    }

    /// Iterate warnings attached to one file.
    pub fn warnings_for(&self, file: FileId) -> impl Iterator<Item = &LinkedWarning> {
        self.warnings.iter().filter(move |w| w.file == file)
    }

    fn finish_resolution(&mut self) {
        let file_count = self.files.len();
        let mut old_maps: Vec<HashMap<u64, usize>> = Vec::with_capacity(file_count);
        let mut key_maps: Vec<HashMap<IdKey, usize>> = Vec::with_capacity(file_count);
        let mut local_locations: Vec<HashMap<u64, IdLocation>> = Vec::with_capacity(file_count);
        for (fi, file) in self.files.iter().enumerate() {
            let mut old_map = HashMap::with_capacity(file.ids.len());
            let mut key_map: HashMap<IdKey, usize> = HashMap::with_capacity(file.ids.len());
            let mut local_map = HashMap::with_capacity(file.ids.len());
            for (ii, id) in file.ids.iter().enumerate() {
                old_map.insert(id.old, ii);
                // Local IDs win over linked placeholders with the same name;
                // Blender keeps both when a local override shadows a linked ID.
                let replace = match key_map.get(&id.key) {
                    Some(&existing) => id.local && !file.ids[existing].local,
                    None => true,
                };
                if replace {
                    key_map.insert(id.key.clone(), ii);
                }
                local_map.insert(
                    id.old,
                    IdLocation {
                        file: fi,
                        old: id.old,
                        key: id.key.clone(),
                    },
                );
            }
            old_maps.push(old_map);
            key_maps.push(key_map);
            local_locations.push(local_map);
        }

        let library_status: Vec<HashMap<u64, LibraryStatus>> = self
            .files
            .iter()
            .map(|file| {
                file.libraries
                    .iter()
                    .map(|link| (link.old, link.status))
                    .collect()
            })
            .collect();

        let mut origins: Vec<Vec<Option<IdLocation>>> = Vec::with_capacity(file_count);
        let mut resolutions: Vec<Vec<IdResolution>> = Vec::with_capacity(file_count);
        for fi in 0..file_count {
            let len = self.files[fi].ids.len();
            let mut file_origins = Vec::with_capacity(len);
            let mut file_resolutions = Vec::with_capacity(len);
            for ii in 0..len {
                let info = &self.files[fi].ids[ii];
                if info.local {
                    file_origins.push(Some(IdLocation {
                        file: fi,
                        old: info.old,
                        key: info.key.clone(),
                    }));
                    file_resolutions.push(IdResolution::Local);
                    continue;
                }
                let start_key = info.key.clone();
                let mut current_file = fi;
                let mut current_index = ii;
                let mut visited = HashSet::new();
                visited.insert((fi, ii));
                let (origin, resolution) = loop {
                    let current = &self.files[current_file].ids[current_index];
                    if current.local {
                        break (
                            Some(IdLocation {
                                file: current_file,
                                old: current.old,
                                key: current.key.clone(),
                            }),
                            IdResolution::Resolved,
                        );
                    }
                    let Some(&status) = library_status
                        .get(current_file)
                        .and_then(|map| map.get(&current.library))
                    else {
                        break (None, IdResolution::Unresolved(UnresolvedReason::BadLibrary));
                    };
                    match status {
                        LibraryStatus::Virtual => {
                            let location = IdLocation {
                                file: current_file,
                                old: current.old,
                                key: current.key.clone(),
                            };
                            break (Some(location), IdResolution::Embedded);
                        }
                        LibraryStatus::Missing => {
                            break (
                                None,
                                IdResolution::Unresolved(UnresolvedReason::MissingLibrary),
                            );
                        }
                        LibraryStatus::EmptyPath | LibraryStatus::InvalidPacked => {
                            break (
                                None,
                                IdResolution::Unresolved(UnresolvedReason::UnavailableLibrary),
                            );
                        }
                        LibraryStatus::DepthLimited | LibraryStatus::FileLimit => {
                            break (
                                None,
                                IdResolution::Unresolved(UnresolvedReason::LimitedLibrary),
                            );
                        }
                        LibraryStatus::Loaded(target) | LibraryStatus::Cycle(target) => {
                            let Some(&target_index) =
                                key_maps.get(target).and_then(|map| map.get(&start_key))
                            else {
                                break (None, IdResolution::Unresolved(UnresolvedReason::NotFound));
                            };
                            if !visited.insert((target, target_index)) {
                                break (None, IdResolution::Unresolved(UnresolvedReason::Cycle));
                            }
                            current_file = target;
                            current_index = target_index;
                        }
                    }
                };
                file_origins.push(origin);
                file_resolutions.push(resolution);
            }
            origins.push(file_origins);
            resolutions.push(file_resolutions);
        }

        let mut warnings = std::mem::take(&mut self.warnings);
        for fi in 0..file_count {
            for (ii, id) in self.files[fi].ids.iter_mut().enumerate() {
                id.original = origins[fi][ii].clone();
                id.resolution = resolutions[fi][ii];
                if let IdResolution::Unresolved(reason) = id.resolution {
                    let key = id.key.clone();
                    warnings.push(LinkedWarning {
                        file: fi,
                        id: Some(key.clone()),
                        kind: LinkedWarningKind::UnresolvedId { key, reason },
                    });
                }
            }
        }

        for (fi, file) in self.files.iter_mut().enumerate() {
            for id in &mut file.ids {
                let owner = id.key.clone();
                fill_pointer(
                    &mut id.orig_id,
                    fi,
                    &owner,
                    "orig_id",
                    &old_maps,
                    &local_locations,
                    &origins,
                    &mut warnings,
                );
                if let Some(over) = id.override_library.as_mut() {
                    fill_pointer(
                        &mut over.reference,
                        fi,
                        &owner,
                        "override_library.reference",
                        &old_maps,
                        &local_locations,
                        &origins,
                        &mut warnings,
                    );
                    fill_pointer(
                        &mut over.hierarchy_root,
                        fi,
                        &owner,
                        "override_library.hierarchy_root",
                        &old_maps,
                        &local_locations,
                        &origins,
                        &mut warnings,
                    );
                    for prop in &mut over.properties {
                        for op in &mut prop.operations {
                            fill_pointer(
                                &mut op.subitem_reference_id,
                                fi,
                                &owner,
                                "operation.subitem_reference_id",
                                &old_maps,
                                &local_locations,
                                &origins,
                                &mut warnings,
                            );
                            fill_pointer(
                                &mut op.subitem_local_id,
                                fi,
                                &owner,
                                "operation.subitem_local_id",
                                &old_maps,
                                &local_locations,
                                &origins,
                                &mut warnings,
                            );
                        }
                    }
                }
            }
        }

        self.warnings = warnings;
        self.old_maps = old_maps;
        self.key_maps = key_maps;
    }
}

#[allow(clippy::too_many_arguments)] // Three read-only indices and a separate diagnostics sink.
fn fill_pointer(
    pointer: &mut IdPointer,
    file: FileId,
    owner: &IdKey,
    context: &'static str,
    old_maps: &[HashMap<u64, usize>],
    local_locations: &[HashMap<u64, IdLocation>],
    origins: &[Vec<Option<IdLocation>>],
    warnings: &mut Vec<LinkedWarning>,
) {
    let raw = pointer.pointer;
    if raw == 0 {
        pointer.id = None;
        pointer.original = None;
        return;
    }
    let Some(location) = local_locations
        .get(file)
        .and_then(|map| map.get(&raw))
        .cloned()
    else {
        pointer.id = None;
        pointer.original = None;
        warnings.push(LinkedWarning {
            file,
            id: Some(owner.clone()),
            kind: LinkedWarningKind::DanglingIdPointer {
                pointer: raw,
                context,
            },
        });
        return;
    };
    pointer.original = old_maps
        .get(file)
        .and_then(|map| map.get(&raw))
        .and_then(|&index| {
            origins
                .get(file)
                .and_then(|list| list.get(index))
                .cloned()
                .flatten()
        });
    pointer.id = Some(location);
}

// File-backed rig evaluation needs the very same SDNA and address
// namespace used during resolution. Keep each decoded library once,
// including packed children of external files, in graph index order.
pub(crate) struct FileViews {
    pub(crate) remaining: usize,
    pub(crate) children: Vec<Option<Blend<'static>>>,
}

struct Builder<'p, P: ?Sized> {
    retain: Option<&'p mut FileViews>,
    anonymous_root: Option<&'p [u8]>,
    options: ResolveOptions,
    provider: &'p mut P,
    files: Vec<LinkedFile>,
    known: HashMap<String, FileId>,
    missing: HashSet<String>,
    active: Vec<FileId>,
    warnings: Vec<LinkedWarning>,
}

fn empty_file(id: FileId, path: String, parent: Option<FileId>, depth: usize) -> LinkedFile {
    LinkedFile {
        id,
        path,
        parent,
        depth,
        libraries: Vec::new(),
        ids: Vec::new(),
    }
}

impl<P: LibraryProvider + ?Sized> Builder<'_, P> {
    fn resolve_root(mut self, blend: &Blend<'_>) -> Result<LinkedGraph, LinkedError> {
        let root_path = self
            .options
            .root_path
            .as_deref()
            .map(normalize_library_path)
            .unwrap_or_default();
        self.files.push(empty_file(0, root_path.clone(), None, 0));
        if !root_path.is_empty() {
            self.known.insert(root_path.clone(), 0);
        }
        self.active.push(0);
        let ids = snapshot_ids(blend, 0, &mut self.warnings);
        self.files[0].ids = ids;
        // A directory-only provider needs a nonempty declaring path so
        // Blender's // prefix becomes relative, but no key in `known`.
        let base = if self.anonymous_root.is_some() {
            "<memory>"
        } else {
            &root_path
        };
        let links = self.resolve_file_libraries(blend, 0, base, 0)?;
        self.files[0].libraries = links;
        self.active.pop();

        let mut graph = LinkedGraph {
            files: self.files,
            warnings: self.warnings,
            old_maps: Vec::new(),
            key_maps: Vec::new(),
        };
        graph.finish_resolution();
        Ok(graph)
    }

    fn resolve_file_libraries(
        &mut self,
        blend: &Blend<'_>,
        file_id: FileId,
        declaring_path: &str,
        depth: usize,
    ) -> Result<Vec<LibraryLink>, LinkedError> {
        let libraries: Vec<Library> = blend.libraries().collect();
        let mut links = Vec::with_capacity(libraries.len());
        for library in libraries {
            let link = self.resolve_library(blend, file_id, declaring_path, depth, library)?;
            links.push(link);
        }
        Ok(links)
    }

    fn resolve_library(
        &mut self,
        blend: &Blend<'_>,
        from_file: FileId,
        declaring_path: &str,
        depth: usize,
        library: Library,
    ) -> Result<LibraryLink, LinkedError> {
        let raw_path = library.path.clone();
        let resolved_path = if raw_path.is_empty() {
            String::new()
        } else {
            resolve_library_path(
                if declaring_path.is_empty() {
                    None
                } else {
                    Some(declaring_path)
                },
                &raw_path,
            )
        };
        let mut link = LibraryLink {
            file: from_file,
            old: library.old,
            name: library.name.clone(),
            raw_path,
            resolved_path: resolved_path.clone(),
            flag: library.flag,
            archive_parent: library.archive_parent,
            packed: library.packed.is_some(),
            status: LibraryStatus::EmptyPath,
        };

        let is_virtual = library.flag & (LIBRARY_FLAG_IS_ARCHIVE | LIBRARY_FLAG_IS_EXTERNAL) != 0
            || library.archive_parent != 0;
        if is_virtual {
            link.status = LibraryStatus::Virtual;
            return Ok(link);
        }

        let key = if !resolved_path.is_empty() {
            resolved_path.clone()
        } else if library.packed.is_some() {
            format!("packed:{from_file}:{}", library.old)
        } else {
            String::new()
        };
        if key.is_empty() {
            link.status = LibraryStatus::EmptyPath;
            self.warnings.push(LinkedWarning {
                file: from_file,
                id: None,
                kind: LinkedWarningKind::EmptyLibraryPath,
            });
            return Ok(link);
        }

        if let Some(&target) = self.known.get(&key) {
            if self.active.contains(&target) {
                link.status = LibraryStatus::Cycle(target);
                self.warnings.push(LinkedWarning {
                    file: from_file,
                    id: None,
                    kind: LinkedWarningKind::Cycle {
                        path: resolved_path,
                        target,
                    },
                });
            } else {
                link.status = LibraryStatus::Loaded(target);
            }
            return Ok(link);
        }

        let packed_bytes = library
            .packed
            .as_ref()
            .and_then(|packed| packed.bytes(blend));
        if library.packed.is_some()
            && match packed_bytes {
                Some(bytes) => bytes.is_empty(),
                None => true,
            }
        {
            link.status = LibraryStatus::InvalidPacked;
            self.warnings.push(LinkedWarning {
                file: from_file,
                id: None,
                kind: LinkedWarningKind::InvalidPackedLibrary {
                    path: resolved_path,
                },
            });
            return Ok(link);
        }
        if library.packed.is_none() && self.missing.contains(&key) {
            link.status = LibraryStatus::Missing;
            return Ok(link);
        }

        let child_depth = depth.saturating_add(1);
        if child_depth > self.options.max_depth.min(64) {
            link.status = LibraryStatus::DepthLimited;
            self.warnings.push(LinkedWarning {
                file: from_file,
                id: None,
                kind: LinkedWarningKind::DepthLimit {
                    path: resolved_path,
                    limit: self.options.max_depth.min(64),
                },
            });
            return Ok(link);
        }
        let max_files = self.options.max_files.max(1);
        if self.files.len() >= max_files {
            link.status = LibraryStatus::FileLimit;
            self.warnings.push(LinkedWarning {
                file: from_file,
                id: None,
                kind: LinkedWarningKind::FileLimit {
                    path: resolved_path,
                    limit: max_files,
                },
            });
            return Ok(link);
        }

        let child_id = if let Some(bytes) = packed_bytes {
            self.load_bytes(key, resolved_path.clone(), from_file, child_depth, bytes)?
        } else {
            let result = {
                let request = LibraryRequest {
                    from_file,
                    library_old: library.old,
                    raw_path: &library.path,
                    declaring_path: if declaring_path.is_empty() {
                        None
                    } else {
                        Some(declaring_path)
                    },
                    resolved_path: resolved_path.clone(),
                    depth: child_depth,
                    flag: library.flag,
                };
                self.provider.load(&request)
            };
            match result {
                Ok(Some(bytes)) => {
                    self.load_bytes(key, resolved_path.clone(), from_file, child_depth, &bytes)?
                }
                Ok(None) => {
                    self.missing.insert(key);
                    link.status = LibraryStatus::Missing;
                    self.warnings.push(LinkedWarning {
                        file: from_file,
                        id: None,
                        kind: LinkedWarningKind::MissingLibrary {
                            path: resolved_path,
                        },
                    });
                    return Ok(link);
                }
                Err(message) => {
                    return Err(LinkedError::Provider {
                        path: resolved_path,
                        message,
                    });
                }
            }
        };
        if child_id == 0 {
            link.status = LibraryStatus::Cycle(0);
            self.warnings.push(LinkedWarning {
                file: from_file,
                id: None,
                kind: LinkedWarningKind::Cycle {
                    path: resolved_path,
                    target: 0,
                },
            });
        } else {
            link.status = LibraryStatus::Loaded(child_id);
        }
        Ok(link)
    }

    fn load_bytes(
        &mut self,
        key: String,
        path: String,
        parent: FileId,
        depth: usize,
        bytes: &[u8],
    ) -> Result<FileId, LinkedError> {
        let invalid = |source| LinkedError::Blend {
            path: path.clone(),
            source,
        };
        if let Some(views) = self.retain.as_deref_mut() {
            if bytes.len() > views.remaining {
                return Err(invalid(crate::Error::Invalid(
                    "linked file budget exceeded",
                )));
            }
            let blend = Blend::from_reader(bytes, views.remaining).map_err(invalid)?;
            // A caller that only knows the document directory has no
            // basename to compare. Match a back-link by the entire
            // decoded buffer rather than guessing a filename.
            if self.anonymous_root == Some(blend.as_bytes()) {
                self.known.insert(key, 0);
                return Ok(0);
            }
            views.remaining -= blend.as_bytes().len().max(bytes.len());
            views.children.push(None);
            let id = self.visit_child(key, path, parent, depth, &blend)?;
            self.retain.as_deref_mut().unwrap().children[id - 1] = Some(blend);
            Ok(id)
        } else {
            let blend = Blend::parse(bytes).map_err(invalid)?;
            self.visit_child(key, path, parent, depth, &blend)
        }
    }

    fn visit_child(
        &mut self,
        key: String,
        path: String,
        parent: FileId,
        depth: usize,
        blend: &Blend<'_>,
    ) -> Result<FileId, LinkedError> {
        let file_id = self.files.len();
        self.files
            .push(empty_file(file_id, path.clone(), Some(parent), depth));
        self.known.insert(key, file_id);
        self.active.push(file_id);
        let ids = snapshot_ids(blend, file_id, &mut self.warnings);
        self.files[file_id].ids = ids;
        let links = self.resolve_file_libraries(blend, file_id, &path, depth)?;
        self.files[file_id].libraries = links;
        self.active.pop();
        Ok(file_id)
    }
}

enum ListEnd {
    Complete,
    Cycle,
    Limit,
    Invalid(String),
    Dangling(u64),
}

fn list_first<'a>(owner: Value<'a>, field: &str) -> (Option<Value<'a>>, u64) {
    let Some(list) = owner.field(field) else {
        return (None, 0);
    };
    let pointer = list.ptr("first");
    if pointer == 0 {
        return (None, 0);
    }
    (list.follow("first"), pointer)
}

fn walk_list<'a>(
    first: Option<Value<'a>>,
    max: usize,
    seen: &mut HashSet<u64>,
    expected: &str,
    mut visit: impl FnMut(Value<'a>),
) -> ListEnd {
    let mut next = first;
    while let Some(item) = next.take() {
        if !seen.insert(item.old()) {
            return ListEnd::Cycle;
        }
        if item.ty() != expected {
            return ListEnd::Invalid(item.ty().to_owned());
        }
        if seen.len() > max {
            return ListEnd::Limit;
        }
        visit(item);
        let pointer = item.ptr("next");
        if pointer == 0 {
            next = None;
        } else {
            next = item.get(pointer);
            if next.is_none() {
                return ListEnd::Dangling(pointer);
            }
        }
    }
    ListEnd::Complete
}

fn optional_string(value: Value<'_>, field: &str) -> Option<String> {
    let text = value.string(field);
    if text.is_empty() {
        None
    } else {
        Some(text.to_owned())
    }
}

fn parse_operation(value: Value<'_>) -> OverrideOperation {
    OverrideOperation {
        operation: i16::try_from(value.int("operation")).unwrap_or(0),
        flag: i16::try_from(value.int("flag")).unwrap_or(0),
        tag: i16::try_from(value.int("tag")).unwrap_or(0),
        subitem_reference_name: optional_string(value, "subitem_reference_name"),
        subitem_local_name: optional_string(value, "subitem_local_name"),
        subitem_reference_index: i32::try_from(value.int("subitem_reference_index")).unwrap_or(0),
        subitem_local_index: i32::try_from(value.int("subitem_local_index")).unwrap_or(0),
        subitem_reference_id: IdPointer::new(value.ptr("subitem_reference_id")),
        subitem_local_id: IdPointer::new(value.ptr("subitem_local_id")),
        label: optional_string(value, "label"),
        tooltip: optional_string(value, "tooltip"),
    }
}

fn parse_override(
    owner: Value<'_>,
    file_id: FileId,
    key: &IdKey,
    pointer: u64,
    warnings: &mut Vec<LinkedWarning>,
) -> Option<IdOverride> {
    let value = owner.get(pointer).filter(|v| v.ty() == "IDOverrideLibrary");
    let Some(value) = value else {
        warnings.push(LinkedWarning {
            file: file_id,
            id: Some(key.clone()),
            kind: LinkedWarningKind::InvalidOverridePointer { pointer },
        });
        return None;
    };
    let reference = IdPointer::new(value.ptr("reference"));
    let hierarchy_root = IdPointer::new(value.ptr("hierarchy_root"));
    let flag = i32::try_from(value.int("flag")).unwrap_or(0);
    let mut properties = Vec::new();
    let mut properties_truncated = false;
    let (first, first_pointer) = list_first(value, "properties");
    if first.is_none() && first_pointer != 0 {
        properties_truncated = true;
        warnings.push(LinkedWarning {
            file: file_id,
            id: Some(key.clone()),
            kind: LinkedWarningKind::DanglingListLink {
                pointer: first_pointer,
            },
        });
    }
    // An operation node can belong to one property only. Share the
    // traversal budget across properties so malformed shared tails cannot
    // amplify one list into thousands of copied operation lists.
    let mut seen_operations = HashSet::new();
    let end = walk_list(
        first,
        MAX_OVERRIDE_PROPERTIES,
        &mut HashSet::new(),
        "IDOverrideLibraryProperty",
        |item| {
            let rna_path = item.string("rna_path").to_owned();
            let rna_prop_type = i32::try_from(item.int("rna_prop_type")).unwrap_or(0);
            let tag = i16::try_from(item.int("tag")).unwrap_or(0);
            let mut operations = Vec::new();
            let mut operations_truncated = false;
            let (first_op, first_op_pointer) = list_first(item, "operations");
            if first_op.is_none() && first_op_pointer != 0 {
                operations_truncated = true;
                warnings.push(LinkedWarning {
                    file: file_id,
                    id: Some(key.clone()),
                    kind: LinkedWarningKind::DanglingListLink {
                        pointer: first_op_pointer,
                    },
                });
            }
            let op_end = walk_list(
                first_op,
                MAX_OVERRIDE_OPERATIONS,
                &mut seen_operations,
                "IDOverrideLibraryPropertyOperation",
                |op| {
                    operations.push(parse_operation(op));
                },
            );
            match op_end {
                ListEnd::Complete => {}
                ListEnd::Cycle => {
                    operations_truncated = true;
                    warnings.push(LinkedWarning {
                        file: file_id,
                        id: Some(key.clone()),
                        kind: LinkedWarningKind::CyclicList {
                            list: "override operations",
                        },
                    });
                }
                ListEnd::Limit => {
                    operations_truncated = true;
                    warnings.push(LinkedWarning {
                        file: file_id,
                        id: Some(key.clone()),
                        kind: LinkedWarningKind::TruncatedList {
                            list: "override operations",
                            limit: MAX_OVERRIDE_OPERATIONS,
                        },
                    });
                }
                ListEnd::Invalid(found) => {
                    operations_truncated = true;
                    warnings.push(LinkedWarning {
                        file: file_id,
                        id: Some(key.clone()),
                        kind: LinkedWarningKind::InvalidListEntry {
                            expected: "IDOverrideLibraryPropertyOperation",
                            found,
                        },
                    });
                }
                ListEnd::Dangling(pointer) => {
                    operations_truncated = true;
                    warnings.push(LinkedWarning {
                        file: file_id,
                        id: Some(key.clone()),
                        kind: LinkedWarningKind::DanglingListLink { pointer },
                    });
                }
            }
            properties.push(OverrideProperty {
                rna_path,
                rna_prop_type,
                tag,
                operations,
                operations_truncated,
            });
        },
    );
    match end {
        ListEnd::Complete => {}
        ListEnd::Cycle => {
            properties_truncated = true;
            warnings.push(LinkedWarning {
                file: file_id,
                id: Some(key.clone()),
                kind: LinkedWarningKind::CyclicList {
                    list: "override properties",
                },
            });
        }
        ListEnd::Limit => {
            properties_truncated = true;
            warnings.push(LinkedWarning {
                file: file_id,
                id: Some(key.clone()),
                kind: LinkedWarningKind::TruncatedList {
                    list: "override properties",
                    limit: MAX_OVERRIDE_PROPERTIES,
                },
            });
        }
        ListEnd::Invalid(found) => {
            properties_truncated = true;
            warnings.push(LinkedWarning {
                file: file_id,
                id: Some(key.clone()),
                kind: LinkedWarningKind::InvalidListEntry {
                    expected: "IDOverrideLibraryProperty",
                    found,
                },
            });
        }
        ListEnd::Dangling(pointer) => {
            properties_truncated = true;
            warnings.push(LinkedWarning {
                file: file_id,
                id: Some(key.clone()),
                kind: LinkedWarningKind::DanglingListLink { pointer },
            });
        }
    }
    Some(IdOverride {
        reference,
        hierarchy_root,
        flag,
        properties,
        properties_truncated,
    })
}

fn snapshot_ids(
    blend: &Blend<'_>,
    file_id: FileId,
    warnings: &mut Vec<LinkedWarning>,
) -> Vec<LinkedIdInfo> {
    let mut ids = Vec::new();
    let mut seen_records = HashSet::new();
    for block in blend.blocks() {
        if block.code == *b"DATA" {
            continue;
        }
        let Some(value) = Value::new(blend, block, 0) else {
            continue;
        };
        let id = if value.ty() == "ID" {
            value
        } else {
            let Some(id) = value.field("id") else {
                continue;
            };
            if id.ty() != "ID" {
                continue;
            }
            id
        };
        let full_name = id.string("name");
        let Some(code) = full_name.get(..2) else {
            warnings.push(LinkedWarning {
                file: file_id,
                id: None,
                kind: LinkedWarningKind::InvalidIdName {
                    name: full_name.to_owned(),
                },
            });
            continue;
        };
        let Some(name) = full_name.get(2..) else {
            continue;
        };
        if name.is_empty() {
            warnings.push(LinkedWarning {
                file: file_id,
                id: None,
                kind: LinkedWarningKind::InvalidIdName {
                    name: full_name.to_owned(),
                },
            });
            continue;
        }
        let key = IdKey::new(code, name);
        let library = id.ptr("lib");
        let local = library == 0;
        if !seen_records.insert((key.clone(), local, if local { 0 } else { library })) {
            warnings.push(LinkedWarning {
                file: file_id,
                id: Some(key.clone()),
                kind: LinkedWarningKind::DuplicateId { key },
            });
            continue;
        }
        if ids.len() >= MAX_IDS_PER_FILE {
            warnings.push(LinkedWarning {
                file: file_id,
                id: None,
                kind: LinkedWarningKind::TooManyIds {
                    limit: MAX_IDS_PER_FILE,
                },
            });
            break;
        }
        let override_pointer = id.ptr("override_library");
        let override_library = if override_pointer != 0 {
            parse_override(id, file_id, &key, override_pointer, warnings)
        } else {
            None
        };
        ids.push(LinkedIdInfo {
            old: block.old,
            key,
            local,
            library,
            resolution: if local {
                IdResolution::Local
            } else {
                IdResolution::Unresolved(UnresolvedReason::BadLibrary)
            },
            original: None,
            orig_id: IdPointer::new(id.ptr("orig_id")),
            override_library,
        });
    }
    ids
}

/// Normalize path separators and `.`/`..` segments without touching the
/// filesystem. Leading `//` is preserved as a Blender relative-path prefix.
pub fn normalize_library_path(path: &str) -> String {
    if path.is_empty() {
        return String::new();
    }
    let bytes = path.as_bytes();
    let windows = bytes.len() >= 2
        && ((bytes[0] == b'\\' && bytes[1] == b'\\')
            || (bytes[0].is_ascii_alphabetic() && bytes[1] == b':'));
    let converted;
    let mut rest: &str = if windows {
        converted = path.replace('\\', "/");
        &converted
    } else {
        path
    };
    let mut prefix = String::new();
    let rest_bytes = rest.as_bytes();
    if windows && rest_bytes.len() >= 2 {
        if rest_bytes[0] == b'/' && rest_bytes[1] == b'/' {
            prefix.push_str("//");
            rest = &rest[2..];
        } else if rest_bytes[0].is_ascii_alphabetic() && rest_bytes[1] == b':' {
            prefix.push_str(&rest[..2]);
            prefix.push('/');
            rest = &rest[2..];
            rest = rest.strip_prefix('/').unwrap_or(rest);
        }
    }
    if prefix.is_empty() {
        if let Some(tail) = rest.strip_prefix("//") {
            prefix.push_str("//");
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix('/') {
            prefix.push('/');
            rest = tail;
        }
    }
    let mut stack: Vec<&str> = Vec::new();
    for segment in rest.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            match stack.last() {
                Some(last) if *last != ".." => {
                    stack.pop();
                }
                _ => {
                    if prefix.is_empty() || prefix == "//" {
                        stack.push("..");
                    }
                }
            }
        } else {
            stack.push(segment);
        }
    }
    let joined = stack.join("/");
    if prefix.is_empty() {
        joined
    } else if joined.is_empty() {
        prefix
    } else if prefix.ends_with('/') {
        format!("{prefix}{joined}")
    } else {
        format!("{prefix}/{joined}")
    }
}

fn parent_dir(path: &str) -> &str {
    let Some(index) = path.rfind(['/', '\\']) else {
        return "";
    };
    if index == 0 {
        return &path[..1];
    }
    if index == 1 && path.starts_with("//") {
        return &path[..2];
    }
    let bytes = path.as_bytes();
    if index == 2
        && bytes.first().is_some_and(|byte| byte.is_ascii_alphabetic())
        && bytes.get(1) == Some(&b':')
    {
        return &path[..=index];
    }
    &path[..index]
}

fn join_path(dir: &str, rest: &str) -> String {
    if dir.is_empty() {
        rest.to_owned()
    } else if dir.ends_with('/') || dir.ends_with('\\') {
        format!("{dir}{rest}")
    } else {
        format!("{dir}/{rest}")
    }
}

fn is_absolute_path(path: &str) -> bool {
    if path.starts_with('/') || path.starts_with('\\') {
        return true;
    }
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Lexically resolve a library path against the declaring blend file path.
///
/// Blender's `//` prefix is relative to the declaring file's directory. Plain
/// relative paths are treated the same way; absolute paths are normalized in
/// place. When `declaring_path` is `None`, `//` paths keep their `//` prefix.
pub fn resolve_library_path(declaring_path: Option<&str>, library_path: &str) -> String {
    if library_path.is_empty() {
        return String::new();
    }
    if let Some(rest) = library_path.strip_prefix("//") {
        if let Some(base) = declaring_path.filter(|path| !path.is_empty()) {
            let joined = join_path(parent_dir(base), rest);
            return normalize_library_path(&joined);
        }
        let normalized = normalize_library_path(rest);
        return if normalized.is_empty() {
            "//".to_owned()
        } else {
            format!("//{normalized}")
        };
    }
    if is_absolute_path(library_path) {
        return normalize_library_path(library_path);
    }
    if let Some(base) = declaring_path.filter(|path| !path.is_empty()) {
        let joined = join_path(parent_dir(base), library_path);
        return normalize_library_path(&joined);
    }
    normalize_library_path(library_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Block, Dna, Header};
    use std::rc::Rc;

    fn field_range(dna: &Dna, sdna: usize, path: &str) -> (usize, usize) {
        let mut index = sdna;
        let mut offset = 0usize;
        let mut parts = path.split('.').peekable();
        while let Some(key) = parts.next() {
            let field = dna
                .field(index, key)
                .unwrap_or_else(|| panic!("missing field {path}"));
            offset += field.offset;
            if parts.peek().is_some() {
                index = dna
                    .find(dna.type_name(field.ty))
                    .unwrap_or_else(|| panic!("missing nested type for {path}"));
            } else {
                return (offset, field.size);
            }
        }
        unreachable!()
    }

    struct Rec {
        dna: Rc<Dna>,
        sdna: usize,
        bytes: Vec<u8>,
    }

    impl Rec {
        fn new(dna: Rc<Dna>, ty: &str) -> Self {
            let sdna = dna.find(ty).unwrap_or_else(|| panic!("missing type {ty}"));
            let size = dna.structure(sdna).unwrap().size;
            Self {
                dna,
                sdna,
                bytes: vec![0; size],
            }
        }

        fn set_ptr(&mut self, path: &str, value: u64) {
            let (offset, size) = field_range(&self.dna, self.sdna, path);
            assert_eq!(size, 8, "pointer field {path}");
            self.bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }

        fn set_int(&mut self, path: &str, value: i64) {
            let (offset, size) = field_range(&self.dna, self.sdna, path);
            let bytes = value.to_le_bytes();
            self.bytes[offset..offset + size].copy_from_slice(&bytes[..size]);
        }

        fn set_text(&mut self, path: &str, value: &str) {
            let (offset, size) = field_range(&self.dna, self.sdna, path);
            assert!(value.len() < size, "text too long for {path}");
            self.bytes[offset..offset + size].fill(0);
            self.bytes[offset..offset + value.len()].copy_from_slice(value.as_bytes());
        }
    }

    struct Builder {
        header: Header,
        dna: Rc<Dna>,
        blocks: Vec<(Block, Vec<u8>)>,
        next: u64,
    }

    impl Builder {
        fn new() -> Self {
            let header = Header::parse(b"BLENDER17-01v0503").unwrap();
            let bytes = crate::compression::decode(include_bytes!("dna.bin.gz"), 1 << 20).unwrap();
            let dna = Rc::new(Dna::parse(&bytes, header).unwrap());
            Self {
                header,
                dna,
                blocks: Vec::new(),
                next: 0x1000,
            }
        }

        fn alloc(&mut self) -> u64 {
            self.next += 16;
            self.next
        }

        fn rec(&self, ty: &str) -> Rec {
            Rec::new(self.dna.clone(), ty)
        }

        fn push_block(&mut self, code: &str, old: u64, sdna: usize, count: usize, bytes: Vec<u8>) {
            let mut key = [0u8; 4];
            key[..code.len()].copy_from_slice(code.as_bytes());
            self.blocks.push((
                Block {
                    code: key,
                    old,
                    sdna,
                    count,
                    len: bytes.len(),
                    start: 0,
                },
                bytes,
            ));
        }

        fn emit(&mut self, code: &str, old: u64, record: Rec) {
            self.push_block(code, old, record.sdna, 1, record.bytes);
        }

        fn data(&mut self, old: u64, record: Rec) {
            self.push_block("DATA", old, record.sdna, 1, record.bytes);
        }

        fn raw_at(&mut self, old: u64, bytes: Vec<u8>) {
            self.push_block("DATA", old, 0, 1, bytes);
        }

        fn raw(&mut self, bytes: Vec<u8>) -> u64 {
            let old = self.alloc();
            self.raw_at(old, bytes);
            old
        }

        fn string(&mut self, value: &str) -> u64 {
            let mut bytes = value.as_bytes().to_vec();
            bytes.push(0);
            self.raw(bytes)
        }

        fn id(&mut self, old: u64, full_name: &str, library: u64, override_ptr: u64) {
            let mut record = self.rec("ID");
            record.set_text("name", full_name);
            record.set_ptr("lib", library);
            if override_ptr != 0 {
                record.set_ptr("override_library", override_ptr);
            }
            self.emit("ID", old, record);
        }

        fn library(&mut self, old: u64, name: &str, path: &str, flag: u16) {
            let mut record = self.rec("Library");
            record.set_text("id.name", &format!("LI{name}"));
            record.set_text("name", path);
            record.set_int("flag", flag as i64);
            self.emit("LI", old, record);
        }

        fn library_packed(
            &mut self,
            old: u64,
            name: &str,
            path: &str,
            payload: &[u8],
            declared_size: i64,
        ) {
            let packed_old = self.alloc();
            let data_old = self.alloc();
            let mut record = self.rec("Library");
            record.set_text("id.name", &format!("LI{name}"));
            record.set_text("name", path);
            record.set_ptr("packedfile", packed_old);
            self.emit("LI", old, record);
            let mut packed = self.rec("PackedFile");
            packed.set_int("size", declared_size);
            packed.set_int("seek", 0);
            packed.set_ptr("data", data_old);
            self.data(packed_old, packed);
            self.raw_at(data_old, payload.to_vec());
        }

        fn override_data(
            &mut self,
            override_old: u64,
            reference: u64,
            hierarchy_root: u64,
            flag: i32,
            props: &[PropSpec],
        ) -> (Vec<u64>, Vec<Vec<u64>>) {
            let prop_olds: Vec<u64> = props.iter().map(|_| self.alloc()).collect();
            let mut all_op_olds = Vec::new();
            for (pi, prop) in props.iter().enumerate() {
                let op_olds: Vec<u64> = prop.operations.iter().map(|_| self.alloc()).collect();
                for (oi, op) in prop.operations.iter().enumerate() {
                    let mut record = self.rec("IDOverrideLibraryPropertyOperation");
                    record.set_ptr("next", op_olds.get(oi + 1).copied().unwrap_or(0));
                    record.set_ptr("prev", if oi == 0 { 0 } else { op_olds[oi - 1] });
                    record.set_int("operation", op.operation as i64);
                    record.set_int("flag", op.flag as i64);
                    record.set_int("tag", op.tag as i64);
                    if let Some(name) = op.reference_name {
                        let ptr = self.string(name);
                        record.set_ptr("subitem_reference_name", ptr);
                    }
                    if let Some(name) = op.local_name {
                        let ptr = self.string(name);
                        record.set_ptr("subitem_local_name", ptr);
                    }
                    record.set_int("subitem_reference_index", op.reference_index as i64);
                    record.set_int("subitem_local_index", op.local_index as i64);
                    record.set_ptr("subitem_reference_id", op.reference_id);
                    record.set_ptr("subitem_local_id", op.local_id);
                    if let Some(label) = op.label {
                        let ptr = self.string(label);
                        record.set_ptr("label", ptr);
                    }
                    if let Some(tooltip) = op.tooltip {
                        let ptr = self.string(tooltip);
                        record.set_ptr("tooltip", ptr);
                    }
                    self.data(op_olds[oi], record);
                }
                let mut record = self.rec("IDOverrideLibraryProperty");
                record.set_ptr("next", prop_olds.get(pi + 1).copied().unwrap_or(0));
                record.set_ptr("prev", if pi == 0 { 0 } else { prop_olds[pi - 1] });
                let path = self.string(prop.path);
                record.set_ptr("rna_path", path);
                record.set_int("rna_prop_type", prop.rna_prop_type as i64);
                record.set_int("tag", prop.tag as i64);
                record.set_ptr("operations.first", op_olds.first().copied().unwrap_or(0));
                record.set_ptr("operations.last", op_olds.last().copied().unwrap_or(0));
                self.data(prop_olds[pi], record);
                all_op_olds.push(op_olds);
            }
            let mut record = self.rec("IDOverrideLibrary");
            record.set_ptr("reference", reference);
            record.set_ptr("hierarchy_root", hierarchy_root);
            record.set_ptr("properties.first", prop_olds.first().copied().unwrap_or(0));
            record.set_ptr("properties.last", prop_olds.last().copied().unwrap_or(0));
            record.set_int("flag", flag as i64);
            self.data(override_old, record);
            (prop_olds, all_op_olds)
        }

        fn patch_ptr(&mut self, old: u64, path: &str, value: u64) {
            let (index, sdna) = self
                .blocks
                .iter()
                .enumerate()
                .find_map(|(index, (block, _))| {
                    (block.old == old && block.code == *b"DATA").then_some((index, block.sdna))
                })
                .unwrap_or_else(|| panic!("missing DATA block {old}"));
            let (offset, size) = field_range(&self.dna, sdna, path);
            assert_eq!(size, 8);
            self.blocks[index].1[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }

        fn finish(mut self) -> Vec<u8> {
            let dna = self.dna.encode().unwrap();
            let old = self.alloc();
            self.push_block("DNA1", old, 0, 1, dna);
            self.push_block("ENDB", 0, 0, 0, Vec::new());
            let mut out = self.header.encode().unwrap();
            for (block, bytes) in self.blocks {
                out.extend(block.encode(self.header).unwrap());
                out.extend(bytes);
            }
            out
        }
    }

    #[derive(Default, Clone)]
    struct OpSpec {
        operation: i16,
        flag: i16,
        tag: i16,
        reference_name: Option<&'static str>,
        local_name: Option<&'static str>,
        reference_index: i32,
        local_index: i32,
        reference_id: u64,
        local_id: u64,
        label: Option<&'static str>,
        tooltip: Option<&'static str>,
    }

    #[derive(Default, Clone)]
    struct PropSpec {
        path: &'static str,
        rna_prop_type: i32,
        tag: i16,
        operations: Vec<OpSpec>,
    }

    #[test]
    fn paths_resolve_lexically() {
        assert_eq!(
            resolve_library_path(Some("/work/root.blend"), "//lib/rig.blend"),
            "/work/lib/rig.blend"
        );
        assert_eq!(
            resolve_library_path(Some("/work/root.blend"), "//lib/../rig.blend"),
            "/work/rig.blend"
        );
        assert_eq!(
            resolve_library_path(Some("/work/root.blend"), "sub/./a.blend"),
            "/work/sub/a.blend"
        );
        assert_eq!(
            resolve_library_path(None, "//lib/../rig.blend"),
            "//rig.blend"
        );
        assert_eq!(
            resolve_library_path(Some("/work/root.blend"), "/other/../x.blend"),
            "/x.blend"
        );
        assert_eq!(
            resolve_library_path(Some("C:\\work\\root.blend"), "..\\lib\\rig.blend"),
            "C:/lib/rig.blend"
        );
        assert_eq!(
            resolve_library_path(Some("C:\\work\\root.blend"), "C:\\other\\..\\rig.blend"),
            "C:/rig.blend"
        );
        assert_eq!(
            normalize_library_path("\\\\server\\share\\x.blend"),
            "//server/share/x.blend"
        );
        assert_eq!(normalize_library_path("/a/../../b"), "/b");
        assert_eq!(normalize_library_path("//../b"), "//../b");
        assert_eq!(normalize_library_path("a/../../b"), "../b");
        assert_eq!(normalize_library_path(""), "");
        assert_eq!(resolve_library_path(None, ""), "");
    }

    #[test]
    fn resolves_nested_libraries_and_local_overrides() {
        let mut c_builder = Builder::new();
        let c_ob = c_builder.alloc();
        c_builder.id(c_ob, "OBCharacter", 0, 0);
        let c_ar = c_builder.alloc();
        c_builder.id(c_ar, "ARRig", 0, 0);
        let c_bytes = c_builder.finish();

        let mut b_builder = Builder::new();
        let b_lib_c = b_builder.alloc();
        b_builder.library(b_lib_c, "LibC", "//c.blend", 0);
        let b_ob = b_builder.alloc();
        b_builder.id(b_ob, "OBCharacter", b_lib_c, 0);
        let b_ar = b_builder.alloc();
        b_builder.id(b_ar, "ARRig", b_lib_c, 0);
        let b_bytes = b_builder.finish();

        let mut root_builder = Builder::new();
        let root_lib_b = root_builder.alloc();
        root_builder.library(root_lib_b, "LibB", "//libs/b.blend", 0);
        let root_linked_ob = root_builder.alloc();
        root_builder.id(root_linked_ob, "OBCharacter", root_lib_b, 0);
        let root_linked_ar = root_builder.alloc();
        root_builder.id(root_linked_ar, "ARRig", root_lib_b, 0);
        let root_local_ar = root_builder.alloc();
        let override_old = root_builder.alloc();
        root_builder.id(root_local_ar, "ARRig", 0, override_old);
        let props = vec![PropSpec {
            path: "pose.bones[\"Hip\"].rotation_quaternion",
            rna_prop_type: 5,
            tag: 2,
            operations: vec![
                OpSpec {
                    operation: OverrideOperation::REPLACE,
                    flag: 3,
                    tag: 4,
                    reference_name: Some("Hip"),
                    local_name: Some("Hip"),
                    reference_index: 7,
                    local_index: -1,
                    reference_id: root_linked_ob,
                    local_id: root_local_ar,
                    label: Some("Rotate"),
                    tooltip: Some("Hip rotation"),
                },
                OpSpec {
                    operation: OverrideOperation::REMOVE,
                    ..Default::default()
                },
            ],
        }];
        let (prop_olds, op_olds) =
            root_builder.override_data(override_old, root_linked_ob, root_local_ar, 9, &props);
        assert_eq!(prop_olds.len(), 1);
        assert_eq!(op_olds[0].len(), 2);
        let root_bytes = root_builder.finish();

        let root = Blend::parse(&root_bytes).unwrap();
        let entries = HashMap::from([
            ("/project/libs/b.blend".to_owned(), b_bytes),
            ("/project/libs/c.blend".to_owned(), c_bytes),
        ]);
        let mut requests = Vec::new();
        let mut provider = |request: &LibraryRequest<'_>| -> ProviderResult {
            requests.push((
                request.from_file,
                request.library_old,
                request.raw_path.to_owned(),
                request.declaring_path.map(str::to_owned),
                request.resolved_path.clone(),
                request.depth,
                request.flag,
            ));
            Ok(entries.get(&request.resolved_path).cloned())
        };
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/project/root.blend"),
            &mut provider,
        )
        .unwrap();
        assert!(graph.warnings.is_empty(), "{:?}", graph.warnings);
        assert_eq!(graph.files.len(), 3);
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].0, 0);
        assert_eq!(requests[0].1, root_lib_b);
        assert_eq!(requests[0].2, "//libs/b.blend");
        assert_eq!(requests[0].3.as_deref(), Some("/project/root.blend"));
        assert_eq!(requests[0].4, "/project/libs/b.blend");
        assert_eq!(requests[0].5, 1);
        assert_eq!(requests[1].0, 1);
        assert_eq!(requests[1].2, "//c.blend");
        assert_eq!(requests[1].3.as_deref(), Some("/project/libs/b.blend"));
        assert_eq!(requests[1].4, "/project/libs/c.blend");
        assert_eq!(requests[1].5, 2);

        let b_file = graph.root().libraries[0].target().unwrap();
        assert_eq!(b_file, 1);
        assert_eq!(graph.file(b_file).unwrap().path, "/project/libs/b.blend");
        assert_eq!(graph.file(b_file).unwrap().parent, Some(0));
        assert_eq!(graph.file(b_file).unwrap().depth, 1);
        let c_file = graph.file(b_file).unwrap().libraries[0].target().unwrap();
        assert_eq!(c_file, 2);
        assert_eq!(graph.file(c_file).unwrap().path, "/project/libs/c.blend");
        assert_eq!(graph.file(c_file).unwrap().parent, Some(1));
        assert_eq!(graph.file(c_file).unwrap().depth, 2);

        let linked_ob = graph.id(0, root_linked_ob).unwrap();
        assert!(!linked_ob.local);
        assert_eq!(linked_ob.library, root_lib_b);
        assert_eq!(linked_ob.resolution, IdResolution::Resolved);
        assert_eq!(
            linked_ob.original,
            Some(IdLocation {
                file: c_file,
                old: c_ob,
                key: IdKey::new("OB", "Character"),
            })
        );
        assert_eq!(
            graph
                .id_at(linked_ob.original.as_ref().unwrap())
                .unwrap()
                .old,
            c_ob
        );

        let local_ar = graph.id(0, root_local_ar).unwrap();
        assert!(local_ar.local);
        assert!(local_ar.is_local_override());
        assert_eq!(local_ar.resolution, IdResolution::Local);
        assert_eq!(local_ar.original.as_ref().unwrap().old, root_local_ar);
        let over = local_ar.override_library.as_ref().unwrap();
        assert_eq!(over.flag, 9);
        assert!(!over.properties_truncated);
        assert_eq!(over.reference.pointer, root_linked_ob);
        assert_eq!(over.reference.id.as_ref().unwrap().old, root_linked_ob);
        assert_eq!(over.reference.original.as_ref().unwrap().file, c_file);
        assert_eq!(over.reference.original.as_ref().unwrap().old, c_ob);
        assert_eq!(over.hierarchy_root.id.as_ref().unwrap().old, root_local_ar);
        assert_eq!(over.properties.len(), 1);
        let prop = &over.properties[0];
        assert_eq!(prop.rna_path, "pose.bones[\"Hip\"].rotation_quaternion");
        assert_eq!(prop.rna_prop_type, 5);
        assert_eq!(prop.tag, 2);
        assert!(!prop.operations_truncated);
        assert_eq!(prop.operations.len(), 2);
        let op = &prop.operations[0];
        assert_eq!(op.operation, OverrideOperation::REPLACE);
        assert_eq!(op.flag, 3);
        assert_eq!(op.tag, 4);
        assert_eq!(op.subitem_reference_name.as_deref(), Some("Hip"));
        assert_eq!(op.subitem_local_name.as_deref(), Some("Hip"));
        assert_eq!(op.subitem_reference_index, 7);
        assert_eq!(op.subitem_local_index, -1);
        assert_eq!(op.subitem_reference_id.pointer, root_linked_ob);
        assert_eq!(
            op.subitem_reference_id.original.as_ref().unwrap().file,
            c_file
        );
        assert_eq!(
            op.subitem_local_id.original.as_ref().unwrap().old,
            root_local_ar
        );
        assert_eq!(op.label.as_deref(), Some("Rotate"));
        assert_eq!(op.tooltip.as_deref(), Some("Hip rotation"));
        assert!(prop.operations[1].is_remove());
        assert!(!prop.operations[1].is_insert());

        // Root holds both a linked placeholder and a same-named local override.
        let ar_key = IdKey::new("AR", "Rig");
        assert!(graph.find_id(0, &ar_key).unwrap().local);
        assert_eq!(graph.ids_for_key(0, &ar_key).count(), 2);
        assert_eq!(
            graph
                .find_id_by_name(c_file, "AR", "Rig")
                .unwrap()
                .resolution,
            IdResolution::Local
        );
        assert_eq!(graph.local_overrides(0).count(), 1);
    }

    type CycleFiles = (Vec<u8>, Vec<u8>, Vec<u8>, u64, u64, u64, u64, u64);
    fn cycle_files() -> CycleFiles {
        let mut c_builder = Builder::new();
        let c_lib_b = c_builder.alloc();
        c_builder.library(c_lib_b, "LibB", "//b.blend", 0);
        let c_thing = c_builder.alloc();
        c_builder.id(c_thing, "OBThing", 0, 0);
        let c_loop = c_builder.alloc();
        c_builder.id(c_loop, "OBLoop", c_lib_b, 0);
        let c_bytes = c_builder.finish();

        let mut b_builder = Builder::new();
        let b_lib_root = b_builder.alloc();
        b_builder.library(b_lib_root, "LibRoot", "//../root.blend", 0);
        let b_lib_c = b_builder.alloc();
        b_builder.library(b_lib_c, "LibC", "//c.blend", 0);
        let b_root_thing = b_builder.alloc();
        b_builder.id(b_root_thing, "OBRootThing", b_lib_root, 0);
        let b_thing = b_builder.alloc();
        b_builder.id(b_thing, "OBThing", b_lib_c, 0);
        let b_loop = b_builder.alloc();
        b_builder.id(b_loop, "OBLoop", b_lib_c, 0);
        let b_bytes = b_builder.finish();

        let mut root_builder = Builder::new();
        let root_lib_b = root_builder.alloc();
        root_builder.library(root_lib_b, "LibB", "//lib/b.blend", 0);
        let root_lib_c_alias = root_builder.alloc();
        root_builder.library(root_lib_c_alias, "LibCAlias", "//lib/c.blend", 0);
        let root_local = root_builder.alloc();
        root_builder.id(root_local, "OBRootThing", 0, 0);
        let root_thing = root_builder.alloc();
        root_builder.id(root_thing, "OBThing", root_lib_b, 0);
        let root_loop = root_builder.alloc();
        root_builder.id(root_loop, "OBLoop", root_lib_b, 0);
        let root_bytes = root_builder.finish();
        (
            root_bytes, b_bytes, c_bytes, root_lib_b, b_lib_root, b_lib_c, root_local, c_thing,
        )
    }

    #[test]
    fn handles_library_cycles_and_id_cycles() {
        let (root_bytes, b_bytes, c_bytes, root_lib_b, b_lib_root, _b_lib_c, root_local, c_thing) =
            cycle_files();
        let root = Blend::parse(&root_bytes).unwrap();
        let entries = HashMap::from([
            ("/proj/lib/b.blend".to_owned(), b_bytes),
            ("/proj/lib/c.blend".to_owned(), c_bytes),
        ]);
        let mut calls = 0usize;
        let mut provider = |request: &LibraryRequest<'_>| -> ProviderResult {
            calls += 1;
            Ok(entries.get(&request.resolved_path).cloned())
        };
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/proj/root.blend"),
            &mut provider,
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(graph.files.len(), 3);
        assert_eq!(graph.root().libraries[0].old, root_lib_b);
        assert_eq!(graph.root().libraries[0].status, LibraryStatus::Loaded(1));
        assert_eq!(graph.root().libraries[1].status, LibraryStatus::Loaded(2));

        let b_file = 1;
        let c_file = 2;
        assert_eq!(graph.file(b_file).unwrap().libraries[0].old, b_lib_root);
        assert_eq!(
            graph.file(b_file).unwrap().libraries[0].status,
            LibraryStatus::Cycle(0)
        );
        assert_eq!(
            graph.file(b_file).unwrap().libraries[1].status,
            LibraryStatus::Loaded(c_file)
        );
        assert_eq!(
            graph.file(c_file).unwrap().libraries[0].status,
            LibraryStatus::Cycle(b_file)
        );
        assert_eq!(
            graph
                .warnings
                .iter()
                .filter(|warning| matches!(warning.kind, LinkedWarningKind::Cycle { .. }))
                .count(),
            2
        );

        // Resolution continues through a cyclic library edge to the ancestor's
        // local ID, and across nested links to the defining file.
        let root_thing = graph.find_id_by_name(0, "OB", "Thing").unwrap();
        assert_eq!(root_thing.resolution, IdResolution::Resolved);
        assert_eq!(root_thing.original.as_ref().unwrap().file, c_file);
        assert_eq!(root_thing.original.as_ref().unwrap().old, c_thing);
        let root_thing_ref = graph.find_id_by_name(b_file, "OB", "RootThing").unwrap();
        assert_eq!(root_thing_ref.resolution, IdResolution::Resolved);
        assert_eq!(root_thing_ref.original.as_ref().unwrap().file, 0);
        assert_eq!(root_thing_ref.original.as_ref().unwrap().old, root_local);

        // A chain of linked placeholders with no local definition is detected.
        let loop_id = graph.find_id_by_name(0, "OB", "Loop").unwrap();
        assert_eq!(
            loop_id.resolution,
            IdResolution::Unresolved(UnresolvedReason::Cycle)
        );
        assert!(loop_id.original.is_none());
        assert!(graph.warnings.iter().any(|warning| matches!(
            &warning.kind,
            LinkedWarningKind::UnresolvedId {
                reason: UnresolvedReason::Cycle,
                ..
            }
        )));
    }

    fn chain_root() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut b_builder = Builder::new();
        let b_ob = b_builder.alloc();
        b_builder.id(b_ob, "OBThing", 0, 0);
        let b_bytes = b_builder.finish();

        let mut a_builder = Builder::new();
        let a_lib_b = a_builder.alloc();
        a_builder.library(a_lib_b, "LibB", "//b.blend", 0);
        let a_ob = a_builder.alloc();
        a_builder.id(a_ob, "OBThing", a_lib_b, 0);
        let a_bytes = a_builder.finish();

        let mut root_builder = Builder::new();
        let root_lib_a = root_builder.alloc();
        root_builder.library(root_lib_a, "LibA", "//a.blend", 0);
        let root_ob = root_builder.alloc();
        root_builder.id(root_ob, "OBThing", root_lib_a, 0);
        let root_bytes = root_builder.finish();
        (root_bytes, a_bytes, b_bytes)
    }

    #[test]
    fn enforces_depth_and_file_limits() {
        let (root_bytes, a_bytes, b_bytes) = chain_root();
        let root = Blend::parse(&root_bytes).unwrap();
        let entries = HashMap::from([
            ("/p/a.blend".to_owned(), a_bytes.clone()),
            ("/p/b.blend".to_owned(), b_bytes.clone()),
        ]);
        let mut calls = 0usize;
        let mut provider = |request: &LibraryRequest<'_>| -> ProviderResult {
            calls += 1;
            Ok(entries.get(&request.resolved_path).cloned())
        };
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions {
                root_path: Some("/p/root.blend".to_owned()),
                max_depth: 1,
                max_files: 16,
            },
            &mut provider,
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(graph.files.len(), 2);
        assert_eq!(
            graph.files[1].libraries[0].status,
            LibraryStatus::DepthLimited
        );
        assert!(
            graph.warnings.iter().any(|warning| matches!(
                warning.kind,
                LinkedWarningKind::DepthLimit { limit: 1, .. }
            ))
        );
        assert_eq!(
            graph.find_id_by_name(0, "OB", "Thing").unwrap().resolution,
            IdResolution::Unresolved(UnresolvedReason::LimitedLibrary)
        );

        // Zero depth disables all linked files; file limit of one allows root only.
        let mut root_only = HashMap::new();
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions {
                root_path: Some("/p/root.blend".to_owned()),
                max_depth: 0,
                max_files: 0,
            },
            &mut root_only,
        )
        .unwrap();
        assert_eq!(graph.files.len(), 1);
        assert_eq!(
            graph.files[0].libraries[0].status,
            LibraryStatus::DepthLimited
        );

        // HashMap provider + file count limit (root plus one library).
        let mut libs = HashMap::from([("/p/a.blend".to_owned(), a_bytes)]);
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions {
                root_path: Some("/p/root.blend".to_owned()),
                max_depth: 8,
                max_files: 2,
            },
            &mut libs,
        )
        .unwrap();
        assert_eq!(graph.files.len(), 2);
        assert_eq!(graph.files[1].libraries[0].status, LibraryStatus::FileLimit);
        assert!(
            graph.warnings.iter().any(|warning| matches!(
                warning.kind,
                LinkedWarningKind::FileLimit { limit: 2, .. }
            ))
        );
    }

    fn single_library_root(
        raw_path: &str,
        flag: u16,
        packed: Option<(&[u8], i64)>,
        include_id: bool,
    ) -> (Vec<u8>, u64) {
        let mut b = Builder::new();
        let lib = b.alloc();
        if let Some((payload, size)) = packed {
            b.library_packed(lib, "Lib", raw_path, payload, size);
        } else {
            b.library(lib, "Lib", raw_path, flag);
        }
        if include_id {
            let id = b.alloc();
            b.id(id, "OBThing", lib, 0);
        }
        (b.finish(), lib)
    }

    #[test]
    fn missing_provider_error_virtual_and_packed_libraries() {
        // Missing library is non-fatal, reported once, and cached by path.
        let (root_bytes, _) = single_library_root("//missing.blend", 0, None, true);
        let mut b = Builder::new();
        let lib1 = b.alloc();
        b.library(lib1, "Lib", "//missing.blend", 0);
        let lib2 = b.alloc();
        b.library(lib2, "Lib2", "//missing.blend", 0);
        let id = b.alloc();
        b.id(id, "OBThing", lib1, 0);
        let dup_root_bytes = b.finish();
        let root = Blend::parse(&dup_root_bytes).unwrap();
        let mut calls = 0usize;
        let mut provider = |_request: &LibraryRequest<'_>| -> ProviderResult {
            calls += 1;
            Ok(None)
        };
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/p/root.blend"),
            &mut provider,
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(graph.files.len(), 1);
        assert_eq!(graph.files[0].libraries[0].status, LibraryStatus::Missing);
        assert_eq!(graph.files[0].libraries[1].status, LibraryStatus::Missing);
        let thing = graph.find_id_by_name(0, "OB", "Thing").unwrap();
        assert_eq!(
            thing.resolution,
            IdResolution::Unresolved(UnresolvedReason::MissingLibrary)
        );
        assert_eq!(
            graph
                .warnings
                .iter()
                .filter(|warning| matches!(warning.kind, LinkedWarningKind::MissingLibrary { .. }))
                .count(),
            1
        );

        // Provider hard error is fatal.
        let root = Blend::parse(&root_bytes).unwrap();
        let mut failing =
            |_request: &LibraryRequest<'_>| -> ProviderResult { Err("boom".to_owned()) };
        let error = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/p/root.blend"),
            &mut failing,
        )
        .unwrap_err();
        match error {
            LinkedError::Provider { path, message } => {
                assert_eq!(path, "/p/missing.blend");
                assert_eq!(message, "boom");
            }
            other => panic!("unexpected error: {other:?}"),
        }

        // Malformed linked blend bytes are fatal and name the resolved path.
        let mut malformed =
            |_request: &LibraryRequest<'_>| -> ProviderResult { Ok(Some(vec![1, 2, 3])) };
        let error = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/p/root.blend"),
            &mut malformed,
        )
        .unwrap_err();
        match error {
            LinkedError::Blend { path, .. } => assert_eq!(path, "/p/missing.blend"),
            other => panic!("unexpected error: {other:?}"),
        }

        // Virtual archive library: no provider call, ID stays embedded.
        let (archive_bytes, _) =
            single_library_root("//archive.blend", LIBRARY_FLAG_IS_ARCHIVE, None, true);
        let root = Blend::parse(&archive_bytes).unwrap();
        let mut never = |_request: &LibraryRequest<'_>| -> ProviderResult {
            panic!("provider must not be called for virtual library")
        };
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/p/root.blend"),
            &mut never,
        )
        .unwrap();
        assert_eq!(graph.files.len(), 1);
        assert_eq!(graph.files[0].libraries[0].status, LibraryStatus::Virtual);
        assert!(graph.files[0].libraries[0].is_archive());
        let thing = graph.find_id_by_name(0, "OB", "Thing").unwrap();
        assert_eq!(thing.resolution, IdResolution::Embedded);
        assert_eq!(thing.original.as_ref().unwrap().file, 0);

        // Packed library parses inline payload without any provider access.
        let mut child = Builder::new();
        let child_ob = child.alloc();
        child.id(child_ob, "OBThing", 0, 0);
        let child_bytes = child.finish();
        let (packed_root_bytes, _) = single_library_root(
            "//packed.blend",
            0,
            Some((&child_bytes, child_bytes.len() as i64)),
            true,
        );
        let root = Blend::parse(&packed_root_bytes).unwrap();
        let mut never = |_request: &LibraryRequest<'_>| -> ProviderResult {
            panic!("provider must not be called for packed library")
        };
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/p/root.blend"),
            &mut never,
        )
        .unwrap();
        assert_eq!(graph.files.len(), 2);
        assert!(graph.files[0].libraries[0].packed);
        assert_eq!(graph.files[0].libraries[0].status, LibraryStatus::Loaded(1));
        let thing = graph.find_id_by_name(0, "OB", "Thing").unwrap();
        assert_eq!(thing.resolution, IdResolution::Resolved);
        assert_eq!(thing.original.as_ref().unwrap().file, 1);
        assert_eq!(thing.original.as_ref().unwrap().old, child_ob);

        // Corrupt packed payload is non-fatal and never hits the provider.
        let (bad_packed_bytes, _) =
            single_library_root("//packed.blend", 0, Some((&child_bytes, 999_999)), true);
        let root = Blend::parse(&bad_packed_bytes).unwrap();
        let mut never = |_request: &LibraryRequest<'_>| -> ProviderResult {
            panic!("provider must not be called for invalid packed library")
        };
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/p/root.blend"),
            &mut never,
        )
        .unwrap();
        assert_eq!(
            graph.files[0].libraries[0].status,
            LibraryStatus::InvalidPacked
        );
        assert_eq!(
            graph.find_id_by_name(0, "OB", "Thing").unwrap().resolution,
            IdResolution::Unresolved(UnresolvedReason::UnavailableLibrary)
        );
        assert!(
            graph.warnings.iter().any(|warning| matches!(
                warning.kind,
                LinkedWarningKind::InvalidPackedLibrary { .. }
            ))
        );

        // Empty non-packed library path is non-fatal and skips the provider.
        let (empty_root_bytes, _) = single_library_root("", 0, None, true);
        let root = Blend::parse(&empty_root_bytes).unwrap();
        let mut never = |_request: &LibraryRequest<'_>| -> ProviderResult {
            panic!("provider must not be called for empty path")
        };
        let graph = LinkedGraph::resolve(
            &root,
            ResolveOptions::with_root("/p/root.blend"),
            &mut never,
        )
        .unwrap();
        assert_eq!(graph.files[0].libraries[0].status, LibraryStatus::EmptyPath);
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| matches!(warning.kind, LinkedWarningKind::EmptyLibraryPath))
        );
    }

    #[test]
    fn shared_override_operations_are_not_expanded_twice() {
        let mut b = Builder::new();
        let obj = b.alloc();
        let data = b.alloc();
        b.id(obj, "OBShared", 0, data);
        let (props, ops) = b.override_data(
            data,
            0,
            obj,
            0,
            &[
                PropSpec {
                    path: "a",
                    operations: vec![OpSpec::default()],
                    ..Default::default()
                },
                PropSpec {
                    path: "b",
                    ..Default::default()
                },
            ],
        );
        b.patch_ptr(props[1], "operations.first", ops[0][0]);
        b.patch_ptr(props[1], "operations.last", ops[0][0]);
        let bytes = b.finish();
        let file = Blend::parse(&bytes).unwrap();
        let graph =
            LinkedGraph::resolve(&file, ResolveOptions::default(), &mut HashMap::new()).unwrap();
        let props = &graph
            .id(0, obj)
            .unwrap()
            .override_library
            .as_ref()
            .unwrap()
            .properties;
        assert_eq!(props[0].operations.len(), 1);
        assert!(props[1].operations.is_empty() && props[1].operations_truncated);
    }

    #[test]
    fn malformed_overrides_and_ids_are_bounded_and_reported() {
        let mut b = Builder::new();

        // Self-cyclic property and operation lists.
        let ov_id = b.alloc();
        let ov_data = b.alloc();
        b.id(ov_id, "OBOverride", 0, ov_data);
        let props = vec![
            PropSpec {
                path: "alpha",
                rna_prop_type: 1,
                tag: 1,
                operations: vec![
                    OpSpec {
                        operation: OverrideOperation::REPLACE,
                        ..Default::default()
                    },
                    OpSpec {
                        operation: OverrideOperation::ADD,
                        ..Default::default()
                    },
                ],
            },
            PropSpec {
                path: "beta",
                ..Default::default()
            },
        ];
        let (prop_olds, op_olds) = b.override_data(ov_data, 0, ov_id, 0, &props);
        b.patch_ptr(prop_olds[1], "next", prop_olds[0]);
        b.patch_ptr(op_olds[0][1], "next", op_olds[0][0]);

        // A dangling next link truncates the list and leaves a warning.
        let dangling_list_id = b.alloc();
        let dangling_list_ov = b.alloc();
        b.id(dangling_list_id, "OBDanglingList", 0, dangling_list_ov);
        let (list_props, list_ops) = b.override_data(
            dangling_list_ov,
            dangling_list_id,
            dangling_list_id,
            0,
            &[PropSpec {
                path: "delta",
                operations: vec![OpSpec::default()],
                ..Default::default()
            }],
        );
        assert_eq!(list_props.len(), 1);
        b.patch_ptr(list_ops[0][0], "next", 0xbad0_bad0);

        // Property list points at an operation instead of a property.
        let wrong_id = b.alloc();
        let wrong_ov = b.alloc();
        b.id(wrong_id, "OBWrongList", 0, wrong_ov);
        let (wrong_props, wrong_ops) = b.override_data(
            wrong_ov,
            wrong_id,
            wrong_id,
            0,
            &[PropSpec {
                path: "gamma",
                operations: vec![OpSpec::default()],
                ..Default::default()
            }],
        );
        assert_eq!(wrong_props.len(), 1);
        b.patch_ptr(wrong_ov, "properties.first", wrong_ops[0][0]);

        // Dangling reference pointer is retained raw and reported.
        let dangling_ref_id = b.alloc();
        let dangling_ref_ov = b.alloc();
        b.id(dangling_ref_id, "OBDanglingRef", 0, dangling_ref_ov);
        b.override_data(dangling_ref_ov, 0xdead_beef, dangling_ref_id, 0, &[]);

        // Dangling override_library pointer: no override data retained.
        let bad_override_id = b.alloc();
        b.id(bad_override_id, "OBBadOverridePtr", 0, 0xfeed_face);

        // Malformed IDs and exact duplicate local ID.
        let short_name = b.alloc();
        b.id(short_name, "X", 0, 0);
        let code_only = b.alloc();
        b.id(code_only, "OB", 0, 0);
        let dup_a = b.alloc();
        b.id(dup_a, "OBDup", 0, 0);
        let dup_b = b.alloc();
        b.id(dup_b, "OBDup", 0, 0);

        let bytes = b.finish();
        let root = Blend::parse(&bytes).unwrap();
        let mut never = |_request: &LibraryRequest<'_>| -> ProviderResult {
            panic!("no external libraries expected")
        };
        let graph = LinkedGraph::resolve(&root, ResolveOptions::default(), &mut never).unwrap();

        let over_id = graph.find_id_by_name(0, "OB", "Override").unwrap();
        let over = over_id.override_library.as_ref().unwrap();
        assert!(over.properties_truncated);
        assert_eq!(over.properties.len(), 2);
        assert_eq!(over.properties[0].rna_path, "alpha");
        assert_eq!(over.properties[0].operations.len(), 2);
        assert!(over.properties[0].operations_truncated);
        assert_eq!(over.properties[1].rna_path, "beta");
        assert_eq!(over.properties[1].operations.len(), 0);
        assert!(!over.properties[1].operations_truncated);
        assert_eq!(
            graph
                .warnings
                .iter()
                .filter(|warning| matches!(
                    warning.kind,
                    LinkedWarningKind::CyclicList {
                        list: "override properties"
                    }
                ))
                .count(),
            1
        );
        assert_eq!(
            graph
                .warnings
                .iter()
                .filter(|warning| matches!(
                    warning.kind,
                    LinkedWarningKind::CyclicList {
                        list: "override operations"
                    }
                ))
                .count(),
            1
        );

        let wrong = graph
            .find_id_by_name(0, "OB", "WrongList")
            .unwrap()
            .override_library
            .as_ref()
            .unwrap();
        assert!(wrong.properties_truncated);
        assert!(wrong.properties.is_empty());
        assert!(graph.warnings.iter().any(|warning| matches!(
            &warning.kind,
            LinkedWarningKind::InvalidListEntry { expected, found }
                if *expected == "IDOverrideLibraryProperty"
                    && found == "IDOverrideLibraryPropertyOperation"
        )));

        let dangling = graph
            .find_id_by_name(0, "OB", "DanglingRef")
            .unwrap()
            .override_library
            .as_ref()
            .unwrap();
        assert_eq!(dangling.reference.pointer, 0xdead_beef);
        assert!(dangling.reference.id.is_none());
        assert!(dangling.reference.original.is_none());
        assert!(graph.warnings.iter().any(|warning| matches!(
            warning.kind,
            LinkedWarningKind::DanglingIdPointer {
                pointer: 0xdead_beef,
                context: "override_library.reference"
            }
        )));

        assert!(
            graph
                .find_id_by_name(0, "OB", "BadOverridePtr")
                .unwrap()
                .override_library
                .is_none()
        );
        assert!(graph.warnings.iter().any(|warning| matches!(
            warning.kind,
            LinkedWarningKind::InvalidOverridePointer {
                pointer: 0xfeed_face
            }
        )));
        assert!(graph.find_id_by_name(0, "X", "S").is_none());
        assert!(graph.find_id_by_name(0, "OB", "").is_none());
        assert_eq!(
            graph
                .warnings
                .iter()
                .filter(|warning| matches!(warning.kind, LinkedWarningKind::InvalidIdName { .. }))
                .count(),
            2
        );
        let dup_key = IdKey::new("OB", "Dup");
        assert_eq!(graph.ids_for_key(0, &dup_key).count(), 1);
        assert_eq!(
            graph
                .warnings
                .iter()
                .filter(|warning| matches!(warning.kind, LinkedWarningKind::DuplicateId { .. }))
                .count(),
            1
        );
        let dangling_list = graph
            .find_id_by_name(0, "OB", "DanglingList")
            .unwrap()
            .override_library
            .as_ref()
            .unwrap();
        assert_eq!(dangling_list.properties.len(), 1);
        assert_eq!(dangling_list.properties[0].operations.len(), 1);
        assert!(dangling_list.properties[0].operations_truncated);
        assert!(graph.warnings.iter().any(|warning| matches!(
            warning.kind,
            LinkedWarningKind::DanglingListLink {
                pointer: 0xbad0_bad0
            }
        )));
        assert_eq!(graph.local_overrides(0).count(), 4);
    }

    #[test]
    fn duplicate_normalized_library_paths_share_one_provider_read() {
        let mut child = Builder::new();
        let child_ob = child.alloc();
        child.id(child_ob, "OBThing", 0, 0);
        let child_bytes = child.finish();

        let mut root = Builder::new();
        let lib1 = root.alloc();
        root.library(lib1, "A", "//libs/a.blend", 0);
        let lib2 = root.alloc();
        root.library(lib2, "B", "//libs/sub/../a.blend", 0);
        let thing = root.alloc();
        root.id(thing, "OBThing", lib2, 0);
        let root_bytes = root.finish();
        let root_blend = Blend::parse(&root_bytes).unwrap();

        let mut calls = 0usize;
        let mut provider = |request: &LibraryRequest<'_>| -> ProviderResult {
            assert_eq!(request.resolved_path, "/p/libs/a.blend");
            calls += 1;
            Ok(Some(child_bytes.clone()))
        };
        let graph = LinkedGraph::resolve(
            &root_blend,
            ResolveOptions::with_root("/p/root.blend"),
            &mut provider,
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(graph.files.len(), 2);
        assert_eq!(graph.files[0].libraries[0].status, LibraryStatus::Loaded(1));
        assert_eq!(graph.files[0].libraries[1].status, LibraryStatus::Loaded(1));
        assert_eq!(graph.files[1].path, "/p/libs/a.blend");
        assert_eq!(graph.files[1].parent, Some(0));
        let info = graph.find_id_by_name(0, "OB", "Thing").unwrap();
        assert_eq!(info.resolution, IdResolution::Resolved);
        assert_eq!(info.original.as_ref().unwrap().file, 1);
    }

    #[test]
    fn file_backed_resolution_preserves_cycles_and_file_views() {
        let dir = tempfile::tempdir().unwrap();
        let mut child = Builder::new();
        let root_ref = child.alloc();
        child.library(root_ref, "Root", "//shot.blend", 0);
        let child_local = child.alloc();
        child.id(child_local, "OBThing", 0, 0);
        let child_link = child.alloc();
        child.id(child_link, "OBLoop", root_ref, 0);
        let child_bytes = child.finish();

        let mut root = Builder::new();
        let lib = root.alloc();
        root.library(lib, "Lib", "//root.blend", 0);
        let link = root.alloc();
        root.id(link, "OBThing", lib, 0);
        let root_loop = root.alloc();
        root.id(root_loop, "OBLoop", lib, 0);
        let root_bytes = root.finish();

        std::fs::write(dir.path().join("shot.blend"), &root_bytes).unwrap();
        std::fs::write(dir.path().join("root.blend"), &child_bytes).unwrap();
        let root_blend = Blend::parse(&root_bytes)
            .unwrap()
            .with_evaluation(crate::scene::InstanceMode::Viewport);
        let (named, views) =
            crate::library::resolve_file_libraries(&root_blend, &dir.path().join("shot.blend"))
                .unwrap();
        assert_eq!(named.files[1].libraries[0].status, LibraryStatus::Cycle(0));
        assert_eq!(named.files.len(), 2);
        assert!(
            views
                .iter()
                .all(|v| v.evaluation() == crate::scene::InstanceMode::Viewport)
        );
        let (graph, files) =
            crate::library::resolve_file_libraries(&root_blend, dir.path()).unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(graph.files.len(), 2);
        assert_eq!(graph.files[0].libraries[0].status, LibraryStatus::Loaded(1));
        assert_eq!(graph.files[1].libraries[0].status, LibraryStatus::Cycle(0));
        let info = graph.find_id_by_name(0, "OB", "Thing").unwrap();
        assert_eq!(info.resolution, IdResolution::Resolved);
        assert_eq!(info.original.as_ref().unwrap().file, 1);
        assert!(files[1].get(child_local).is_some());
        assert!(files[1].get(child_link).is_some());
        let loop_id = graph.find_id_by_name(1, "OB", "Loop").unwrap();
        assert_eq!(
            loop_id.resolution,
            IdResolution::Unresolved(UnresolvedReason::Cycle)
        );
    }

    #[cfg(unix)]
    #[test]
    fn file_provider_deduplicates_canonical_alias_reads() {
        use crate::library::FileLibraryProvider;
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let mut child = Builder::new();
        let ob = child.alloc();
        child.id(ob, "OBThing", 0, 0);
        let bytes = child.finish();
        std::fs::write(dir.path().join("lib.blend"), &bytes).unwrap();
        symlink("lib.blend", dir.path().join("alias.blend")).unwrap();

        let mut provider = FileLibraryProvider::new(dir.path(), 1 << 20).unwrap();

        let request = |raw_path: &'static str, resolved_path: &str| LibraryRequest {
            from_file: 0,
            library_old: 1,
            raw_path,
            declaring_path: None,
            resolved_path: resolved_path.to_owned(),
            depth: 1,
            flag: 0,
        };
        let a = provider
            .load(&request("//lib.blend", "lib.blend"))
            .unwrap()
            .unwrap();
        let b = provider
            .load(&request("//alias.blend", "alias.blend"))
            .unwrap()
            .unwrap();
        assert_eq!(a, bytes);
        assert_eq!(b, bytes);
        assert_eq!(provider.cache.len(), 1);
        assert!(
            provider
                .load(&request("//lib.blend", "../lib.blend"))
                .unwrap()
                .is_none()
        );
        assert!(
            provider
                .load(&request("lib.blend", "lib.blend"))
                .unwrap()
                .is_none()
        );
        assert!(
            provider
                .load(&request("//missing.blend", "missing.blend"))
                .unwrap()
                .is_none()
        );
    }
}
