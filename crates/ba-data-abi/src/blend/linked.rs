//! Depth-first resolution of linked libraries and library overrides.

use super::{Blend, Error as BlendError};
use crate::hook::{self, WriteOutFn};
use crate::wire::{R, W};
use std::collections::HashMap;
use std::fmt;

const OP_LINKED_RESOLVE: u32 = 0x0290;
const OP_NORMALIZE_LIBRARY_PATH: u32 = 0x0291;
const OP_RESOLVE_LIBRARY_PATH: u32 = 0x0292;

/// Library flag: library is a virtual archive containing embedded IDs.
pub const LIBRARY_FLAG_IS_ARCHIVE: u16 = 1 << 0;
/// Library flag: library is a virtual external (non-blend) archive.
pub const LIBRARY_FLAG_IS_EXTERNAL: u16 = 1 << 1;

/// Default maximum library nesting depth (the root file is depth zero).
pub const DEFAULT_MAX_DEPTH: usize = usize::MAX;
/// Default maximum number of files in a resolved graph, including the root.
pub const DEFAULT_MAX_FILES: usize = usize::MAX;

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
    /// Whether the raw pointer is null.
    pub fn is_null(&self) -> bool {
        self.pointer == 0
    }
}

/// One property operation in an `IDOverrideLibraryProperty`.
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
    /// True if the operation list was truncated.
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
    /// True if the property list was truncated.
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
    /// An `override_library` pointer did not address an `IDOverrideLibrary` struct.
    InvalidOverridePointer { pointer: u64 },
    /// A list entry had an unexpected DNA struct type.
    InvalidListEntry {
        expected: &'static str,
        found: String,
    },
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

/// Fatal resolution error.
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
        source: BlendError,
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

/// Callback source for linked blend bytes.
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
    /// Known path of the root blend.
    pub root_path: Option<String>,
    /// Maximum library nesting depth; root is depth zero.
    pub max_depth: usize,
    /// Maximum number of files including the root.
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
}

impl LinkedGraph {
    /// Resolve the root blend and its linked libraries recursively.
    pub fn resolve<P: LibraryProvider + ?Sized>(
        blend: &Blend<'_>,
        options: ResolveOptions,
        provider: &mut P,
    ) -> std::result::Result<Self, LinkedError> {
        let mut ctx = ProviderCtx { provider };
        let cb_fp = linked_provider_cb::<P> as *const () as usize as u64;
        let cb_ctx = (&mut ctx as *mut ProviderCtx<'_, P>) as usize as u64;
        let mut w = W::new();
        w.u64(blend.handle());
        w.opt_str(options.root_path.as_deref());
        w.u64(usize_u64(options.max_depth));
        w.u64(usize_u64(options.max_files));
        w.u64(cb_fp);
        w.u64(cb_ctx);
        let (rc, out) = blend.call(OP_LINKED_RESOLVE, &w.buf);
        if rc == 0 {
            let mut r = R::new(&out);
            return linked_read_graph(&mut r).map_err(|message| LinkedError::Provider {
                path: String::new(),
                message,
            });
        }
        if rc == 1 {
            let mut r = R::new(&out);
            return match linked_read_error(&mut r) {
                Ok(err) => Err(err),
                Err(message) => Err(LinkedError::Provider {
                    path: String::new(),
                    message,
                }),
            };
        }
        Err(LinkedError::Provider {
            path: String::new(),
            message: String::from_utf8_lossy(&out).into_owned(),
        })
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
        self.files
            .get(file)?
            .ids
            .iter()
            .rev()
            .find(|id| id.old == old)
    }

    /// Look up the preferred ID record in a file by code and name.
    pub fn find_id(&self, file: FileId, key: &IdKey) -> Option<&LinkedIdInfo> {
        let ids = &self.files.get(file)?.ids;
        let mut first = None;
        for id in ids {
            if &id.key == key {
                if id.local {
                    return Some(id);
                }
                if first.is_none() {
                    first = Some(id);
                }
            }
        }
        first
    }

    /// Iterate every ID in a file with the given code and name.
    pub fn ids_for_key<'a>(
        &'a self,
        file: FileId,
        key: &'a IdKey,
    ) -> impl Iterator<Item = &'a LinkedIdInfo> {
        let ids: &'a [LinkedIdInfo] = match self.files.get(file) {
            Some(f) => f.ids.as_slice(),
            None => &[],
        };
        ids.iter().filter(move |id| &id.key == key)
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
}

/// Normalize a library path lexically.
pub fn normalize_library_path(path: &str) -> String {
    let mut w = W::new();
    w.str(path);
    call_string(OP_NORMALIZE_LIBRARY_PATH, &w.buf)
}

/// Resolve a library path against an optional declaring file path.
pub fn resolve_library_path(declaring_path: Option<&str>, library_path: &str) -> String {
    let mut w = W::new();
    w.opt_str(declaring_path);
    w.str(library_path);
    call_string(OP_RESOLVE_LIBRARY_PATH, &w.buf)
}

fn call_string(op: u32, input: &[u8]) -> String {
    let (rc, out) = hook::call(op, input, &[], &[]);
    if rc != 0 {
        return String::new();
    }
    let mut r = R::new(&out);
    r.str().unwrap_or_default()
}

fn usize_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

fn to_usize(v: u64) -> std::result::Result<usize, String> {
    usize::try_from(v).map_err(|_| "ba_data integer exceeds usize".to_owned())
}

struct ProviderReq {
    from_file: usize,
    library_old: u64,
    raw_path: String,
    declaring_path: Option<String>,
    resolved_path: String,
    depth: usize,
    flag: u16,
}

fn decode_provider_req(input: &[u8]) -> std::result::Result<ProviderReq, String> {
    let mut r = R::new(input);
    Ok(ProviderReq {
        from_file: r.usize()?,
        library_old: r.u64()?,
        raw_path: r.str()?,
        declaring_path: r.opt_str()?,
        resolved_path: r.str()?,
        depth: r.usize()?,
        flag: r.u16()?,
    })
}

struct ProviderCtx<'a, P: ?Sized> {
    provider: &'a mut P,
}

unsafe extern "C" fn linked_provider_cb<P: LibraryProvider + ?Sized>(
    cb_ctx: u64,
    _kind: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_fn: WriteOutFn,
    out_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let input: &[u8] = if in_len == 0 {
            &[]
        } else {
            // SAFETY: the pure-Blood callback provides a valid slice for this call.
            unsafe { std::slice::from_raw_parts(in_ptr, in_len) }
        };
        let req = match decode_provider_req(input) {
            Ok(v) => v,
            Err(_) => {
                let msg = b"invalid library provider callback payload";
                // SAFETY: out_fn is the live sink supplied by `ba_dos_invoke_rust_cb`.
                unsafe { out_fn(out_ctx, msg.as_ptr(), msg.len()) };
                return 1;
            }
        };
        // SAFETY: cb_ctx is the pointer to the stack `ProviderCtx` for this synchronous call.
        let state = unsafe { &mut *(cb_ctx as usize as *mut ProviderCtx<'_, P>) };
        let request = LibraryRequest {
            from_file: req.from_file,
            library_old: req.library_old,
            raw_path: &req.raw_path,
            declaring_path: req.declaring_path.as_deref(),
            resolved_path: req.resolved_path.clone(),
            depth: req.depth,
            flag: req.flag,
        };
        match state.provider.load(&request) {
            Ok(Some(data)) => {
                let flag = [1u8];
                // SAFETY: out_fn is the live sink supplied by `ba_dos_invoke_rust_cb`.
                unsafe {
                    out_fn(out_ctx, flag.as_ptr(), flag.len());
                    if !data.is_empty() {
                        out_fn(out_ctx, data.as_ptr(), data.len());
                    }
                }
                0
            }
            Ok(None) => {
                let flag = [0u8];
                // SAFETY: out_fn is the live sink supplied by `ba_dos_invoke_rust_cb`.
                unsafe { out_fn(out_ctx, flag.as_ptr(), flag.len()) };
                0
            }
            Err(msg) => {
                if !msg.is_empty() {
                    // SAFETY: out_fn is the live sink supplied by `ba_dos_invoke_rust_cb`.
                    unsafe { out_fn(out_ctx, msg.as_ptr(), msg.len()) };
                }
                1
            }
        }
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            let msg = b"library provider callback panicked";
            // SAFETY: out_fn is the live sink supplied by `ba_dos_invoke_rust_cb`.
            unsafe { out_fn(out_ctx, msg.as_ptr(), msg.len()) };
            1
        }
    }
}

fn read_id_key(r: &mut R<'_>) -> std::result::Result<IdKey, String> {
    Ok(IdKey {
        code: r.str()?,
        name: r.str()?,
    })
}

fn read_opt_id_key(r: &mut R<'_>) -> std::result::Result<Option<IdKey>, String> {
    if r.bool()? {
        Ok(Some(read_id_key(r)?))
    } else {
        Ok(None)
    }
}

fn read_id_location(r: &mut R<'_>) -> std::result::Result<IdLocation, String> {
    Ok(IdLocation {
        file: r.usize()?,
        old: r.u64()?,
        key: read_id_key(r)?,
    })
}

fn read_opt_id_location(r: &mut R<'_>) -> std::result::Result<Option<IdLocation>, String> {
    if r.bool()? {
        Ok(Some(read_id_location(r)?))
    } else {
        Ok(None)
    }
}

fn read_id_pointer(r: &mut R<'_>) -> std::result::Result<IdPointer, String> {
    Ok(IdPointer {
        pointer: r.u64()?,
        id: read_opt_id_location(r)?,
        original: read_opt_id_location(r)?,
    })
}

fn read_override_operation(r: &mut R<'_>) -> std::result::Result<OverrideOperation, String> {
    Ok(OverrideOperation {
        operation: r.i16()?,
        flag: r.i16()?,
        tag: r.i16()?,
        subitem_reference_name: r.opt_str()?,
        subitem_local_name: r.opt_str()?,
        subitem_reference_index: r.i32()?,
        subitem_local_index: r.i32()?,
        subitem_reference_id: read_id_pointer(r)?,
        subitem_local_id: read_id_pointer(r)?,
        label: r.opt_str()?,
        tooltip: r.opt_str()?,
    })
}

fn read_override_property(r: &mut R<'_>) -> std::result::Result<OverrideProperty, String> {
    let rna_path = r.str()?;
    let rna_prop_type = r.i32()?;
    let tag = r.i16()?;
    let n = r.usize()?;
    let mut operations = Vec::with_capacity(n);
    for _ in 0..n {
        operations.push(read_override_operation(r)?);
    }
    let operations_truncated = r.bool()?;
    Ok(OverrideProperty {
        rna_path,
        rna_prop_type,
        tag,
        operations,
        operations_truncated,
    })
}

fn read_id_override(r: &mut R<'_>) -> std::result::Result<IdOverride, String> {
    let reference = read_id_pointer(r)?;
    let hierarchy_root = read_id_pointer(r)?;
    let flag = r.i32()?;
    let n = r.usize()?;
    let mut properties = Vec::with_capacity(n);
    for _ in 0..n {
        properties.push(read_override_property(r)?);
    }
    let properties_truncated = r.bool()?;
    Ok(IdOverride {
        reference,
        hierarchy_root,
        flag,
        properties,
        properties_truncated,
    })
}

fn read_opt_id_override(r: &mut R<'_>) -> std::result::Result<Option<IdOverride>, String> {
    if r.bool()? {
        Ok(Some(read_id_override(r)?))
    } else {
        Ok(None)
    }
}

fn read_unresolved_reason(r: &mut R<'_>) -> std::result::Result<UnresolvedReason, String> {
    match r.u8()? {
        0 => Ok(UnresolvedReason::BadLibrary),
        1 => Ok(UnresolvedReason::MissingLibrary),
        2 => Ok(UnresolvedReason::LimitedLibrary),
        3 => Ok(UnresolvedReason::UnavailableLibrary),
        4 => Ok(UnresolvedReason::NotFound),
        5 => Ok(UnresolvedReason::Cycle),
        v => Err(format!("invalid unresolved reason {v}")),
    }
}

fn read_id_resolution(r: &mut R<'_>) -> std::result::Result<IdResolution, String> {
    match r.u8()? {
        0 => Ok(IdResolution::Local),
        1 => Ok(IdResolution::Resolved),
        2 => Ok(IdResolution::Embedded),
        3 => Ok(IdResolution::Unresolved(read_unresolved_reason(r)?)),
        v => Err(format!("invalid id resolution tag {v}")),
    }
}

fn read_linked_id_info(r: &mut R<'_>) -> std::result::Result<LinkedIdInfo, String> {
    Ok(LinkedIdInfo {
        old: r.u64()?,
        key: read_id_key(r)?,
        local: r.bool()?,
        library: r.u64()?,
        resolution: read_id_resolution(r)?,
        original: read_opt_id_location(r)?,
        orig_id: read_id_pointer(r)?,
        override_library: read_opt_id_override(r)?,
    })
}

fn read_library_status(r: &mut R<'_>) -> std::result::Result<LibraryStatus, String> {
    match r.u8()? {
        0 => Ok(LibraryStatus::Loaded(r.usize()?)),
        1 => Ok(LibraryStatus::Cycle(r.usize()?)),
        2 => Ok(LibraryStatus::Virtual),
        3 => Ok(LibraryStatus::Missing),
        4 => Ok(LibraryStatus::EmptyPath),
        5 => Ok(LibraryStatus::DepthLimited),
        6 => Ok(LibraryStatus::FileLimit),
        7 => Ok(LibraryStatus::InvalidPacked),
        v => Err(format!("invalid library status tag {v}")),
    }
}

fn read_library_link(r: &mut R<'_>) -> std::result::Result<LibraryLink, String> {
    Ok(LibraryLink {
        file: r.usize()?,
        old: r.u64()?,
        name: r.str()?,
        raw_path: r.str()?,
        resolved_path: r.str()?,
        flag: r.u16()?,
        archive_parent: r.u64()?,
        packed: r.bool()?,
        status: read_library_status(r)?,
    })
}

fn intern_static(s: String) -> &'static str {
    match s.as_str() {
        "override operations" => "override operations",
        "override properties" => "override properties",
        "IDOverrideLibraryPropertyOperation" => "IDOverrideLibraryPropertyOperation",
        "IDOverrideLibraryProperty" => "IDOverrideLibraryProperty",
        "orig_id" => "orig_id",
        "override_library.reference" => "override_library.reference",
        "override_library.hierarchy_root" => "override_library.hierarchy_root",
        "operation.subitem_reference_id" => "operation.subitem_reference_id",
        "operation.subitem_local_id" => "operation.subitem_local_id",
        _ => Box::leak(s.into_boxed_str()),
    }
}

fn read_warning_kind(r: &mut R<'_>) -> std::result::Result<LinkedWarningKind, String> {
    match r.u8()? {
        0 => {
            let path = r.str()?;
            let target = r.usize()?;
            Ok(LinkedWarningKind::Cycle { path, target })
        }
        1 => {
            let path = r.str()?;
            let limit = r.usize()?;
            Ok(LinkedWarningKind::DepthLimit { path, limit })
        }
        2 => {
            let path = r.str()?;
            let limit = r.usize()?;
            Ok(LinkedWarningKind::FileLimit { path, limit })
        }
        3 => {
            let path = r.str()?;
            Ok(LinkedWarningKind::MissingLibrary { path })
        }
        4 => Ok(LinkedWarningKind::EmptyLibraryPath),
        5 => {
            let path = r.str()?;
            Ok(LinkedWarningKind::InvalidPackedLibrary { path })
        }
        6 => {
            let key = read_id_key(r)?;
            let reason = read_unresolved_reason(r)?;
            Ok(LinkedWarningKind::UnresolvedId { key, reason })
        }
        7 => {
            let name = r.str()?;
            Ok(LinkedWarningKind::InvalidIdName { name })
        }
        8 => {
            let key = read_id_key(r)?;
            Ok(LinkedWarningKind::DuplicateId { key })
        }
        9 => Ok(LinkedWarningKind::InvalidOverridePointer { pointer: r.u64()? }),
        10 => {
            let expected = intern_static(r.str()?);
            let found = r.str()?;
            Ok(LinkedWarningKind::InvalidListEntry { expected, found })
        }
        11 => Ok(LinkedWarningKind::CyclicList {
            list: intern_static(r.str()?),
        }),
        12 => {
            let pointer = r.u64()?;
            let context = intern_static(r.str()?);
            Ok(LinkedWarningKind::DanglingIdPointer { pointer, context })
        }
        13 => Ok(LinkedWarningKind::DanglingListLink { pointer: r.u64()? }),
        v => Err(format!("invalid linked warning kind tag {v}")),
    }
}

fn read_linked_warning(r: &mut R<'_>) -> std::result::Result<LinkedWarning, String> {
    Ok(LinkedWarning {
        file: r.usize()?,
        id: read_opt_id_key(r)?,
        kind: read_warning_kind(r)?,
    })
}

fn read_linked_file(r: &mut R<'_>) -> std::result::Result<LinkedFile, String> {
    let id = r.usize()?;
    let path = r.str()?;
    let parent = r.opt_u64()?.map(to_usize).transpose()?;
    let depth = r.usize()?;
    let ln = r.usize()?;
    let mut libraries = Vec::with_capacity(ln);
    for _ in 0..ln {
        libraries.push(read_library_link(r)?);
    }
    let in_n = r.usize()?;
    let mut ids = Vec::with_capacity(in_n);
    for _ in 0..in_n {
        ids.push(read_linked_id_info(r)?);
    }
    Ok(LinkedFile {
        id,
        path,
        parent,
        depth,
        libraries,
        ids,
    })
}

pub(crate) fn linked_read_graph(r: &mut R<'_>) -> std::result::Result<LinkedGraph, String> {
    let fn_n = r.usize()?;
    let mut files = Vec::with_capacity(fn_n);
    for _ in 0..fn_n {
        files.push(read_linked_file(r)?);
    }
    let wn = r.usize()?;
    let mut warnings = Vec::with_capacity(wn);
    for _ in 0..wn {
        warnings.push(read_linked_warning(r)?);
    }
    Ok(LinkedGraph { files, warnings })
}

fn read_blend_error(r: &mut R<'_>) -> std::result::Result<BlendError, String> {
    let tag = r.u8()?;
    let msg = r.str()?;
    if tag == 1 {
        return Ok(BlendError::Io(std::io::Error::other(msg)));
    }
    Ok(BlendError::Invalid(msg))
}

fn linked_read_error(r: &mut R<'_>) -> std::result::Result<LinkedError, String> {
    match r.u8()? {
        0 => Ok(LinkedError::Provider {
            path: r.str()?,
            message: r.str()?,
        }),
        1 => {
            let path = r.str()?;
            let source = read_blend_error(r)?;
            Ok(LinkedError::Blend { path, source })
        }
        v => Err(format!("invalid linked error tag {v}")),
    }
}
