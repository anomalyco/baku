//! Self-contained exact export for the render farm.
//!
//! The farm only ever runs a scene that the home actor can hand over as one
//! immutable exact copy. This module answers two questions and writes nothing
//! to the live scene:
//!
//! - [`eligible`] / [`eligible_in_root`] / [`preflight_home`]: can the scene be
//!   exported at all? On Home, external assets anywhere on disk (linked `.blend`
//!   libraries, textures, HDRIs, system fonts, fluid caches, NAS shares) are
//!   allowed unless they resolve—before or after `canonicalize()`—into the
//!   sensitive credential/secret/system denylist ([`ASSET_OUTSIDE_ROOT`]). On
//!   remote workers, [`eligible_in_root`] still enforces strict containment
//!   inside the materialized `/in/linked` sandbox tree.
//! - [`seal`] / [`seal_detailed`]: take the exact, uncompressed copy the worker
//!   will open and return its bytes (followed by any staged external assets
//!   mapped into safe relative slots under `/in/linked/`). The live scene,
//!   filepath, dirty flag, frame, camera and render settings are left exactly
//!   as they were, and the exact-save staging name is a private scratch name,
//!   never an output destination.
//!
//! Both functions require the engine's thread: [`blender_sys::BlenderEngine`]
//! is neither `Send` nor `Sync`, so safe Rust cannot move the borrow to another
//! thread, and every shim call here is a main-thread read only.
#![cfg(feature = "farm")]

use crate::eligibility::Rna;
use blender_sys::{BlenderEngine, rna};
use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

pub mod fluids;
mod linked;
mod policy;
pub use linked::resolve as resolve_linked;
pub(crate) use linked::{native_relative_slot, project_root, relative_blender_path};
pub use policy::{ExportError, check_home_asset, is_denied_path};

/// Biggest exact copy the broker accepts. A larger scene keeps the ordinary
/// local path; it is never truncated or split.
pub const MAX_EXPORT_BYTES: u64 = ba_protocol::farm::MAX_SCENE_BYTES;

fn export_size(len: u64) -> Result<(), &'static str> {
    if len == 0 {
        return Err(EMPTY_EXPORT);
    }
    if len > MAX_EXPORT_BYTES {
        return Err(TOO_LARGE);
    }
    Ok(())
}

/// A dependency is denied by the sensitive-path policy on Home, or escapes the
/// sandboxed `/in/linked` root on a worker.
pub const ASSET_OUTSIDE_ROOT: &str = "asset_outside_root";
/// Scene state that cannot be reproduced from the exact copy.
pub const LOCAL_ONLY: &str = "local_only";
/// A driver needs Python or is invalid; only simple, valid drivers run.
pub const UNSUPPORTED_DRIVER: &str = "unsupported_driver";
/// OSL is enabled, or a shader script node / external IES is present.
pub const EXTERNAL_OSL: &str = "external_osl";
/// A compositor tree contains a File Output node.
pub const COMPOSITOR_OUTPUT: &str = "compositor_output";
/// Live or baked simulation state.
pub const SIMULATION: &str = "simulation";
/// A point/GN bake or external cache that is not part of the copy.
pub const CACHE: &str = "cache";
/// An object keeps edit buffers the exact copy does not flush.
pub const EDIT_BUFFERS: &str = "edit_buffers";
/// A library override changes the meaning of loaded data.
pub const LIBRARY_OVERRIDE: &str = "library_override";
/// A dependency is absent, empty or has no usable path.
pub const MISSING_DATA: &str = "missing_data";
/// An image carries unsaved pixels that the exact copy does not contain.
pub const DIRTY_IMAGE: &str = "dirty_image";
/// A live Render Result/Viewer image is referenced by the render graph.
pub const LIVE_RESULT: &str = "live_result";
/// Sequence/movie/UDIM or other temporal media, or multiview images.
pub const MEDIA: &str = "media";
/// The scene has sequencer strips.
pub const VSE: &str = "vse";
/// The active renderer is not Cycles.
pub const ENGINE: &str = "engine";
/// A script changed a process-global bpy.app member.
pub const PROCESS_STATE: &str = "process_state";
/// A render is already running on this engine.
pub const RENDER_RUNNING: &str = "render_running";
/// The exact copy exceeds [`MAX_EXPORT_BYTES`].
pub const TOO_LARGE: &str = "too_large";
/// The exact save produced no bytes.
pub const EMPTY_EXPORT: &str = "empty_export";
/// The exact save changed the live scene's identity.
pub const SCENE_CHANGED: &str = "scene_changed";

/// Every reason [`eligible`], [`eligible_in_root`] and [`seal`] can return.
/// This is the closed set a caller may forward to `FarmClient::local_only`.
pub const REASONS: &[&str] = &[
    ASSET_OUTSIDE_ROOT,
    LOCAL_ONLY,
    "exact_save_failed",
    "export_open_failed",
    "export_map_failed",
    "scene_action",
    "unverified_digest",
    UNSUPPORTED_DRIVER,
    EXTERNAL_OSL,
    COMPOSITOR_OUTPUT,
    SIMULATION,
    CACHE,
    EDIT_BUFFERS,
    LIBRARY_OVERRIDE,
    MISSING_DATA,
    DIRTY_IMAGE,
    LIVE_RESULT,
    MEDIA,
    VSE,
    ENGINE,
    PROCESS_STATE,
    RENDER_RUNNING,
    TOO_LARGE,
    EMPTY_EXPORT,
    SCENE_CHANGED,
];

/// The private staging name the exact copy records. It is not an output name:
/// [`seal`] returns bytes and writes no frame or movie.
const SEAL_NAME: &str = ".sealed.blend";

#[derive(Clone, Copy)]
enum Mode<'a> {
    /// Strictly self-contained (no external files). Used by `eligible` and
    /// workers without a materialized `/in/linked` tree.
    SelfContained,
    /// Worker sandbox containment: every external path must lexically resolve
    /// inside `root`.
    Contained(&'a Path),
    /// Home farm export: allow external files anywhere except the canonicalized
    /// sensitive-path denylist.
    Home,
}

impl Mode<'_> {
    fn allows_linked(self) -> bool {
        !matches!(self, Self::SelfContained)
    }
}

#[derive(Debug, Clone)]
pub(super) struct ExternalRef {
    pub owner_library: Option<PathBuf>,
    pub owner_base: PathBuf,
    pub raw: String,
    pub resolved: PathBuf,
    pub canonical: PathBuf,
    pub is_library: bool,
}

#[derive(Default)]
struct Collected {
    assets: BTreeSet<PathBuf>,
    refs: Vec<ExternalRef>,
    // Raw external IES paths with a proven NotFound result. Preserve the
    // same empty profile on workers without forwarding a host path.
    absent_ies: BTreeSet<String>,
    warnings: Vec<String>,
    /// Live Render Result / Viewer Node buffers. Harmless when nothing in the
    /// render graph reads them; rejected with their owner when something does.
    live_images: BTreeSet<String>,
    /// Compositor node trees reachable from an enabled render compositor in
    /// the render. Every other CompositorNodeTree is dormant and its File Output
    /// nodes never run during this render.
    active_compositor_trees: BTreeSet<String>,
}

/// Can this scene be sealed as a strictly self-contained copy with no external
/// dependencies?
pub fn eligible(engine: &BlenderEngine) -> Result<(), &'static str> {
    eligible_with_mode(engine, Mode::SelfContained, &[])
        .map(drop)
        .map_err(|e| e.reason)
}

/// The same check after a restricted open, when the child's materialized bundle
/// is the only authorized tree. Every external path must resolve, lexically and
/// without following links, inside `root`; a path that escapes it, is relative,
/// or is the filesystem root is [`ASSET_OUTSIDE_ROOT`]. Packed and generated
/// data still pass without a path.
///
/// `root` must be an absolute, non-root directory without `..` components.
/// The child's sandbox remains the enforcement; this is the loader's recheck.
pub fn eligible_in_root(engine: &BlenderEngine, root: &Path) -> Result<(), &'static str> {
    if !narrow_root(root) {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    eligible_with_mode(engine, Mode::Contained(root), &[])
        .map(drop)
        .map_err(|e| e.reason)
}

/// Fast, read-only Home farm export preflight (no `.sealed.blend` save and no
/// asset byte copying). Validates scene eligibility, linked/external assets
/// against the sensitive-path denylist, and any Baku Fluid / VDB tracks.
pub fn preflight_home(engine: &BlenderEngine, frames: &[i32]) -> Result<Vec<String>, ExportError> {
    fluids::Bundle::preflight(engine, frames)
}

pub(super) fn eligible_rooted(
    engine: &BlenderEngine,
    root: Option<&Path>,
    volumes: &[&str],
) -> Result<BTreeSet<PathBuf>, &'static str> {
    let mode = match root {
        Some(root) => {
            if !narrow_root(root) {
                return Err(ASSET_OUTSIDE_ROOT);
            }
            Mode::Contained(root)
        }
        None => Mode::SelfContained,
    };
    eligible_with_mode(engine, mode, volumes)
        .map(|c| c.assets)
        .map_err(|e| e.reason)
}

fn eligible_with_mode(
    engine: &BlenderEngine,
    mode: Mode<'_>,
    volumes: &[&str],
) -> Result<Collected, ExportError> {
    if crate::eligibility::process_state_changed() {
        return Err(ExportError::reason(PROCESS_STATE));
    }
    if blender_sys::app::is_job_running("RENDER").map_err(|_| ExportError::reason(LOCAL_ONLY))? {
        return Err(ExportError::reason(RENDER_RUNNING));
    }
    let blend = PathBuf::from(engine.file_path());
    let mut collected = Collected::default();
    let mut unused_cache_paths = scoped(|| inspect(&blend, mode, volumes, &mut collected))?;
    {
        // Follow the typed checks with the shim's live BPath walk. It skips
        // packed data, expands owner-relative paths and catches path fields
        // a new Blender version might add before this adapter knows them.
        let paths = engine
            .external_paths_json()
            .map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        let paths: Vec<String> =
            serde_json::from_str(&paths).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        for path in paths {
            // BPath also lists prospective Ocean / particle bake directories.
            // Consume exactly one occurrence per proven unused destination;
            // another reference to the same path still fails closed.
            if let Some(i) = unused_cache_paths
                .iter()
                .position(|p| p == Path::new(&path))
            {
                unused_cache_paths.swap_remove(i);
                continue;
            }
            let norm = crate::normalize_path(Path::new(&path));
            if collected.assets.contains(&norm) {
                continue;
            }
            if matches!(mode, Mode::Home)
                && let Ok(canon) = std::fs::canonicalize(&norm)
                && collected.assets.contains(&canon)
            {
                continue;
            }
            if !volumes.is_empty() && path.to_ascii_lowercase().ends_with(".vdb") {
                if matches!(mode, Mode::Home) {
                    policy::check_home_asset(&norm, true)?;
                }
                continue;
            }
            if matches!(mode, Mode::Home) {
                // Report exact offending path locally on Home (never over the wire).
                if let Err(err) = policy::check_home_asset(&norm, true)
                    && matches!(err.reason, ASSET_OUTSIDE_ROOT | MISSING_DATA)
                {
                    return Err(err);
                }
                return Err(ExportError::denied(norm));
            }
            return Err(ExportError::reason(ASSET_OUTSIDE_ROOT));
        }
    }
    Ok(collected)
}

/// Take one exact copy of the scene and return its bytes.
///
/// `scratch` is an existing private directory owned by the actor. The exact
/// save writes `.sealed.blend` inside a fresh private subdirectory, maps
/// it read-only and removes the staging name; no output, frame or movie is ever
/// written. The copy is uncompressed and byte-for-byte what
/// `BlenderEngine::file_save_exact` writes, followed by any staged linked assets.
///
/// The live scene is not changed: identity (scene, frame, object count,
/// camera, filepath and the effective render state) is captured before and
/// after, and a difference refuses the export. The bytes must parse as a
/// .blend whose semantic digest contains no point cache, bake or sequencer
/// strip, and must be at most [`MAX_EXPORT_BYTES`].
pub fn seal(engine: &BlenderEngine, scratch: &Path) -> Result<memmap2::Mmap, &'static str> {
    seal_detailed(engine, scratch).map_err(|e| e.reason)
}

/// Like [`seal`], returning a structured [`ExportError`] with the local-only
/// offending host path when an asset is refused by the sensitive-path denylist.
pub fn seal_detailed(
    engine: &BlenderEngine,
    scratch: &Path,
) -> Result<memmap2::Mmap, ExportError> {
    let plan = linked::Plan::capture(engine, &[])?;
    let bytes = exact(engine, scratch).map_err(ExportError::reason)?;
    plan.seal(bytes, scratch)
}

fn exact(engine: &BlenderEngine, scratch: &Path) -> Result<memmap2::Mmap, &'static str> {
    if !scratch.is_absolute() || scratch.file_name().is_none() {
        return Err(LOCAL_ONLY);
    }
    let before = fingerprint(engine)?;
    let dir = tempfile::tempdir_in(scratch).map_err(|_| "export_open_failed")?;
    let path = dir.path().join(SEAL_NAME);
    let staged = (|| {
        let written = engine
            .file_save_exact(&path)
            .map_err(|_| "exact_save_failed")?;
        export_size(written)?;
        let file = std::fs::File::open(&path).map_err(|_| "export_open_failed")?;
        // SAFETY: the actor exclusively owns this private exact save. The
        // writer is closed, and the staging name is removed before return.
        let bytes = unsafe { memmap2::Mmap::map(&file) }.map_err(|_| "export_map_failed")?;
        if bytes.len() as u64 != written {
            return Err(LOCAL_ONLY);
        }
        Ok(bytes)
    })();
    let _ = std::fs::remove_file(&path);
    let bytes = staged?;
    let after = fingerprint(engine)?;
    if before != after {
        return Err(SCENE_CHANGED);
    }
    // The digest is over the actual bytes, not the live pointers. It must not
    // contain evaluation-history structs (point caches, GN bakes, VSE strips),
    // even if a later eligibility check missed a way to create one.
    let inactive = scoped(|| {
        let data = rna::root(0).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        crate::render_inputs::inactive_particle_objects(&mut Rna::default(), data).closed()
    })
    .map_err(|e| e.reason)?;
    crate::blend_digest::verify_farm_save(&bytes, &inactive).map_err(|_| "unverified_digest")?;
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// Read-only RNA walk
// ---------------------------------------------------------------------------

/// Map an RNA read error to the closed "unverified scene state" reason. An
/// unreadable property never becomes an absent one.
trait Closed<T> {
    fn closed(self) -> Result<T, ExportError>;
}

impl<T> Closed<T> for Result<T, String> {
    fn closed(self) -> Result<T, ExportError> {
        self.map_err(|_| ExportError::reason(LOCAL_ONLY))
    }
}

fn scoped<T>(f: impl FnOnce() -> Result<T, ExportError>) -> Result<T, ExportError> {
    // Only starting the RNA scope can turn a specific refusal into a
    // generic one. Preserve the walker's closed reason for the local actor.
    crate::mirror::with_scope(|| Ok(f())).map_err(|_| ExportError::reason(LOCAL_ONLY))?
}

fn inspect(
    blend: &Path,
    mode: Mode<'_>,
    volumes: &[&str],
    collected: &mut Collected,
) -> Result<Vec<PathBuf>, ExportError> {
    let data = rna::root(0).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    let mut r = Rna::default();
    if !mode.allows_linked() && r.has_override(data).closed()? {
        return Err(ExportError::reason(LIBRARY_OVERRIDE));
    }
    check_ids(&mut r, data)?;
    check_libraries(&mut r, data, blend, mode, collected)?;
    check_images(&mut r, data, blend, mode, collected)?;
    check_media(&mut r, data, blend, mode, volumes, collected)?;
    let unused_cache_paths = check_objects(&mut r, data, blend, mode, collected)?;
    check_scenes(&mut r, data, blend, mode, collected)?;
    check_node_trees(&mut r, data, blend, mode, collected)?;
    Ok(unused_cache_paths)
}

/// Drivers and overrides stand behind every ID, including shape keys, data
/// blocks and embedded node trees. A driver is safe only when Blender can
/// evaluate it without Python (`is_simple_expression`) and it is valid.
fn check_ids(r: &mut Rna, data: f64) -> Result<(), ExportError> {
    for collection in r.collection_names(data).closed()? {
        for id in r.items(data, &collection).closed()? {
            check_animation(r, id)?;
        }
    }
    Ok(())
}

fn check_animation(r: &mut Rna, id: f64) -> Result<(), ExportError> {
    let Some(animation) = r.optional_pointer(id, "animation_data").closed()? else {
        return Ok(());
    };
    for curve in r.optional_items(animation, "drivers").closed()? {
        let Some(driver) = r.optional_pointer(curve, "driver").closed()? else {
            continue;
        };
        let kind = r.optional_text(driver, "type").closed()?;
        let simple = r
            .optional_flag(driver, "is_simple_expression")
            .closed()?
            .unwrap_or(false);
        let valid = r
            .optional_flag(driver, "is_valid")
            .closed()?
            .unwrap_or(false);
        if !driver_supported(kind.as_deref(), simple, valid) {
            return Err(ExportError::reason(UNSUPPORTED_DRIVER));
        }
    }
    Ok(())
}

fn driver_supported(kind: Option<&str>, simple: bool, valid: bool) -> bool {
    if !valid {
        return false;
    }
    match kind {
        // Blender evaluates a simple Python expression without the Python VM;
        // anything else would need the script host or driver_namespace.
        Some("SCRIPTED") | Some("PYTHON") => simple,
        Some(_) => true,
        // An unknown driver type cannot be proven simple.
        None => false,
    }
}

/// Resolve and record an external asset dependency under `mode`.
fn record_asset(
    owner: &str,
    raw: &str,
    owner_base: &Path,
    owner_library: Option<PathBuf>,
    mode: Mode<'_>,
    is_library: bool,
    collected: &mut Collected,
) -> Result<(PathBuf, Option<PathBuf>), ExportError> {
    match mode {
        Mode::SelfContained => Err(ExportError::reason(ASSET_OUTSIDE_ROOT)),
        Mode::Contained(root) => {
            let path = linked::resolve(raw, owner_base, Some(root))?;
            collected.assets.insert(path.clone());
            Ok((path, None))
        }
        Mode::Home => {
            let resolved =
                crate::render_inputs::resolve_export_path(raw, owner_base).ok_or_else(|| {
                    ExportError::missing(format!("{owner}: empty or unresolved path '{raw}'"))
                })?;
            let canonical = policy::check_home_asset(&resolved, true)
                .map_err(|err| err.with_missing_context(owner, raw, Some(resolved.as_path())))?;
            collected.assets.insert(resolved.clone());
            collected.assets.insert(canonical.clone());
            collected.refs.push(ExternalRef {
                owner_library,
                owner_base: owner_base.to_owned(),
                raw: raw.to_owned(),
                resolved: resolved.clone(),
                canonical: canonical.clone(),
                is_library,
            });
            Ok((resolved, Some(canonical)))
        }
    }
}

/// Check an unsupported media path so a denied secret path reports
/// `ASSET_OUTSIDE_ROOT` before falling through to `MEDIA`.
fn check_unsupported_path(
    owner: &str,
    raw: &str,
    base: &Path,
    mode: Mode<'_>,
) -> Result<(), ExportError> {
    match mode {
        Mode::SelfContained => resolve_checked(raw, base, None)
            .map(drop)
            .map_err(ExportError::reason),
        Mode::Contained(root) => resolve_checked(raw, base, Some(root))
            .map(drop)
            .map_err(ExportError::reason),
        Mode::Home => {
            let resolved =
                crate::render_inputs::resolve_export_path(raw, base).ok_or_else(|| {
                    ExportError::missing(format!("{owner}: empty or unresolved path '{raw}'"))
                })?;
            policy::check_home_asset(&resolved, true)
                .map(drop)
                .map_err(|err| err.with_missing_context(owner, raw, Some(resolved.as_path())))
        }
    }
}

/// Linked `.blend` data brings a second path base and its own dependency graph.
/// A packed library is not enough: its textures can still be external and the
/// home cannot prove their bytes are part of the copy, so it stays local.
fn check_libraries(
    r: &mut Rna,
    data: f64,
    blend: &Path,
    mode: Mode<'_>,
    collected: &mut Collected,
) -> Result<(), ExportError> {
    for library in r.items(data, "libraries").closed()? {
        let owner = format!("library '{}'", r.text(library, "name").closed()?);
        match packed(r, library)? {
            Packed::Present => return Err(ExportError::reason(LOCAL_ONLY)),
            Packed::Empty => {
                return Err(ExportError::missing(format!(
                    "{owner}: empty packed payload"
                )));
            }
            Packed::None => {
                if r.flag(library, "is_missing").closed()? {
                    let raw = r
                        .optional_text(library, "filepath")
                        .closed()?
                        .unwrap_or_default();
                    return Err(ExportError::missing(format!(
                        "{owner}: library is missing (filepath '{raw}')"
                    )));
                }
                let chain = crate::render_inputs::library_chain(r, library).closed()?;
                let mut base = blend.to_owned();
                let mut owner_lib: Option<PathBuf> = None;
                for raw in chain {
                    let (resolved, canon) =
                        record_asset(&owner, &raw, &base, owner_lib, mode, true, collected)?;
                    base = resolved;
                    owner_lib = canon;
                }
            }
        }
    }
    Ok(())
}

fn library_base(
    r: &mut Rna,
    library: f64,
    blend: &Path,
    mode: Mode<'_>,
) -> Result<(PathBuf, Option<PathBuf>), ExportError> {
    let owner = format!("library '{}'", r.text(library, "name").closed()?);
    let chain = crate::render_inputs::library_chain(r, library).closed()?;
    let mut base = blend.to_owned();
    let mut canon: Option<PathBuf> = None;
    for raw in chain {
        match mode {
            Mode::SelfContained => return Err(ExportError::reason(ASSET_OUTSIDE_ROOT)),
            Mode::Contained(root) => {
                base = linked::resolve(&raw, &base, Some(root))?;
            }
            Mode::Home => {
                let resolved =
                    crate::render_inputs::resolve_export_path(&raw, &base).ok_or_else(|| {
                        ExportError::missing(format!(
                            "{owner}: empty or unresolved library path '{raw}'"
                        ))
                    })?;
                let c = policy::check_home_asset(&resolved, true).map_err(|err| {
                    err.with_missing_context(&owner, &raw, Some(resolved.as_path()))
                })?;
                base = resolved;
                canon = Some(c);
            }
        }
    }
    Ok((base, canon))
}

fn id_base(
    r: &mut Rna,
    id: f64,
    blend: &Path,
    mode: Mode<'_>,
) -> Result<(PathBuf, Option<PathBuf>), ExportError> {
    match r.optional_pointer(id, "library").closed()? {
        Some(library) => library_base(r, library, blend, mode),
        None => Ok((blend.to_owned(), None)),
    }
}

/// Packed payload state, for any ID that can carry `packed_file`/`packed_files`.
/// An empty payload is missing data, never a usable immutable source.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Packed {
    None,
    Empty,
    Present,
}

fn packed(r: &mut Rna, owner: f64) -> Result<Packed, ExportError> {
    if let Some(file) = r.optional_pointer(owner, "packed_file").closed()? {
        let size = r.int(file, "size").closed()?.max(0) as u64;
        return Ok(if size == 0 {
            Packed::Empty
        } else {
            Packed::Present
        });
    }
    let files = r.optional_items(owner, "packed_files").closed()?;
    if files.is_empty() {
        return Ok(Packed::None);
    }
    let mut total = 0u64;
    for file in files {
        total = total.saturating_add(r.int(file, "size").closed()?.max(0) as u64);
    }
    Ok(if total == 0 {
        Packed::Empty
    } else {
        Packed::Present
    })
}

/// Home-side advisory for mixed farms. Keep other backends eligible and
/// never depend on a remote worker returning its console or an asset path.
pub fn metal_texture_warnings() -> Vec<String> {
    use crate::handlers::asset::{Handles, rna::R};
    fn inspect() -> Result<Vec<String>, String> {
        let _handles = Handles::acquire()?;
        let mut warnings = Vec::new();
        for image in R::data()?.ptr("images")?.items()? {
            if image.string("source")? == "VIEWER" {
                continue;
            }
            let Ok(size) = image.array("size") else {
                continue;
            };
            if let [width, height] = size[..]
                && width.max(height) > 16384.0
            {
                let name = image.string("name_full")?;
                warnings.push(format!("{name} ({width}x{height}) exceeds Metal 16384 px texture limit; resize to <=16384 px for Mac GPU workers"));
            }
        }
        Ok(warnings)
    }
    inspect().unwrap_or_default()
}

fn check_images(
    r: &mut Rna,
    data: f64,
    blend: &Path,
    mode: Mode<'_>,
    collected: &mut Collected,
) -> Result<(), ExportError> {
    for image in r.items(data, "images").closed()? {
        let name = r.text(image, "name").closed()?;
        let source = r.text(image, "source").closed()?;
        let kind = r.optional_text(image, "type").closed()?.unwrap_or_default();
        let live = source == "VIEWER" || kind == "RENDER_RESULT" || kind == "COMPOSITING";
        if live {
            // Render Result / Viewer Node buffers are transient and are not
            // saved into the .blend. Blender's user count also includes UI
            // editors showing them, so remember them and reject only when a
            // render-relevant owner actually reads one.
            collected.live_images.insert(name);
            continue;
        }
        let owner = format!("image '{name}'");
        if r.flag(image, "is_dirty").closed()? {
            return Err(ExportError::reason(DIRTY_IMAGE));
        }
        if source == "GENERATED" {
            continue;
        }
        if r.optional_flag(image, "is_multiview")
            .closed()?
            .unwrap_or(false)
        {
            return Err(ExportError::reason(MEDIA));
        }
        let packed = packed(r, image)?;
        match source.as_str() {
            "TILED" | "SEQUENCE" | "MOVIE" => {
                if packed == Packed::None {
                    let (base, _) = id_base(r, image, blend, mode)?;
                    let raw = r.text(image, "filepath").closed()?;
                    check_unsupported_path(&owner, &raw, &base, mode)?;
                }
                return Err(ExportError::reason(MEDIA));
            }
            "FILE" => match packed {
                Packed::Present => {}
                Packed::Empty => {
                    return Err(ExportError::missing(format!(
                        "{owner}: empty packed payload"
                    )));
                }
                Packed::None => {
                    let (base, owner_lib) = id_base(r, image, blend, mode)?;
                    let raw = r.text(image, "filepath").closed()?;
                    record_asset(&owner, &raw, &base, owner_lib, mode, false, collected)?;
                }
            },
            // An unknown image source is never guessed to be self-contained.
            _ => return Err(ExportError::reason(LOCAL_ONLY)),
        }
    }
    Ok(())
}

fn check_media(
    r: &mut Rna,
    data: f64,
    blend: &Path,
    mode: Mode<'_>,
    volumes: &[&str],
    collected: &mut Collected,
) -> Result<(), ExportError> {
    for font in r.optional_items(data, "fonts").closed()? {
        let raw = r
            .optional_text(font, "filepath")
            .closed()?
            .unwrap_or_default();
        if raw.is_empty() || raw == "<builtin>" {
            continue;
        }
        let owner = format!(
            "font '{}'",
            r.optional_text(font, "name").closed()?.unwrap_or_default()
        );
        check_file(r, font, &raw, blend, mode, collected, &owner)?;
    }
    for sound in r.optional_items(data, "sounds").closed()? {
        let raw = r
            .optional_text(sound, "filepath")
            .closed()?
            .unwrap_or_default();
        let owner = format!(
            "sound '{}'",
            r.optional_text(sound, "name").closed()?.unwrap_or_default()
        );
        check_file(r, sound, &raw, blend, mode, collected, &owner)?;
    }
    for volume in r.optional_items(data, "volumes").closed()? {
        let name = r.text(volume, "name").closed()?;
        let raw = r
            .optional_text(volume, "filepath")
            .closed()?
            .unwrap_or_default();
        // An empty path is a procedural volume, not a missing file.
        if raw.is_empty() {
            continue;
        }
        if raw.to_ascii_lowercase().ends_with(".vdb")
            && volumes.contains(&name.as_str())
            && r.optional_pointer(volume, "library").closed()?.is_none()
        {
            continue;
        }
        let sequence = r
            .optional_flag(volume, "is_sequence")
            .closed()?
            .unwrap_or(false);
        let owner = format!("volume '{name}'");
        check_file(r, volume, &raw, blend, mode, collected, &owner)?;
        if sequence {
            return Err(ExportError::reason(MEDIA));
        }
    }
    if let Some(clip) = r
        .optional_items(data, "movieclips")
        .closed()?
        .into_iter()
        .next()
    {
        let owner = format!(
            "movie clip '{}'",
            r.optional_text(clip, "name").closed()?.unwrap_or_default()
        );
        let raw = r
            .optional_text(clip, "filepath")
            .closed()?
            .unwrap_or_default();
        if raw.is_empty() {
            return Err(ExportError::missing(format!("{owner}: empty filepath")));
        }
        if packed(r, clip)? != Packed::Present {
            let (base, _) = id_base(r, clip, blend, mode)?;
            check_unsupported_path(&owner, &raw, &base, mode)?;
        }
        return Err(ExportError::reason(MEDIA));
    }
    for cache in r.optional_items(data, "cache_files").closed()? {
        if !mode.allows_linked()
            || r.flag(cache, "is_sequence").closed()?
            || !r.optional_items(cache, "layers").closed()?.is_empty()
        {
            return Err(ExportError::reason(CACHE));
        }
        let raw = r.text(cache, "filepath").closed()?;
        // A USD stage can reference sublayers, clips, payloads and textures
        // invisible to Blender's BPath traversal. Only seal single-file ABC.
        if !standalone_cache(&raw) {
            return Err(ExportError::reason(CACHE));
        }
        let owner = format!(
            "cache file '{}'",
            r.optional_text(cache, "name").closed()?.unwrap_or_default()
        );
        let (base, owner_lib) = id_base(r, cache, blend, mode)?;
        record_asset(&owner, &raw, &base, owner_lib, mode, false, collected)?;
    }
    Ok(())
}

fn standalone_cache(raw: &str) -> bool {
    Path::new(raw)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("abc"))
}

#[test]
fn composition_stages_are_not_standalone_caches() {
    for ext in ["usd", "usda", "usdc", "usdz", "USD", "unknown"] {
        assert!(!standalone_cache(&format!("//props/floor.{ext}")));
    }
    assert!(standalone_cache("//props/floor.ABC"));
}

fn check_file(
    r: &mut Rna,
    id: f64,
    raw: &str,
    blend: &Path,
    mode: Mode<'_>,
    collected: &mut Collected,
    owner: &str,
) -> Result<(), ExportError> {
    match packed(r, id)? {
        Packed::Present => Ok(()),
        Packed::Empty => Err(ExportError::missing(format!(
            "{owner}: empty packed payload"
        ))),
        Packed::None => {
            let (base, owner_lib) = id_base(r, id, blend, mode)?;
            record_asset(owner, raw, &base, owner_lib, mode, false, collected)?;
            Ok(())
        }
    }
}

fn object_mode_exportable(mode: &str) -> bool {
    matches!(mode, "OBJECT" | "POSE")
}

fn check_objects(
    r: &mut Rna,
    data: f64,
    blend: &Path,
    mode: Mode<'_>,
    collected: &mut Collected,
) -> Result<Vec<PathBuf>, ExportError> {
    let mut unused_cache_paths = Vec::new();
    let inactive = crate::render_inputs::inactive_particle_objects(r, data).closed()?;
    for object in r.items(data, "objects").closed()? {
        let object_name = r.text(object, "name_full").closed()?;
        let inactive_particles = inactive.contains(&object_name);
        if r.optional_text(object, "type").closed()?.as_deref() == Some("EMPTY")
            && r.optional_text(object, "empty_display_type")
                .closed()?
                .as_deref()
                == Some("IMAGE")
        {
            let image = r.optional_pointer(object, "data").closed()?;
            reject_live_reference(r, collected, image, &format!("object '{object_name}'"))?;
        }
        let obj_mode = r
            .optional_text(object, "mode")
            .closed()?
            .unwrap_or_default();
        // Edit, sculpt and paint modes keep buffers an exact save would have
        // to flush or does not contain. An object/pose scene needs neither, so
        // sealing it changes no live data. Authors in Edit Mode render locally.
        if !object_mode_exportable(&obj_mode) {
            return Err(ExportError::reason(EDIT_BUFFERS));
        }
        for modifier in r.optional_items(object, "modifiers").closed()? {
            let kind = r.text(modifier, "type").closed()?;
            if kind == "OCEAN" && r.procedural_ocean(modifier).closed()? {
                let path = r.text(modifier, "filepath").closed()?;
                if let Some(path) = crate::render_inputs::resolve_export_path(&path, blend) {
                    unused_cache_paths.push(path);
                }
                continue;
            }
            if mode.allows_linked() {
                match kind.as_str() {
                    "MESH_CACHE" => {
                        let (base, owner_lib) = id_base(r, object, blend, mode)?;
                        let raw = r.text(modifier, "filepath").closed()?;
                        let modifier_name = r
                            .optional_text(modifier, "name")
                            .closed()?
                            .unwrap_or_default();
                        let owner = format!(
                            "object '{object_name}' modifier '{modifier_name}' (mesh cache)"
                        );
                        record_asset(&owner, &raw, &base, owner_lib, mode, false, collected)?;
                        continue;
                    }
                    // CacheFile IDs were validated by check_media.
                    "MESH_SEQUENCE_CACHE" => continue,
                    _ => (),
                }
            }
            if inactive_particles && kind == "PARTICLE_SYSTEM" {
                continue;
            }
            if crate::eligibility::is_simulation_modifier(&kind) {
                return Err(ExportError::reason(SIMULATION));
            }
            if kind == "NODES" && !r.optional_items(modifier, "bakes").closed()?.is_empty() {
                return Err(ExportError::reason(CACHE));
            }
        }
        // Blender object_foreach_path_particles reports this synthetic
        // directory even for a point cache embedded in the blend.
        if inactive_particles && let Some(stem) = blend.file_stem() {
            let mut dir = std::ffi::OsString::from("blendcache_");
            dir.push(stem);
            for _ in r.items(object, "particle_systems").closed()? {
                unused_cache_paths.push(blend.with_file_name(&dir));
            }
        }
        if !inactive_particles
            && !r
                .optional_items(object, "particle_systems")
                .closed()?
                .is_empty()
        {
            return Err(ExportError::reason(SIMULATION));
        }
    }
    Ok(unused_cache_paths)
}

// Seed curves affect pixels, not the agreed render recipe. They travel in
// the exact copy and Cycles evaluates them at each requested frame. All
// other Scene animation (including unknown action layouts) stays local.
fn seed_animation(r: &mut Rna, animation: f64) -> Result<bool, ExportError> {
    if !r
        .optional_items(animation, "nla_tracks")
        .closed()?
        .is_empty()
    {
        return Ok(false);
    }
    for driver in r.optional_items(animation, "drivers").closed()? {
        if r.text(driver, "data_path").closed()? != "cycles.seed" {
            return Ok(false);
        }
    }
    let Some(action) = r.optional_pointer(animation, "action").closed()? else {
        return Ok(true);
    };
    let slot = r.int(animation, "action_slot_handle").closed()?;
    let mut found = false;
    for layer in r.items(action, "layers").closed()? {
        for strip in r.items(layer, "strips").closed()? {
            for bag in r.items(strip, "channelbags").closed()? {
                if r.int(bag, "slot_handle").closed()? != slot {
                    continue;
                }
                for curve in r.items(bag, "fcurves").closed()? {
                    if r.text(curve, "data_path").closed()? != "cycles.seed" {
                        return Ok(false);
                    }
                    found = true;
                }
            }
        }
    }
    Ok(found)
}

fn compositing(r: &mut Rna, scene: f64, render: f64) -> Result<bool, ExportError> {
    Ok(r.optional_flag(render, "use_compositing")
        .closed()?
        .unwrap_or(true)
        && r.optional_flag(scene, "use_nodes")
            .closed()?
            .unwrap_or(true))
}

fn check_scenes(
    r: &mut Rna,
    data: f64,
    blend: &Path,
    mode: Mode<'_>,
    collected: &mut Collected,
) -> Result<(), ExportError> {
    let context = rna::root(1).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    let active = r.pointer(context, "scene").closed()?.ok_or(LOCAL_ONLY)?;
    let render = r.pointer(active, "render").closed()?.ok_or(LOCAL_ONLY)?;
    // Background sets and compositor Render Layers can pull in another
    // scene. Without either, only the active scene supplies render settings.
    // Sequencer strips are separately rejected below.
    let scenes = if compositing(r, active, render)?
        || r.optional_pointer(active, "background_set")
            .closed()?
            .is_some()
    {
        r.items(data, "scenes").closed()?
    } else {
        vec![active]
    };
    for scene in scenes {
        if let Some(animation) = r.optional_pointer(scene, "animation_data").closed()?
            && !seed_animation(r, animation)?
        {
            return Err(ExportError::reason("scene_action"));
        }
        let Some(render) = r.optional_pointer(scene, "render").closed()? else {
            return Err(ExportError::reason(LOCAL_ONLY));
        };
        if r.text(render, "engine").closed()? != "CYCLES" {
            return Err(ExportError::reason(ENGINE));
        }
        if r.optional_flag(render, "use_freestyle")
            .closed()?
            .unwrap_or(false)
        {
            return Err(ExportError::reason(LOCAL_ONLY));
        }
        if let Some(cycles) = r.optional_pointer(scene, "cycles").closed()?
            && r.optional_flag(cycles, "shading_system")
                .closed()?
                .unwrap_or(false)
        {
            return Err(ExportError::reason(EXTERNAL_OSL));
        }
        if r.optional_pointer(scene, "rigidbody_world")
            .closed()?
            .is_some()
        {
            return Err(ExportError::reason(SIMULATION));
        }
        if let Some(editor) = r.optional_pointer(scene, "sequence_editor").closed()?
            && !r.optional_items(editor, "strips").closed()?.is_empty()
        {
            return Err(ExportError::reason(VSE));
        }
        let scene_name = r.text(scene, "name").closed()?;
        let (base, owner_lib) = id_base(r, scene, blend, mode)?;
        // A disabled compositor (render.use_compositing off) or a disabled
        // effect never executes during a render, so its node tree is dormant:
        // its File Output and Viewer nodes cannot touch the render.
        if compositing(r, scene, render)? {
            let effects = r.optional_items(scene, "compositor_effects").closed()?;
            let has_effects = !effects.is_empty();
            for effect in effects {
                let enabled = r
                    .optional_flag(effect, "enable_for_render")
                    .closed()?
                    .unwrap_or(true);
                if !enabled {
                    continue;
                }
                let Some(group) = r.optional_pointer(effect, "node_group").closed()? else {
                    continue;
                };
                let effect_name = r
                    .optional_text(effect, "name")
                    .closed()?
                    .unwrap_or_default();
                let owner = format!("scene '{scene_name}' compositor effect '{effect_name}'");
                mark_compositor_tree(r, group, collected, 0)?;
                check_tree(
                    r,
                    group,
                    &base,
                    owner_lib.as_deref(),
                    mode,
                    collected,
                    &owner,
                )?;
            }
            // 5.3 keeps the compositor in compositor_effects; an in-memory old
            // scene can still use compositing_node_group without an effect.
            if !has_effects
                && let Some(group) = r
                    .optional_pointer(scene, "compositing_node_group")
                    .closed()?
            {
                let owner = format!("scene '{scene_name}' compositor");
                mark_compositor_tree(r, group, collected, 0)?;
                check_tree(
                    r,
                    group,
                    &base,
                    owner_lib.as_deref(),
                    mode,
                    collected,
                    &owner,
                )?;
            }
            // Older files keep the compositor in scene.node_tree.
            if let Some(tree) = r.optional_pointer(scene, "node_tree").closed()? {
                let owner = format!("scene '{scene_name}' legacy compositor");
                mark_compositor_tree(r, tree, collected, 0)?;
                check_tree(
                    r,
                    tree,
                    &base,
                    owner_lib.as_deref(),
                    mode,
                    collected,
                    &owner,
                )?;
            }
        }
    }
    Ok(())
}

/// A live Render Result / Viewer image is only a refusal when something that
/// renders actually reads that buffer; unreferenced leftovers and UI editors
/// displaying them are harmless.
fn reject_live_reference(
    r: &mut Rna,
    collected: &Collected,
    image: Option<f64>,
    owner: &str,
) -> Result<(), ExportError> {
    let Some(image) = image else {
        return Ok(());
    };
    if collected.live_images.is_empty() {
        return Ok(());
    }
    let name = r.optional_text(image, "name").closed()?.unwrap_or_default();
    if collected.live_images.contains(&name) {
        return Err(ExportError::reason(LIVE_RESULT)
            .with_detail(format!("{owner} references live image '{name}'")));
    }
    Ok(())
}

/// Record a render-enabled compositor tree and every node group it reaches
/// through group nodes. Trees outside this closure are dormant.
fn mark_compositor_tree(
    r: &mut Rna,
    tree: f64,
    collected: &mut Collected,
    depth: usize,
) -> Result<(), ExportError> {
    if depth > 64 {
        return Err(ExportError::reason(LOCAL_ONLY));
    }
    let name = r.text(tree, "name").closed()?;
    if !collected.active_compositor_trees.insert(name) {
        return Ok(());
    }
    for node in r.optional_items(tree, "nodes").closed()? {
        if let Some(group) = r.optional_pointer(node, "node_tree").closed()? {
            mark_compositor_tree(r, group, collected, depth + 1)?;
        }
    }
    Ok(())
}

fn check_node_trees(
    r: &mut Rna,
    data: f64,
    blend: &Path,
    mode: Mode<'_>,
    collected: &mut Collected,
) -> Result<(), ExportError> {
    for group in r.optional_items(data, "node_groups").closed()? {
        let name = r.text(group, "name").closed()?;
        let kind = r
            .optional_text(group, "bl_idname")
            .closed()?
            .unwrap_or_default();
        let dormant =
            kind == "CompositorNodeTree" && !collected.active_compositor_trees.contains(&name);
        if dormant {
            continue;
        }
        let (base, owner_lib) = id_base(r, group, blend, mode)?;
        let owner = format!("node group '{name}'");
        check_tree(
            r,
            group,
            &base,
            owner_lib.as_deref(),
            mode,
            collected,
            &owner,
        )?;
    }
    for collection in ["materials", "worlds", "lights"] {
        for id in r.optional_items(data, collection).closed()? {
            if !r.flag(id, "use_nodes").closed()? {
                continue;
            }
            let Some(tree) = r.optional_pointer(id, "node_tree").closed()? else {
                continue;
            };
            let (base, owner_lib) = id_base(r, id, blend, mode)?;
            let name = r.text(id, "name").closed()?;
            let label = match collection {
                "materials" => "material",
                "worlds" => "world",
                _ => "light",
            };
            let owner = format!("{label} '{name}'");
            check_tree(
                r,
                tree,
                &base,
                owner_lib.as_deref(),
                mode,
                collected,
                &owner,
            )?;
        }
    }
    for texture in r.optional_items(data, "textures").closed()? {
        let owner = format!(
            "texture '{}'",
            r.optional_text(texture, "name")
                .closed()?
                .unwrap_or_default()
        );
        let image = r.optional_pointer(texture, "image").closed()?;
        reject_live_reference(r, collected, image, &owner)?;
    }
    Ok(())
}

fn check_tree(
    r: &mut Rna,
    tree: f64,
    base: &Path,
    owner_lib: Option<&Path>,
    mode: Mode<'_>,
    collected: &mut Collected,
    owner: &str,
) -> Result<(), ExportError> {
    check_animation(r, tree)?;
    for node in r.optional_items(tree, "nodes").closed()? {
        let kind = r.text(node, "bl_idname").closed()?;
        let node_name = r.optional_text(node, "name").closed()?.unwrap_or_default();
        if kind == "CompositorNodeOutputFile" {
            return Err(ExportError::reason(COMPOSITOR_OUTPUT).with_detail(format!(
                "{owner} node '{node_name}' is an enabled compositor File Output"
            )));
        }
        if let Some(image) = r.optional_pointer(node, "image").closed()? {
            reject_live_reference(
                r,
                collected,
                Some(image),
                &format!("{owner} node '{node_name}'"),
            )?;
        }
        if kind == "ShaderNodeScript" {
            return Err(ExportError::reason(EXTERNAL_OSL));
        }
        if crate::eligibility::is_simulation_node(&kind) {
            return Err(ExportError::reason(SIMULATION));
        }
        if kind == "ShaderNodeTexIES" {
            let ies_mode = r.optional_text(node, "mode").closed()?;
            let raw = r
                .optional_text(node, "filepath")
                .closed()?
                .unwrap_or_default();
            if ies_mode.as_deref() != Some("INTERNAL") && !raw.is_empty() {
                let ies_owner = format!("{owner} node '{node_name}' (IES profile)");
                if let Err(error) = record_asset(
                    &ies_owner,
                    &raw,
                    base,
                    owner_lib.map(Path::to_owned),
                    mode,
                    false,
                    collected,
                ) {
                    // Cycles LightManager::add_ies_from_file passes exactly
                    // the same empty content to add_ies for a missing file
                    // and for an empty filename. Freeze that fallback only
                    // for a proven absence, never for denied/unreadable data.
                    let absent = matches!(mode, Mode::Home)
                        && owner_lib.is_none()
                        && error.reason == MISSING_DATA;
                    let Some(path) =
                        crate::render_inputs::resolve_export_path(&raw, base).filter(|p| {
                            absent
                                && std::fs::symlink_metadata(p)
                                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
                        })
                    else {
                        return Err(error);
                    };
                    collected.assets.insert(path);
                    if collected.absent_ies.insert(raw.clone()) {
                        collected.warnings.push(format!(
                            "{}; preserving Cycles' empty IES profile",
                            error.local_detail().unwrap_or(ies_owner)
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Paths, without touching the filesystem (worker containment)
// ---------------------------------------------------------------------------

/// Resolve a dependency name against its owner's base and require it inside
/// the authorized root. Nothing is statted, canonicalized or opened; the
/// lexical result is the check, and OS isolation remains the backstop.
pub fn resolve_checked(
    raw: &str,
    base: &Path,
    root: Option<&Path>,
) -> Result<PathBuf, &'static str> {
    let Some(path) = crate::render_inputs::resolve_export_path(raw, base) else {
        return Err(MISSING_DATA);
    };
    if !path.is_absolute() {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    let Some(root) = root else {
        return Err(ASSET_OUTSIDE_ROOT);
    };
    if narrow_root(root) && path.starts_with(root) {
        Ok(path)
    } else {
        Err(ASSET_OUTSIDE_ROOT)
    }
}

/// A root that is only the filesystem root would authorize everything. The
/// child passes the per-job materialized input tree, never `/` or a drive.
fn narrow_root(root: &Path) -> bool {
    root.is_absolute()
        && root.parent().is_some()
        && !root
            .components()
            .any(|part| matches!(part, Component::ParentDir))
}

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct Fingerprint {
    filepath: String,
    scene: String,
    frame: i64,
    objects: i64,
    camera: Option<String>,
    render: crate::mirror::RenderState,
}

fn fingerprint(engine: &BlenderEngine) -> Result<Fingerprint, &'static str> {
    let filepath = engine.file_path();
    let render = crate::mirror::RenderState::capture(engine);
    let (scene, frame, objects, camera) = scoped(|| {
        let data = rna::root(0).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        let context = rna::root(1).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        let mut r = Rna::default();
        let scene = r
            .pointer(context, "scene")
            .closed()?
            .ok_or_else(|| ExportError::reason(LOCAL_ONLY))?;
        let name = r.text(scene, "name").closed()?;
        let frame = r.int(scene, "frame_current").closed()?;
        let objects = r.items(data, "objects").closed()?.len() as i64;
        let camera = match r.pointer(scene, "camera").closed()? {
            Some(camera) => Some(r.text(camera, "name").closed()?),
            None => None,
        };
        Ok((name, frame, objects, camera))
    })
    .map_err(|e| e.reason)?;
    Ok(Fingerprint {
        filepath,
        scene,
        frame,
        objects,
        camera,
        render,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_are_a_closed_unique_set() {
        let mut seen = std::collections::BTreeSet::new();
        for reason in REASONS {
            assert!(!reason.is_empty());
            assert!(
                reason.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'),
                "not a closed machine reason: {reason}"
            );
            assert!(seen.insert(*reason), "duplicate reason: {reason}");
        }
        assert!(seen.contains(ASSET_OUTSIDE_ROOT));
        assert!(seen.contains(LOCAL_ONLY));
    }

    #[test]
    fn export_size_is_bounded_and_nonempty() {
        assert_eq!(export_size(0), Err(EMPTY_EXPORT));
        assert_eq!(export_size(1), Ok(()));
        assert_eq!(export_size(2_801_826_229), Ok(()));
        assert_eq!(export_size(17 << 30), Ok(()));
        assert_eq!(export_size(MAX_EXPORT_BYTES), Ok(()));
        assert_eq!(export_size(MAX_EXPORT_BYTES + 1), Err(TOO_LARGE));
    }

    #[test]
    fn an_exportable_object_has_no_unsaved_edit_buffers() {
        assert!(object_mode_exportable("OBJECT"));
        assert!(object_mode_exportable("POSE"));
        for mode in [
            "EDIT",
            "EDIT_MESH",
            "SCULPT",
            "VERTEX_PAINT",
            "WEIGHT_PAINT",
            "TEXTURE_PAINT",
            "PARTICLE_EDIT",
            "",
        ] {
            assert!(!object_mode_exportable(mode), "{mode} must stay local");
        }
    }

    #[test]
    fn only_simple_valid_drivers_pass() {
        assert!(driver_supported(Some("AVERAGE"), false, true));
        assert!(driver_supported(Some("SUM"), false, true));
        assert!(driver_supported(Some("SCRIPTED"), true, true));
        assert!(!driver_supported(Some("SCRIPTED"), false, true));
        assert!(!driver_supported(Some("SCRIPTED"), true, false));
        assert!(!driver_supported(Some("AVERAGE"), true, false));
        assert!(!driver_supported(None, true, true));
    }

    #[cfg(unix)]
    #[test]
    fn a_narrow_root_is_not_the_filesystem_root() {
        assert!(narrow_root(Path::new("/sandbox/in")));
        assert!(!narrow_root(Path::new("/")));
        assert!(!narrow_root(Path::new("relative/in")));
        assert!(!narrow_root(Path::new("/sandbox/../in")));
        // `.` is lexically the same path and is harmless.
        assert!(narrow_root(Path::new("/sandbox/./in")));
    }

    #[cfg(windows)]
    #[test]
    fn a_windows_drive_root_is_not_a_narrow_root() {
        assert!(narrow_root(Path::new("C:\\sandbox\\in")));
        assert!(!narrow_root(Path::new("C:\\")));
    }

    #[cfg(windows)]
    #[test]
    fn windows_paths_stay_inside_the_authorized_root() {
        let root = Path::new("C:\\sandbox\\in");
        let base = Path::new("C:\\sandbox\\in\\b0\\main.blend");
        assert_eq!(
            resolve_checked("C:\\sandbox\\in\\a7\\x.exr", base, Some(root)),
            Ok(PathBuf::from("C:\\sandbox\\in\\a7\\x.exr"))
        );
        assert_eq!(
            resolve_checked("C:\\sandbox\\out\\x.exr", base, Some(root)),
            Err(ASSET_OUTSIDE_ROOT)
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_path_must_resolve_inside_the_authorized_root() {
        let root = Path::new("/sandbox/in");
        let base = Path::new("/sandbox/in/b0/main.blend");
        assert_eq!(
            resolve_checked("/sandbox/in/a7/x.exr", base, Some(root)),
            Ok(PathBuf::from("/sandbox/in/a7/x.exr"))
        );
        assert_eq!(
            resolve_checked("//tex/x.exr", base, Some(root)),
            Ok(PathBuf::from("/sandbox/in/b0/tex/x.exr"))
        );
        assert_eq!(
            resolve_checked("/sandbox/out/x.exr", base, Some(root)),
            Err(ASSET_OUTSIDE_ROOT)
        );
        assert_eq!(
            resolve_checked("/sandbox/in/../out/x.exr", base, Some(root)),
            Err(ASSET_OUTSIDE_ROOT)
        );
        assert_eq!(
            resolve_checked("/sandbox/in-old/x.exr", base, Some(root)),
            Err(ASSET_OUTSIDE_ROOT)
        );
        assert_eq!(
            resolve_checked("relative.exr", base, Some(root)),
            Err(ASSET_OUTSIDE_ROOT)
        );
        assert_eq!(
            resolve_checked("/sandbox/in/x.exr", base, None),
            Err(ASSET_OUTSIDE_ROOT)
        );
        assert_eq!(resolve_checked("", base, Some(root)), Err(MISSING_DATA));
    }
}
