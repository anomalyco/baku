//! Self-contained exact export for the render farm.
//!
//! - [`eligible`] / [`eligible_in_root`] / [`preflight_home`]: determine whether
//!   the live native scene can be exported to farm workers without leaking
//!   sensitive host paths or relying on unsealed local state.
//! - [`seal`] / [`seal_detailed`]: take an exact, uncompressed copy of the
//!   scene (`NativeEngine::file_save_exact`), verify its semantic digest, and
//!   append any staged linked/external assets mapped into safe relative slots.
#![cfg(feature = "farm")]

use crate::render_inputs::{library_chain, record_path};
use ba_blend::{Blend, Value as Record};
use ba_core::dom::drivers::driver_expression_is_simple;
use ba_core::dom::{Kind, NativeEngine};
use std::collections::{BTreeSet, HashSet};
use std::path::{Component, Path, PathBuf};

pub mod fluids;
mod linked;
mod policy;
pub use linked::resolve as resolve_linked;
pub(crate) use linked::{native_relative_slot, project_root, relative_blender_path};
pub use policy::{ExportError, check_home_asset, is_denied_path, sanitize_portable_filename};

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

pub const ASSET_OUTSIDE_ROOT: &str = "asset_outside_root";
pub const LOCAL_ONLY: &str = "local_only";
pub const UNSUPPORTED_DRIVER: &str = "unsupported_driver";
pub const EXTERNAL_OSL: &str = "external_osl";
pub const COMPOSITOR_OUTPUT: &str = "compositor_output";
pub const SIMULATION: &str = "simulation";
pub const CACHE: &str = "cache";
pub const EDIT_BUFFERS: &str = "edit_buffers";
pub const LIBRARY_OVERRIDE: &str = "library_override";
pub const MISSING_DATA: &str = "missing_data";
pub const DIRTY_IMAGE: &str = "dirty_image";
pub const LIVE_RESULT: &str = "live_result";
pub const MEDIA: &str = "media";
pub const VSE: &str = "vse";
pub const ENGINE: &str = "engine";
pub const PROCESS_STATE: &str = "process_state";
pub const RENDER_RUNNING: &str = "render_running";
pub const TOO_LARGE: &str = "too_large";
pub const EMPTY_EXPORT: &str = "empty_export";
pub const SCENE_CHANGED: &str = "scene_changed";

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

const SEAL_NAME: &str = ".sealed.blend";
const MAX_LIBRARY_DEPTH: usize = 64;

// Blender DNA flags verified against Blender 5.x headers.
const DRIVER_FLAG_INVALID: i64 = 1 << 0;
const DRIVER_FLAG_PYTHON_BLOCKED: i64 = 1 << 5;
const DRIVER_FLAG_USE_SELF: i64 = 1 << 6;
const FCURVE_DISABLED: i64 = 1 << 10;
const IMA_USE_VIEWS: i64 = 1 << 14;
const IMA_TYPE_R_RESULT: i64 = 4;
const IMA_TYPE_COMPOSITE: i64 = 5;
const OB_EMPTY: i64 = 0;
const OB_EMPTY_IMAGE: i64 = 8;
const R_DOCOMP: i64 = 1 << 6;
const NTREE_COMPOSIT: i64 = 1;

// Exact Blender 5.3 ModifierType values (matching ba_blend::scene).
const MOD_SOFT_BODY: i64 = 10;
const MOD_PARTICLE_SYSTEM: i64 = 19;
const MOD_PARTICLE_INSTANCE: i64 = 20;
const MOD_EXPLODE: i64 = 21;
const MOD_CLOTH: i64 = 22;
const MOD_FLUID_SIM: i64 = 26;
const MOD_OCEAN: i64 = 39;
const MOD_DYNAMIC_PAINT: i64 = 40;
const MOD_MESH_CACHE: i64 = 46;
const MOD_MESH_SEQUENCE_CACHE: i64 = 52;
const MOD_FLUID: i64 = 56;
const MOD_NODES: i64 = 57;

#[derive(Clone, Copy)]
enum Mode<'a> {
    SelfContained,
    Contained(&'a Path),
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
    /// Root-relative expansions produced by `NativeEngine::external_paths_json`
    /// for root-document IDs whose `id.lib` or parent library already resolved
    /// them against their owning library base.
    root_aliases: BTreeSet<PathBuf>,
    absent_ies: BTreeSet<String>,
    warnings: Vec<String>,
    live_images: BTreeSet<String>,
    active_compositor_trees: BTreeSet<String>,
    visited_libraries: BTreeSet<PathBuf>,
    unused_cache_paths: Vec<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Packed {
    None,
    Empty,
    Present,
}

pub fn eligible(engine: &NativeEngine) -> Result<(), &'static str> {
    eligible_with_mode(engine, Mode::SelfContained, &[])
        .map(drop)
        .map_err(|e| e.reason)
}

pub fn eligible_in_root(engine: &NativeEngine, root: &Path) -> Result<(), &'static str> {
    if !narrow_root(root) {
        return Err(ASSET_OUTSIDE_ROOT);
    }
    eligible_with_mode(engine, Mode::Contained(root), &[])
        .map(drop)
        .map_err(|e| e.reason)
}

pub fn preflight_home(engine: &NativeEngine, frames: &[i32]) -> Result<Vec<String>, ExportError> {
    fluids::Bundle::preflight(engine, frames)
}

pub(super) fn eligible_rooted(
    engine: &NativeEngine,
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

fn object_mode_name(bits: i64) -> &'static str {
    match bits {
        0 => "OBJECT",
        64 => "POSE",
        1 => "EDIT",
        2 => "SCULPT",
        4 => "VERTEX_PAINT",
        8 => "WEIGHT_PAINT",
        16 => "TEXTURE_PAINT",
        32 => "PARTICLE_EDIT",
        _ => "",
    }
}

fn object_mode_exportable(mode: &str) -> bool {
    matches!(mode, "OBJECT" | "POSE")
}

fn driver_supported(kind: Option<&str>, simple: bool, valid: bool) -> bool {
    if !valid {
        return false;
    }
    match kind {
        Some("AVERAGE" | "SUM" | "MIN" | "MAX") => true,
        Some("SCRIPTED" | "PYTHON") => simple,
        _ => false,
    }
}

fn standalone_cache(raw: &str) -> bool {
    Path::new(raw)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("abc"))
}

fn packed_state(rec: Record<'_>) -> Packed {
    for field in ["packedfile", "newpackedfile"] {
        if let Some(pf) = rec.follow(field) {
            let size = pf.int("size").max(0) as u64;
            return if size == 0 {
                Packed::Empty
            } else {
                Packed::Present
            };
        }
    }
    if rec.field("packedfiles").is_some() {
        let mut any = false;
        let mut total = 0u64;
        for entry in rec.list("packedfiles") {
            any = true;
            let size = entry
                .follow("packedfile")
                .map_or(entry.int("size"), |pf| pf.int("size"))
                .max(0) as u64;
            total = total.saturating_add(size);
        }
        if any {
            return if total == 0 {
                Packed::Empty
            } else {
                Packed::Present
            };
        }
    }
    Packed::None
}

fn record_root_alias(raw: &str, root_blend: &Path, collected: &mut Collected) {
    if let Some(p) = crate::render_inputs::resolve_export_path(raw, root_blend) {
        collected.root_aliases.insert(p);
    }
    if root_blend.as_os_str().is_empty()
        && let Some(rest) = raw.strip_prefix("//")
        && let Ok(cwd) = std::env::current_dir()
    {
        collected.root_aliases.insert(crate::normalize_path(&cwd.join(rest)));
    }
}

fn record_asset(
    owner: &str,
    raw: &str,
    owner_base: &Path,
    owner_library: Option<PathBuf>,
    mode: Mode<'_>,
    is_library: bool,
    collected: &mut Collected,
) -> Result<(PathBuf, Option<PathBuf>), ExportError> {
    if raw.is_empty() {
        return Err(ExportError::missing(format!("{owner}: empty filepath")));
    }
    match mode {
        Mode::SelfContained => Err(ExportError::reason(ASSET_OUTSIDE_ROOT)),
        Mode::Contained(root) => {
            let path =
                linked::resolve(raw, owner_base, Some(root)).map_err(ExportError::reason)?;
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
        Mode::Contained(root) => linked::resolve(raw, base, Some(root))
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

fn library_base(
    file: &Blend<'_>,
    lib_old: u64,
    doc_base: &Path,
    doc_owner_lib: Option<&Path>,
    mode: Mode<'_>,
) -> Result<(PathBuf, Option<PathBuf>), ExportError> {
    let owner = file
        .get(lib_old)
        .map(|v| format!("library '{}'", v.id_name()))
        .unwrap_or_else(|| "library".into());
    let chain = library_chain(file, lib_old).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    let mut base = doc_base.to_owned();
    let mut canon = doc_owner_lib.map(Path::to_owned);
    for raw in chain {
        match mode {
            Mode::SelfContained => return Err(ExportError::reason(ASSET_OUTSIDE_ROOT)),
            Mode::Contained(root) => {
                base = linked::resolve(&raw, &base, Some(root)).map_err(ExportError::reason)?;
                canon = None;
            }
            Mode::Home => {
                let resolved = crate::render_inputs::resolve_export_path(&raw, &base).ok_or_else(
                    || {
                        ExportError::missing(format!(
                            "{owner}: empty or unresolved library path '{raw}'"
                        ))
                    },
                )?;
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
    file: &Blend<'_>,
    id: Record<'_>,
    doc_base: &Path,
    doc_owner_lib: Option<&Path>,
    mode: Mode<'_>,
) -> Result<(PathBuf, Option<PathBuf>), ExportError> {
    let lib = id.ptr("id.lib");
    if lib == 0 {
        Ok((doc_base.to_owned(), doc_owner_lib.map(Path::to_owned)))
    } else {
        library_base(file, lib, doc_base, doc_owner_lib, mode)
    }
}

/// True when `id` is a non-placeholder linked data-block stored directly inside
/// the inspected `.blend` rather than as a bare `ID` link placeholder.
fn is_embedded_linked(id: Record<'_>) -> bool {
    id.ptr("id.lib") != 0 && id.ty() != "ID"
}

/// Refuse a non-placeholder linked data-block that carries its own external
/// path inside the inspected `.blend`. Legacy exports relied on linked IDs being
/// saved only as bare `ID` placeholders so path rewrites targeted solely the
/// owning library; embedded linked blocks would leave unrewritten paths in the
/// containing `.blend` (and string-keyed rewrites cannot safely disambiguate
/// them from local paths or differing library/scene slot depths). Run the path
/// policy check first so denied or missing paths keep their specific reason.
fn reject_embedded_linked_path(
    embedded_linked: bool,
    owner: &str,
    raw: &str,
    base: &Path,
    mode: Mode<'_>,
) -> Result<(), ExportError> {
    if !embedded_linked {
        return Ok(());
    }
    check_unsupported_path(owner, raw, base, mode)?;
    Err(ExportError::reason(LOCAL_ONLY).with_detail(format!(
        "{owner} is a linked data-block embedded with its own external path '{raw}'"
    )))
}

fn check_file(
    file: &Blend<'_>,
    id: Record<'_>,
    raw: &str,
    ctx: &InspectCtx<'_>,
    collected: &mut Collected,
    owner: &str,
) -> Result<(), ExportError> {
    match packed_state(id) {
        Packed::Present => Ok(()),
        Packed::Empty => Err(ExportError::missing(format!(
            "{owner}: empty packed payload"
        ))),
        Packed::None => {
            let (base, owner_lib) =
                id_base(file, id, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
            reject_embedded_linked_path(is_embedded_linked(id), owner, raw, &base, ctx.mode)?;
            if ctx.is_root && id.ptr("id.lib") != 0 {
                record_root_alias(raw, ctx.root_blend, collected);
            }
            record_asset(owner, raw, &base, owner_lib, ctx.mode, false, collected)?;
            Ok(())
        }
    }
}

fn check_animation(id: Record<'_>) -> Result<(), ExportError> {
    let Some(adt) = id.follow("adt") else {
        return Ok(());
    };
    for curve in adt.list("drivers") {
        let Some(driver) = curve.follow("driver") else {
            continue;
        };
        let kind = match driver.int("type") {
            0 => Some("AVERAGE"),
            1 => Some("SCRIPTED"),
            2 => Some("SUM"),
            3 => Some("MIN"),
            4 => Some("MAX"),
            _ => None,
        };
        let flag = driver.int("flag");
        let valid = (flag & (DRIVER_FLAG_INVALID | DRIVER_FLAG_PYTHON_BLOCKED)) == 0
            && (curve.int("flag") & FCURVE_DISABLED) == 0;
        let vars: Vec<String> = driver
            .list("variables")
            .map(|v| v.string("name").to_owned())
            .collect();
        let simple = (flag & DRIVER_FLAG_USE_SELF) == 0
            && driver_expression_is_simple(driver.string("expression"), &vars);
        if !driver_supported(kind, simple, valid) {
            return Err(ExportError::reason(UNSUPPORTED_DRIVER));
        }
    }
    Ok(())
}

fn seed_animation(file: &Blend<'_>, adt: Record<'_>) -> bool {
    if adt.list("nla_tracks").next().is_some() {
        return false;
    }
    for curve in adt.list("drivers") {
        if curve.string("rna_path") != "cycles.seed" {
            return false;
        }
    }
    let Some(action) = adt.follow("action") else {
        return true;
    };
    let slot_handle = adt.int("slot_handle");
    let mut found = false;
    // Layered action storage (Blender 4.4+ / 5.x).
    let kf_count = action.int("strip_keyframe_data_array_num").max(0) as usize;
    let kf_ptrs: Vec<u64> = action
        .pointers("strip_keyframe_data_array")
        .take(kf_count)
        .collect();
    if !kf_ptrs.is_empty() {
        let layer_count = action.int("layer_array_num").max(0) as usize;
        for layer_addr in action.pointers("layer_array").take(layer_count) {
            let Some(layer) = file.get(layer_addr) else {
                return false;
            };
            let strip_count = layer.int("strip_array_num").max(0) as usize;
            for strip_addr in layer.pointers("strip_array").take(strip_count) {
                let Some(strip) = file.get(strip_addr) else {
                    return false;
                };
                let idx = strip.int("data_index");
                let Some(&kf_addr) = usize::try_from(idx).ok().and_then(|i| kf_ptrs.get(i)) else {
                    return false;
                };
                let Some(kf) = file.get(kf_addr) else {
                    return false;
                };
                let bag_count = kf.int("channelbag_array_num").max(0) as usize;
                for bag_addr in kf.pointers("channelbag_array").take(bag_count) {
                    let Some(bag) = file.get(bag_addr) else {
                        return false;
                    };
                    if bag.int("slot_handle") != slot_handle {
                        continue;
                    }
                    let fc_count = bag.int("fcurve_array_num").max(0) as usize;
                    for fc_addr in bag.pointers("fcurve_array").take(fc_count) {
                        let Some(fc) = file.get(fc_addr) else {
                            return false;
                        };
                        if fc.string("rna_path") != "cycles.seed" {
                            return false;
                        }
                        found = true;
                    }
                }
            }
        }
        return found;
    }
    // Legacy flat F-curve list.
    for fc in action.list("curves") {
        if fc.string("rna_path") != "cycles.seed" {
            return false;
        }
        found = true;
    }
    found
}

fn scene_cycles_bool(scene: Record<'_>, key: &str) -> bool {
    for root_field in ["id.properties", "id.system_properties"] {
        let Some(root) = scene.follow(root_field) else {
            continue;
        };
        let Some(grp) = root
            .list("data.group")
            .find(|p| p.ty() == "IDProperty" && p.int("type") == 6 && p.string("name") == "cycles")
        else {
            continue;
        };
        if let Some(item) = grp
            .list("data.group")
            .find(|p| p.ty() == "IDProperty" && p.string("name") == key)
        {
            return match item.int("type") {
                1 | 10 => item.int("data.val") != 0,
                2 => item.float("data.val") != 0.0,
                _ => false,
            };
        }
    }
    false
}

fn reject_live_reference(
    collected: &Collected,
    image: Option<Record<'_>>,
    owner: &str,
) -> Result<(), ExportError> {
    if let Some(img) = image {
        let name = img.id_name();
        if collected.live_images.contains(name) {
            return Err(ExportError::reason(LIVE_RESULT).with_detail(format!(
                "{owner} references transient image '{name}'"
            )));
        }
    }
    Ok(())
}

fn compositing_enabled(scene: Record<'_>) -> bool {
    scene.int("r.scemode") & R_DOCOMP != 0
        && (scene.field("use_nodes").is_none() || scene.int("use_nodes") != 0)
}

struct InspectCtx<'a> {
    root_blend: &'a Path,
    doc_base: &'a Path,
    doc_owner_lib: Option<&'a Path>,
    mode: Mode<'a>,
    volumes: &'a [&'a str],
    is_root: bool,
    depth: usize,
}

fn inspect_blend(
    file: &Blend<'_>,
    active_scene_old: Option<u64>,
    ctx: &InspectCtx<'_>,
    collected: &mut Collected,
) -> Result<(), ExportError> {
    if ctx.depth > MAX_LIBRARY_DEPTH {
        return Err(ExportError::reason(LOCAL_ONLY));
    }

    // 1. Check overrides (when self-contained) and drivers on every ID block.
    for block in file.blocks() {
        if block.code == *b"DATA" || block.code == *b"ENDB" || block.code == *b"DNA1" {
            continue;
        }
        let Some(rec) = file.get(block.old) else {
            continue;
        };
        if !ctx.mode.allows_linked()
            && rec.field("id.override_library").is_some()
            && rec.ptr("id.override_library") != 0
        {
            return Err(ExportError::reason(LIBRARY_OVERRIDE));
        }
        check_animation(rec)?;
        if let Some(nt) = rec.follow("nodetree") {
            check_animation(nt)?;
        }
    }

    // 2. Libraries (including parent chain) + queue nested libraries for inspection.
    let mut nested_libs: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
    for lib in file.ids("LI") {
        let owner = format!("library '{}'", lib.id_name());
        match packed_state(lib) {
            Packed::Present => return Err(ExportError::reason(LOCAL_ONLY)),
            Packed::Empty => {
                return Err(ExportError::missing(format!(
                    "{owner}: empty packed payload"
                )));
            }
            Packed::None => {
                let raw_leaf = record_path(lib);
                if ctx.is_root {
                    record_root_alias(&raw_leaf, ctx.root_blend, collected);
                }
                let chain =
                    library_chain(file, lib.old()).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
                let mut base = ctx.doc_base.to_owned();
                let mut owner_lib = ctx.doc_owner_lib.map(Path::to_owned);
                for raw in chain {
                    let (resolved, canon) =
                        record_asset(&owner, &raw, &base, owner_lib, ctx.mode, true, collected)?;
                    nested_libs.push((resolved.clone(), canon.clone()));
                    base = resolved;
                    owner_lib = canon;
                }
            }
        }
    }

    // 3. Images.
    for img in file.ids("IM") {
        let name = img.id_name().to_owned();
        let source = img.int("source");
        let kind = img.int("type");
        if source == 5 || kind == IMA_TYPE_R_RESULT || kind == IMA_TYPE_COMPOSITE {
            collected.live_images.insert(name);
            continue;
        }
        if source == 4 {
            continue;
        }
        let owner = format!("image '{name}'");
        if img.int("flag") & IMA_USE_VIEWS != 0 {
            return Err(ExportError::reason(MEDIA));
        }
        let raw = record_path(img);
        if ctx.is_root && img.ptr("id.lib") != 0 && !raw.is_empty() {
            record_root_alias(&raw, ctx.root_blend, collected);
        }
        match source {
            2 | 3 | 6 => {
                if packed_state(img) == Packed::None {
                    let (base, _) =
                        id_base(file, img, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
                    check_unsupported_path(&owner, &raw, &base, ctx.mode)?;
                }
                return Err(ExportError::reason(MEDIA));
            }
            1 => {
                check_file(file, img, &raw, ctx, collected, &owner)?;
            }
            _ => return Err(ExportError::reason(LOCAL_ONLY)),
        }
    }

    // 4. Media: fonts (VF), sounds (SO), volumes (VO), movieclips (MC), cache_files (CF).
    for font in file.ids("VF") {
        let raw = record_path(font);
        if raw.is_empty() || raw == "<builtin>" || raw == ".Bfont" {
            continue;
        }
        let owner = format!("font '{}'", font.id_name());
        check_file(file, font, &raw, ctx, collected, &owner)?;
    }
    for sound in file.ids("SO") {
        let raw = record_path(sound);
        let owner = format!("sound '{}'", sound.id_name());
        check_file(file, sound, &raw, ctx, collected, &owner)?;
    }
    for volume in file.ids("VO") {
        if volume.ty() != "Volume" {
            continue;
        }
        let raw = record_path(volume);
        if raw.is_empty() {
            continue;
        }
        let name = volume.id_name().to_owned();
        if raw.to_ascii_lowercase().ends_with(".vdb") && packed_state(volume) == Packed::None {
            if ctx.is_root {
                record_root_alias(&raw, ctx.root_blend, collected);
            }
            if ctx.volumes.contains(&name.as_str()) && volume.ptr("id.lib") == 0 {
                continue;
            }
            return Err(ExportError::reason(CACHE).with_detail(format!(
                "external VDB volume '{name}' cannot be bound on farm workers yet"
            )));
        }
        let owner = format!("volume '{name}'");
        check_file(file, volume, &raw, ctx, collected, &owner)?;
        if volume.int("is_sequence") != 0 {
            return Err(ExportError::reason(MEDIA));
        }
    }
    if let Some(clip) = file.ids("MC").next() {
        let owner = format!("movie clip '{}'", clip.id_name());
        let raw = record_path(clip);
        if raw.is_empty() {
            return Err(ExportError::missing(format!("{owner}: empty filepath")));
        }
        if packed_state(clip) != Packed::Present {
            let (base, _) = id_base(file, clip, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
            check_unsupported_path(&owner, &raw, &base, ctx.mode)?;
        }
        return Err(ExportError::reason(MEDIA));
    }
    for cache in file.ids("CF") {
        if !ctx.mode.allows_linked()
            || cache.int("is_sequence") != 0
            || cache.list("layers").next().is_some()
        {
            return Err(ExportError::reason(CACHE));
        }
        let raw = record_path(cache);
        if !standalone_cache(&raw) {
            return Err(ExportError::reason(CACHE));
        }
        let owner = format!("cache file '{}'", cache.id_name());
        let (base, owner_lib) = id_base(file, cache, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
        reject_embedded_linked_path(is_embedded_linked(cache), &owner, &raw, &base, ctx.mode)?;
        if ctx.is_root && cache.ptr("id.lib") != 0 {
            record_root_alias(&raw, ctx.root_blend, collected);
        }
        record_asset(&owner, &raw, &base, owner_lib, ctx.mode, false, collected)?;
    }

    // 5. Objects: modes, image empties, modifiers, particle systems.
    for ob in file.ids("OB") {
        let ob_name = ob.id_name().to_owned();
        if ob.int("type") == OB_EMPTY && ob.int("empty_drawtype") == OB_EMPTY_IMAGE {
            reject_live_reference(collected, ob.follow("data"), &format!("object '{ob_name}'"))?;
        }
        if !object_mode_exportable(object_mode_name(ob.int("mode"))) {
            return Err(ExportError::reason(EDIT_BUFFERS));
        }
        for md in ob.list("modifiers") {
            let ty = md.int("modifier.type");
            if ty == MOD_OCEAN && md.field("cached").is_some() && md.int("cached") == 0 {
                let raw = md.string("cachepath");
                if let Some(p) = crate::render_inputs::resolve_export_path(raw, ctx.doc_base) {
                    collected.unused_cache_paths.push(p);
                }
                continue;
            }
            if ctx.mode.allows_linked() {
                if ty == MOD_MESH_CACHE {
                    let (base, owner_lib) =
                        id_base(file, ob, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
                    let raw = md.string("filepath");
                    let mod_name = md.string("modifier.name");
                    let owner =
                        format!("object '{ob_name}' modifier '{mod_name}' (mesh cache)");
                    reject_embedded_linked_path(is_embedded_linked(ob), &owner, raw, &base, ctx.mode)?;
                    record_asset(&owner, raw, &base, owner_lib, ctx.mode, false, collected)?;
                    continue;
                }
                if ty == MOD_MESH_SEQUENCE_CACHE {
                    continue;
                }
            }
            if matches!(
                ty,
                MOD_SOFT_BODY
                    | MOD_PARTICLE_SYSTEM
                    | MOD_PARTICLE_INSTANCE
                    | MOD_EXPLODE
                    | MOD_CLOTH
                    | MOD_FLUID_SIM
                    | MOD_OCEAN
                    | MOD_DYNAMIC_PAINT
                    | MOD_MESH_CACHE
                    | MOD_MESH_SEQUENCE_CACHE
                    | MOD_FLUID
            ) {
                return Err(ExportError::reason(SIMULATION));
            }
            if ty == MOD_NODES && md.int("bakes_num") > 0 {
                return Err(ExportError::reason(CACHE));
            }
        }
        if ob.list("particlesystem").next().is_some() {
            return Err(ExportError::reason(SIMULATION));
        }
    }

    // 6. Scenes (root document only).
    if ctx.is_root
        && let Some(active_old) = active_scene_old
    {
        let active = file
            .get(active_old)
            .ok_or_else(|| ExportError::reason(LOCAL_ONLY))?;
        let scenes: Vec<Record<'_>> =
            if compositing_enabled(active) || active.ptr("set") != 0 {
                file.ids("SC").collect()
            } else {
                vec![active]
            };
        for scene in scenes {
            if let Some(adt) = scene.follow("adt")
                && !seed_animation(file, adt)
            {
                return Err(ExportError::reason("scene_action"));
            }
            if scene.string("r.engine") != "CYCLES" {
                return Err(ExportError::reason(ENGINE));
            }
            if scene_cycles_bool(scene, "use_osl") || scene_cycles_bool(scene, "shading_system") {
                return Err(ExportError::reason(EXTERNAL_OSL));
            }
            if scene.ptr("rigidbody_world") != 0 {
                return Err(ExportError::reason(SIMULATION));
            }
            if let Some(ed) = scene.follow("ed")
                && ed.list("seqbase").next().is_some()
            {
                return Err(ExportError::reason(VSE));
            }
            if compositing_enabled(scene) {
                let mut seen_trees = HashSet::new();
                let mut pending = Vec::new();
                for effect in scene.list("compositor_effects") {
                    if let Some(tree) = effect.follow("node_group") {
                        pending.push(tree);
                    }
                }
                if let Some(tree) = scene.follow("compositing_node_group") {
                    pending.push(tree);
                }
                if let Some(tree) = scene.follow("nodetree") {
                    pending.push(tree);
                }
                let (base, owner_lib) =
                    id_base(file, scene, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
                let scene_embedded = is_embedded_linked(scene);
                let scene_owner = format!("scene '{}'", scene.id_name());
                while let Some(tree) = pending.pop() {
                    if tree.ty() != "bNodeTree" || !seen_trees.insert(tree.old()) {
                        continue;
                    }
                    let tname = tree.id_name();
                    if !tname.is_empty() {
                        collected.active_compositor_trees.insert(tname.to_owned());
                    }
                    let (tree_base, tree_owner_lib, tree_embedded) = if is_embedded_linked(tree) {
                        let (tb, tol) =
                            id_base(file, tree, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
                        (tb, tol, true)
                    } else {
                        (base.clone(), owner_lib.clone(), scene_embedded)
                    };
                    check_tree(
                        tree,
                        &tree_base,
                        tree_owner_lib.as_deref(),
                        tree_embedded,
                        ctx.mode,
                        collected,
                        &scene_owner,
                    )?;
                    for node in tree.list("nodes") {
                        if let Some(sub) = node.follow("id")
                            && sub.ty() == "bNodeTree"
                        {
                            pending.push(sub);
                        }
                    }
                }
            }
        }
    }

    // 7. Node trees and textures.
    for group in file.ids("NT") {
        let name = group.id_name().to_owned();
        let is_comp = group.int("type") == NTREE_COMPOSIT
            || group.string("idname") == "CompositorNodeTree";
        if is_comp && !collected.active_compositor_trees.contains(&name) {
            continue;
        }
        let (base, owner_lib) = id_base(file, group, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
        check_tree(
            group,
            &base,
            owner_lib.as_deref(),
            is_embedded_linked(group),
            ctx.mode,
            collected,
            &format!("node group '{name}'"),
        )?;
    }
    for (code, label) in [("MA", "material"), ("WO", "world"), ("LA", "light")] {
        for id in file.ids(code) {
            if id.field("use_nodes").is_some() && id.int("use_nodes") == 0 {
                continue;
            }
            let Some(tree) = id.follow("nodetree") else {
                continue;
            };
            let (base, owner_lib) = id_base(file, id, ctx.doc_base, ctx.doc_owner_lib, ctx.mode)?;
            check_tree(
                tree,
                &base,
                owner_lib.as_deref(),
                is_embedded_linked(id),
                ctx.mode,
                collected,
                &format!("{label} '{}'", id.id_name()),
            )?;
        }
    }
    for tex in file.ids("TE") {
        reject_live_reference(
            collected,
            tex.follow("ima"),
            &format!("texture '{}'", tex.id_name()),
        )?;
    }

    // 8. Recursively inspect uncompressed linked libraries so their nested
    //    libraries and assets are collected under their owning library base.
    for (lib_resolved, lib_canon) in nested_libs {
        let visit_key = lib_canon.clone().unwrap_or_else(|| lib_resolved.clone());
        if !collected.visited_libraries.insert(visit_key.clone()) {
            continue;
        }
        let lib_file = match std::fs::File::open(&visit_key) {
            Ok(f) => f,
            Err(_) => {
                // In Contained mode on tests that validate lexical paths without
                // writing dummy linked files on disk, allow skipping unreadable
                // libraries only when absent; Bundle::recheck verifies file existence.
                if matches!(ctx.mode, Mode::Contained(_)) {
                    continue;
                }
                return Err(ExportError::reason(MISSING_DATA));
            }
        };
        let lib_len = lib_file
            .metadata()
            .map_err(|_| ExportError::reason(MISSING_DATA))?
            .len();
        if lib_len < 7 {
            return Err(ExportError::reason(LOCAL_ONLY));
        }
        // SAFETY: read-only inspection of a linked `.blend` library; avoids
        // allocating a multi-gigabyte anonymous heap copy during farm export.
        let bytes = unsafe { memmap2::Mmap::map(&lib_file) }
            .map_err(|_| ExportError::reason(MISSING_DATA))?;
        if !bytes.starts_with(b"BLENDER") {
            return Err(ExportError::reason(LOCAL_ONLY));
        }
        let sub_blend = Blend::parse(&bytes).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
        let sub_ctx = InspectCtx {
            root_blend: ctx.root_blend,
            doc_base: &lib_resolved,
            doc_owner_lib: lib_canon.as_deref(),
            mode: ctx.mode,
            volumes: ctx.volumes,
            is_root: false,
            depth: ctx.depth + 1,
        };
        inspect_blend(&sub_blend, None, &sub_ctx, collected)?;
    }

    Ok(())
}

fn check_tree(
    tree: Record<'_>,
    base: &Path,
    owner_lib: Option<&Path>,
    embedded_linked: bool,
    mode: Mode<'_>,
    collected: &mut Collected,
    owner: &str,
) -> Result<(), ExportError> {
    check_animation(tree)?;
    for node in tree.list("nodes") {
        let idname = node.string("idname");
        let node_name = node.string("name");
        if idname == "CompositorNodeOutputFile" {
            return Err(ExportError::reason(COMPOSITOR_OUTPUT).with_detail(format!(
                "{owner} node '{node_name}' is an enabled compositor File Output"
            )));
        }
        if let Some(target) = node.follow("id")
            && target.ty() == "Image"
        {
            reject_live_reference(collected, Some(target), &format!("{owner} node '{node_name}'"))?;
        }
        if idname == "ShaderNodeScript" {
            return Err(ExportError::reason(EXTERNAL_OSL));
        }
        if matches!(
            idname,
            "GeometryNodeSimulationOutput" | "GeometryNodeBake"
        ) {
            return Err(ExportError::reason(SIMULATION));
        }
        if idname == "ShaderNodeTexIES"
            && let Some(storage) = node.follow("storage")
            && storage.int("mode") != 0
        {
            let raw = storage.string("filepath");
            if !raw.is_empty() {
                let ies_owner = format!("{owner} node '{node_name}' (IES profile)");
                reject_embedded_linked_path(embedded_linked, &ies_owner, raw, base, mode)?;
                if let Err(error) = record_asset(
                    &ies_owner,
                    raw,
                    base,
                    owner_lib.map(Path::to_owned),
                    mode,
                    false,
                    collected,
                ) {
                    let absent = matches!(mode, Mode::Home)
                        && owner_lib.is_none()
                        && error.reason == MISSING_DATA;
                    let Some(path) =
                        crate::render_inputs::resolve_export_path(raw, base).filter(|p| {
                            absent
                                && std::fs::symlink_metadata(p)
                                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
                        })
                    else {
                        return Err(error);
                    };
                    collected.assets.insert(path);
                    if collected.absent_ies.insert(raw.to_owned()) {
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

fn eligible_with_mode(
    engine: &NativeEngine,
    mode: Mode<'_>,
    volumes: &[&str],
) -> Result<Collected, ExportError> {
    let blend = PathBuf::from(engine.file_path());
    let file = engine.document();
    let scene_handle = engine
        .active_scene()
        .map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    let mut collected = Collected::default();
    if let Ok(canon) = std::fs::canonicalize(&blend) {
        collected.visited_libraries.insert(canon);
    }
    let ctx = InspectCtx {
        root_blend: &blend,
        doc_base: &blend,
        doc_owner_lib: None,
        mode,
        volumes,
        is_root: true,
        depth: 0,
    };
    inspect_blend(file, Some(scene_handle.old()), &ctx, &mut collected)?;

    // External paths backstop from the engine's own walk.
    let paths_json = engine
        .external_paths_json()
        .map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    let paths: Vec<String> =
        serde_json::from_str(&paths_json).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    for path in paths {
        if let Some(i) = collected
            .unused_cache_paths
            .iter()
            .position(|p| p == Path::new(&path))
        {
            collected.unused_cache_paths.swap_remove(i);
            continue;
        }
        let norm = crate::normalize_path(Path::new(&path));
        if collected.assets.contains(&norm) || collected.root_aliases.contains(&norm) {
            continue;
        }
        if matches!(mode, Mode::Home)
            && let Ok(canon) = std::fs::canonicalize(&norm)
            && (collected.assets.contains(&canon) || collected.root_aliases.contains(&canon))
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
            if let Err(err) = policy::check_home_asset(&norm, true)
                && matches!(err.reason, ASSET_OUTSIDE_ROOT | MISSING_DATA)
            {
                return Err(err);
            }
            return Err(ExportError::denied(norm));
        }
        return Err(ExportError::reason(ASSET_OUTSIDE_ROOT));
    }

    Ok(collected)
}

pub fn seal(engine: &NativeEngine, scratch: &Path) -> Result<memmap2::Mmap, &'static str> {
    seal_detailed(engine, scratch).map_err(|e| e.reason)
}

pub fn seal_detailed(
    engine: &NativeEngine,
    scratch: &Path,
) -> Result<memmap2::Mmap, ExportError> {
    let plan = linked::Plan::capture(engine, &[])?;
    let bytes = exact(engine, scratch).map_err(ExportError::reason)?;
    plan.seal(bytes, scratch)
}

fn exact(engine: &NativeEngine, scratch: &Path) -> Result<memmap2::Mmap, &'static str> {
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
    crate::blend_digest::verify_farm_save(&bytes, &BTreeSet::new())
        .map_err(|_| "unverified_digest")?;
    Ok(bytes)
}

/// Compress an uncompressed `.blend` stream into independent seekable zstd
/// frames (2 MiB of input per frame) plus Blender's seek table footer.
/// Returns the original mapping unchanged when the result would not be
/// strictly smaller.
pub(super) fn compress_blend_zstd(
    raw: memmap2::Mmap,
    scratch: &Path,
) -> Result<memmap2::Mmap, ExportError> {
    use ruzstd::encoding::{CompressionLevel, compress_to_vec};
    use std::io::Write;

    const FRAME_SIZE: usize = 2 * 1024 * 1024;
    if raw.is_empty() || !raw.starts_with(b"BLENDER") {
        return Ok(raw);
    }
    let frames: Vec<&[u8]> = raw.chunks(FRAME_SIZE).collect();
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let file = tempfile::tempfile_in(scratch)
        .map_err(|_| ExportError::reason("export_open_failed"))?;
    let mut writer = std::io::BufWriter::with_capacity(1 << 20, file);
    let mut entries: Vec<(u32, u32)> = Vec::with_capacity(frames.len());
    let mut total_written = 0u64;
    for batch in frames.chunks(workers) {
        let compressed: Vec<Option<Vec<u8>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = batch
                .iter()
                .map(|slice| {
                    scope.spawn(move || {
                        std::panic::catch_unwind(|| {
                            compress_to_vec(*slice, CompressionLevel::Fastest)
                        })
                        .ok()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().ok().flatten()).collect()
        });
        for (slice, bytes) in batch.iter().zip(compressed) {
            let bytes = bytes.ok_or_else(|| ExportError::reason("export_open_failed"))?;
            let compressed_len =
                u32::try_from(bytes.len()).map_err(|_| ExportError::reason(TOO_LARGE))?;
            let slice_len =
                u32::try_from(slice.len()).map_err(|_| ExportError::reason(TOO_LARGE))?;
            writer
                .write_all(&bytes)
                .map_err(|_| ExportError::reason("export_open_failed"))?;
            total_written += bytes.len() as u64;
            entries.push((compressed_len, slice_len));
        }
    }
    if entries.len() >= 4
        && let Some(table_len) = entries
            .len()
            .checked_mul(8)
            .and_then(|v| v.checked_add(9))
            .and_then(|v| u32::try_from(v).ok())
    {
        writer
            .write_all(&[0x5e, 0x2a, 0x4d, 0x18])
            .map_err(|_| ExportError::reason("export_open_failed"))?;
        writer
            .write_all(&table_len.to_le_bytes())
            .map_err(|_| ExportError::reason("export_open_failed"))?;
        for (compressed_len, slice_len) in &entries {
            writer
                .write_all(&compressed_len.to_le_bytes())
                .map_err(|_| ExportError::reason("export_open_failed"))?;
            writer
                .write_all(&slice_len.to_le_bytes())
                .map_err(|_| ExportError::reason("export_open_failed"))?;
        }
        writer
            .write_all(&(entries.len() as u32).to_le_bytes())
            .map_err(|_| ExportError::reason("export_open_failed"))?;
        writer
            .write_all(&[0, 0xb1, 0xea, 0x92, 0x8f])
            .map_err(|_| ExportError::reason("export_open_failed"))?;
        total_written += table_len as u64 + 8;
    }
    writer
        .flush()
        .map_err(|_| ExportError::reason("export_open_failed"))?;
    if total_written >= raw.len() as u64 {
        return Ok(raw);
    }
    let file = writer
        .into_inner()
        .map_err(|_| ExportError::reason("export_open_failed"))?;
    // SAFETY: private anonymous staging file; no writes after mapping.
    unsafe { memmap2::Mmap::map(&file) }.map_err(|_| ExportError::reason("export_map_failed"))
}

pub fn metal_texture_warnings(engine: &NativeEngine) -> Vec<String> {
    const LIMIT: u32 = 16_384;
    let mut warnings = Vec::new();
    for handle in engine.items(Kind::Image) {
        let Ok(value) = engine.value(handle) else {
            continue;
        };
        let name = value.id_name().to_owned();
        let dims = engine
            .image_packed_bytes(handle)
            .ok()
            .flatten()
            .and_then(|bytes| ba_imaging::texture_cap::encoded_dimensions(&bytes).ok())
            .or_else(|| {
                let w = value.int("gen_x").max(0) as u32;
                let h = value.int("gen_y").max(0) as u32;
                (w > 0 && h > 0).then_some((w, h))
            });
        if let Some((w, h)) = dims
            && (w > LIMIT || h > LIMIT)
        {
            warnings.push(format!(
                "{name} ({w}x{h}) exceeds Metal {LIMIT} px texture limit; resize to <={LIMIT} px for Mac GPU workers"
            ));
        }
    }
    warnings.truncate(8);
    warnings
}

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

fn narrow_root(root: &Path) -> bool {
    root.is_absolute()
        && root.parent().is_some()
        && !root
            .components()
            .any(|part| matches!(part, Component::ParentDir))
}

#[derive(Debug, PartialEq)]
struct Fingerprint {
    filepath: String,
    revision: u64,
    scene: String,
    frame: i32,
    objects: usize,
    camera: Option<String>,
}

fn fingerprint(engine: &NativeEngine) -> Result<Fingerprint, &'static str> {
    let scene_handle = engine.active_scene().map_err(|_| LOCAL_ONLY)?;
    let scene = engine.value(scene_handle).map_err(|_| LOCAL_ONLY)?;
    let name = scene.id_name().to_owned();
    let frame = engine.frame();
    let objects = engine.items(Kind::Object).len();
    let camera = scene
        .follow("camera")
        .map(|c| c.id_name().to_owned())
        .filter(|s| !s.is_empty());
    Ok(Fingerprint {
        filepath: engine.file_path(),
        revision: engine.snapshot().revision(),
        scene: name,
        frame,
        objects,
        camera,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_blend::Block;
    use ba_core::dom::ResetSpec;

    fn cycles_engine() -> NativeEngine {
        let mut eng = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
        eng.rna_set_str("scene.render.engine", "CYCLES").unwrap();
        eng
    }

    fn write_cstr(dst: &mut [u8], text: &str) {
        let bytes = text.as_bytes();
        let n = bytes.len().min(dst.len().saturating_sub(1));
        dst[..n].copy_from_slice(&bytes[..n]);
    }

    fn insert_block(raw: &mut Vec<u8>, code: [u8; 4], ty: &str, fill: impl FnOnce(&ba_blend::Dna, usize, &mut [u8])) -> u64 {
        let base = Blend::parse(raw).unwrap();
        let (dna, header) = (base.dna(), base.header());
        let sdna = dna.find(ty).unwrap_or_else(|| panic!("no struct {ty}"));
        let size = dna.structure(sdna).unwrap().size;
        let old = base.blocks().iter().map(|b| b.old).max().unwrap_or(0) + 0x2000;
        let mut payload = vec![0u8; size];
        fill(dna, sdna, &mut payload);
        let mut inserted = Block {
            code,
            old,
            sdna,
            count: 1,
            len: size,
            start: 0,
        }
        .encode(header)
        .unwrap();
        inserted.extend_from_slice(&payload);
        let dna_blk = base.blocks().iter().find(|b| b.code == *b"DNA1").unwrap();
        let at = dna_blk.start - header.block_size();
        raw.splice(at..at, inserted);
        old
    }

    fn set_id_name(dna: &ba_blend::Dna, payload: &mut [u8], name: &str) {
        let id = dna.find("ID").unwrap();
        let f = dna.field(id, "name").unwrap();
        write_cstr(&mut payload[f.offset..f.offset + f.size], name);
    }

    fn set_id_path(dna: &ba_blend::Dna, sdna: usize, payload: &mut [u8], path: &str) {
        let f = dna
            .field(sdna, "filepath")
            .or_else(|| dna.field(sdna, "name"))
            .unwrap();
        write_cstr(&mut payload[f.offset..f.offset + f.size], path);
    }

    #[test]
    fn reasons_are_a_closed_unique_set() {
        let mut seen = BTreeSet::new();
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
        assert_eq!(export_size(MAX_EXPORT_BYTES), Ok(()));
        assert_eq!(export_size(MAX_EXPORT_BYTES + 1), Err(TOO_LARGE));
    }

    #[test]
    fn an_exportable_object_has_no_unsaved_edit_buffers() {
        assert!(object_mode_exportable("OBJECT"));
        assert!(object_mode_exportable("POSE"));
        for mode in [
            "EDIT",
            "SCULPT",
            "VERTEX_PAINT",
            "WEIGHT_PAINT",
            "TEXTURE_PAINT",
            "",
        ] {
            assert!(!object_mode_exportable(mode));
        }
    }

    #[test]
    fn only_simple_valid_drivers_pass() {
        assert!(driver_supported(Some("AVERAGE"), false, true));
        assert!(driver_supported(Some("SCRIPTED"), true, true));
        assert!(!driver_supported(Some("SCRIPTED"), false, true));
        assert!(!driver_supported(Some("AVERAGE"), true, false));
    }

    #[test]
    fn composition_stages_are_not_standalone_caches() {
        for ext in ["usd", "usda", "usdc", "usdz", "USD", "unknown"] {
            assert!(!standalone_cache(&format!("//props/floor.{ext}")));
        }
        assert!(standalone_cache("//props/floor.ABC"));
    }

    #[cfg(unix)]
    #[test]
    fn a_narrow_root_is_not_the_filesystem_root() {
        assert!(narrow_root(Path::new("/sandbox/in")));
        assert!(!narrow_root(Path::new("/")));
        assert!(!narrow_root(Path::new("relative/in")));
        assert!(!narrow_root(Path::new("/sandbox/../in")));
        assert!(narrow_root(Path::new("/sandbox/./in")));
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
        assert_eq!(resolve_checked("", base, Some(root)), Err(MISSING_DATA));
    }

    #[test]
    fn cycles_factory_scene_seals_cleanly() {
        let eng = cycles_engine();
        eligible(&eng).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let sealed = seal(&eng, dir.path()).unwrap();
        assert!(sealed.starts_with(b"BLENDER"));
    }

    #[test]
    fn fonts_sounds_and_nested_library_assets_are_collected_with_owning_library() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let shots = root.join("shots");
        let lib_dir = root.join("assets");
        let tex_dir = lib_dir.join("tex");
        std::fs::create_dir_all(&shots).unwrap();
        std::fs::create_dir_all(&tex_dir).unwrap();
        let font_path = shots.join("title.ttf");
        let sound_path = shots.join("boom.wav");
        let nested_tex = tex_dir.join("skin.png");
        let lib_blend = lib_dir.join("rig.blend");
        let root_blend = shots.join("main.blend");
        std::fs::write(&font_path, b"ttf").unwrap();
        std::fs::write(&sound_path, b"wav").unwrap();
        std::fs::write(&nested_tex, b"png").unwrap();

        // Build linked library containing an external image //tex/skin.png.
        let mut lib_eng = cycles_engine();
        let img = lib_eng.create(Kind::Image, "Skin").unwrap();
        lib_eng.set_image_filepath(img, "//tex/skin.png").unwrap();
        std::fs::write(&lib_blend, lib_eng.exact_save()).unwrap();

        // Build root blend referencing //title.ttf, //boom.wav, and //../assets/rig.blend.
        let eng = cycles_engine();
        let mut raw = eng.document().as_bytes().to_vec();
        insert_block(&mut raw, [b'V', b'F', 0, 0], "VFont", |dna, sdna, p| {
            set_id_name(dna, p, "VFTitle");
            set_id_path(dna, sdna, p, "//title.ttf");
        });
        insert_block(&mut raw, [b'S', b'O', 0, 0], "bSound", |dna, sdna, p| {
            set_id_name(dna, p, "SOBoom");
            set_id_path(dna, sdna, p, "//boom.wav");
        });
        insert_block(&mut raw, [b'L', b'I', 0, 0], "Library", |dna, sdna, p| {
            set_id_name(dna, p, "LIrig.blend");
            set_id_path(dna, sdna, p, "//../assets/rig.blend");
        });
        let mut patched = NativeEngine::from_bytes(&raw).unwrap();
        patched
            .file_set_filepath(Some(root_blend.to_str().unwrap()))
            .unwrap();

        // SelfContained refuses external library/assets.
        assert_eq!(eligible(&patched), Err(ASSET_OUTSIDE_ROOT));

        // Home mode collects font, sound, library, and the nested library texture
        // under owner_library = Some(lib_blend).
        let collected = eligible_with_mode(&patched, Mode::Home, &[]).unwrap();
        assert!(collected.assets.contains(&font_path));
        assert!(collected.assets.contains(&sound_path));
        assert!(collected.assets.contains(&lib_blend));
        let skin_ref = collected
            .refs
            .iter()
            .find(|r| r.canonical == nested_tex)
            .expect("nested texture collected");
        assert_eq!(skin_ref.owner_library.as_deref(), Some(lib_blend.as_path()));
        assert_eq!(skin_ref.owner_base, lib_blend);

        // Contained mode accepts // paths inside root via linked::resolve.
        eligible_in_root(&patched, &root).unwrap();
    }

    #[test]
    fn contained_mode_rejects_absolute_image_path_via_linked_resolve() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let blend = root.join("main.blend");
        let tex = root.join("tex.png");
        std::fs::write(&tex, b"png").unwrap();
        let mut eng = cycles_engine();
        let img = eng.create(Kind::Image, "Abs").unwrap();
        eng.set_image_filepath(img, tex.to_str().unwrap()).unwrap();
        eng.file_set_filepath(Some(blend.to_str().unwrap())).unwrap();
        assert_eq!(eligible_in_root(&eng, &root), Err(ASSET_OUTSIDE_ROOT));
    }

    #[test]
    fn rejects_unsupported_driver_scene_action_rigidbody_and_particles() {
        // 1. Particle system modifier (19) -> SIMULATION; Remesh (41) -> Ok.
        let mut eng = cycles_engine();
        let cube = eng.find(Kind::Object, "Cube").unwrap();
        eng.create_modifier(cube, "REMESH", "Remesh").unwrap();
        eligible(&eng).unwrap();
        eng.create_modifier(cube, "PARTICLE_SYSTEM", "Particles")
            .unwrap();
        assert_eq!(eligible(&eng), Err(SIMULATION));

        // 2. Invalid / non-simple driver -> UNSUPPORTED_DRIVER; simple driver -> Ok.
        let mut eng = cycles_engine();
        let cube = eng.find(Kind::Object, "Cube").unwrap();
        let curves = eng.driver_add(cube, "location", 0).unwrap();
        eng.driver_set_expression(curves[0], "frame * 2.0").unwrap();
        eligible(&eng).unwrap();
        let mut raw = eng.document().as_bytes().to_vec();
        let (blk, expr_off, expr_sz) = {
            let base = Blend::parse(&raw).unwrap();
            let dna = base.dna();
            let cd_sdna = dna.find("ChannelDriver").unwrap();
            let expr_f = dna.field(cd_sdna, "expression").unwrap();
            let blk = base
                .blocks()
                .iter()
                .find(|b| b.sdna == cd_sdna)
                .unwrap()
                .start;
            (blk, expr_f.offset, expr_f.size)
        };
        raw[blk + expr_off..blk + expr_off + expr_sz].fill(0);
        write_cstr(
            &mut raw[blk + expr_off..blk + expr_off + expr_sz],
            "__import__('os').getcwd()",
        );
        let bad_driver = NativeEngine::from_bytes(&raw).unwrap();
        assert_eq!(eligible(&bad_driver), Err(UNSUPPORTED_DRIVER));

        // 3. Scene action (non-cycles.seed) -> "scene_action".
        let mut eng = cycles_engine();
        let scene = eng.active_scene().unwrap();
        eng.keyframe_insert(scene, "render.fps", -1, Some(1.0))
            .unwrap();
        assert_eq!(eligible(&eng), Err("scene_action"));

        // 4. Scene rigidbody_world -> SIMULATION.
        let eng = cycles_engine();
        let mut raw = eng.document().as_bytes().to_vec();
        let rbw_old = insert_block(&mut raw, *b"DATA", "RigidBodyWorld", |_, _, _| {});
        let (sc_blk, f_off, ptr_sz) = {
            let base = Blend::parse(&raw).unwrap();
            let dna = base.dna();
            let ptr_sz = base.header().pointer_size;
            let sc = base.ids("SC").next().unwrap();
            let sc_blk = base.block(sc.old()).unwrap().start;
            let sc_sdna = dna.find("Scene").unwrap();
            let f = dna.field(sc_sdna, "rigidbody_world").unwrap();
            (sc_blk, f.offset, ptr_sz)
        };
        raw[sc_blk + f_off..sc_blk + f_off + ptr_sz]
            .copy_from_slice(&rbw_old.to_le_bytes()[..ptr_sz]);
        let rbw_eng = NativeEngine::from_bytes(&raw).unwrap();
        assert_eq!(eligible(&rbw_eng), Err(SIMULATION));

        // 5. External VDB volume -> CACHE (not ASSET_OUTSIDE_ROOT).
        let eng = cycles_engine();
        let mut raw = eng.document().as_bytes().to_vec();
        insert_block(&mut raw, [b'V', b'O', 0, 0], "Volume", |dna, sdna, p| {
            set_id_name(dna, p, "VOMist");
            set_id_path(dna, sdna, p, "//mist.vdb");
        });
        let vdb_eng = NativeEngine::from_bytes(&raw).unwrap();
        assert_eq!(eligible(&vdb_eng), Err(CACHE));
    }

    #[test]
    fn refuses_root_resident_linked_image_and_cache_before_sealing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let shots = root.join("shots");
        let lib_dir = root.join("assets");
        let tex_dir = lib_dir.join("tex");
        let outside = root.join("outside");
        let scratch = root.join("scratch");
        let fake_ssh = root.join(".ssh");
        std::fs::create_dir_all(&shots).unwrap();
        std::fs::create_dir_all(&tex_dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&scratch).unwrap();
        std::fs::create_dir_all(&fake_ssh).unwrap();

        let root_blend = shots.join("main.blend");
        let lib_blend = lib_dir.join("rig.blend");
        let abs_skin = outside.join("skin.png");
        let rel_skin = tex_dir.join("skin.png");
        let secret = fake_ssh.join("id_ed25519");
        let cache_abc = outside.join("cloth.abc");
        std::fs::write(&abs_skin, b"png").unwrap();
        std::fs::write(&rel_skin, b"png").unwrap();
        std::fs::write(&secret, b"key").unwrap();
        std::fs::write(&cache_abc, b"abc").unwrap();

        let lib_eng = cycles_engine();
        std::fs::write(&lib_blend, lib_eng.exact_save()).unwrap();

        let build_with_linked_image = |path: &str| {
            let eng = cycles_engine();
            let mut raw = eng.document().as_bytes().to_vec();
            let lib_old = insert_block(&mut raw, [b'L', b'I', 0, 0], "Library", |dna, sdna, p| {
                set_id_name(dna, p, "LIrig.blend");
                set_id_path(dna, sdna, p, "//../assets/rig.blend");
            });
            let ptr_sz = Blend::parse(&raw).unwrap().header().pointer_size;
            insert_block(&mut raw, [b'I', b'M', 0, 0], "Image", |dna, sdna, p| {
                set_id_name(dna, p, "IMSkin");
                set_id_path(dna, sdna, p, path);
                let id_sdna = dna.find("ID").unwrap();
                let lib_f = dna.field(id_sdna, "lib").unwrap();
                p[lib_f.offset..lib_f.offset + ptr_sz]
                    .copy_from_slice(&lib_old.to_le_bytes()[..ptr_sz]);
                let src_f = dna.field(sdna, "source").unwrap();
                p[src_f.offset..src_f.offset + src_f.size]
                    .copy_from_slice(&1i16.to_le_bytes()[..src_f.size]);
            });
            let mut patched = NativeEngine::from_bytes(&raw).unwrap();
            patched
                .file_set_filepath(Some(root_blend.to_str().unwrap()))
                .unwrap();
            patched
        };

        // 1. Absolute path on a non-placeholder root-resident linked Image:
        //    refused before sealing so no host path leaks, and rejected as
        //    ASSET_OUTSIDE_ROOT in contained mode.
        let abs_eng = build_with_linked_image(abs_skin.to_str().unwrap());
        let err = seal_detailed(&abs_eng, &scratch).unwrap_err();
        assert_eq!(err.reason, LOCAL_ONLY, "{err:?}");
        assert_eq!(eligible_in_root(&abs_eng, &root), Err(ASSET_OUTSIDE_ROOT));

        // 2. Relative path on a non-placeholder root-resident linked Image:
        //    still refused with LOCAL_ONLY in both Home and Contained modes.
        let rel_eng = build_with_linked_image("//tex/skin.png");
        let err = seal_detailed(&rel_eng, &scratch).unwrap_err();
        assert_eq!(err.reason, LOCAL_ONLY, "{err:?}");
        assert_eq!(eligible_in_root(&rel_eng, &root), Err(LOCAL_ONLY));

        // 3. Denied path on a non-placeholder linked Image keeps ASSET_OUTSIDE_ROOT.
        let denied_eng = build_with_linked_image(secret.to_str().unwrap());
        let err = seal_detailed(&denied_eng, &scratch).unwrap_err();
        assert_eq!(err.reason, ASSET_OUTSIDE_ROOT, "{err:?}");

        // 4. Non-placeholder root-resident linked CacheFile with absolute path:
        //    also refused with LOCAL_ONLY before sealing.
        let eng = cycles_engine();
        let mut raw = eng.document().as_bytes().to_vec();
        let lib_old = insert_block(&mut raw, [b'L', b'I', 0, 0], "Library", |dna, sdna, p| {
            set_id_name(dna, p, "LIrig.blend");
            set_id_path(dna, sdna, p, "//../assets/rig.blend");
        });
        let ptr_sz = Blend::parse(&raw).unwrap().header().pointer_size;
        insert_block(&mut raw, [b'C', b'F', 0, 0], "CacheFile", |dna, sdna, p| {
            set_id_name(dna, p, "CFCloth");
            set_id_path(dna, sdna, p, cache_abc.to_str().unwrap());
            let id_sdna = dna.find("ID").unwrap();
            let lib_f = dna.field(id_sdna, "lib").unwrap();
            p[lib_f.offset..lib_f.offset + ptr_sz]
                .copy_from_slice(&lib_old.to_le_bytes()[..ptr_sz]);
        });
        let mut cf_eng = NativeEngine::from_bytes(&raw).unwrap();
        cf_eng
            .file_set_filepath(Some(root_blend.to_str().unwrap()))
            .unwrap();
        let err = seal_detailed(&cf_eng, &scratch).unwrap_err();
        assert_eq!(err.reason, LOCAL_ONLY, "{err:?}");
    }

    #[test]
    fn compress_blend_zstd_writes_seekable_frames_and_roundtrips_blend() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        // 1. Real saved .blend round-trips cleanly through ba_blend::Blend::parse.
        let eng = cycles_engine();
        let raw_blend = eng.document().as_bytes().to_vec();
        let mut f = tempfile::tempfile_in(dir.path()).unwrap();
        f.write_all(&raw_blend).unwrap();
        let mapped = unsafe { memmap2::Mmap::map(&f) }.unwrap();
        let compressed = compress_blend_zstd(mapped, dir.path()).unwrap();
        assert!(
            compressed.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]),
            "expected zstd magic on compressible .blend"
        );
        assert!(compressed.len() < raw_blend.len());
        let parsed = Blend::parse(&compressed).expect("ba-blend must parse zstd-sealed .blend");
        assert_eq!(parsed.as_bytes(), raw_blend.as_slice());

        // 2. 9 MiB compressible stream emits 5 frames + seekable zstd footer.
        let mut big = vec![0u8; 9 * 1024 * 1024];
        big[..7].copy_from_slice(b"BLENDER");
        for (i, chunk) in big[7..].chunks_mut(4096).enumerate() {
            chunk[0] = (i & 0xff) as u8;
            chunk[1] = ((i >> 8) & 0xff) as u8;
        }
        let mut bf = tempfile::tempfile_in(dir.path()).unwrap();
        bf.write_all(&big).unwrap();
        let bmapped = unsafe { memmap2::Mmap::map(&bf) }.unwrap();
        let bcomp = compress_blend_zstd(bmapped, dir.path()).unwrap();
        assert!(bcomp.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]));
        assert!(bcomp.ends_with(&[0, 0xb1, 0xea, 0x92, 0x8f]));
        assert!(bcomp.len() < big.len() / 4);
        let footer = &bcomp[bcomp.len() - 9..];
        let n = u32::from_le_bytes(footer[..4].try_into().unwrap()) as usize;
        assert_eq!(n, 5);
        let table_start = bcomp.len() - (n * 8 + 17);
        assert_eq!(&bcomp[table_start..table_start + 4], &[0x5e, 0x2a, 0x4d, 0x18]);
        let mut decoded = Vec::with_capacity(big.len());
        let mut offset = 0usize;
        for i in 0..n {
            let entry = &bcomp[table_start + 8 + i * 8..table_start + 16 + i * 8];
            let clen = u32::from_le_bytes(entry[..4].try_into().unwrap()) as usize;
            let dlen = u32::from_le_bytes(entry[4..].try_into().unwrap()) as usize;
            let mut dec = ruzstd::decoding::StreamingDecoder::new(&bcomp[offset..offset + clen])
                .expect("init zstd frame decoder");
            let mut out = Vec::with_capacity(dlen);
            std::io::Read::read_to_end(&mut dec, &mut out).expect("decode zstd frame");
            assert_eq!(out.len(), dlen);
            decoded.extend_from_slice(&out);
            offset += clen;
        }
        assert_eq!(offset, table_start);
        assert_eq!(decoded, big);
    }

    #[test]
    fn archive_library_passes_farm_export_and_seals_owner_once() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let lib_dir = root.join("lib");
        let scratch = root.join("scratch");
        let fake_ssh = root.join(".ssh");
        std::fs::create_dir_all(&lib_dir).unwrap();
        std::fs::create_dir_all(&scratch).unwrap();
        std::fs::create_dir_all(&fake_ssh).unwrap();
        let lib_blend = lib_dir.join("mat.blend");
        let shot_blend = root.join("shot.blend");
        let secret = fake_ssh.join("id_ed25519");

        let lib_eng = cycles_engine();
        std::fs::write(&lib_blend, lib_eng.exact_save()).unwrap();
        std::fs::write(&secret, b"key").unwrap();

        let build_with_archive_path = |archive_path: &str| {
            let eng = cycles_engine();
            let mut raw = eng.document().as_bytes().to_vec();
            let owner_old = insert_block(&mut raw, [b'L', b'I', 0, 0], "Library", |dna, sdna, p| {
                set_id_name(dna, p, "LImat.blend");
                set_id_path(dna, sdna, p, "//lib/mat.blend");
            });
            let ptr_sz = Blend::parse(&raw).unwrap().header().pointer_size;
            insert_block(&mut raw, [b'L', b'I', 0, 0], "Library", |dna, sdna, p| {
                set_id_name(dna, p, "LImat.blend.001");
                set_id_path(dna, sdna, p, archive_path);
                if let Some(flag_f) = dna.field(sdna, "flag") {
                    p[flag_f.offset..flag_f.offset + flag_f.size]
                        .copy_from_slice(&1u16.to_le_bytes()[..flag_f.size]);
                }
                let up_f = dna.field(sdna, "archive_parent_library").unwrap();
                p[up_f.offset..up_f.offset + ptr_sz]
                    .copy_from_slice(&owner_old.to_le_bytes()[..ptr_sz]);
            });
            let mut patched = NativeEngine::from_bytes(&raw).unwrap();
            patched
                .file_set_filepath(Some(shot_blend.to_str().unwrap()))
                .unwrap();
            patched
        };

        let patched = build_with_archive_path("//lib/mat.blend");
        eligible_in_root(&patched, &root).unwrap();
        let collected = eligible_with_mode(&patched, Mode::Home, &[]).unwrap();
        assert_eq!(collected.assets, BTreeSet::from([lib_blend.clone()]));
        let sealed = seal_detailed(&patched, &scratch).unwrap();
        let index = ba_protocol::farm::linked::Index::parse(&sealed)
            .unwrap()
            .expect("sealed linked bundle");
        assert_eq!(index.files.len(), 1);
        let (slot, _) = &index.files[0];
        let sealed_scene = Blend::parse(&sealed[..index.scene_len]).unwrap();
        let lib_paths: Vec<String> = sealed_scene.ids("LI").map(record_path).collect();
        assert_eq!(lib_paths, vec![format!("//{slot}"), format!("//{slot}")]);

        // An archive whose own filepath diverges from its owner is still
        // validated against its own path rather than inherited from the owner.
        let diverged = build_with_archive_path(secret.to_str().unwrap());
        assert_eq!(eligible_in_root(&diverged, &root), Err(ASSET_OUTSIDE_ROOT));
        let err = seal_detailed(&diverged, &scratch).unwrap_err();
        assert_eq!(err.reason, ASSET_OUTSIDE_ROOT, "{err:?}");
    }
}