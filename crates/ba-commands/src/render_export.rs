//! Self-contained exact export for the render farm.
//!
//! - [`eligible`] / [`eligible_in_root`] / [`preflight_home`]: determine whether
//!   the live native scene can be exported to farm workers without leaking
//!   sensitive host paths or relying on unsealed local state.
//! - [`seal`] / [`seal_detailed`]: take an exact, uncompressed copy of the
//!   scene (`NativeEngine::file_save_exact`), verify its semantic digest, and
//!   append any staged linked/external assets mapped into safe relative slots.
#![cfg(feature = "farm")]

use ba_blend::scene::ObjectType;
use ba_core::dom::{Kind, NativeEngine};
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
    absent_ies: BTreeSet<String>,
    warnings: Vec<String>,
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

#[allow(dead_code)]
fn driver_supported(kind: Option<&str>, simple: bool, valid: bool) -> bool {
    if !valid {
        return false;
    }
    match kind {
        Some("AVERAGE" | "SUM" | "MIN" | "MAX") => true,
        Some("SCRIPTED") => simple,
        _ => false,
    }
}

fn record_external(
    raw: &str,
    owner_base: &Path,
    owner_library: Option<PathBuf>,
    is_library: bool,
    mode: Mode<'_>,
    collected: &mut Collected,
) -> Result<(), ExportError> {
    if raw.is_empty() {
        return Err(ExportError::reason(MISSING_DATA));
    }
    match mode {
        Mode::SelfContained => Err(ExportError::reason(ASSET_OUTSIDE_ROOT)),
        Mode::Contained(root) => {
            let resolved =
                resolve_checked(raw, owner_base, Some(root)).map_err(ExportError::reason)?;
            collected.assets.insert(resolved);
            Ok(())
        }
        Mode::Home => {
            let resolved = crate::render_inputs::resolve_export_path(raw, owner_base)
                .ok_or_else(|| ExportError::reason(MISSING_DATA))?;
            let canonical = policy::check_home_asset(&resolved, true)?;
            collected.assets.insert(resolved.clone());
            collected.assets.insert(canonical.clone());
            collected.refs.push(ExternalRef {
                owner_library,
                owner_base: owner_base.to_owned(),
                raw: raw.to_owned(),
                resolved,
                canonical,
                is_library,
            });
            Ok(())
        }
    }
}

fn eligible_with_mode(
    engine: &NativeEngine,
    mode: Mode<'_>,
    volumes: &[&str],
) -> Result<Collected, ExportError> {
    let blend = PathBuf::from(engine.file_path());
    let file = engine.document();
    let mut collected = Collected::default();

    let scene_handle = engine
        .active_scene()
        .map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    let scene = engine
        .value(scene_handle)
        .map_err(|_| ExportError::reason(LOCAL_ONLY))?;

    let engine_name = scene.string("r.engine");
    if engine_name != "CYCLES" {
        return Err(ExportError::reason(ENGINE));
    }
    // Check OSL on Scene.cycles IDProperty if present.
    if engine
        .get_json(scene_handle, "cycles.use_osl")
        .ok()
        .and_then(|v| v.as_bool())
        == Some(true)
        || engine
            .get_json(scene_handle, "cycles.shading_system")
            .ok()
            .and_then(|v| v.as_bool())
            == Some(true)
    {
        return Err(ExportError::reason(EXTERNAL_OSL));
    }
    // Check VSE strips when sequencer is enabled (R_DOSEQ = 1 << 0).
    if scene.int("r.scemode") & 1 != 0
        && let Some(ed) = scene.follow("ed")
        && ed.list("seqbase").next().is_some()
    {
        return Err(ExportError::reason(VSE));
    }

    // Active compositor File Output nodes.
    if scene.int("r.scemode") & (1 << 6) != 0
        && let Some(tree) = scene.follow("compositing_node_group")
    {
        for node in tree.list("nodes") {
            if node.string("idname") == "CompositorNodeOutputFile" {
                return Err(ExportError::reason(COMPOSITOR_OUTPUT));
            }
        }
    }

    // Check library overrides when self-contained.
    if !mode.allows_linked() {
        for block in file.blocks() {
            if block.code == *b"DATA" || block.code == *b"ENDB" || block.code == *b"DNA1" {
                continue;
            }
            if let Some(rec) = file.get(block.old)
                && rec.field("id.override_library").is_some()
                && rec.ptr("id.override_library") != 0
            {
                return Err(ExportError::reason(LIBRARY_OVERRIDE));
            }
        }
    }

    // Objects: check modes & simulation modifiers.
    for ob in file.ids("OB") {
        let mode_str = object_mode_name(ob.int("mode"));
        if !object_mode_exportable(mode_str) {
            return Err(ExportError::reason(EDIT_BUFFERS));
        }
        let _ = ObjectType::from_raw(ob.int("type") as i16);
        for md in ob.list("modifiers") {
            let ty = md.int("modifier.type");
            if matches!(ty, 21..=23 | 30 | 40 | 41 | 46) {
                return Err(ExportError::reason(SIMULATION));
            }
            if matches!(ty, 43 | 49) {
                return Err(ExportError::reason(CACHE));
            }
        }
    }

    // Shader nodes: disallow OSL script nodes.
    for nt in file.ids("NT") {
        for node in nt.list("nodes") {
            let idname = node.string("idname");
            if idname == "ShaderNodeScript" {
                return Err(ExportError::reason(EXTERNAL_OSL));
            }
            if matches!(
                idname,
                "GeometryNodeSimulationOutput" | "GeometryNodeBake"
            ) {
                return Err(ExportError::reason(SIMULATION));
            }
        }
    }

    // Libraries.
    for lib in file.ids("LI") {
        if lib.ptr("packedfile") != 0 {
            continue;
        }
        let raw = {
            let fp = lib.string("filepath");
            if fp.is_empty() { lib.string("name") } else { fp }
        };
        record_external(raw, &blend, None, true, mode, &mut collected)?;
    }

    // External images.
    for img in file.ids("IM") {
        if img.ptr("packedfile") != 0 || img.list("packedfiles").next().is_some() {
            continue;
        }
        let source = img.int("source");
        if matches!(source, 0 | 4) {
            continue;
        }
        if matches!(source, 2 | 3 | 6) {
            return Err(ExportError::reason(MEDIA));
        }
        if source == 5 {
            continue;
        }
        let raw = {
            let fp = img.string("filepath");
            if fp.is_empty() { img.string("name") } else { fp }
        };
        record_external(raw, &blend, None, false, mode, &mut collected)?;
    }

    // External paths backstop from the engine's own walk.
    let paths_json = engine
        .external_paths_json()
        .map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    let paths: Vec<String> =
        serde_json::from_str(&paths_json).map_err(|_| ExportError::reason(LOCAL_ONLY))?;
    for path in paths {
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
    use ba_core::dom::ResetSpec;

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
        for mode in ["EDIT", "SCULPT", "VERTEX_PAINT", "WEIGHT_PAINT", "TEXTURE_PAINT", ""] {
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
        eligible(&eng).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let sealed = seal(&eng, dir.path()).unwrap();
        assert!(sealed.starts_with(b"BLENDER"));
    }
}