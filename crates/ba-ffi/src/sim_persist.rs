//! Packed, versioned, little-endian binary persistence (`BASIMSRC` v1) for
//! disk-backed `ba-ffi` snow (`.bsnow`) and coupled liquid (`BFLUID01`) sources,
//! plus `NativeEngine` per-frame binding used by both `ba-farm` workers and
//! local playback of reopened `.blend` files.

use crate::engine::overlay::EngineOverlay;
use crate::engine::shader_ops;
use crate::liquid::{self, CachedJetSurface};
use crate::snow;
use anyhow::{Context, Result, bail, ensure};
use ba_core::dom::{
    Handle, Kind, MeshAttributeDomain, MeshAttributeType, MeshAttributeValues, NativeEngine,
};
use ba_fluid_gpu::mesher::FluidMesh;
use ba_fluid_gpu::vdb_writer;
use ba_snow_gpu::{AirKind, AirborneSnow, ClingPoint, SnowFrame, crystal};
use std::path::Path;

pub const SIM_SOURCES_PROP: &str = "baku_sim_sources";
pub const SIM_SOURCES_MAGIC: &[u8; 8] = b"BASIMSRC";
pub const SIM_SOURCES_VERSION: u32 = 1;
const SNOW_FLAG_SHOW_POWDER_MESH: u32 = 1;
const SNOW_FLAG_HAS_CONTACT_TARGETS: u32 = 2;

pub use crate::liquid::BFLUID01_MAGIC;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedContactTarget {
    pub collider_index: u32,
    pub object_name: String,
    pub vertex_offset: u32,
    pub vertex_count: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PersistedSnowSource {
    pub index: u32,
    pub cache_dir: String,
    pub fps: f32,
    pub last_frame: u32,
    pub show_powder_mesh: bool,
    pub mist_density: f32,
    pub mist_cell: f32,
    pub snow_material: String,
    pub flake_material: String,
    pub powder_material: String,
    pub contact_targets: Vec<PersistedContactTarget>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PersistedLiquidSource {
    pub index: u32,
    pub cache_dir: String,
    pub fps: f32,
    pub body_material: String,
    pub spray_material: String,
    pub pool_material: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct PersistedSimSources {
    pub snow: Vec<PersistedSnowSource>,
    pub liquids: Vec<PersistedLiquidSource>,
}

impl PersistedSimSources {
    pub fn is_empty(&self) -> bool {
        self.snow.is_empty() && self.liquids.is_empty()
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(SIM_SOURCES_MAGIC);
        out.extend_from_slice(&SIM_SOURCES_VERSION.to_le_bytes());
        put_len(&mut out, self.snow.len(), "snow count")?;
        for s in &self.snow {
            ensure!(s.fps.is_finite() && s.fps >= 0.0, "invalid snow fps");
            ensure!(
                s.mist_density.is_finite()
                    && s.mist_density >= 0.0
                    && s.mist_cell.is_finite()
                    && s.mist_cell >= 0.0,
                "invalid snow mist parameters"
            );
            out.extend_from_slice(&s.index.to_le_bytes());
            put_str(&mut out, &s.cache_dir)?;
            out.extend_from_slice(&s.fps.to_le_bytes());
            out.extend_from_slice(&s.last_frame.to_le_bytes());
            let mut flags = 0u32;
            if s.show_powder_mesh {
                flags |= SNOW_FLAG_SHOW_POWDER_MESH;
            }
            if !s.contact_targets.is_empty() {
                flags |= SNOW_FLAG_HAS_CONTACT_TARGETS;
            }
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&s.mist_density.to_le_bytes());
            out.extend_from_slice(&s.mist_cell.to_le_bytes());
            put_str(&mut out, &s.snow_material)?;
            put_str(&mut out, &s.flake_material)?;
            put_str(&mut out, &s.powder_material)?;
            if !s.contact_targets.is_empty() {
                put_len(&mut out, s.contact_targets.len(), "snow contact target")?;
                for target in &s.contact_targets {
                    out.extend_from_slice(&target.collider_index.to_le_bytes());
                    put_str(&mut out, &target.object_name)?;
                    out.extend_from_slice(&target.vertex_offset.to_le_bytes());
                    out.extend_from_slice(&target.vertex_count.to_le_bytes());
                }
            }
        }
        put_len(&mut out, self.liquids.len(), "liquid count")?;
        for l in &self.liquids {
            ensure!(l.fps.is_finite() && l.fps >= 0.0, "invalid liquid fps");
            out.extend_from_slice(&l.index.to_le_bytes());
            put_str(&mut out, &l.cache_dir)?;
            out.extend_from_slice(&l.fps.to_le_bytes());
            put_str(&mut out, &l.body_material)?;
            put_str(&mut out, &l.spray_material)?;
            put_str(&mut out, &l.pool_material)?;
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader { bytes, pos: 0 };
        ensure!(r.take(8)? == SIM_SOURCES_MAGIC, "bad BASIMSRC magic");
        let version = r.u32()?;
        ensure!(
            version == SIM_SOURCES_VERSION,
            "unsupported BASIMSRC version {version}"
        );
        let snow_count = r.count(40, "snow source")?;
        let mut snow = Vec::with_capacity(snow_count);
        for _ in 0..snow_count {
            let index = r.u32()?;
            let cache_dir = r.str()?;
            let fps = r.f32()?;
            ensure!(fps.is_finite() && fps >= 0.0, "invalid BASIMSRC snow fps");
            let last_frame = r.u32()?;
            let flags = r.u32()?;
            ensure!(
                flags & !(SNOW_FLAG_SHOW_POWDER_MESH | SNOW_FLAG_HAS_CONTACT_TARGETS) == 0,
                "unknown BASIMSRC snow flags {flags}"
            );
            let mist_density = r.f32()?;
            let mist_cell = r.f32()?;
            ensure!(
                mist_density.is_finite()
                    && mist_density >= 0.0
                    && mist_cell.is_finite()
                    && mist_cell >= 0.0,
                "invalid BASIMSRC snow mist parameters"
            );
            let snow_material = r.str()?;
            let flake_material = r.str()?;
            let powder_material = r.str()?;
            let mut contact_targets = Vec::new();
            if flags & SNOW_FLAG_HAS_CONTACT_TARGETS != 0 {
                let target_count = r.count(16, "snow contact target")?;
                contact_targets.reserve(target_count);
                for _ in 0..target_count {
                    let collider_index = r.u32()?;
                    let object_name = r.str()?;
                    let vertex_offset = r.u32()?;
                    let vertex_count = r.u32()?;
                    contact_targets.push(PersistedContactTarget {
                        collider_index,
                        object_name,
                        vertex_offset,
                        vertex_count,
                    });
                }
            }
            snow.push(PersistedSnowSource {
                index,
                cache_dir,
                fps,
                last_frame,
                show_powder_mesh: flags & SNOW_FLAG_SHOW_POWDER_MESH != 0,
                mist_density,
                mist_cell,
                snow_material,
                flake_material,
                powder_material,
                contact_targets,
            });
        }
        let liq_count = r.count(24, "liquid source")?;
        let mut liquids = Vec::with_capacity(liq_count);
        for _ in 0..liq_count {
            let index = r.u32()?;
            let cache_dir = r.str()?;
            let fps = r.f32()?;
            ensure!(fps.is_finite() && fps >= 0.0, "invalid BASIMSRC liquid fps");
            let body_material = r.str()?;
            let spray_material = r.str()?;
            let pool_material = r.str()?;
            liquids.push(PersistedLiquidSource {
                index,
                cache_dir,
                fps,
                body_material,
                spray_material,
                pool_material,
            });
        }
        ensure!(r.pos == r.bytes.len(), "trailing bytes in BASIMSRC");
        Ok(Self { snow, liquids })
    }
}

pub fn read_persisted_sim_sources(engine: &NativeEngine) -> Result<Option<PersistedSimSources>> {
    let scene = engine.active_scene().map_err(anyhow::Error::msg)?;
    let keys = engine.idprop_keys(scene).unwrap_or_default();
    if !keys.iter().any(|k| k == SIM_SOURCES_PROP) {
        return Ok(None);
    }
    let bytes = engine
        .idprop_get_bytes(scene, SIM_SOURCES_PROP)
        .map_err(anyhow::Error::msg)?;
    let decoded = PersistedSimSources::decode(&bytes)?;
    Ok((!decoded.is_empty()).then_some(decoded))
}

pub fn write_persisted_sim_sources(
    engine: &mut NativeEngine,
    sources: &PersistedSimSources,
) -> Result<bool> {
    let scene = engine.active_scene().map_err(anyhow::Error::msg)?;
    let has_existing = engine
        .idprop_keys(scene)
        .unwrap_or_default()
        .iter()
        .any(|k| k == SIM_SOURCES_PROP);
    if sources.is_empty() {
        if has_existing {
            engine
                .idprop_remove(scene, SIM_SOURCES_PROP)
                .map_err(anyhow::Error::msg)?;
            return Ok(true);
        }
        return Ok(false);
    }
    let encoded = sources.encode()?;
    if has_existing
        && engine
            .idprop_get_bytes(scene, SIM_SOURCES_PROP)
            .is_ok_and(|cur| cur == encoded)
    {
        return Ok(false);
    }
    engine
        .idprop_set_bytes(scene, SIM_SOURCES_PROP, &encoded)
        .map_err(anyhow::Error::msg)?;
    Ok(true)
}

fn ensure_overlay_material(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    doc_index: u32,
    fallback_prefix: &str,
) -> Result<(String, bool)> {
    if let Some(name) = overlay.overlay_to_engine_mat.get(&doc_index).cloned() {
        let handle = engine
            .find(Kind::Material, &name)
            .map_err(|_| anyhow::anyhow!("missing engine material '{name}'"))?;
        let _ = engine.set_bool(handle, "use_fake_user", true);
        return Ok((name, false));
    }
    let index = doc_index as usize;
    let doc = overlay
        .doc
        .as_ref()
        .context("overlay has no document")?
        .clone();
    let engine_name = overlay
        .materialized_materials
        .get(&(index as u64, 0))
        .cloned()
        .unwrap_or_else(|| {
            doc.scene
                .materials
                .get(index)
                .map(|m| m.name.clone())
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| format!("{fallback_prefix}.{index}"))
        });
    let already_recorded = overlay
        .materialized_materials
        .contains_key(&(index as u64, 0));
    let mut changed = false;
    let handle = match engine.find(Kind::Material, &engine_name) {
        Ok(h) => {
            if !already_recorded && let Some(graph) = doc.textures.graphs.get(&index) {
                let meta = doc.textures.optics_meta.get(&index);
                if shader_ops::install_material_graph(engine, h, graph, meta).is_ok() {
                    changed = true;
                }
            }
            h
        }
        Err(_) => {
            let h = engine
                .create(Kind::Material, &engine_name)
                .map_err(anyhow::Error::msg)?;
            if let Some(graph) = doc.textures.graphs.get(&index) {
                let meta = doc.textures.optics_meta.get(&index);
                shader_ops::install_material_graph(engine, h, graph, meta)
                    .map_err(|(_, msg)| anyhow::anyhow!("install material '{engine_name}': {msg}"))?;
            }
            changed = true;
            h
        }
    };
    let _ = engine.set_bool(handle, "use_fake_user", true);
    overlay
        .materialized_materials
        .insert((index as u64, 0), engine_name.clone());
    overlay
        .materialized_mat_indices
        .insert(engine_name.clone(), index);
    Ok((engine_name, changed))
}

/// Flush pending background `.bsnow` writers, install referenced snow/liquid
/// materials into `engine` (with `use_fake_user`), and persist disk-backed
/// snow & `BFLUID01` source metadata into the active scene's binary
/// `baku_sim_sources` ID property.
///
/// Snow and liquid sources created without an explicit cache are assigned an
/// automatic cache directory (from `overlay.default_snow_cache_dir()`, the
/// open `.blend`'s sibling `blendcache_<stem>/snow`, or
/// [`default_snow_cache_root`]) so solved frames are never silently omitted.
pub fn engine_persist_sim_sources(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
) -> std::result::Result<bool, String> {
    persist_sim_sources_inner(engine, overlay, None).map_err(|e| format!("{e:#}"))
}

/// Like [`engine_persist_sim_sources`], but copies/relocates any
/// automatically-assigned snow or liquid cache directory into `dest_blend`'s sibling
/// `blendcache_<stem>/snow/<key>` folder so the saved `.blend` survives
/// session shutdown and scratch cleanup. Explicit caller-supplied `cache_dir`
/// paths are left untouched.
///
/// When `is_copy` is `true`, the live `Source` cache directories are not
/// repointed; the caller should restore the live `BASIMSRC` property after
/// writing the copy.
pub fn engine_persist_sim_sources_for_save(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    dest_blend: &Path,
    is_copy: bool,
) -> std::result::Result<bool, String> {
    persist_sim_sources_inner(engine, overlay, Some((dest_blend, is_copy)))
        .map_err(|e| format!("{e:#}"))
}

/// Ensure every requested frame of every live overlay snow and GPU liquid source
/// is solved, flushed to its `.bsnow`/`BFLUID01` cache directory on disk, and
/// recorded in the active scene's `BASIMSRC` (`baku_sim_sources`) ID property
/// with fake-user materials.
pub fn engine_ensure_sim_frames(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    frames: &[i32],
) -> std::result::Result<bool, String> {
    ensure_sim_frames_inner(engine, overlay, frames).map_err(|e| format!("{e:#}"))
}

/// Returns `true` if `path` resides inside Baku's protected config, state, or
/// runtime directories (or contains a `.baku` component), which Home farm
/// export intentionally denies.
pub fn is_protected_baku_cache_path(path: &Path) -> bool {
    if path.components().any(|c| {
        matches!(c, std::path::Component::Normal(s) if s.to_string_lossy().eq_ignore_ascii_case(".baku"))
    }) {
        return true;
    }
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let canon = std::fs::canonicalize(&abs).ok();
    for protected in [
        ba_core::engine_abi::platform::config_dir(),
        ba_core::engine_abi::platform::state_dir(),
        ba_core::engine_abi::platform::runtime_dir(),
    ] {
        let p_abs = std::path::absolute(&protected).unwrap_or(protected);
        if abs.starts_with(&p_abs) {
            return true;
        }
        if let Ok(p_canon) = std::fs::canonicalize(&p_abs)
            && (abs.starts_with(&p_canon)
                || canon.as_ref().is_some_and(|c| c.starts_with(&p_canon)))
        {
            return true;
        }
    }
    false
}

/// Default root directory for automatic simulation caches when no explicit
/// `cache_dir` is supplied. Kept outside Baku's protected config/state/runtime
/// directories (and `TMPDIR`, which `ba-daemon` points into session scratch)
/// so farm export can package `.bsnow` caches cleanly.
pub fn default_snow_cache_root() -> std::path::PathBuf {
    #[cfg(unix)]
    if let Some(home) = ba_core::engine_abi::platform::home_dir() {
        let candidate = home.join(".cache").join("baku-sim").join("snow");
        if !is_protected_baku_cache_path(&candidate) {
            return candidate;
        }
    }
    let tmp = std::env::temp_dir().join("baku-sim").join("snow");
    if !is_protected_baku_cache_path(&tmp) {
        return tmp;
    }
    #[cfg(unix)]
    {
        std::path::PathBuf::from("/tmp").join("baku-sim").join("snow")
    }
    #[cfg(not(unix))]
    {
        tmp
    }
}

/// Blender-convention sibling snow cache root (`<dir>/blendcache_<stem>/snow`)
/// for a `.blend` file path.
pub fn blend_snow_cache_dir(blend_path: &Path) -> Option<std::path::PathBuf> {
    if blend_path.as_os_str().is_empty() {
        return None;
    }
    let abs = std::path::absolute(blend_path).unwrap_or_else(|_| blend_path.to_path_buf());
    let parent = abs.parent()?;
    let stem = abs.file_stem()?.to_string_lossy();
    if stem.is_empty() {
        return None;
    }
    Some(parent.join(format!("blendcache_{stem}")).join("snow"))
}

fn resolve_auto_snow_cache_root(
    engine: &NativeEngine,
    overlay: &EngineOverlay,
) -> std::path::PathBuf {
    if let Some(dir) = overlay.default_snow_cache_dir() {
        return dir.to_path_buf();
    }
    let file_path = engine.file_path();
    if !file_path.is_empty()
        && let Some(dir) = blend_snow_cache_dir(Path::new(&file_path))
    {
        return dir;
    }
    default_snow_cache_root()
}

fn link_or_copy_file(src: &Path, dst: &Path, overwrite: bool) -> Result<()> {
    if dst.exists() {
        if !overwrite {
            return Ok(());
        }
        let _ = std::fs::remove_file(dst);
    }
    if std::fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    let parent = dst.parent().context("snow cache destination has no parent")?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("create temp file in {}", parent.display()))?;
    let mut reader = std::fs::File::open(src)
        .with_context(|| format!("open snow cache file {}", src.display()))?;
    std::io::copy(&mut reader, tmp.as_file_mut())
        .with_context(|| format!("copy snow cache file {}", src.display()))?;
    tmp.persist(dst)
        .map_err(|e| anyhow::anyhow!("persist snow cache file {}: {}", dst.display(), e.error))?;
    Ok(())
}

fn copy_sim_cache_dir(src: &Path, dst: &Path) -> Result<()> {
    if src == dst {
        return Ok(());
    }
    if let (Ok(cs), Ok(cd)) = (std::fs::canonicalize(src), std::fs::canonicalize(dst))
        && cs == cd
    {
        return Ok(());
    }
    let Ok(meta) = std::fs::symlink_metadata(src) else {
        return Ok(());
    };
    if !meta.is_dir() {
        return Ok(());
    }
    std::fs::create_dir_all(dst)
        .with_context(|| format!("create snow cache directory {}", dst.display()))?;
    for entry in std::fs::read_dir(src)
        .with_context(|| format!("read snow cache directory {}", src.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let entry_meta = std::fs::symlink_metadata(&path)?;
        if entry_meta.is_file()
            && path
                .extension()
                .is_some_and(|e| e == "bsnow" || e == "bfluid")
        {
            link_or_copy_file(&path, &dst.join(&name), true)?;
        } else if entry_meta.is_dir() && name == ba_snow_gpu::cache::CHUNK_DIR {
            let dst_chunks = dst.join(&name);
            std::fs::create_dir_all(&dst_chunks).with_context(|| {
                format!("create snow chunk directory {}", dst_chunks.display())
            })?;
            for chunk in std::fs::read_dir(&path)
                .with_context(|| format!("read snow chunk directory {}", path.display()))?
            {
                let chunk = chunk?;
                let cpath = chunk.path();
                let cmeta = std::fs::symlink_metadata(&cpath)?;
                if cmeta.is_file() && cpath.extension().is_some_and(|e| e == "bchk") {
                    link_or_copy_file(&cpath, &dst_chunks.join(chunk.file_name()), false)?;
                }
            }
        }
    }
    Ok(())
}

/// Give every live source without a cache of its own a directory under
/// `auto_root`, so no solved frame is ever left out of a saved or sealed scene.
fn assign_auto_cache_dirs(doc: &crate::Document, auto_root: &Path) -> Result<()> {
    for sn_arc in &doc.film.snow {
        let mut sn = sn_arc
            .lock()
            .map_err(|_| anyhow::anyhow!("snow source poisoned"))?;
        if sn.cache_dir().is_none() {
            sn.set_auto_cache_dir(auto_root.to_path_buf())?;
        }
    }
    crate::coupling::sync_coupled_cache_keys(doc)?;
    for liq_arc in &doc.film.liquids {
        liq_arc
            .lock()
            .map_err(|_| anyhow::anyhow!("fluid source poisoned"))?
            .set_cache_dir_if_unset(auto_root.join("liquid"), true)?;
    }
    Ok(())
}

fn ensure_sim_frames_inner(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    frames: &[i32],
) -> Result<bool> {
    if frames.is_empty() {
        return Ok(false);
    }
    let Some(doc) = overlay.doc.clone() else {
        return Ok(false);
    };
    if doc.film.snow.is_empty() && doc.film.liquids.is_empty() {
        return Ok(false);
    }
    let auto_root = resolve_auto_snow_cache_root(engine, overlay);
    assign_auto_cache_dirs(&doc, &auto_root)?;
    let mut ordered = Vec::with_capacity(frames.len());
    for &frame in frames {
        // Liquids hold their initial state before frame 0.
        let number = if doc.film.snow.is_empty() {
            frame.max(0) as u32
        } else {
            u32::try_from(frame).map_err(|_| anyhow::anyhow!("snow frame {frame} is negative"))?
        };
        ordered.push(number);
    }
    ordered.sort_unstable();
    ordered.dedup();
    let last_ordered = ordered.last().copied();
    for frame in ordered {
        crate::coupling::prepare_coupled_frame_with_scratch(
            &doc,
            frame,
            Some(frame) == last_ordered,
        )?;
        for sn_arc in &doc.film.snow {
            let mut sn = sn_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("snow source poisoned"))?;
            sn.ensure_frame_cached(frame)?;
        }
        for liq_arc in &doc.film.liquids {
            liq_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("fluid source poisoned"))?
                .ensure_frame_cached(frame)?;
        }
    }
    persist_sim_sources_inner(engine, overlay, None)
}

fn persisted_cache_dir(dir: &Path) -> String {
    if dir.is_absolute() {
        return dir.to_string_lossy().into_owned();
    }
    match std::env::current_dir() {
        Ok(cwd) => cwd.join(dir).to_string_lossy().into_owned(),
        Err(_) => dir.to_string_lossy().into_owned(),
    }
}

fn persist_sim_sources_inner(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    save_target: Option<(&Path, bool)>,
) -> Result<bool> {
    let Some(doc) = overlay.doc.clone() else {
        return Ok(false);
    };
    if doc.film.snow.is_empty() && doc.film.liquids.is_empty() {
        return write_persisted_sim_sources(engine, &PersistedSimSources::default());
    }
    let auto_root = resolve_auto_snow_cache_root(engine, overlay);
    assign_auto_cache_dirs(&doc, &auto_root)?;

    let save_root = save_target.and_then(|(dest, is_copy)| {
        blend_snow_cache_dir(dest).map(|root| (root, is_copy))
    });
    let mut relocated_live_root: Option<std::path::PathBuf> = None;

    let mut changed = false;
    let mut out = PersistedSimSources::default();

    for (i, sn_arc) in doc.film.snow.iter().enumerate() {
        let (dir, look, fps, last_frame, contact_targets, contact_rest) = {
            let mut sn = sn_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("snow source poisoned"))?;
            sn.flush_writer()?;
            let mut dir = sn.cache_key_dir().ok_or_else(|| {
                anyhow::anyhow!("snow source {i} has no .bsnow cache directory")
            })?;
            if sn.is_auto_cache()
                && let Some((ref target_root, is_copy)) = save_root
            {
                let target_dir = sn.cache_key_dir_for(target_root);
                copy_sim_cache_dir(&dir, &target_dir)?;
                if !is_copy {
                    sn.set_auto_cache_dir(target_root.clone())?;
                    relocated_live_root = Some(target_root.clone());
                }
                dir = target_dir;
            }
            let mut contact_targets = Vec::new();
            let mut contact_rest = Vec::new();
            for (collider_idx, parts) in sn.feedback_targets().iter().enumerate() {
                let Ok(collider_index) = u32::try_from(collider_idx) else {
                    continue;
                };
                for part in parts {
                    let (Ok(vertex_offset), Ok(vertex_count)) = (
                        u32::try_from(part.vertex_offset),
                        u32::try_from(part.vertex_count),
                    ) else {
                        continue;
                    };
                    let end = part.vertex_offset.saturating_add(part.vertex_count);
                    contact_rest.push(
                        sn.contact_rest(collider_idx)
                            .get(part.vertex_offset..end)
                            .unwrap_or_default()
                            .to_vec(),
                    );
                    contact_targets.push(PersistedContactTarget {
                        collider_index,
                        object_name: part.object_name.clone(),
                        vertex_offset,
                        vertex_count,
                    });
                }
            }
            (dir, sn.look(), sn.fps(), sn.last_frame(), contact_targets, contact_rest)
        };
        let (snow_material, c1) =
            ensure_overlay_material(engine, overlay, look.snow_material, "Snow")?;
        let (flake_material, c2) =
            ensure_overlay_material(engine, overlay, look.flake_material, "Snow.Flake")?;
        let (powder_material, c3) =
            ensure_overlay_material(engine, overlay, look.powder_material, "Snow.Powder")?;
        changed |= c1 || c2 || c3;
        for (target, rest) in contact_targets.iter().zip(&contact_rest) {
            if let Ok(object) = engine.find(Kind::Object, &target.object_name) {
                changed |= ensure_contact_rest(engine, object, rest)?;
                changed |= snow::splice_snow_contact_object_materials(engine, object)
                    .map_err(anyhow::Error::msg)?;
            }
        }
        out.snow.push(PersistedSnowSource {
            index: u32::try_from(i).context("snow source index overflow")?,
            cache_dir: persisted_cache_dir(&dir),
            fps,
            last_frame,
            show_powder_mesh: look.show_powder_mesh,
            mist_density: look.mist_density,
            mist_cell: look.mist_cell,
            snow_material,
            flake_material,
            powder_material,
            contact_targets,
        });
    }

    for (i, liq_arc) in doc.film.liquids.iter().enumerate() {
        let (dir, fps, layers) = {
            let mut liq = liq_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("fluid source poisoned"))?;
            // Rain and replayed takes have no frame cache; renders that need
            // one refuse them (`EngineOverlay::has_uncacheable_sims`).
            let Some((mut dir, fps)) = liq.bfluid01_cache_info() else {
                continue;
            };
            liq.flush_cached_frames()?;
            if liq.is_auto_cache()
                && let Some((target_root, is_copy)) = &save_root
            {
                let liquid_root = target_root.join("liquid");
                let target_dir = liquid_root.join(dir.file_name().context("liquid cache key")?);
                copy_sim_cache_dir(&dir, &target_dir)?;
                if !is_copy {
                    liq.move_auto_cache(liquid_root);
                    relocated_live_root = Some(target_root.clone());
                }
                dir = target_dir;
            }
            (dir, fps, liq.layers())
        };
        let (body_material, c1) =
            ensure_overlay_material(engine, overlay, layers.body, "Liquid.Body")?;
        let (spray_material, c2) =
            ensure_overlay_material(engine, overlay, layers.spray, "Liquid.Spray")?;
        let (pool_material, c3) =
            ensure_overlay_material(engine, overlay, layers.pool, "Liquid.Pool")?;
        changed |= c1 || c2 || c3;
        out.liquids.push(PersistedLiquidSource {
            index: u32::try_from(i).context("liquid source index overflow")?,
            cache_dir: persisted_cache_dir(&dir),
            fps,
            body_material,
            spray_material,
            pool_material,
        });
    }

    if let Some(root) = relocated_live_root {
        overlay.set_default_snow_cache_dir(Some(root));
    }

    changed |= write_persisted_sim_sources(engine, &out)?;
    Ok(changed)
}

/// Encode a `BFLUID01` frame buffer (shared with `ba-ffi` coupled liquid caches).
pub fn encode_bfluid01_bytes(
    frame: u32,
    liquid_mesh: FluidMesh,
    spray: Option<FluidMesh>,
    wetting: Option<(FluidMesh, Vec<f32>)>,
) -> Result<Vec<u8>> {
    liquid::encode_bfluid01(
        frame,
        &CachedJetSurface {
            liquid: liquid_mesh,
            spray,
            wetting,
        },
    )
}

/// Return the canonical `BFLUID01` frame filename inside a hashed cache directory.
pub fn bfluid01_frame_name(frame: u32) -> String {
    format!("fluid_{frame:06}.bfluid")
}

pub struct SnowBindSpec<'a> {
    pub index: u32,
    pub target_object: &'a str,
    pub fps: f32,
    pub show_powder_mesh: bool,
    pub mist_density: f32,
    pub mist_cell: f32,
    pub snow_material: &'a str,
    pub flake_material: &'a str,
    pub powder_material: &'a str,
    pub contact_targets: &'a [PersistedContactTarget],
}

pub struct Liquid01BindSpec<'a> {
    pub index: u32,
    pub body_material: &'a str,
    pub spray_material: &'a str,
    pub pool_material: &'a str,
}

fn active_camera_eye_and_lens(engine: &NativeEngine) -> ([f32; 3], f32) {
    let Ok(scene) = engine.active_scene() else {
        return ([0.0; 3], 50.0);
    };
    let Ok(Some(cam_obj)) = engine.ptr(scene, "camera") else {
        return ([0.0; 3], 50.0);
    };
    let eye = engine
        .value(cam_obj)
        .ok()
        .map(|v| [v.float("loc[0]"), v.float("loc[1]"), v.float("loc[2]")])
        .filter(|p| p.iter().all(|x| x.is_finite()))
        .unwrap_or([0.0; 3]);
    let lens = engine
        .ptr(cam_obj, "data")
        .ok()
        .flatten()
        .and_then(|data| engine.value(data).ok())
        .map(|v| v.float("lens"))
        .filter(|l| l.is_finite() && *l > 0.0)
        .unwrap_or(50.0);
    (eye, lens)
}

fn assign_material_if_present(
    engine: &mut NativeEngine,
    object: Handle,
    material_name: &str,
) -> Result<()> {
    if material_name.is_empty() {
        return Ok(());
    }
    let Ok(material) = engine.find(Kind::Material, material_name) else {
        return Ok(());
    };
    match engine
        .material_slots(object)
        .map_err(anyhow::Error::msg)?
        .first()
    {
        None => engine
            .append_material(object, material)
            .map_err(anyhow::Error::msg)?,
        Some(Some(current)) if *current == material => {}
        Some(_) => engine
            .set_material_slot(object, 0, Some(material))
            .map_err(anyhow::Error::msg)?,
    }
    Ok(())
}

/// Upload a smooth triangle mesh into `name`, dropping any prior-frame
/// attributes (such as `custom_normal`, `velocity`, or `snow_*`) whose domain
/// count no longer matches when `name` already exists.
pub(crate) fn upload_or_replace_tri_mesh(
    engine: &mut NativeEngine,
    name: &str,
    positions: &[[f32; 3]],
    corners: &[i32],
) -> ba_core::dom::Result<()> {
    let face_count = corners.len() / 3;
    match engine.find(Kind::Object, name) {
        Ok(object) => {
            let face_offsets = if face_count == 0 {
                Vec::new()
            } else {
                (0..=face_count).map(|i| (i * 3) as i32).collect()
            };
            let geometry = ba_core::dom::mesh::MeshGeometry {
                positions: positions.to_vec(),
                face_offsets,
                corner_verts: corners.to_vec(),
                sharp_face: vec![false; face_count],
                ..Default::default()
            };
            engine.mesh_replace_dropping_attrs(object, &geometry)
        }
        Err(err) if err.code == ba_core::dom::BA_ERR_NOT_FOUND => {
            let sizes = vec![3i32; face_count];
            engine.mesh_upload(name, positions.as_flattened(), corners, &sizes, true)
        }
        Err(err) => Err(err),
    }
}

fn remove_attr_if_present(engine: &mut NativeEngine, object: Handle, name: &str) -> Result<()> {
    let has = engine
        .mesh_attributes(object)
        .map_err(anyhow::Error::msg)?
        .iter()
        .any(|attr| attr.name == name);
    if has {
        engine
            .mesh_attribute_remove(object, name)
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

fn clear_existing_mesh(engine: &mut NativeEngine, name: &str) -> Result<()> {
    if let Ok(object) = engine.find(Kind::Object, name) {
        engine
            .mesh_replace_dropping_attrs(object, &ba_core::dom::mesh::MeshGeometry::default())
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

fn clear_existing_powder(engine: &mut NativeEngine, name: &str) -> Result<()> {
    let Ok(object) = engine.find(Kind::Object, name) else {
        return Ok(());
    };
    if crate::engine::object_kind_code(engine, object) == crate::engine::BA_OBJ_POINTCLOUD {
        engine
            .pointcloud_upload(object, &[], &[], &[], None)
            .map_err(anyhow::Error::msg)?;
        return Ok(());
    }
    let is_mesh = engine
        .ptr(object, "data")
        .ok()
        .flatten()
        .is_some_and(|data| engine.kind(data).is_ok_and(|kind| kind == Kind::Mesh));
    if is_mesh {
        clear_existing_mesh(engine, name)
    } else {
        crate::engine::overlay::remove_object_and_orphan_mesh(engine, name)
            .map_err(|(_, message)| anyhow::anyhow!(message))
    }
}

/// Matches the per-flake shade hash in `crystal::mesh` so native point-cloud
/// powder evaluates the flake shader with identical attributes.
pub(crate) fn snow_flake_hash(id: u32, seed: u32) -> u32 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(id.wrapping_mul(0x85EB_CA6B))
        .wrapping_add(0xC2B2_AE35);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

pub(crate) const POWDER_THINNESS: f32 = 0.4;

fn emit_native_powder(
    engine: &mut NativeEngine,
    name: &str,
    powder: &[AirborneSnow],
    material_name: &str,
) -> Result<()> {
    let mut positions = Vec::with_capacity(powder.len());
    let mut velocities = Vec::with_capacity(powder.len());
    let mut radii = Vec::with_capacity(powder.len());
    let mut mass = Vec::with_capacity(powder.len());
    let mut age = Vec::with_capacity(powder.len());
    let mut random = Vec::with_capacity(powder.len());
    let mut flake_shade = Vec::with_capacity(powder.len());
    for record in powder {
        if !record.position.iter().all(|value| value.is_finite())
            || !record.velocity.iter().all(|value| value.is_finite())
            || !record.radius.is_finite()
            || record.radius <= 0.0
            || !record.mass.is_finite()
            || !record.age.is_finite()
        {
            continue;
        }
        let kind = record.kind as usize;
        if kind != AirKind::Powder as usize {
            continue;
        }
        let hash = snow_flake_hash(record.id, record.seed);
        let flake_random = ((hash >> 8) & 0x00FF_FFFF) as f32 / 16_777_216.0;
        let fade = 1.0 / (1.0 + record.age.max(0.0) * 0.12);
        positions.push(record.position);
        velocities.push(record.velocity);
        radii.push(record.radius);
        mass.push(record.mass);
        age.push(record.age);
        random.push(flake_random);
        flake_shade.push([kind as f32 / 4.0, flake_random, fade, POWDER_THINNESS]);
    }
    if positions.is_empty() {
        return clear_existing_powder(engine, name);
    }
    let object = match engine.find(Kind::Object, name) {
        Ok(object)
            if crate::engine::object_kind_code(engine, object)
                == crate::engine::BA_OBJ_POINTCLOUD =>
        {
            object
        }
        Ok(_) => {
            crate::engine::overlay::remove_object_and_orphan_mesh(engine, name)
                .map_err(|(_, message)| anyhow::anyhow!(message))?;
            let cloud = engine
                .create(Kind::PointCloud, name)
                .map_err(anyhow::Error::msg)?;
            engine
                .create_object(name, Some(cloud))
                .map_err(anyhow::Error::msg)?
        }
        Err(_) => {
            let cloud = engine
                .create(Kind::PointCloud, name)
                .map_err(anyhow::Error::msg)?;
            engine
                .create_object(name, Some(cloud))
                .map_err(anyhow::Error::msg)?
        }
    };
    engine
        .pointcloud_upload(
            object,
            &positions,
            &velocities,
            &[
                ("radius", radii.as_slice()),
                ("mass", mass.as_slice()),
                ("age", age.as_slice()),
                ("random", random.as_slice()),
            ],
            None,
        )
        .map_err(anyhow::Error::msg)?;
    engine
        .pointcloud_set_attribute(
            object,
            "flake_shade",
            MeshAttributeType::FloatColor,
            MeshAttributeValues::Floats(flake_shade.as_flattened()),
        )
        .map_err(anyhow::Error::msg)?;
    assign_material_if_present(engine, object, material_name)?;
    Ok(())
}

fn ensure_native_cling_material(engine: &mut NativeEngine) -> Option<String> {
    let name = crate::snow::snow_recipe::CLING_MATERIAL;
    let handle = match engine.find(Kind::Material, name) {
        Ok(handle) => {
            if engine.node_tree(handle).ok().flatten().is_some() {
                let _ = engine.set_bool(handle, "use_fake_user", true);
                return Some(name.to_owned());
            }
            handle
        }
        Err(_) => engine.create(Kind::Material, name).ok()?,
    };
    let graph = crate::snow::cling_material_graph().ok()?;
    shader_ops::install_material_graph(engine, handle, &graph, None).ok()?;
    let _ = engine.set_bool(handle, "use_fake_user", true);
    Some(name.to_owned())
}

/// Give a mesh that carries snow its `snow_rest` anchor, once. Without a
/// solved rest pose its stored shape stands in. Returns whether it was added.
fn ensure_contact_rest(
    engine: &mut NativeEngine,
    object: Handle,
    rest: &[[f32; 4]],
) -> Result<bool> {
    let Some(data) = engine.ptr(object, "data").map_err(anyhow::Error::msg)? else {
        return Ok(false);
    };
    let Ok(geometry) = engine.mesh_geometry(data) else {
        return Ok(false);
    };
    let stored = {
        let mesh = engine.value(data).map_err(anyhow::Error::msg)?;
        let count = usize::try_from(mesh.int("attribute_storage.dna_attributes_num")).unwrap_or(0);
        mesh.array("attribute_storage.dna_attributes")
            .take(count)
            .any(|attribute| attribute.string("name") == "snow_rest")
    };
    if stored || geometry.positions.is_empty() {
        return Ok(false);
    }
    let own;
    let rest = if rest.len() == geometry.positions.len() {
        rest
    } else {
        let mut triangles = Vec::new();
        for face in geometry.face_offsets.windows(2) {
            let corners = geometry
                .corner_verts
                .get(face[0].max(0) as usize..face[1].max(0) as usize)
                .unwrap_or_default();
            for pair in corners.windows(2).skip(1) {
                triangles.push([corners[0], pair[0], pair[1]].map(|v| v as u32));
            }
        }
        own = ba_snow_gpu::contact_rest(&geometry.positions, &triangles);
        &own
    };
    engine
        .mesh_attribute_set(
            data,
            "snow_rest",
            MeshAttributeDomain::Point,
            MeshAttributeType::FloatColor,
            MeshAttributeValues::Floats(rest.as_flattened()),
        )
        .map_err(anyhow::Error::msg)?;
    Ok(true)
}

fn emit_native_cling(
    engine: &mut NativeEngine,
    name: &str,
    cling: &[ClingPoint],
    material_name: &str,
) -> Result<()> {
    let mut positions = Vec::with_capacity(cling.len());
    let mut velocities = Vec::with_capacity(cling.len());
    let mut radii = Vec::with_capacity(cling.len());
    let mut random = Vec::with_capacity(cling.len());
    let mut pack = Vec::with_capacity(cling.len());
    let mut wet = Vec::with_capacity(cling.len());
    let mut snow_state = Vec::with_capacity(cling.len());
    for point in cling {
        if !point.position.iter().all(|value| value.is_finite())
            || !point.velocity.iter().all(|value| value.is_finite())
            || !point.radius.is_finite()
            || point.radius <= 0.0
            || !point.pack.is_finite()
            || !point.wet.is_finite()
            || !point.random.is_finite()
        {
            continue;
        }
        positions.push(point.position);
        velocities.push(point.velocity);
        radii.push(point.radius);
        random.push(point.random);
        pack.push(point.pack);
        wet.push(point.wet);
        snow_state.push([
            (point.pack * 0.15).clamp(0.0, 0.15),
            0.35,
            (point.wet * 0.25).clamp(0.0, 0.04),
            1.0,
        ]);
    }
    if positions.is_empty() {
        return clear_existing_powder(engine, name);
    }
    let object = match engine.find(Kind::Object, name) {
        Ok(object)
            if crate::engine::object_kind_code(engine, object)
                == crate::engine::BA_OBJ_POINTCLOUD =>
        {
            object
        }
        Ok(_) => {
            crate::engine::overlay::remove_object_and_orphan_mesh(engine, name)
                .map_err(|(_, message)| anyhow::anyhow!(message))?;
            let cloud = engine
                .create(Kind::PointCloud, name)
                .map_err(anyhow::Error::msg)?;
            engine
                .create_object(name, Some(cloud))
                .map_err(anyhow::Error::msg)?
        }
        Err(_) => {
            let cloud = engine
                .create(Kind::PointCloud, name)
                .map_err(anyhow::Error::msg)?;
            engine
                .create_object(name, Some(cloud))
                .map_err(anyhow::Error::msg)?
        }
    };
    engine
        .pointcloud_upload(
            object,
            &positions,
            &velocities,
            &[
                ("radius", radii.as_slice()),
                ("random", random.as_slice()),
                ("snow_pack", pack.as_slice()),
                ("snow_wet", wet.as_slice()),
            ],
            None,
        )
        .map_err(anyhow::Error::msg)?;
    engine
        .pointcloud_set_attribute(
            object,
            "snow_state",
            MeshAttributeType::FloatColor,
            MeshAttributeValues::Floats(snow_state.as_flattened()),
        )
        .map_err(anyhow::Error::msg)?;
    let material = ensure_native_cling_material(engine)
        .unwrap_or_else(|| material_name.to_owned());
    assign_material_if_present(engine, object, &material)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn upload_tri_mesh(
    engine: &mut NativeEngine,
    name: &str,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    velocities: &[[f32; 3]],
    indices: &[u32],
    reset_transform: bool,
    material_name: &str,
) -> Result<Handle> {
    ensure!(
        indices.len().is_multiple_of(3),
        "mesh '{name}' index count is not a multiple of 3"
    );
    let corners: Vec<i32> = indices
        .iter()
        .map(|&i| i32::try_from(i))
        .collect::<std::result::Result<_, _>>()
        .with_context(|| format!("mesh '{name}' index exceeds Blender limits"))?;
    upload_or_replace_tri_mesh(engine, name, positions, &corners).map_err(anyhow::Error::msg)?;
    let object = engine
        .find(Kind::Object, name)
        .map_err(anyhow::Error::msg)?;
    if reset_transform {
        engine
            .set_json(object, "location", serde_json::json!([0.0, 0.0, 0.0]))
            .map_err(anyhow::Error::msg)?;
        engine
            .set_json(object, "rotation_euler", serde_json::json!([0.0, 0.0, 0.0]))
            .map_err(anyhow::Error::msg)?;
        engine
            .set_json(object, "scale", serde_json::json!([1.0, 1.0, 1.0]))
            .map_err(anyhow::Error::msg)?;
    }
    let vcount = positions.len();
    if vcount > 0 {
        if normals.len() == vcount {
            engine
                .mesh_attribute_set(
                    object,
                    "custom_normal",
                    MeshAttributeDomain::Point,
                    MeshAttributeType::FloatVector,
                    MeshAttributeValues::Floats(normals.as_flattened()),
                )
                .map_err(anyhow::Error::msg)?;
        } else {
            remove_attr_if_present(engine, object, "custom_normal")?;
        }
        if velocities.len() == vcount {
            engine
                .mesh_attribute_set(
                    object,
                    "velocity",
                    MeshAttributeDomain::Point,
                    MeshAttributeType::FloatVector,
                    MeshAttributeValues::Floats(velocities.as_flattened()),
                )
                .map_err(anyhow::Error::msg)?;
        } else {
            remove_attr_if_present(engine, object, "velocity")?;
        }
    }
    assign_material_if_present(engine, object, material_name)?;
    Ok(object)
}

/// Bind one decoded `SnowFrame` (surface mesh + `snow_state`, `snow_stain`,
/// `snow_glaze`, `custom_normal`, `velocity`, plus airborne `Flakes`, `Powder`,
/// and optional `Mist` VDB) into `engine`.
pub fn apply_snow_frame_to_engine(
    engine: &mut NativeEngine,
    spec: &SnowBindSpec<'_>,
    frame: &SnowFrame,
    scratch_dir: Option<&Path>,
) -> Result<()> {
    let is_overlay = spec.target_object.is_empty();
    let surface_name = if is_overlay {
        format!("Snow.{}.Surface", spec.index)
    } else {
        spec.target_object.to_owned()
    };
    let mesh = &frame.mesh;
    let vcount = mesh.positions.len();
    ensure!(
        mesh.normals.len() == vcount && mesh.surface.len() == vcount,
        "snow mesh '{surface_name}' arrays are inconsistent"
    );
    if mesh.indices.is_empty() && is_overlay {
        clear_existing_mesh(engine, &surface_name)?;
    } else {
        let object = upload_tri_mesh(
            engine,
            &surface_name,
            &mesh.positions,
            &mesh.normals,
            &mesh.velocities,
            &mesh.indices,
            is_overlay,
            spec.snow_material,
        )?;
        if vcount > 0 {
            engine
                .mesh_attribute_set(
                    object,
                    "snow_state",
                    MeshAttributeDomain::Point,
                    MeshAttributeType::FloatColor,
                    MeshAttributeValues::Floats(mesh.surface.as_flattened()),
                )
                .map_err(anyhow::Error::msg)?;
            if mesh.stain.len() == vcount {
                engine
                    .mesh_attribute_set(
                        object,
                        "snow_stain",
                        MeshAttributeDomain::Point,
                        MeshAttributeType::FloatColor,
                        MeshAttributeValues::Floats(mesh.stain.as_flattened()),
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            if mesh.glaze.len() == vcount {
                let glaze_rgba: Vec<[f32; 4]> =
                    mesh.glaze.iter().map(|&g| [g, g, g, g]).collect();
                engine
                    .mesh_attribute_set(
                        object,
                        "snow_glaze",
                        MeshAttributeDomain::Point,
                        MeshAttributeType::FloatColor,
                        MeshAttributeValues::Floats(glaze_rgba.as_flattened()),
                    )
                    .map_err(anyhow::Error::msg)?;
            }
        }
    }

    if !is_overlay {
        return Ok(());
    }

    let (eye, lens) = active_camera_eye_and_lens(engine);
    let pixel_angle = 36.0 / (lens.max(1.0) * 1280.0);
    let (fragments, rest): (Vec<AirborneSnow>, Vec<AirborneSnow>) = frame
        .air
        .iter()
        .copied()
        .partition(|a| a.kind == AirKind::Fragment as u32);
    let (powder, flakes): (Vec<_>, Vec<_>) = rest
        .into_iter()
        .partition(|a| a.kind == AirKind::Powder as u32);

    let emit_air = |engine: &mut NativeEngine,
                    label: &str,
                    air: &[AirborneSnow],
                    material: &str|
     -> Result<()> {
        let name = format!("Snow.{}.{label}", spec.index);
        if air.is_empty() {
            return clear_existing_mesh(engine, &name);
        }
        let air_mesh = crystal::mesh(air, Some(eye), pixel_angle)?;
        if air_mesh.indices.is_empty() {
            return clear_existing_mesh(engine, &name);
        }
        ensure!(
            air_mesh.positions.len() == air_mesh.shade.len(),
            "flake shade length mismatch"
        );
        let obj = upload_tri_mesh(
            engine,
            &name,
            &air_mesh.positions,
            &air_mesh.normals,
            &air_mesh.velocities,
            &air_mesh.indices,
            true,
            material,
        )?;
        engine
            .mesh_attribute_set(
                obj,
                "flake_shade",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(air_mesh.shade.as_flattened()),
            )
            .map_err(anyhow::Error::msg)?;
        Ok(())
    };

    emit_air(engine, "Flakes", &flakes, spec.flake_material)?;
    let visible = if spec.show_powder_mesh {
        fragments.as_slice()
    } else {
        &[]
    };
    emit_air(engine, "Fragments", visible, spec.powder_material)?;
    let powder_name = format!("Snow.{}.Powder", spec.index);
    if spec.show_powder_mesh && !powder.is_empty() {
        emit_native_powder(engine, &powder_name, &powder, spec.powder_material)?;
    } else {
        clear_existing_powder(engine, &powder_name)?;
    }
    let cling_name = format!("Snow.{}.Cling", spec.index);
    if frame.cling.is_empty() {
        clear_existing_powder(engine, &cling_name)?;
    } else {
        emit_native_cling(engine, &cling_name, &frame.cling, spec.snow_material)?;
    }
    for target in spec.contact_targets {
        let Some(contact_frame) = frame
            .contacts
            .iter()
            .find(|contact| contact.collider_index == target.collider_index)
        else {
            continue;
        };
        let start = target.vertex_offset as usize;
        let count = target.vertex_count as usize;
        let Some(end) = start.checked_add(count) else {
            continue;
        };
        let Some(contacts) = contact_frame.vertices.get(start..end) else {
            continue;
        };
        if count == 0 {
            continue;
        }
        let Ok(object) = engine.find(Kind::Object, &target.object_name) else {
            continue;
        };
        let Ok(Some(data)) = engine.ptr(object, "data") else {
            continue;
        };
        let Ok(geometry) = engine.mesh_geometry(data) else {
            continue;
        };
        if geometry.positions.len() != count {
            continue;
        }
        ensure_contact_rest(engine, object, &[])?;
        let pack: Vec<f32> = contacts.iter().map(|c| c.snow_pack).collect();
        let wet: Vec<f32> = contacts.iter().map(|c| c.snow_wet).collect();
        let stain: Vec<[f32; 4]> = contacts.iter().map(|c| c.snow_stain).collect();
        engine
            .mesh_attribute_set(
                object,
                "snow_pack",
                MeshAttributeDomain::Point,
                MeshAttributeType::Float,
                MeshAttributeValues::Floats(&pack),
            )
            .map_err(anyhow::Error::msg)?;
        engine
            .mesh_attribute_set(
                object,
                "snow_wet",
                MeshAttributeDomain::Point,
                MeshAttributeType::Float,
                MeshAttributeValues::Floats(&wet),
            )
            .map_err(anyhow::Error::msg)?;
        engine
            .mesh_attribute_set(
                object,
                "snow_stain",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(stain.as_flattened()),
            )
            .map_err(anyhow::Error::msg)?;
        snow::splice_snow_contact_object_materials(engine, object).map_err(anyhow::Error::msg)?;
    }

    if spec.mist_density > 0.0
        && let Some(dir) = scratch_dir
        && let Some(grid) = crystal::density_grid(&frame.air, spec.mist_cell)?
    {
        let mist = snow::mist_frame(&grid);
        if !mist.is_empty() {
            let vdb = vdb_writer::write_vdb_bytes(&mist, false)
                .map_err(|e| anyhow::anyhow!(e))?;
            let path = dir.join(format!("snow_{}_mist.vdb", spec.index));
            std::fs::write(&path, &vdb)?;
            let name = format!("Snow.{}.Mist", spec.index);
            let vol = match engine.find(Kind::Volume, &name) {
                Ok(v) => v,
                Err(_) => {
                    let v = engine
                        .create(Kind::Volume, &name)
                        .map_err(anyhow::Error::msg)?;
                    if engine.find(Kind::Object, &name).is_err() {
                        engine
                            .create_object(&name, Some(v))
                            .map_err(anyhow::Error::msg)?;
                    }
                    v
                }
            };
            engine
                .set_bool(vol, "is_sequence", false)
                .map_err(anyhow::Error::msg)?;
            engine
                .set_volume_filepath(vol, &path.to_string_lossy())
                .map_err(anyhow::Error::msg)?;
        }
    }
    let _ = spec.fps;
    Ok(())
}

/// Decode and bind one `BFLUID01` coupled liquid frame (`Fluid.{index}.Liquid`,
/// `Spray`, `Wetting.0`) into `engine`.
pub fn apply_bfluid01_to_engine(
    engine: &mut NativeEngine,
    spec: &Liquid01BindSpec<'_>,
    bytes: &[u8],
    expected_frame: u32,
) -> Result<()> {
    let surface = liquid::decode_bfluid01(bytes, expected_frame)?;
    ensure!(
        !surface.liquid.vertex_overflow && !surface.liquid.triangle_overflow,
        "truncated fluid mesh at frame {expected_frame}"
    );
    let liq_name = format!("Fluid.{}.Liquid", spec.index);
    if surface.liquid.indices.is_empty() {
        clear_existing_mesh(engine, &liq_name)?;
    } else {
        upload_tri_mesh(
            engine,
            &liq_name,
            &surface.liquid.positions,
            &surface.liquid.normals,
            &surface.liquid.velocities,
            &surface.liquid.indices,
            true,
            spec.body_material,
        )?;
    }

    let spray_name = format!("Fluid.{}.Spray", spec.index);
    match &surface.spray {
        Some(spray) if !spray.indices.is_empty() => {
            upload_tri_mesh(
                engine,
                &spray_name,
                &spray.positions,
                &spray.normals,
                &spray.velocities,
                &spray.indices,
                true,
                spec.spray_material,
            )?;
        }
        _ => clear_existing_mesh(engine, &spray_name)?,
    }

    let wet_name = format!("Fluid.{}.Wetting.0", spec.index);
    match &surface.wetting {
        Some((wet, mask)) if !wet.indices.is_empty() => {
            let obj = upload_tri_mesh(
                engine,
                &wet_name,
                &wet.positions,
                &wet.normals,
                &wet.velocities,
                &wet.indices,
                true,
                spec.pool_material,
            )?;
            if mask.len() == wet.positions.len() {
                engine
                    .mesh_attribute_set(
                        obj,
                        "wet_mask",
                        MeshAttributeDomain::Point,
                        MeshAttributeType::Float,
                        MeshAttributeValues::Floats(mask),
                    )
                    .map_err(anyhow::Error::msg)?;
                engine
                    .set_json(obj, "visible_shadow", serde_json::json!(false))
                    .map_err(anyhow::Error::msg)?;
            }
        }
        _ => clear_existing_mesh(engine, &wet_name)?,
    }
    Ok(())
}

fn put_len(out: &mut Vec<u8>, len: usize, label: &str) -> Result<()> {
    let n = u32::try_from(len).with_context(|| format!("BASIMSRC {label} overflow"))?;
    out.extend_from_slice(&n.to_le_bytes());
    Ok(())
}

fn put_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    put_len(out, s.len(), "string length")?;
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("BASIMSRC offset overflow")?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .context("truncated BASIMSRC")?;
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn count(&mut self, min_elem_bytes: usize, label: &str) -> Result<usize> {
        let n = usize::try_from(self.u32()?).with_context(|| format!("BASIMSRC {label} overflow"))?;
        let need = n
            .checked_mul(min_elem_bytes)
            .with_context(|| format!("BASIMSRC {label} overflow"))?;
        if need > self.bytes.len() - self.pos {
            bail!("truncated BASIMSRC {label} table");
        }
        Ok(n)
    }

    fn str(&mut self) -> Result<String> {
        let len = self.count(1, "string")?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| anyhow::anyhow!("invalid UTF-8 in BASIMSRC"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BaStatus, Document, ba_scene_free, ba_scene_new, ba_scene_save_blend,
        ba_scene_set_render_engine,
    };
    use std::ffi::CString;

    #[test]
    fn basimsrc_roundtrip_and_blend_persistence() {
        let mut engine = NativeEngine::new().unwrap();
        assert!(read_persisted_sim_sources(&engine).unwrap().is_none());

        let sources = PersistedSimSources {
            snow: vec![PersistedSnowSource {
                index: 0,
                cache_dir: "/tmp/snow/0123456789abcdef".into(),
                fps: 24.0,
                last_frame: 48,
                show_powder_mesh: true,
                mist_density: 0.25,
                mist_cell: 0.1,
                snow_material: "Snow.Look".into(),
                flake_material: "Snow.Flake".into(),
                powder_material: "Snow.Flake".into(),
                contact_targets: Vec::new(),
            }],
            liquids: vec![PersistedLiquidSource {
                index: 0,
                cache_dir: "/tmp/snow/liquid/0123456789abcdef".into(),
                fps: 24.0,
                body_material: "Liquid.0.Body".into(),
                spray_material: "Liquid.0.Spray".into(),
                pool_material: "Liquid.0.Pool".into(),
            }],
        };
        assert!(write_persisted_sim_sources(&mut engine, &sources).unwrap());
        assert!(!write_persisted_sim_sources(&mut engine, &sources).unwrap());

        let saved = engine.exact_save().to_vec();
        let mut reopened = NativeEngine::from_bytes(&saved).unwrap();
        assert_eq!(
            read_persisted_sim_sources(&reopened).unwrap().as_ref(),
            Some(&sources)
        );

        assert!(write_persisted_sim_sources(&mut reopened, &PersistedSimSources::default()).unwrap());
        assert!(read_persisted_sim_sources(&reopened).unwrap().is_none());
    }

    #[test]
    fn builtin_snow_material_graph_installs_into_native_engine() {
        let mut doc = Document::default();
        let graph = crate::snow::snow_material_graph(&mut doc).unwrap();
        let meta = crate::optics::OpticsMatMeta {
            ramp_stops: crate::snow::snow_recipe::TINT_POS
                .iter()
                .copied()
                .zip(crate::snow::snow_recipe::TINT_COLORS)
                .collect(),
            ..Default::default()
        };
        let mut engine = NativeEngine::new().unwrap();
        let mat = engine.create(Kind::Material, "Snow.Look").unwrap();
        shader_ops::install_material_graph(&mut engine, mat, &graph, Some(&meta))
            .expect("Snow.Look graph must install cleanly into NativeEngine");
    }

    #[test]
    fn scene_new_defaults_to_cycles_and_render_engine_overrides() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("default.blend");
        let p2 = dir.path().join("eevee.blend");
        let c1 = CString::new(p1.to_str().unwrap()).unwrap();
        let c2 = CString::new(p2.to_str().unwrap()).unwrap();
        let eevee = CString::new("BLENDER_EEVEE").unwrap();
        let cycles = CString::new("CYCLES").unwrap();
        let bogus = CString::new("NOT_AN_ENGINE").unwrap();

        let mut s = 0u64;
        unsafe {
            assert_eq!(ba_scene_new(&mut s), BaStatus::Ok);
            assert_eq!(ba_scene_save_blend(s, c1.as_ptr()), BaStatus::Ok);
            assert_eq!(
                ba_scene_set_render_engine(s, bogus.as_ptr()),
                BaStatus::InvalidArgument
            );
            assert_eq!(ba_scene_set_render_engine(s, eevee.as_ptr()), BaStatus::Ok);
            assert_eq!(ba_scene_save_blend(s, c2.as_ptr()), BaStatus::Ok);
            assert_eq!(ba_scene_free(s), BaStatus::Ok);
        }

        let e1 = NativeEngine::from_bytes(&std::fs::read(&p1).unwrap()).unwrap();
        assert_eq!(e1.rna_get_json("scene.render.engine").unwrap(), "\"CYCLES\"");
        let e2 = NativeEngine::from_bytes(&std::fs::read(&p2).unwrap()).unwrap();
        assert_eq!(
            e2.rna_get_json("scene.render.engine").unwrap(),
            "\"BLENDER_EEVEE\""
        );

        // Engine-backed scene handle via BaHostApi slot 298.
        let mut eng = NativeEngine::new().unwrap();
        let mut overlay = EngineOverlay::default();
        let api = crate::host::ba_host_api();
        crate::with_engine_scene_overlay(&mut eng, &mut overlay, |handle| unsafe {
            assert_eq!(
                ((*api).scene_set_render_engine)(handle, cycles.as_ptr()),
                BaStatus::Ok
            );
        });
        assert_eq!(
            eng.rna_get_json("scene.render.engine").unwrap(),
            "\"CYCLES\""
        );
    }

    #[test]
    fn bfluid01_and_snow_playback_replace_topology_with_custom_normal() {
        let make_mesh = |positions: Vec<[f32; 3]>, normals: Vec<[f32; 3]>, indices: Vec<u32>| {
            let vcount = positions.len();
            FluidMesh {
                positions,
                normals,
                velocities: vec![[0.1, 0.0, -0.2]; vcount],
                indices,
                active_cells: 1,
                vertex_overflow: false,
                triangle_overflow: false,
                extract_ms: 0.0,
            }
        };
        let f1_mesh = make_mesh(
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0.0, 0.0, 1.0]; 3],
            vec![0, 1, 2],
        );
        let f2_mesh = make_mesh(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![[0.0, 1.0, 0.0]; 4],
            vec![0, 1, 2, 0, 2, 3],
        );
        let f3_empty = make_mesh(vec![], vec![], vec![]);

        let b1 = encode_bfluid01_bytes(1, f1_mesh.clone(), None, Some((f1_mesh, vec![0.5; 3])))
            .unwrap();
        let b2 = encode_bfluid01_bytes(2, f2_mesh.clone(), None, Some((f2_mesh, vec![0.8; 4])))
            .unwrap();
        let b3 = encode_bfluid01_bytes(3, f3_empty, None, None).unwrap();

        let spec = Liquid01BindSpec {
            index: 0,
            body_material: "",
            spray_material: "",
            pool_material: "",
        };
        let mut engine = NativeEngine::new().unwrap();
        apply_bfluid01_to_engine(&mut engine, &spec, &b1, 1).expect("frame 1");
        apply_bfluid01_to_engine(&mut engine, &spec, &b2, 2)
            .expect("frame 2 topology change with custom_normal + velocity + wet_mask");

        let liq = engine.find(Kind::Object, "Fluid.0.Liquid").unwrap();
        let liq_mesh = engine.ptr(liq, "data").unwrap().unwrap();
        assert_eq!(engine.mesh_geometry(liq_mesh).unwrap().positions.len(), 4);
        let norms = engine
            .foreach_get_floats(liq_mesh, "attributes", "custom_normal", 3)
            .unwrap();
        assert_eq!(norms, [0.0, 1.0, 0.0].repeat(4));

        // Clearing to an empty frame must also drop incompatible attributes cleanly.
        apply_bfluid01_to_engine(&mut engine, &spec, &b3, 3).expect("frame 3 empty clear");
        assert_eq!(engine.mesh_geometry(liq_mesh).unwrap().positions.len(), 0);

        // Snow surface playback across changing vertex counts with custom_normal + snow_state.
        let snow_obj = upload_tri_mesh(
            &mut engine,
            "Snow.0.Surface",
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[[0.0, 0.0, 1.0]; 3],
            &[[0.0; 3]; 3],
            &[0, 1, 2],
            true,
            "",
        )
        .unwrap();
        engine
            .mesh_attribute_set(
                snow_obj,
                "snow_state",
                MeshAttributeDomain::Point,
                MeshAttributeType::FloatColor,
                MeshAttributeValues::Floats(&[0.5; 12]),
            )
            .unwrap();
        let snow_obj2 = upload_tri_mesh(
            &mut engine,
            "Snow.0.Surface",
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.5, 0.5, 0.2],
            ],
            &[[1.0, 0.0, 0.0]; 5],
            &[[0.0; 3]; 5],
            &[0, 1, 4, 1, 2, 4, 2, 3, 4],
            true,
            "",
        )
        .expect("snow frame 2 topology change");
        let snow_mesh = engine.ptr(snow_obj2, "data").unwrap().unwrap();
        let snow_norms = engine
            .foreach_get_floats(snow_mesh, "attributes", "custom_normal", 3)
            .unwrap();
        assert_eq!(snow_norms, [1.0, 0.0, 0.0].repeat(5));
    }

    #[test]
    fn snow_powder_emits_native_pointcloud_bapcld02_with_velocities() {
        use ba_snow_gpu::SnowMesh;
        let powder_positions = [[1.0f32, 2.0, 3.0], [-0.5f32, 0.75, 4.0]];
        let powder_velocities = [[3.0f32, -1.5, 0.25], [-2.0f32, 0.5, -0.125]];
        let powder_radii = [0.02f32, 0.004];
        let powder = [
            AirborneSnow {
                position: powder_positions[0],
                radius: powder_radii[0],
                velocity: powder_velocities[0],
                kind: AirKind::Powder as u32,
                rotation: [0.0, 0.0, 0.0, 1.0],
                mass: 5e-7,
                age: 0.25,
                id: 7,
                seed: 41,
            },
            AirborneSnow {
                position: powder_positions[1],
                radius: powder_radii[1],
                velocity: powder_velocities[1],
                kind: AirKind::Powder as u32,
                rotation: [0.0, 0.0, 0.0, 1.0],
                mass: 2.5e-7,
                age: 1.5,
                id: 9,
                seed: 77,
            },
        ];
        let flake = AirborneSnow {
            position: [0.0, 0.0, 5.0],
            radius: 0.01,
            velocity: [0.0, 0.0, -0.4],
            kind: AirKind::Dendrite as u32,
            rotation: [0.0, 0.0, 0.0, 1.0],
            mass: 1e-6,
            age: 0.5,
            id: 3,
            seed: 11,
        };
        let empty_mesh = || SnowMesh {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            surface: Vec::new(),
            velocities: Vec::new(),
            stain: Vec::new(),
            glaze: Vec::new(),
        };
        let frame = SnowFrame {
            frame: 0,
            mesh: empty_mesh(),
            air: vec![
                powder[0],
                flake,
                powder[1],
                AirborneSnow {
                    kind: AirKind::Fragment as u32,
                    id: 12,
                    ..powder[1]
                },
            ],
            contacts: Vec::new(),
            cling: Vec::new(),
        };
        let spec = SnowBindSpec {
            index: 0,
            target_object: "",
            fps: 24.0,
            show_powder_mesh: true,
            mist_density: 0.0,
            mist_cell: 0.1,
            snow_material: "",
            flake_material: "",
            powder_material: "",
            contact_targets: &[],
        };
        let mut engine = NativeEngine::new().unwrap();
        apply_snow_frame_to_engine(&mut engine, &spec, &frame, None).unwrap();
        assert!(engine.find(Kind::Object, "Snow.0.Flakes").is_ok());
        assert!(engine.find(Kind::Object, "Snow.0.Fragments").is_ok());
        let object = engine.find(Kind::Object, "Snow.0.Powder").unwrap();
        assert_eq!(
            crate::engine::object_kind_code(&engine, object),
            crate::engine::BA_OBJ_POINTCLOUD
        );
        assert_eq!(engine.pointcloud_point_count(object).unwrap(), 2);
        let names = engine.pointcloud_attribute_names(object).unwrap();
        for expected in ["position", "velocity", "radius", "random", "flake_shade"] {
            assert!(
                names.iter().any(|name| name == expected),
                "missing {expected} in {names:?}"
            );
        }
        let data_handle = engine.ptr(object, "data").unwrap().unwrap();
        let point_data =
            ba_data_abi::blend::strands::read_pointcloud_data(engine.document(), data_handle.old()).unwrap();
        let flake_shade = point_data
            .attrs
            .iter()
            .find_map(|(name, values)| match (name.as_str(), values) {
                ("flake_shade", ba_data_abi::blend::strands::PointAttrValues::Float4(values)) => {
                    Some(values.as_slice())
                }
                _ => None,
            })
            .expect("flake_shade attribute");
        let expected_shade = |record: &AirborneSnow| {
            let hash = snow_flake_hash(record.id, record.seed);
            let random = ((hash >> 8) & 0x00FF_FFFF) as f32 / 16_777_216.0;
            let fade = 1.0 / (1.0 + record.age.max(0.0) * 0.12);
            [1.0, random, fade, 0.4]
        };
        assert_eq!(flake_shade.len(), 2);
        for (got, record) in flake_shade.iter().zip(&powder) {
            let want = expected_shade(record);
            for k in 0..4 {
                assert_eq!(got[k].to_bits(), want[k].to_bits());
            }
        }

        engine.frame_set(0).unwrap();
        let snap = engine.snapshot();
        let root = snap.root_record();
        let entity = engine.object_entity_id("Snow.0.Powder").unwrap();
        let asset = ba_core::scene::ids(&snap, root.assets)
            .filter_map(|id| snap.asset(id))
            .find(|bytes| bytes.starts_with(b"BAPCLD02"))
            .expect("BAPCLD02 asset");
        assert_eq!(&asset[..8], b"BAPCLD02");
        let mut at = 8usize;
        assert_eq!(&asset[at..at + 16], &entity[..]);
        at += 16;
        at += 16;
        let flags = u32::from_le_bytes(asset[at..at + 4].try_into().unwrap());
        at += 4;
        assert_ne!(flags & 4, 0, "BAPCLD02 velocity flag");
        let count = u32::from_le_bytes(asset[at..at + 4].try_into().unwrap());
        at += 4;
        assert_eq!(count, 2);
        let mut positions = Vec::new();
        let mut radii = Vec::new();
        for _ in 0..count {
            let x = f32::from_le_bytes(asset[at..at + 4].try_into().unwrap());
            let y = f32::from_le_bytes(asset[at + 4..at + 8].try_into().unwrap());
            let z = f32::from_le_bytes(asset[at + 8..at + 12].try_into().unwrap());
            let radius = f32::from_le_bytes(asset[at + 12..at + 16].try_into().unwrap());
            positions.push([x, y, z]);
            radii.push(radius);
            at += 16;
        }
        let mut random = Vec::new();
        if flags & 2 != 0 {
            for _ in 0..count {
                random.push(f32::from_le_bytes(asset[at..at + 4].try_into().unwrap()));
                at += 4;
            }
        }
        let mut velocities = Vec::new();
        for _ in 0..count {
            let x = f32::from_le_bytes(asset[at..at + 4].try_into().unwrap());
            let y = f32::from_le_bytes(asset[at + 4..at + 8].try_into().unwrap());
            let z = f32::from_le_bytes(asset[at + 8..at + 12].try_into().unwrap());
            velocities.push([x, y, z]);
            at += 12;
        }
        let attr_count = u32::from_le_bytes(asset[at..at + 4].try_into().unwrap());
        at += 4;
        for _ in 0..attr_count {
            let name_len =
                u32::from_le_bytes(asset[at..at + 4].try_into().unwrap()) as usize;
            at += 4 + name_len;
            let components =
                u32::from_le_bytes(asset[at..at + 4].try_into().unwrap()) as usize;
            at += 4;
            at += count as usize * components * 4;
        }
        assert_eq!(at, asset.len(), "trailing bytes in BAPCLD02");
        for (got, want) in positions.iter().zip(powder_positions) {
            for k in 0..3 {
                assert_eq!(got[k].to_bits(), want[k].to_bits());
            }
        }
        for (got, want) in radii.iter().zip(powder_radii) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        for (got, want) in velocities.iter().zip(powder_velocities) {
            for k in 0..3 {
                assert_eq!(got[k].to_bits(), want[k].to_bits());
            }
        }
        assert_eq!(random.len(), 2);
        for (got, record) in random.iter().zip(&powder) {
            let hash = snow_flake_hash(record.id, record.seed);
            let want = ((hash >> 8) & 0x00FF_FFFF) as f32 / 16_777_216.0;
            assert_eq!(got.to_bits(), want.to_bits());
        }

        let cleared = SnowFrame {
            frame: 1,
            mesh: empty_mesh(),
            air: Vec::new(),
            contacts: Vec::new(),
            cling: Vec::new(),
        };
        apply_snow_frame_to_engine(&mut engine, &spec, &cleared, None).unwrap();
        if let Ok(object) = engine.find(Kind::Object, "Snow.0.Powder") {
            assert_eq!(engine.pointcloud_point_count(object).unwrap(), 0);
            assert!(engine.pointcloud_attribute_names(object).unwrap().is_empty());
        }
    }
    #[test]
    fn basimsrc_contact_targets_and_native_cling_playback() {
        use ba_snow_gpu::{SnowMesh, SolidContactFrame, SolidVertexContact};

        let target = PersistedContactTarget {
            collider_index: 3,
            object_name: "Target.Body".into(),
            vertex_offset: 0,
            vertex_count: 3,
        };
        let without = PersistedSimSources {
            snow: vec![PersistedSnowSource {
                index: 0,
                cache_dir: "/tmp/snow/plain".into(),
                fps: 24.0,
                last_frame: 10,
                show_powder_mesh: false,
                mist_density: 0.0,
                mist_cell: 0.0,
                snow_material: "Snow.Look".into(),
                flake_material: "Snow.Flake".into(),
                powder_material: "Snow.Powder".into(),
                contact_targets: Vec::new(),
            }],
            liquids: Vec::new(),
        };
        let mut with = without.clone();
        with.snow[0].contact_targets.push(target.clone());

        let plain_bytes = without.encode().unwrap();
        let target_bytes = with.encode().unwrap();
        assert!(target_bytes.len() > plain_bytes.len());
        assert_eq!(
            PersistedSimSources::decode(&plain_bytes).unwrap(),
            without
        );
        assert_eq!(
            PersistedSimSources::decode(&target_bytes).unwrap(),
            with
        );
        assert_eq!(
            PersistedSimSources::decode(&target_bytes)
                .unwrap()
                .snow[0]
                .contact_targets,
            vec![target.clone()]
        );

        let mut engine = NativeEngine::new().unwrap();
        upload_or_replace_tri_mesh(
            &mut engine,
            "Target.Body",
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[0, 1, 2],
        )
        .unwrap();
        let target_obj = engine.find(Kind::Object, "Target.Body").unwrap();
        let target_mesh = engine.ptr(target_obj, "data").unwrap().unwrap();

        let cling = vec![
            ClingPoint {
                position: [1.0, 2.0, 3.0],
                radius: 0.015,
                velocity: [0.1, -0.2, 0.3],
                collider_index: 3,
                tri_index: 0,
                bary_u: 0.25,
                bary_v: 0.25,
                normal_offset: 0.01,
                pack: 0.8,
                wet: 0.4,
                random: 0.25,
                id: 11,
            },
            ClingPoint {
                position: [-0.5, 0.25, 0.75],
                radius: 0.005,
                velocity: [-0.4, 0.2, 0.05],
                collider_index: 3,
                tri_index: 0,
                bary_u: 0.5,
                bary_v: 0.1,
                normal_offset: 0.005,
                pack: 0.2,
                wet: 0.9,
                random: 0.75,
                id: 12,
            },
        ];
        let contacts = vec![SolidContactFrame {
            collider_index: 3,
            vertices: vec![
                SolidVertexContact {
                    snow_pack: 0.25,
                    snow_wet: 0.5,
                    _pad: [0.0; 2],
                    snow_stain: [0.1, 0.2, 0.3, 0.4],
                },
                SolidVertexContact {
                    snow_pack: 0.5,
                    snow_wet: 0.75,
                    _pad: [0.0; 2],
                    snow_stain: [0.2, 0.3, 0.4, 0.5],
                },
                SolidVertexContact {
                    snow_pack: 0.9,
                    snow_wet: 0.1,
                    _pad: [0.0; 2],
                    snow_stain: [0.3, 0.4, 0.5, 0.6],
                },
            ],
        }];
        let spec = SnowBindSpec {
            index: 0,
            target_object: "",
            fps: 24.0,
            show_powder_mesh: false,
            mist_density: 0.0,
            mist_cell: 0.0,
            snow_material: "",
            flake_material: "",
            powder_material: "",
            contact_targets: std::slice::from_ref(&target),
        };
        let frame = SnowFrame {
            frame: 0,
            mesh: SnowMesh::default(),
            air: Vec::new(),
            contacts,
            cling,
        };
        apply_snow_frame_to_engine(&mut engine, &spec, &frame, None).unwrap();

        let object = engine.find(Kind::Object, "Snow.0.Cling").unwrap();
        assert_eq!(
            crate::engine::object_kind_code(&engine, object),
            crate::engine::BA_OBJ_POINTCLOUD
        );
        assert_eq!(engine.pointcloud_point_count(object).unwrap(), 2);
        let names = engine.pointcloud_attribute_names(object).unwrap();
        for expected in [
            "position",
            "velocity",
            "radius",
            "random",
            "snow_pack",
            "snow_wet",
            "snow_state",
        ] {
            assert!(
                names.iter().any(|name| name == expected),
                "missing {expected} in {names:?}"
            );
        }
        let data_handle = engine.ptr(object, "data").unwrap().unwrap();
        let point_data =
            ba_data_abi::blend::strands::read_pointcloud_data(engine.document(), data_handle.old()).unwrap();
        assert_eq!(point_data.positions.len(), 2);
        assert_eq!(point_data.radii, vec![0.015, 0.005]);
        let snow_state = point_data
            .attrs
            .iter()
            .find_map(|(name, values)| match (name.as_str(), values) {
                ("snow_state", ba_data_abi::blend::strands::PointAttrValues::Float4(values)) => {
                    Some(values.as_slice())
                }
                _ => None,
            })
            .expect("snow_state attribute");
        assert_eq!(snow_state.len(), 2);
        for (got, want) in snow_state[0].iter().zip([0.12f32, 0.35, 0.04, 1.0]) {
            assert!((*got - want).abs() < 1e-6, "{got} != {want}");
        }
        for (got, want) in snow_state[1].iter().zip([0.03f32, 0.35, 0.04, 1.0]) {
            assert!((*got - want).abs() < 1e-6, "{got} != {want}");
        }

        let pack = engine
            .foreach_get_floats(target_mesh, "attributes", "snow_pack", 1)
            .unwrap();
        let wet = engine
            .foreach_get_floats(target_mesh, "attributes", "snow_wet", 1)
            .unwrap();
        let stain = engine
            .foreach_get_floats(target_mesh, "attributes", "snow_stain", 4)
            .unwrap();
        assert_eq!(pack, vec![0.25, 0.5, 0.9]);
        assert_eq!(wet, vec![0.5, 0.75, 0.1]);
        assert_eq!(stain, vec![0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6]);

        let cleared = SnowFrame {
            frame: 1,
            mesh: SnowMesh::default(),
            air: Vec::new(),
            contacts: Vec::new(),
            cling: Vec::new(),
        };
        apply_snow_frame_to_engine(&mut engine, &spec, &cleared, None).unwrap();
        assert_eq!(engine.pointcloud_point_count(object).unwrap(), 0);
        assert!(engine.pointcloud_attribute_names(object).unwrap().is_empty());
    }

}
