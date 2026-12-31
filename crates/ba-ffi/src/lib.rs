//! Baku's standalone C interface. See `include/baku.h` for the ABI contract.
//! Handles are integer keys, never addresses. Calls take a strong reference
//! before releasing the table lock, so concurrent free cannot invalidate them.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod actor;
pub mod armature;
mod asset;
mod bake_ex;
pub mod cloth_raw;
mod dynamics;
mod engine;
mod eval;
pub mod ext;
mod failure_site;
mod film;
mod garment;
mod fluid;
mod game_ops;
pub mod host;
mod links;
mod liquid;
mod model;
mod motion;
mod objects;
mod optics;
mod passes;
mod physical;
mod reply;
mod scene;
mod shader;
pub mod sim_persist;
pub use sim_persist::{
    engine_ensure_sim_frames, engine_persist_sim_sources, engine_persist_sim_sources_for_save,
};
mod smoke;
mod soft;
pub use soft::*;
pub mod snow_export;
mod coupling;
mod snow;
pub use coupling::{BaSnowLiquidCoupling, ba_scene_couple_snow_liquid};
mod spatial;
mod texture;
mod vision;
mod workbench;
mod worker;
pub use actor::*;
pub use armature::*;
pub use asset::*;
pub use bake_ex::ba_scene_bake_ex;
pub use cloth_raw::*;
pub use dynamics::*;
pub use engine::*;
pub use ext::*;
pub use failure_site::{FailureSite, last_failure_site};
pub use film::*;
pub use garment::*;
pub use fluid::*;
pub use game_ops::{
    BaMeshInfo, ba_mesh_read,
    ba_image_pack, ba_image_save_ex, ba_mesh_attr_add, ba_mesh_attr_names,
    ba_mesh_attr_read_colors, ba_mesh_attr_remove, ba_mesh_attr_set_colors, ba_mesh_uv_add,
    ba_mesh_uv_layers, ba_mesh_uv_lightmap_pack, ba_mesh_uv_remove, ba_mesh_uv_set_active,
    ba_mesh_uv_smart_project, ba_object_clear_materials, ba_object_poly_count,
    ba_object_set_material_slot, ba_scene_export_asset_ex, ba_scene_find_image,
    ba_scene_purge_orphans, ba_scene_save_blend_ex,
};
pub use host::*;
pub use host::{HostBakeFn, HostExportFn, HostImport, HostImportFn, HostJoint, with_host_pipeline_ops};
pub use links::*;
pub use liquid::*;
pub use model::*;
pub use objects::*;
pub use optics::BaLiquidLook;
pub use passes::*;
pub use physical::*;
pub use shader::*;
pub use smoke::*;
pub use snow::*;
pub use snow_export::{
    ba_scene_snow_bake_maps, ba_scene_snow_materialize, bake_overlay_snow_maps,
    bake_snow_maps_from_meshes,
};
pub use spatial::*;
pub use texture::*;
pub use vision::*;
pub use workbench::*;

use ba_data_abi::blend::writer::{Geometry, MeshObject, Scene, Transform};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::{CStr, CString, c_char},
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    process::Command,
    ptr::{self, NonNull},
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

#[repr(i32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BaStatus {
    Ok = 0,
    InvalidArgument = 1,
    InvalidHandle = 2,
    BufferTooSmall = 3,
    Io = 4,
    Engine = 5,
    Panic = 6,
}

type Failure = (BaStatus, String);
type Result<T = ()> = std::result::Result<T, Failure>;
fn invalid(msg: &str) -> Failure {
    (BaStatus::InvalidArgument, msg.to_owned())
}
fn engine(e: impl std::fmt::Display) -> Failure {
    (BaStatus::Engine, format!("{e:#}"))
}
fn io(e: std::io::Error) -> Failure {
    (BaStatus::Io, io_text(&e))
}
/// The reason without the platform's error number.
fn io_text(e: &std::io::Error) -> String {
    let text = e.to_string();
    match text.rfind(" (os error ") {
        Some(end) => text[..end].to_owned(),
        None => text,
    }
}
/// An I/O failure on `path`, naming the file that was tried.
pub(crate) fn io_at(path: impl AsRef<std::path::Path>) -> impl FnOnce(std::io::Error) -> Failure {
    move |e| {
        let path = path.as_ref().display();
        if e.kind() != std::io::ErrorKind::NotFound {
            return (BaStatus::Io, format!("cannot use '{path}': {}", io_text(&e)));
        }
        let base = BASE_DIR
            .try_with(|dir| dir.borrow().as_ref().map(|dir| dir.display().to_string()))
            .ok()
            .flatten();
        let start = base.map_or_else(|| "the working directory".to_owned(), |dir| format!("'{dir}'"));
        (
            BaStatus::Io,
            format!("'{path}' does not exist | fix: pass an existing file; relative paths start at {start}"),
        )
    }
}
/// A lookup by name that found nothing: the closest names that exist, or all of a short list.
pub(crate) fn unknown_name(kind: &str, name: &str, names: &[String]) -> Failure {
    if names.is_empty() {
        return invalid(&format!("no {kind} is named \"{name}\"; the scene has no {kind} yet | fix: create it before this call, or load the file that has it first (`ba run --in FILE` or `session.open`)"));
    }
    let all: Vec<&str> = names.iter().map(String::as_str).collect();
    let close = ba_shape::shape::diag::nearest(name, &all, 3);
    let quoted = |names: &[&str]| {
        names.iter().map(|name| format!("\"{name}\"")).collect::<Vec<_>>().join(", ")
    };
    if !close.is_empty() {
        return invalid(&format!(
            "no {kind} is named \"{name}\"; similar names: {} | fix: use the exact name, or create \"{name}\" before this call",
            quoted(&close)
        ));
    }
    let rest = if all.len() > 12 { format!(" and {} more", all.len() - 12) } else { String::new() };
    invalid(&format!(
        "no {kind} is named \"{name}\"; the scene has {}{rest} | fix: use one of these names, or create \"{name}\" before this call",
        quoted(&all[..all.len().min(12)])
    ))
}
/// Reject `value` unless it lies in `low..=high`.
pub(crate) fn within(what: &str, value: f32, low: f32, high: f32) -> Result {
    if (low..=high).contains(&value) {
        return Ok(());
    }
    Err(invalid(&if high == f32::MAX {
        format!("{what} is {value} | fix: pass {low} or more")
    } else {
        format!("{what} is {value} | fix: pass {low} to {high}")
    }))
}
/// Reject `value` unless it is above 0.
pub(crate) fn above_zero(what: &str, value: f32) -> Result {
    if value.is_finite() && value > 0. {
        return Ok(());
    }
    Err(invalid(&format!("{what} is {value} | fix: pass a number above 0")))
}

thread_local! {
    static ERROR: RefCell<CString> = RefCell::default();
    static BASE_DIR: RefCell<Option<std::path::PathBuf>> = const { RefCell::new(None) };
    static PREVIEW_PRESET: Cell<Option<ba_core::preview_raster::Preset>> = const { Cell::new(None) };
}

/// Run `f` with a thread-local preview raster preset override, restoring the
/// previous value on return or panic.
pub fn with_preview_preset<R>(
    preset: Option<ba_core::preview_raster::Preset>,
    f: impl FnOnce() -> R,
) -> R {
    struct Guard(Option<ba_core::preview_raster::Preset>);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = PREVIEW_PRESET.try_with(|slot| slot.set(self.0));
        }
    }
    let prev = PREVIEW_PRESET.with(|slot| slot.replace(preset));
    let _guard = Guard(prev);
    f()
}

pub(crate) fn active_preview_preset() -> Option<ba_core::preview_raster::Preset> {
    PREVIEW_PRESET.try_with(Cell::get).ok().flatten()
}

fn preview_preset_tag(preset: Option<ba_core::preview_raster::Preset>) -> u32 {
    match preset {
        None => 0,
        Some(ba_core::preview_raster::Preset::Workbench) => 1,
        Some(ba_core::preview_raster::Preset::Wireframe) => 2,
    }
}

pub(crate) fn parse_preview_device(raw: &str) -> Result<ba_core::preview_raster::Device> {
    use ba_core::preview_raster::Device;
    match raw.trim().to_ascii_uppercase().as_str() {
        "CPU" => Ok(Device::Cpu),
        "AUTO" | "" => {
            if std::env::var("BAKU_GPU").as_deref() == Ok("0") {
                Ok(Device::Cpu)
            } else {
                Ok(Device::Auto)
            }
        }
        "GPU" | "OPTIX" | "METAL" | "CUDA" | "HIP" | "ONEAPI" => Ok(Device::Gpu),
        _ => Err(invalid(&format!(
            "device {raw:?} does not exist | fix: pass \"CPU\", \"GPU\", \"AUTO\", \"OPTIX\", \"CUDA\", \"HIP\", \"METAL\" or \"ONEAPI\""
        ))),
    }
}

pub(crate) fn preview_settings(
    preset: ba_core::preview_raster::Preset,
    width: u32,
    height: u32,
    transparent: bool,
) -> ba_core::preview_raster::Settings {
    let defaults = ba_core::preview_raster::Settings::default();
    ba_core::preview_raster::Settings {
        width: width as usize,
        height: height as usize,
        preset,
        background: if transparent {
            [0, 0, 0, 0]
        } else {
            defaults.background
        },
        ..defaults
    }
}

pub(crate) fn render_preview_snapshot(
    snapshot: &ba_data_abi::scene_graph::Snapshot,
    preset: ba_core::preview_raster::Preset,
    width: u32,
    height: u32,
    device: ba_core::preview_raster::Device,
    transparent: bool,
    need_depth: bool,
) -> Result<ba_core::dom::RenderOutput> {
    let settings = preview_settings(preset, width, height, transparent);
    ba_core::dom::render_preview_raster_with_options(snapshot, settings, device, need_depth)
        .map_err(engine)
}

pub(crate) fn preview_output_to_rgba(
    out: ba_core::dom::RenderOutput,
) -> Result<image::RgbaImage> {
    image::RgbaImage::from_raw(out.width, out.height, out.rgba)
        .ok_or_else(|| engine("malformed RGBA8 framebuffer from preview rasterizer"))
}

pub(crate) fn preview_rgba_to_linear(rgba: &[u8]) -> Vec<[f32; 4]> {
    let mut linear = Vec::with_capacity(rgba.len() / 4);
    for px in rgba.as_chunks::<4>().0 {
        let a = f32::from(px[3]) / 255.0;
        let mut r = ba_core::preview_raster::srgb_to_linear_u8(px[0]);
        let mut g = ba_core::preview_raster::srgb_to_linear_u8(px[1]);
        let mut b = ba_core::preview_raster::srgb_to_linear_u8(px[2]);
        if a < 1.0 {
            r *= a;
            g *= a;
            b *= a;
        }
        linear.push([r, g, b, a]);
    }
    linear
}

pub(crate) fn set_thread_error(msg: &str) {
    if !msg.is_empty() {
        failure_site::record(msg);
    }
    store_error_text(msg);
}

fn store_error_text(msg: &str) {
    let text = CString::new(msg.replace('\0', "\\0")).unwrap_or_default();
    let _ = ERROR.try_with(|e| e.replace(text));
}

pub(crate) fn panic_text(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("no message")
}

pub(crate) fn boundary(f: impl FnOnce() -> Result) -> BaStatus {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let (status, message) = match f() {
            Ok(()) => (BaStatus::Ok, String::new()),
            Err(pair) => pair,
        };
        set_thread_error(&message);
        status
    }));
    match result {
        Ok(status) => status,
        Err(payload) => {
            // A user-supplied panic payload can itself panic on drop.
            if let Err(nested) = catch_unwind(AssertUnwindSafe(|| {
                set_thread_error(&format!("engine panic: {}", panic_text(payload.as_ref())));
                drop(payload);
            })) {
                std::mem::forget(nested);
            }
            BaStatus::Panic
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_last_error() -> *const c_char {
    catch_unwind(|| {
        ERROR
            .try_with(|e| e.borrow().as_ptr())
            .unwrap_or(c"thread exiting".as_ptr())
    })
    .unwrap_or(c"error unavailable".as_ptr())
}

/// Sanitize and record a caller-supplied UTF-8 diagnostic as this thread's
/// `ba_last_error()`. Strips a trailing NUL, replaces invalid UTF-8 sequences,
/// and drops control characters other than `\t`, `\r`, and `\n`. Empty or
/// whitespace-only inputs leave the existing error untouched.
///
/// # Safety
/// When `len > 0`, `msg` must be non-null and readable for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_set_last_error(msg: *const u8, len: usize) {
    let _ = catch_unwind(|| {
        if msg.is_null() || len == 0 || len > isize::MAX as usize {
            return;
        }
        // SAFETY: caller guarantees `msg` is readable for `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(msg, len) };
        let bytes = bytes.strip_suffix(&[0]).unwrap_or(bytes);
        let text = String::from_utf8_lossy(bytes);
        let cleaned: String = text
            .chars()
            .filter(|&c| !c.is_control() || matches!(c, '\t' | '\r' | '\n'))
            .collect();
        let trimmed = cleaned.trim();
        if !trimmed.is_empty() {
            failure_site::record_raised(trimmed);
            store_error_text(trimmed);
        }
    });
}

type Table<T> = LazyLock<Mutex<HashMap<u64, Arc<Mutex<T>>>>>;
const fn table<T>() -> Table<T> {
    LazyLock::new(|| Mutex::new(HashMap::new()))
}
fn insert<T>(table: &Table<T>, value: T) -> Result<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| engine("handle space exhausted"))?;
    table
        .lock()
        .map_err(|_| engine("handle table poisoned"))?
        .insert(id, Arc::new(Mutex::new(value)));
    Ok(id)
}
fn bad_handle() -> Failure {
    (BaStatus::InvalidHandle, "unknown or freed handle".into())
}
fn with<T, V>(table: &Table<T>, id: u64, f: impl FnOnce(&mut T) -> Result<V>) -> Result<V> {
    let item = table
        .lock()
        .map_err(|_| engine("handle table poisoned"))?
        .get(&id)
        .cloned()
        .ok_or_else(bad_handle)?;
    let mut guard = item.lock().map_err(|_| engine("handle poisoned"))?;
    f(&mut guard)
}
fn remove<T>(table: &Table<T>, id: u64) -> Result {
    let item = table
        .lock()
        .map_err(|_| engine("handle table poisoned"))?
        .remove(&id)
        .ok_or_else(bad_handle)?;
    drop(item);
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaBytes {
    pub data: *mut u8,
    pub len: usize,
    pub capacity: usize,
}

impl Default for BaBytes {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            len: 0,
            capacity: 0,
        }
    }
}

/// # Safety
/// `bytes` must point to a writable, aligned `BaBytes` initialized to zero or returned by Baku.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_bytes_free(bytes: *mut BaBytes) -> BaStatus {
    boundary(|| {
        let slot = pointer(bytes)?;
        let current = unsafe { slot.read() };
        if current.data.is_null() {
            if current.len != 0 || current.capacity != 0 {
                return Err(invalid("corrupt null BaBytes length or capacity"));
            }
            return Ok(());
        }
        if current.capacity == 0
            || current.len > current.capacity
            || current.capacity > isize::MAX as usize
        {
            return Err(invalid("invalid BaBytes capacity"));
        }
        unsafe {
            slot.write(BaBytes::default());
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                current.data,
                current.capacity,
            )));
        }
        Ok(())
    })
}

fn pointer<T>(p: *mut T) -> Result<NonNull<T>> {
    if !p.is_aligned() {
        return Err(invalid("misaligned pointer"));
    }
    NonNull::new(p).ok_or_else(|| invalid("null pointer"))
}
// The caller guarantees a readable allocation for the declared length.
unsafe fn slice<'a, T>(p: *const T, n: usize) -> Result<&'a [T]> {
    if n == 0 {
        return Ok(&[]);
    }
    if n > isize::MAX as usize / size_of::<T>() {
        return Err(invalid("slice size overflow"));
    }
    unsafe {
        Ok(std::slice::from_raw_parts(
            pointer(p.cast_mut())?.as_ptr(),
            n,
        ))
    }
}
pub(crate) unsafe fn raw_cstr(p: *const c_char) -> Result<String> {
    pointer(p.cast_mut())?;
    // SAFETY: caller guarantees a readable NUL-terminated string.
    let s = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| invalid("invalid UTF-8"))?;
    Ok(s.to_owned())
}

unsafe fn text(p: *const c_char) -> Result<String> {
    let s = unsafe { raw_cstr(p)? };
    if s.is_empty() {
        return Err(invalid("a required text argument is empty | fix: pass a non-empty name or path"));
    }
    Ok(s)
}

/// Set the thread-local scoped preview engine used by subsequent renders
/// without mutating scene SDNA.
///
/// # Safety
/// `engine_name` must be a readable NUL-terminated UTF-8 string (may be empty).
/// `out_prev`, when non-null, must be aligned and writable for one `u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_film_engine(
    scene: u64,
    engine_name: *const c_char,
    out_prev: *mut u32,
) -> BaStatus {
    // Restored after a failed render, whose reason must survive that.
    let reason = crate::host::last_error_string();
    let status = boundary(|| {
        if !engine::is_engine_scene(scene) {
            with(&SCENES, scene, |_| Ok(()))?;
        }
        let raw = unsafe { raw_cstr(engine_name)? };
        let next = match raw.trim().to_ascii_uppercase().as_str() {
            "CYCLES" | "" => None,
            "WORKBENCH" | "BLENDER_WORKBENCH" => {
                Some(ba_core::preview_raster::Preset::Workbench)
            }
            "WIREFRAME" => Some(ba_core::preview_raster::Preset::Wireframe),
            _ => {
                return Err(invalid(&format!(
                    "unknown film engine {raw:?} (expected CYCLES, WORKBENCH, BLENDER_WORKBENCH, or WIREFRAME)"
                )));
            }
        };
        let out = if out_prev.is_null() {
            None
        } else {
            Some(pointer(out_prev)?)
        };
        let prev = PREVIEW_PRESET.with(|slot| slot.replace(next));
        if let Some(out) = out {
            // SAFETY: caller guarantees `out_prev` is writable for one `u32`.
            unsafe { out.write(preview_preset_tag(prev)) };
        }
        Ok(())
    });
    if status == BaStatus::Ok && !reason.is_empty() {
        set_thread_error(&reason);
    }
    status
}

fn resolve_host_path(raw: String) -> String {
    let p = std::path::Path::new(&raw);
    if p.is_absolute() {
        return raw;
    }
    BASE_DIR
        .try_with(|dir| {
            dir.borrow()
                .as_ref()
                .map(|base| base.join(p).to_string_lossy().into_owned())
        })
        .ok()
        .flatten()
        .unwrap_or(raw)
}

unsafe fn path_text(p: *const c_char) -> Result<String> {
    Ok(resolve_host_path(unsafe { text(p) }?))
}

type BonePoseMap = std::collections::BTreeMap<(u32, String, u32), ([f32; 4], Option<[f32; 3]>)>;

#[derive(Default)]
struct WarmSlot(Option<worker::WarmCycles>);

impl Clone for WarmSlot {
    fn clone(&self) -> Self {
        Self(None)
    }
}

#[derive(Clone, Default)]
struct Document {
    film: film::Timeline,
    scene: Scene,
    textures: scene::Textures,
    source: Option<Vec<u8>>,
    render_engine: Option<String>,
    ext_states: std::collections::BTreeMap<(String, String), Vec<u8>>,
    bone_poses: BonePoseMap,
    edited: bool,
    live_borrowed: bool,
    /// Persistent warm Cycles worker for standalone SCENES callers without a
    /// host live-render hook. Shut down deterministically on `ba_scene_free`.
    warm: WarmSlot,
}

pub(crate) fn canonical_render_engine(raw: &str) -> Result<&'static str> {
    match raw {
        "CYCLES" => Ok("CYCLES"),
        "BLENDER_EEVEE" | "EEVEE" => Ok("BLENDER_EEVEE"),
        "BLENDER_WORKBENCH" | "WORKBENCH" => Ok("BLENDER_WORKBENCH"),
        _ => Err(invalid(&format!(
            "unsupported render engine '{raw}'; expected CYCLES, BLENDER_EEVEE or BLENDER_WORKBENCH"
        ))),
    }
}

pub(crate) fn apply_document_render_engine(
    bytes: Vec<u8>,
    render_engine: Option<&str>,
    compress: bool,
    path: &str,
) -> Result {
    let Some(eng_name) = render_engine else {
        return fs::write(path, bytes).map_err(io);
    };
    let mut eng = ba_core::dom::NativeEngine::from_bytes(&bytes).map_err(engine::shim_err)?;
    eng.rna_set_str("scene.render.engine", eng_name)
        .map_err(engine::shim_err)?;
    eng.file_save(std::path::Path::new(path), false, compress)
        .map(drop)
        .map_err(engine::shim_err)
}
static SCENES: Table<Document> = table();
// Writer corner offsets are signed 32-bit, and FFI slices must fit isize.
const MAX_VERTICES: usize = i32::MAX as usize;
const MAX_TRIANGLES: usize = MAX_VERTICES / 3;

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_new(out: *mut u64) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        let id = insert(
            &SCENES,
            Document {
                render_engine: Some("CYCLES".to_owned()),
                ..Document::default()
            },
        )?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// Set the active scene's render engine (`CYCLES`, `BLENDER_EEVEE`, or `BLENDER_WORKBENCH`).
///
/// # Safety
/// `engine_name` must be a readable NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_render_engine(
    scene: u64,
    engine_name: *const c_char,
) -> BaStatus {
    boundary(|| {
        let raw = unsafe { text(engine_name)? };
        let canonical = canonical_render_engine(&raw)?;
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                ctx.engine
                    .rna_set_str("scene.render.engine", canonical)
                    .map_err(engine::shim_err)?;
                ctx.mark_edited();
                Ok(())
            });
        }
        with(&SCENES, scene, |doc| {
            doc.render_engine = Some(canonical.to_owned());
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_open_blend(path: *const c_char, out: *mut u64) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        let path = unsafe { path_text(path) }?;
        let raw = fs::read(&path).map_err(io)?;
        let bytes = match ba_data_abi::blend::Blend::parse(&raw) {
            Ok(parsed) if parsed.libraries().next().is_some() => {
                ba_data_abi::blend::linker::reload_libraries(&parsed, std::path::Path::new(&path))
                    .map_err(|err| engine(err.to_string()))?
                    .unwrap_or(raw)
            }
            _ => raw,
        };
        let mut textures = scene::Textures::default();
        let base = std::path::Path::new(&path)
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join(".");
        let scene = scene::import_with_textures(&bytes, &base, &mut textures).map_err(engine)?;
        let id = insert(
            &SCENES,
            Document {
                film: film::Timeline::default(),
                scene,
                textures,
                source: Some(bytes),
                render_engine: None,
                ext_states: Default::default(),
                bone_poses: Default::default(),
                edited: false,
                live_borrowed: false,
                warm: WarmSlot::default(),
            },
        )?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_save_blend(scene: u64, path: *const c_char) -> BaStatus {
    boundary(|| {
        let path = unsafe { path_text(path) }?;
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| engine::scene_ops::save_blend(ctx, &path));
        }
        with(&SCENES, scene, |doc| {
            if !doc.edited
                && let Some(bytes) = &doc.source
            {
                return fs::write(path, bytes).map_err(io);
            }
            let mut snapshot = doc
                .film
                .sample(&doc.scene, doc.film.frame)?
                .scene
                .into_owned();
            let mut index = 0;
            snapshot.meshes.retain(|_| {
                let keep = !doc.film.hidden.contains(&index);
                index += 1;
                keep
            });
            if snapshot.meshes.iter().any(|o| o.name.len() > 63)
                || snapshot.materials.iter().any(|m| m.name.len() > 63)
            {
                return Err(invalid(
                    "snapshot names must fit the writer's 63-byte ID field",
                ));
            }
            let mut bytes = snapshot
                .encode(ba_data_abi::blend::Compression::Raw)
                .map_err(engine)?;
            if doc
                .film
                .objects
                .curves
                .keys()
                .any(|id| !doc.film.hidden.contains(id))
            {
                bytes = engine::curve_ops::restore_curves(&bytes, doc, &snapshot)?;
            }
            if let Some(curves) = &doc.film.view_curves {
                bytes = passes::restore_view(&bytes, doc.film.color_config.as_ref(), curves)?;
            }
            apply_document_render_engine(bytes, doc.render_engine.as_deref(), false, &path)
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_free(scene: u64) -> BaStatus {
    boundary(|| {
        if engine::is_borrowed_engine_scene(scene) {
            return Err((
                BaStatus::InvalidHandle,
                "cannot free the host session's live scene".into(),
            ));
        }
        if engine::is_engine_scene(scene) {
            return engine::free_owned_engine(scene);
        }
        with(&SCENES, scene, |doc| {
            if doc.live_borrowed {
                return Err((
                    BaStatus::InvalidHandle,
                    "cannot free the host session's live scene".into(),
                ));
            }
            Ok(())
        })?;
        remove(&SCENES, scene)
    })
}

/// Return the PID of a standalone `SCENES` handle's persistent warm Cycles
/// worker, if one is currently running.
#[cfg(feature = "test-hooks")]
pub fn scene_warm_worker_pid(scene: u64) -> Option<u32> {
    with(&SCENES, scene, |doc| {
        Ok(doc.warm.0.as_ref().and_then(worker::WarmCycles::worker_pid))
    })
    .ok()
    .flatten()
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_add_mesh(
    scene: u64,
    name: *const c_char,
    xyz: *const f32,
    vertex_count: usize,
    indices: *const u32,
    triangle_count: usize,
    mesh_id: *mut u32,
) -> BaStatus {
    boundary(|| {
        let out = pointer(mesh_id)?;
        let name = unsafe { text(name) }?;
        if matches!(name.as_str(), "Camera" | "Light")
            || !(3..=MAX_VERTICES).contains(&vertex_count)
            || !(1..=MAX_TRIANGLES).contains(&triangle_count)
            || vertex_count.max(triangle_count) > isize::MAX as usize / 12
        {
            return Err(invalid("invalid mesh name or counts"));
        }
        pointer(xyz.cast_mut())?;
        pointer(indices.cast_mut())?;
        if engine::is_engine_scene(scene) {
            let positions = unsafe { slice(xyz.cast::<[f32; 3]>(), vertex_count)? };
            let triangles = unsafe { slice(indices.cast::<[u32; 3]>(), triangle_count)? };
            let id = engine::with_engine(scene, |ctx| {
                engine::mesh_ops::add_mesh(ctx, &name, positions, triangles)
            })?;
            unsafe { out.write(id) };
            return Ok(());
        }
        with(&SCENES, scene, |doc| {
            let meshes = &mut doc.scene.meshes;
            if meshes
                .iter()
                .enumerate()
                .any(|(i, m)| !doc.film.hidden.contains(&(i as u32)) && m.name == name)
            {
                return Err(invalid("duplicate mesh name"));
            }
            // SAFETY: both lengths bounded above; arrays are borrowed for this call only.
            let positions =
                unsafe { std::slice::from_raw_parts(xyz.cast::<[f32; 3]>(), vertex_count) };
            let triangles =
                unsafe { std::slice::from_raw_parts(indices.cast::<[u32; 3]>(), triangle_count) };
            if positions.iter().flatten().any(|v| !v.is_finite())
                || triangles.iter().any(|&[a, b, c]| {
                    a == b || a == c || b == c || a.max(b).max(c) as usize >= vertex_count
                })
            {
                return Err(invalid("nonfinite position or invalid triangle"));
            }
            let geometry = Geometry {
                positions: positions.to_vec(),
                corner_verts: triangles.iter().flatten().map(|&i| i as i32).collect(),
                face_offsets: (0..=triangle_count).map(|i| (3 * i) as i32).collect(),
                ..Default::default()
            };
            let id = u32::try_from(meshes.len()).map_err(|_| invalid("too many meshes"))?;
            doc.film.smooth.insert(id, model::AUTO);
            meshes.push(MeshObject {
                name,
                geometry,
                ..Default::default()
            });
            doc.edited = true;
            unsafe { out.write(id) };
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
/// `xyz` has `xyz_len` floats (multiple of 3). `normals` is optional (`normals_len == 0`
/// clears custom normals; otherwise `xyz_len` for per-vertex or `corner_count * 3` for
/// per-corner normals). `indices` is optional (`indices_len == 0` preserves existing
/// topology, UVs, and material assignment).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_update_mesh(
    scene: u64,
    mesh_id: u32,
    xyz: *const f32,
    xyz_len: usize,
    normals: *const f32,
    normals_len: usize,
    indices: *const u32,
    indices_len: usize,
) -> BaStatus {
    boundary(|| {
        if xyz_len < 9 || !xyz_len.is_multiple_of(3) {
            return Err(invalid("xyz_len must be a multiple of 3 and >= 9"));
        }
        let vertex_count = xyz_len / 3;
        if vertex_count > MAX_VERTICES || vertex_count > isize::MAX as usize / 12 {
            return Err(invalid("vertex count out of range"));
        }
        let positions = unsafe { slice(xyz.cast::<[f32; 3]>(), vertex_count)? };
        if positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite vertex position"));
        }
        let new_tris = if indices_len > 0 {
            if !indices_len.is_multiple_of(3) {
                return Err(invalid("indices_len must be a multiple of 3"));
            }
            let tri_count = indices_len / 3;
            if tri_count > MAX_TRIANGLES || tri_count > isize::MAX as usize / 12 {
                return Err(invalid("triangle count out of range"));
            }
            let tris = unsafe { slice(indices.cast::<[u32; 3]>(), tri_count)? };
            if tris.iter().any(|&[a, b, c]| {
                a == b || a == c || b == c || a.max(b).max(c) as usize >= vertex_count
            }) {
                return Err(invalid("invalid or degenerate triangle index"));
            }
            Some(tris)
        } else {
            None
        };
        let custom_normals = if normals_len > 0 {
            if !normals_len.is_multiple_of(3) {
                return Err(invalid("normals_len must be a multiple of 3"));
            }
            let n_count = normals_len / 3;
            let norms = unsafe { slice(normals.cast::<[f32; 3]>(), n_count)? };
            if norms.iter().flatten().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite normal"));
            }
            Some(norms)
        } else {
            None
        };
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                engine::mesh_ops::update_mesh(ctx, mesh_id, positions, custom_normals, new_tris)
            });
        }
        with(&SCENES, scene, |doc| {
            if doc.film.hidden.contains(&mesh_id) {
                return Err(invalid("cannot update removed mesh"));
            }
            let mesh = doc
                .scene
                .meshes
                .get_mut(mesh_id as usize)
                .ok_or_else(|| invalid("mesh index"))?;
            let corner_count = if let Some(tris) = new_tris {
                tris.len() * 3
            } else {
                if mesh
                    .geometry
                    .corner_verts
                    .iter()
                    .any(|&v| v < 0 || v as usize >= vertex_count)
                {
                    return Err(invalid(
                        "existing topology references vertex outside updated xyz buffer",
                    ));
                }
                mesh.geometry.corner_verts.len()
            };
            let parsed_normals = if let Some(norms) = custom_normals {
                if norms.len() == vertex_count {
                    Some((false, norms.to_vec()))
                } else if norms.len() == corner_count {
                    Some((true, norms.to_vec()))
                } else {
                    return Err(invalid(
                        "normals_len must match xyz_len (per-vertex) or corner_count * 3 (per-corner)",
                    ));
                }
            } else {
                None
            };
            mesh.geometry.positions = positions.to_vec();
            if let Some(tris) = new_tris {
                let tri_count = tris.len();
                let new_corners: Vec<i32> = tris.iter().flatten().map(|&i| i as i32).collect();
                let new_offsets: Vec<i32> = (0..=tri_count).map(|i| (3 * i) as i32).collect();
                if mesh.geometry.uvs.len() != new_corners.len() {
                    mesh.geometry.uvs.clear();
                }
                if mesh.geometry.material_indices.len() != tri_count {
                    if let Some(&first_mat) = mesh.geometry.material_indices.first() {
                        mesh.geometry.material_indices = vec![first_mat; tri_count];
                    } else {
                        mesh.geometry.material_indices.clear();
                    }
                }
                mesh.geometry.corner_verts = new_corners;
                mesh.geometry.face_offsets = new_offsets;
                mesh.geometry.edges.clear();
            }
            if let Some(norms) = parsed_normals {
                doc.film.custom_normals.insert(mesh_id, norms);
            } else {
                doc.film.custom_normals.remove(&mesh_id);
            }
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_set_transform(
    scene: u64,
    mesh_id: u32,
    trs: *const f32,
) -> BaStatus {
    boundary(|| {
        let values = pointer(trs.cast_mut().cast::<[[f32; 3]; 3]>())?;
        let [location, rotation, scale] = unsafe { values.read() };
        if location
            .iter()
            .chain(&rotation)
            .chain(&scale)
            .any(|v| !v.is_finite())
            || scale.contains(&0.)
        {
            return Err(invalid("invalid TRS"));
        }
        if engine::is_engine_scene(scene) {
            let trs = [location, rotation, scale];
            return engine::with_engine(scene, |ctx| {
                engine::object_ops::set_transform(ctx, mesh_id, trs.as_flattened())
            });
        }
        with(&SCENES, scene, |doc| {
            let mesh = doc
                .scene
                .meshes
                .get_mut(mesh_id as usize)
                .ok_or_else(|| invalid("mesh index"))?;
            mesh.transform = Transform {
                location,
                rotation,
                scale,
            };
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_geonodes_eval(
    scene: u64,
    mesh_id: u32,
    matrix: *const f32,
    subdivision_levels: u32,
) -> BaStatus {
    boundary(|| {
        let matrix = unsafe { pointer(matrix.cast_mut().cast::<[f32; 16]>())?.read() };
        with(&SCENES, scene, |doc| {
            if doc.film.objects.bound(mesh_id) {
                return Err(invalid(
                    "evaluate geometry before binding attributes, morphs, curves or cloth",
                ));
            }
            eval::geonodes(&mut doc.scene, mesh_id as usize, matrix, subdivision_levels)
                .map_err(engine)?;
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_anim_eval_frame(
    scene: u64,
    armature: *const c_char,
    frame: f32,
) -> BaStatus {
    boundary(|| {
        let armature = unsafe { text(armature) }?;
        if !frame.is_finite() {
            return Err(invalid("invalid frame"));
        }
        with(&SCENES, scene, |doc| {
            let source = doc
                .source
                .as_deref()
                .ok_or_else(|| invalid("open a rigged blend first"))?;
            eval::animate(&mut doc.scene, source, &armature, frame).map_err(engine)?;
            doc.edited = true;
            Ok(())
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_export_bsg1(
    scene: u64,
    descriptor: *const c_char,
    arena: *const c_char,
    width: u32,
    height: u32,
    samples: u32,
) -> BaStatus {
    boundary(|| {
        let (descriptor, arena) = unsafe { (path_text(descriptor)?, path_text(arena)?) };
        if descriptor == arena {
            return Err(invalid("descriptor and arena must differ"));
        }
        if engine::is_engine_scene(scene) {
            return engine::with_engine(scene, |ctx| {
                engine::scene_ops::export_bsg1(ctx, &descriptor, &arena, width, height, samples)
            });
        }
        let (d, a) = with(&SCENES, scene, |doc| {
            doc.export(doc.film.frame, width, height, samples)
        })?;
        fs::write(arena, a).map_err(io)?;
        fs::write(descriptor, d).map_err(io)
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_render_bsg1(
    worker: *const c_char,
    descriptor: *const c_char,
    arena: *const c_char,
    out_exr: *const c_char,
    device: *const c_char,
    aovs: *const c_char,
) -> BaStatus {
    unsafe {
        ba_render_bsg1_with_options(
            worker,
            descriptor,
            arena,
            out_exr,
            device,
            aovs,
            &BaRenderOptions::default(),
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BaRenderOptions {
    pub transparent_film: u32,
    pub holdout_object_id: u64,
}

/// # Safety
/// As for `ba_render_bsg1`; options must point to a readable BaRenderOptions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_render_bsg1_with_options(
    worker: *const c_char,
    descriptor: *const c_char,
    arena: *const c_char,
    out_exr: *const c_char,
    device: *const c_char,
    aovs: *const c_char,
    options: *const BaRenderOptions,
) -> BaStatus {
    boundary(|| {
        let options = unsafe { pointer(options.cast_mut())?.read() };
        let (worker, descriptor, arena, out, device) = unsafe {
            (
                worker::requested(worker)?.map(resolve_host_path),
                path_text(descriptor)?,
                path_text(arena)?,
                path_text(out_exr)?,
                text(device)?,
            )
        };
        if !matches!(device.as_str(), "CPU" | "OPTIX" | "METAL")
            || out == descriptor
            || out == arena
        {
            return Err(invalid("invalid render arguments"));
        }
        let mut args = vec![
            "--scene".to_owned(),
            descriptor,
            "--arena".to_owned(),
            arena,
            "--out-exr".to_owned(),
            out,
            "--device".to_owned(),
            device,
        ];
        let passes = if !aovs.is_null() && unsafe { *aovs } != 0 {
            unsafe { text(aovs) }?
        } else {
            String::new()
        };
        if !passes.is_empty() {
            args.extend(["--aovs".to_owned(), passes.clone()]);
        }
        if options.transparent_film > 1
            || (options.transparent_film == 1
                && (passes.is_empty() || options.holdout_object_id != 0))
        {
            return Err(invalid("transparent_film requires AOVs and no holdout"));
        }
        if options.transparent_film == 1 {
            args.push("--transparent-film".to_owned());
        }
        if let Some(index) = options.holdout_object_id.checked_sub(1) {
            if index > u32::MAX as u64 || !passes.split(',').any(|p| p == "holdout") {
                return Err(invalid("expected a scene mesh ID + 1 and the holdout AOV"));
            }
            let entity = scene::id(3, index as usize);
            let hex: String = entity.iter().map(|b| format!("{b:02x}")).collect();
            args.extend(["--holdout-object".to_owned(), hex]);
        }
        // Arguments are judged before the search: a missing worker never
        // hides an invalid call.
        let worker = worker::resolve(worker)?;
        let result = Command::new(worker).args(args).output().map_err(io)?;
        if !result.status.success() {
            return Err(engine(format!(
                "worker {}: {}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            )));
        }
        Ok(())
    })
}
#[cfg(test)]
mod sdk_complete_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panic_stays_inside_boundary() {
        assert_eq!(boundary(|| panic!("test unwind")), BaStatus::Panic);
        assert_eq!(unsafe { CStr::from_ptr(ba_last_error()) }, c"engine panic: test unwind");
        assert_eq!(boundary(|| Ok(())), BaStatus::Ok);
        assert_eq!(unsafe { CStr::from_ptr(ba_last_error()) }, c"");
    }
}
