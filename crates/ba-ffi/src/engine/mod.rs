//! Direct `NativeEngine`-backed scene runtime and `EngineCtx` helpers for the C ABI.
//!
//! A scene handle is either an owned engine opened by `ba_scene_open_native`
//! (stored in `OWNED_ENGINES`) or a borrowed stack entry installed by
//! `with_engine_scene` / `with_engine_scene_overlay`.

use super::*;
use ba_core::dom::mesh::MeshGeometry;
use ba_core::dom::{Handle, Kind, NativeEngine, ShimError};
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::borrow::Borrow;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) mod doc_fallback;
pub(crate) mod light_cam;
pub(crate) mod mesh_ops;
pub(crate) mod object_ops;
pub(crate) mod scene_ops;
pub(crate) mod shader_ops;
pub(crate) mod spatial_render;
pub use doc_fallback::*;

// Object kinds for `ba_object_kind`.
pub const BA_OBJ_UNKNOWN: u32 = 0;
pub const BA_OBJ_MESH: u32 = 1;
pub const BA_OBJ_CURVE: u32 = 2;
pub const BA_OBJ_LIGHT: u32 = 3;
pub const BA_OBJ_CAMERA: u32 = 4;
pub const BA_OBJ_EMPTY: u32 = 5;
pub const BA_OBJ_ARMATURE: u32 = 6;
pub const BA_OBJ_TEXT: u32 = 7;
pub const BA_OBJ_VOLUME: u32 = 8;
pub const BA_OBJ_CURVES: u32 = 9;
pub const BA_OBJ_POINTCLOUD: u32 = 10;
pub const BA_OBJ_LATTICE: u32 = 11;
pub const BA_OBJ_SPEAKER: u32 = 12;
pub const BA_OBJ_LIGHTPROBE: u32 = 13;

// Alignment modes for `ba_object_align_to`.
pub const BA_ALIGN_CENTER: u32 = 0;
pub const BA_ALIGN_MIN: u32 = 1;
pub const BA_ALIGN_MAX: u32 = 2;
pub const BA_ALIGN_MIN_TO_MAX: u32 = 3;
pub const BA_ALIGN_MAX_TO_MIN: u32 = 4;

// Material scalar parameters for `ba_material_set_float` / `ba_material_get_float`.
pub const BA_MAT_METALLIC: u32 = 0;
pub const BA_MAT_ROUGHNESS: u32 = 1;
pub const BA_MAT_IOR: u32 = 2;
pub const BA_MAT_ALPHA: u32 = 3;
pub const BA_MAT_SUBSURFACE: u32 = 4;
pub const BA_MAT_SUBSURFACE_SCALE: u32 = 5;
pub const BA_MAT_SPECULAR: u32 = 6;
pub const BA_MAT_ANISOTROPIC: u32 = 7;
pub const BA_MAT_TRANSMISSION: u32 = 8;
pub const BA_MAT_COAT: u32 = 9;
pub const BA_MAT_COAT_ROUGHNESS: u32 = 10;
pub const BA_MAT_COAT_IOR: u32 = 11;
pub const BA_MAT_SHEEN: u32 = 12;
pub const BA_MAT_SHEEN_ROUGHNESS: u32 = 13;
pub const BA_MAT_EMISSION_STRENGTH: u32 = 14;
pub const BA_MAT_THIN_FILM_THICKNESS: u32 = 15;
pub const BA_MAT_THIN_FILM_IOR: u32 = 16;
pub const BA_MAT_DIFFUSE_ROUGHNESS: u32 = 17;

// Material color parameters for `ba_material_set_color` / `ba_material_get_color`.
pub const BA_MAT_BASE_COLOR: u32 = 100;
pub const BA_MAT_EMISSION_COLOR: u32 = 101;
pub const BA_MAT_SPECULAR_TINT: u32 = 102;
pub const BA_MAT_COAT_TINT: u32 = 103;
pub const BA_MAT_SHEEN_TINT: u32 = 104;
pub const BA_MAT_SUBSURFACE_RADIUS: u32 = 105;

pub const BA_INVALID_ID: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaSceneInfo {
    pub object_count: u32,
    pub mesh_count: u32,
    pub material_count: u32,
    pub light_count: u32,
    pub camera_count: u32,
    pub collection_count: u32,
    pub frame_current: i32,
    pub frame_start: i32,
    pub frame_end: i32,
    pub fps: u32,
    pub fps_base: f32,
    pub has_active_camera: u32,
    pub active_camera_id: u32,
    pub has_bounds: u32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub total_vertices: u64,
    pub total_faces: u64,
    pub is_engine_backed: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Dense handle-to-id slot table preserving stable insertion order.
#[derive(Clone, Debug, Default)]
pub struct HandleSlotMap {
    slots: Vec<Handle>,
    ids: HashMap<Handle, u32>,
}

impl HandleSlotMap {
    pub fn intern(&mut self, handle: Handle) -> u32 {
        if let Some(&id) = self.ids.get(&handle) {
            return id;
        }
        let id = self.slots.len() as u32;
        self.slots.push(handle);
        self.ids.insert(handle, id);
        id
    }

    pub fn get(&self, id: u32) -> Option<Handle> {
        self.slots.get(id as usize).copied()
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.ids.clear();
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Per-scene public handle table and auxiliary authoring state.
#[derive(Clone, Default)]
pub struct EngineHandleMap {
    pub objects: HandleSlotMap,
    pub materials: HandleSlotMap,
    pub lights: HandleSlotMap,
    pub cameras: HandleSlotMap,
    pub collections: HandleSlotMap,
    pub images: HandleSlotMap,
    pub shader_nodes: HashMap<(u32, u32), Handle>,
    pub next_shader_node: HashMap<u32, u32>,
    pub shape_keys: HashMap<(u32, u32), String>,
    pub next_shape_key: HashMap<u32, u32>,
    pub assets: Vec<Vec<(String, u32)>>,
    pub glare: Option<crate::passes::BaGlareConfig>,
    pub shutter: f32,
    pub lights_seeded: bool,
    pub cameras_seeded: bool,
}

/// Legacy writer side-channel state attached to an engine-backed scene.
#[derive(Clone, Default)]
pub struct EngineOverlay {
    pub(crate) doc: Option<Document>,
    pub(crate) obj_map: HashMap<Handle, u32>,
    pub(crate) mat_map: HashMap<Handle, u32>,
}

#[derive(Clone)]
pub struct EngineOverlayCheckpoint {
    pub(crate) doc: Option<Document>,
    pub(crate) obj_map: HashMap<Handle, u32>,
    pub(crate) mat_map: HashMap<Handle, u32>,
}

impl EngineOverlay {
    pub fn is_empty(&self) -> bool {
        self.doc.is_none() && self.obj_map.is_empty() && self.mat_map.is_empty()
    }

    pub fn checkpoint(&self) -> EngineOverlayCheckpoint {
        EngineOverlayCheckpoint {
            doc: self.doc.clone(),
            obj_map: self.obj_map.clone(),
            mat_map: self.mat_map.clone(),
        }
    }

    pub fn restore(&mut self, checkpoint: impl Borrow<EngineOverlayCheckpoint>) {
        let checkpoint = checkpoint.borrow();
        self.doc = checkpoint.doc.clone();
        self.obj_map = checkpoint.obj_map.clone();
        self.mat_map = checkpoint.mat_map.clone();
    }

    pub(crate) fn ensure_doc(&mut self) -> &mut Document {
        self.doc.get_or_insert_with(Document::default)
    }
}

pub(crate) const ENGINE_HANDLE_BASE: u64 = 1u64 << 62;
pub(crate) static NEXT_ENGINE_HANDLE: AtomicU64 = AtomicU64::new(ENGINE_HANDLE_BASE);

struct OwnedEngine {
    engine: NativeEngine,
    map: EngineHandleMap,
    overlay: EngineOverlay,
}

static OWNED_ENGINES: Table<OwnedEngine> = table();

struct ActiveEngine {
    scene: u64,
    engine: *mut NativeEngine,
    overlay: *mut EngineOverlay,
    edited: *mut bool,
    map: EngineHandleMap,
}

thread_local! {
    static ACTIVE_ENGINE: RefCell<Vec<ActiveEngine>> = const { RefCell::new(Vec::new()) };
}

struct PopGuard {
    depth: usize,
}

impl Drop for PopGuard {
    fn drop(&mut self) {
        let _ = ACTIVE_ENGINE.try_with(|stack| {
            if let Ok(mut stack) = stack.try_borrow_mut() {
                stack.truncate(self.depth);
            }
        });
    }
}

fn with_engine_scene_inner<T>(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    f: impl FnOnce(u64) -> T,
) -> (T, bool) {
    let mut edited = false;
    let scene = NEXT_ENGINE_HANDLE.fetch_add(1, Ordering::Relaxed);
    let depth = ACTIVE_ENGINE.with(|stack| {
        let mut stack = stack
            .try_borrow_mut()
            .expect("engine scene stack is already borrowed");
        let depth = stack.len();
        stack.push(ActiveEngine {
            scene,
            engine: engine as *mut NativeEngine,
            overlay: overlay as *mut EngineOverlay,
            edited: &mut edited as *mut bool,
            map: EngineHandleMap::default(),
        });
        depth
    });
    let guard = PopGuard { depth };
    let result = f(scene);
    drop(guard);
    (result, edited)
}

/// Run `f` against a temporary borrowed engine scene handle.
pub fn with_engine_scene<T>(engine: &mut NativeEngine, f: impl FnOnce(u64) -> T) -> (T, bool) {
    let mut overlay = EngineOverlay::default();
    with_engine_scene_inner(engine, &mut overlay, f)
}

/// Run `f` against a temporary borrowed engine scene handle with a persistent overlay.
pub fn with_engine_scene_overlay<T>(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    f: impl FnOnce(u64) -> T,
) -> (T, bool) {
    with_engine_scene_inner(engine, overlay, f)
}

pub(crate) fn is_borrowed_engine_scene(scene: u64) -> bool {
    scene >= ENGINE_HANDLE_BASE
}

pub(crate) fn is_engine_scene(scene: u64) -> bool {
    is_borrowed_engine_scene(scene)
        || OWNED_ENGINES
            .lock()
            .is_ok_and(|engines| engines.contains_key(&scene))
}

pub(crate) fn open_native_engine(path: &str) -> Result<u64> {
    let engine = NativeEngine::open(path).map_err(shim_err)?;
    insert(
        &OWNED_ENGINES,
        OwnedEngine {
            engine,
            map: EngineHandleMap::default(),
            overlay: EngineOverlay::default(),
        },
    )
}

pub(crate) fn free_owned_engine(scene: u64) -> Result {
    if is_borrowed_engine_scene(scene) {
        return Err((
            BaStatus::InvalidHandle,
            "cannot free a borrowed live engine scene".into(),
        ));
    }
    remove(&OWNED_ENGINES, scene)
}

pub(crate) fn with_engine<V>(
    scene: u64,
    f: impl FnOnce(&mut EngineCtx<'_>) -> Result<V>,
) -> Result<V> {
    if is_borrowed_engine_scene(scene) {
        ACTIVE_ENGINE
            .try_with(|stack| {
                let mut stack = match stack.try_borrow_mut() {
                    Ok(stack) => stack,
                    Err(_) => {
                        return Err((
                            BaStatus::Engine,
                            "active engine is already borrowed".to_owned(),
                        ));
                    }
                };
                let entry = stack
                    .iter_mut()
                    .rev()
                    .find(|entry| entry.scene == scene)
                    .ok_or_else(|| {
                        (
                            BaStatus::InvalidHandle,
                            "unknown or freed engine scene".to_owned(),
                        )
                    })?;
                let engine_ptr = entry.engine;
                let overlay_ptr = entry.overlay;
                let edited_ptr = entry.edited;
                // SAFETY: the PopGuard on this thread keeps the entry and its borrowed
                // pointers alive while the ACTIVE_ENGINE borrow blocks re-entry.
                let mut ctx = EngineCtx {
                    engine: unsafe { &mut *engine_ptr },
                    map: &mut entry.map,
                    overlay: unsafe { &mut *overlay_ptr },
                    edited: unsafe { &mut *edited_ptr },
                    borrowed: true,
                };
                f(&mut ctx)
            })
            .unwrap_or_else(|_| {
                Err((
                    BaStatus::Engine,
                    "active engine thread state is unavailable".to_owned(),
                ))
            })
    } else {
        let item = OWNED_ENGINES
            .lock()
            .map_err(|_| engine("handle table poisoned"))?
            .get(&scene)
            .cloned()
            .ok_or_else(bad_handle)?;
        let mut guard = match item.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => {
                return Err(engine("re-entrant scene access while borrowed"));
            }
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err(engine("handle poisoned"));
            }
        };
        let mut edited = false;
        let owned = &mut *guard;
        let mut ctx = EngineCtx {
            engine: &mut owned.engine,
            map: &mut owned.map,
            overlay: &mut owned.overlay,
            edited: &mut edited,
            borrowed: false,
        };
        f(&mut ctx)
    }
}

pub(crate) fn read_id_name(engine: &NativeEngine, h: Handle) -> String {
    engine
        .value(h)
        .map(|value| value.id_name().to_owned())
        .unwrap_or_default()
}

pub(crate) fn object_kind_code(engine: &NativeEngine, obj: Handle) -> u32 {
    let Ok(value) = engine.value(obj) else {
        return BA_OBJ_UNKNOWN;
    };
    if value.ty() != "Object" {
        return BA_OBJ_UNKNOWN;
    }
    match value.int("type") {
        0 => BA_OBJ_EMPTY,
        1 => BA_OBJ_MESH,
        2 | 3 | 26 | 30 => BA_OBJ_CURVE,
        4 => BA_OBJ_TEXT,
        10 => BA_OBJ_LIGHT,
        11 => BA_OBJ_CAMERA,
        12 => BA_OBJ_SPEAKER,
        13 => BA_OBJ_LIGHTPROBE,
        22 => BA_OBJ_LATTICE,
        25 => BA_OBJ_ARMATURE,
        27 => BA_OBJ_CURVES,
        28 => BA_OBJ_POINTCLOUD,
        29 => BA_OBJ_VOLUME,
        _ => BA_OBJ_UNKNOWN,
    }
}

pub(crate) fn shim_err(e: ShimError) -> Failure {
    let status = match e.code {
        ba_core::dom::BA_ERR_IO => BaStatus::Io,
        ba_core::dom::BA_ERR_INVALID_ARG
        | ba_core::dom::BA_ERR_NOT_FOUND
        | ba_core::dom::BA_ERR_INVALID_STATE
        | ba_core::dom::BA_ERR_NOT_INIT
        | ba_core::dom::BA_ERR_DRIVER_UNSAFE
        | ba_core::dom::BA_ERR_OP_REFUSED => BaStatus::InvalidArgument,
        _ => BaStatus::Engine,
    };
    (status, e.message)
}

pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
    if pattern.is_empty() {
        return true;
    }
    if !pattern.contains(['*', '?']) {
        return text.starts_with(pattern);
    }
    let pattern: Vec<char> = pattern.chars().collect();
    let text: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < text.len() {
        if pi < pattern.len() && (pattern[pi] == '?' || pattern[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pattern.len() && pattern[pi] == '*' {
            star = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(star_pi) = star {
            star_ti += 1;
            ti = star_ti;
            pi = star_pi + 1;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == '*' {
        pi += 1;
    }
    pi == pattern.len()
}

/// # Safety
/// `out_len` must be a valid writable pointer. When `out` is non-null it must be
/// valid for `cap` bytes.
pub(crate) unsafe fn write_bytes_buf(
    data: &[u8],
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> Result {
    let out_len = pointer(out_len)?;
    unsafe { out_len.write(data.len()) };
    if data.is_empty() {
        return Ok(());
    }
    if out.is_null() || cap < data.len() {
        return Err((
            BaStatus::BufferTooSmall,
            format!(
                "output buffer too small: need {} bytes, have {cap}",
                data.len()
            ),
        ));
    }
    // SAFETY: the caller guarantees out is writable for cap >= data.len() bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), out, data.len());
    }
    Ok(())
}

/// # Safety
/// `out_len` must be a valid writable pointer. When `out` is non-null it must be
/// valid for `cap` bytes.
pub(crate) unsafe fn write_nul_list_buf(
    items: &[String],
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> Result {
    let mut bytes = Vec::new();
    for item in items {
        bytes.extend_from_slice(item.as_bytes());
        bytes.push(0);
    }
    unsafe { write_bytes_buf(&bytes, out, cap, out_len) }
}

/// # Safety
/// `out_len` must be a valid writable pointer. When `out` is non-null it must be
/// aligned and valid for `cap` u32 values.
pub(crate) unsafe fn write_u32_buf(
    items: &[u32],
    out: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> Result {
    let out_len = pointer(out_len)?;
    unsafe { out_len.write(items.len()) };
    if items.is_empty() {
        return Ok(());
    }
    if out.is_null() || cap < items.len() {
        return Err((
            BaStatus::BufferTooSmall,
            format!(
                "output buffer too small: need {} entries, have {cap}",
                items.len()
            ),
        ));
    }
    let out = pointer(out)?;
    // SAFETY: the caller guarantees out is writable for cap >= items.len() values.
    unsafe {
        std::ptr::copy_nonoverlapping(items.as_ptr(), out.as_ptr(), items.len());
    }
    Ok(())
}

pub(crate) fn check_finite(value: f32, what: &str) -> Result {
    if !value.is_finite() {
        return Err(invalid(&format!("{what} must be finite")));
    }
    Ok(())
}

pub(crate) fn check_finite3(value: [f32; 3], what: &str) -> Result {
    if !value.iter().all(|v| v.is_finite()) {
        return Err(invalid(&format!("{what} must be finite")));
    }
    Ok(())
}

/// # Safety
/// `p` must be null or point to a readable NUL-terminated C string valid for `'a`.
pub(crate) unsafe fn optional_cstr<'a>(p: *const c_char) -> Result<Option<&'a str>> {
    if p.is_null() {
        return Ok(None);
    }
    // SAFETY: caller guarantees a readable NUL-terminated string.
    let text = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| invalid("invalid UTF-8"))?;
    Ok(Some(text))
}

pub struct EngineCtx<'a> {
    pub engine: &'a mut NativeEngine,
    pub map: &'a mut EngineHandleMap,
    pub overlay: &'a mut EngineOverlay,
    pub edited: &'a mut bool,
    pub borrowed: bool,
}

impl EngineCtx<'_> {
    pub fn mark_edited(&mut self) {
        *self.edited = true;
    }

    pub fn intern_object(&mut self, h: Handle) -> u32 {
        self.map.objects.intern(h)
    }

    pub fn intern_material(&mut self, h: Handle) -> u32 {
        self.map.materials.intern(h)
    }

    pub fn intern_light(&mut self, h: Handle) -> u32 {
        self.map.lights.intern(h)
    }

    pub fn intern_camera(&mut self, h: Handle) -> u32 {
        self.map.cameras.intern(h)
    }

    pub fn intern_collection(&mut self, h: Handle) -> u32 {
        self.map.collections.intern(h)
    }

    pub fn intern_image(&mut self, h: Handle) -> u32 {
        self.map.images.intern(h)
    }

    pub fn resolve_object(&self, id: u32) -> Result<Handle> {
        let h = self
            .map
            .objects
            .get(id)
            .ok_or_else(|| invalid(&format!("unknown object id {id}")))?;
        if self.engine.kind(h).ok() != Some(Kind::Object) {
            return Err(invalid(&format!("unknown or stale object id {id}")));
        }
        Ok(h)
    }

    pub fn resolve_mesh_object(&self, id: u32) -> Result<(Handle, Handle)> {
        let obj = self.resolve_object(id)?;
        let data = self
            .engine
            .ptr(obj, "data")
            .map_err(shim_err)?
            .ok_or_else(|| invalid(&format!("object {id} has no mesh data")))?;
        if self.engine.kind(data).map_err(shim_err)? != Kind::Mesh {
            return Err(invalid(&format!("object {id} is not a mesh")));
        }
        Ok((obj, data))
    }

    pub fn resolve_material(&self, id: u32) -> Result<Handle> {
        let candidate = self.map.materials.get(id).or_else(|| {
            let items = self.engine.items(Kind::Material);
            items.get(id as usize).copied()
        });
        let h = candidate.ok_or_else(|| invalid(&format!("unknown material id {id}")))?;
        if self.engine.kind(h).map_err(shim_err)? != Kind::Material {
            return Err(invalid(&format!("unknown or stale material id {id}")));
        }
        Ok(h)
    }

    pub fn resolve_light(&mut self, id: u32) -> Result<(Handle, Handle)> {
        if self.map.lights.get(id).is_none() && !self.map.lights_seeded {
            self.seed_lights();
        }
        let h = self
            .map
            .lights
            .get(id)
            .ok_or_else(|| invalid(&format!("unknown light id {id}")))?;
        self.resolve_kind_pair(h, Kind::Light, "light")
    }

    pub fn resolve_camera(&mut self, id: u32) -> Result<(Handle, Handle)> {
        if self.map.cameras.get(id).is_none() && !self.map.cameras_seeded {
            self.seed_cameras();
        }
        let h = self
            .map
            .cameras
            .get(id)
            .ok_or_else(|| invalid(&format!("unknown camera id {id}")))?;
        self.resolve_kind_pair(h, Kind::Camera, "camera")
    }

    fn resolve_kind_pair(
        &self,
        h: Handle,
        data_kind: Kind,
        label: &str,
    ) -> Result<(Handle, Handle)> {
        let kind = self.engine.kind(h).map_err(shim_err)?;
        if kind == Kind::Object {
            let data = self
                .engine
                .ptr(h, "data")
                .map_err(shim_err)?
                .ok_or_else(|| invalid(&format!("{label} object has no data")))?;
            if self.engine.kind(data).map_err(shim_err)? != data_kind {
                return Err(invalid(&format!("expected a {label} object")));
            }
            Ok((h, data))
        } else if kind == data_kind {
            let data = h;
            for object in self.engine.items(Kind::Object) {
                if self
                    .engine
                    .ptr(object, "data")
                    .ok()
                    .flatten()
                    .is_some_and(|candidate| candidate == data)
                {
                    return Ok((object, data));
                }
            }
            Err(invalid(&format!("{label} has no owning object")))
        } else {
            Err(invalid(&format!("unknown {label} id")))
        }
    }

    pub fn resolve_collection(&self, id: u32) -> Result<Handle> {
        let candidate = self.map.collections.get(id).or_else(|| {
            let items = self.engine.items(Kind::Collection);
            items.get(id as usize).copied()
        });
        let h = candidate.ok_or_else(|| invalid(&format!("unknown collection id {id}")))?;
        if self.engine.kind(h).map_err(shim_err)? != Kind::Collection {
            return Err(invalid(&format!("unknown or stale collection id {id}")));
        }
        Ok(h)
    }

    pub fn resolve_image(&self, id: u32) -> Result<Handle> {
        let candidate = self.map.images.get(id).or_else(|| {
            let items = self.engine.items(Kind::Image);
            items.get(id as usize).copied()
        });
        let h = candidate.ok_or_else(|| invalid(&format!("unknown image id {id}")))?;
        if self.engine.kind(h).map_err(shim_err)? != Kind::Image {
            return Err(invalid(&format!("unknown or stale image id {id}")));
        }
        Ok(h)
    }

    pub fn seed_lights(&mut self) {
        if self.map.lights_seeded {
            return;
        }
        let objects = self.engine.items(Kind::Object);
        for object in objects {
            if object_kind_code(self.engine, object) == BA_OBJ_LIGHT {
                self.map.lights.intern(object);
            }
        }
        self.map.lights_seeded = true;
    }

    pub fn seed_cameras(&mut self) {
        if self.map.cameras_seeded {
            return;
        }
        let objects = self.engine.items(Kind::Object);
        for object in objects {
            if object_kind_code(self.engine, object) == BA_OBJ_CAMERA {
                self.map.cameras.intern(object);
            }
        }
        self.map.cameras_seeded = true;
    }

    pub fn seed_materials(&mut self) {
        let materials = self.engine.items(Kind::Material);
        for material in materials {
            self.map.materials.intern(material);
        }
    }

    fn json_vec<const N: usize>(&self, object: Handle, property: &str) -> Option<[f32; N]> {
        let value = self.engine.get_json(object, property).ok()?;
        let items = value.as_array()?;
        if items.len() < N {
            return None;
        }
        let mut out = [0.0f32; N];
        for (slot, item) in out.iter_mut().zip(items) {
            *slot = item.as_f64()? as f32;
        }
        Some(out)
    }

    fn local_matrix(&self, object: Handle) -> Mat4 {
        let location = self.json_vec::<3>(object, "location").unwrap_or([0.0; 3]);
        let scale = self.json_vec::<3>(object, "scale").unwrap_or([1.0; 3]);
        let mode = self
            .engine
            .get_json(object, "rotation_mode")
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_else(|| "XYZ".to_owned());
        let rotation = if mode == "QUATERNION" {
            let q = self
                .json_vec::<4>(object, "rotation_quaternion")
                .unwrap_or([1.0, 0.0, 0.0, 0.0]);
            let quat = Quat::from_xyzw(q[1], q[2], q[3], q[0]);
            if quat.is_finite() && quat.length_squared() > 1e-24 {
                quat.normalize()
            } else {
                Quat::IDENTITY
            }
        } else if mode == "AXIS_ANGLE" {
            let axis_angle = self
                .json_vec::<4>(object, "rotation_axis_angle")
                .unwrap_or([0.0, 0.0, 1.0, 0.0]);
            let axis = Vec3::new(axis_angle[0], axis_angle[1], axis_angle[2]);
            if axis.is_finite()
                && axis.length_squared() > 1e-24
                && axis_angle[3].is_finite()
            {
                Quat::from_axis_angle(axis.normalize(), axis_angle[3])
            } else {
                Quat::IDENTITY
            }
        } else {
            let euler = self
                .json_vec::<3>(object, "rotation_euler")
                .unwrap_or([0.0; 3]);
            let [x, y, z] = euler;
            match mode.as_str() {
                "XZY" => Quat::from_euler(EulerRot::YZX, y, z, x),
                "YXZ" => Quat::from_euler(EulerRot::ZXY, z, x, y),
                "YZX" => Quat::from_euler(EulerRot::XZY, x, z, y),
                "ZXY" => Quat::from_euler(EulerRot::YXZ, y, x, z),
                "ZYX" => Quat::from_euler(EulerRot::XYZ, x, y, z),
                _ => Quat::from_euler(EulerRot::ZYX, z, y, x),
            }
        };
        Mat4::from_scale_rotation_translation(
            Vec3::from_array(scale),
            rotation,
            Vec3::from_array(location),
        )
    }

    fn parent_inverse(&self, object: Handle) -> Mat4 {
        let Some(values) = self.json_vec::<16>(object, "matrix_parent_inverse") else {
            return Mat4::IDENTITY;
        };
        if values.iter().all(|value| *value == 0.0) {
            Mat4::IDENTITY
        } else {
            Mat4::from_cols_array(&values)
        }
    }

    pub fn world_matrix(&self, obj: Handle) -> Mat4 {
        let mut chain: Vec<(Mat4, Mat4)> = Vec::new();
        let mut seen = HashSet::new();
        let mut current = obj;
        let mut world = loop {
            let local = self.local_matrix(current);
            if !seen.insert(current.old()) {
                break local;
            }
            let parent = self
                .engine
                .ptr(current, "parent")
                .ok()
                .flatten()
                .filter(|&parent| {
                    parent != current && self.engine.kind(parent).ok() == Some(Kind::Object)
                });
            let Some(parent) = parent else {
                break local;
            };
            chain.push((local, self.parent_inverse(current)));
            current = parent;
        };
        for (local, inverse) in chain.into_iter().rev() {
            world = world * inverse * local;
        }
        world
    }

    pub fn world_bounds(&self, obj: Handle, evaluated: bool) -> Result<BaBounds> {
        let corners = self
            .engine
            .object_bound_box(obj, evaluated)
            .map_err(shim_err)?;
        let matrix = self.world_matrix(obj);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for corner in corners {
            let point = matrix.transform_point3(Vec3::from_array(corner)).to_array();
            if !point.iter().all(|value| value.is_finite()) {
                continue;
            }
            for (axis, &value) in point.iter().enumerate() {
                lo[axis] = lo[axis].min(value);
                hi[axis] = hi[axis].max(value);
            }
        }
        if lo.iter().all(|value| value.is_finite()) && hi.iter().all(|value| value.is_finite()) {
            Ok(BaBounds { min: lo, max: hi })
        } else {
            Ok(BaBounds {
                min: [0.0; 3],
                max: [0.0; 3],
            })
        }
    }

    pub fn object_name_str(&self, obj: Handle) -> String {
        read_id_name(self.engine, obj)
    }

    pub fn make_mesh_object(
        &mut self,
        name: &str,
        geometry: &MeshGeometry,
        smooth: bool,
    ) -> Result<u32> {
        let mesh = self.engine.create(Kind::Mesh, name).map_err(shim_err)?;
        let mut adjusted = geometry.clone();
        let face_count = adjusted.face_offsets.len().saturating_sub(1);
        if face_count > 0 {
            adjusted.sharp_face = vec![!smooth; face_count];
        }
        if let Err(error) = self.engine.mesh_replace(mesh, &adjusted) {
            let _ = self.engine.remove(mesh);
            return Err(shim_err(error));
        }
        let object = match self.engine.create_object(name, Some(mesh)) {
            Ok(object) => object,
            Err(error) => {
                let _ = self.engine.remove(mesh);
                return Err(shim_err(error));
            }
        };
        let id = self.intern_object(object);
        self.mark_edited();
        Ok(id)
    }

    pub fn snapshot_for_render(
        &mut self,
        frame: Option<u32>,
    ) -> Result<Arc<ba_scene_graph::Snapshot>> {
        let render_frame = frame.unwrap_or_else(|| self.engine.frame().max(0) as u32);
        let target = frame
            .map(|target| i32::try_from(target).map_err(|_| invalid("frame outside scene range")))
            .transpose()?;
        let need_switch = target.is_some_and(|target| target != self.engine.frame());
        let checkpoint = need_switch.then(|| self.engine.checkpoint());
        let result = (|| -> Result<Arc<ba_scene_graph::Snapshot>> {
            if let Some(target) = target.filter(|_| need_switch) {
                self.engine.frame_set(target).map_err(shim_err)?;
            }
            self.engine.flush_deferred_eval().map_err(shim_err)?;
            self.engine.flush_deferred().map_err(shim_err)?;
            Ok(self.engine.snapshot())
        })();
        if let Some(checkpoint) = checkpoint {
            self.engine.restore(&checkpoint).map_err(shim_err)?;
        }
        let snapshot = result?;
        merge_overlay_snapshot(self.overlay, snapshot, render_frame)
    }
}

fn merge_overlay_snapshot(
    overlay: &mut EngineOverlay,
    snapshot: Arc<ba_scene_graph::Snapshot>,
    frame: u32,
) -> Result<Arc<ba_scene_graph::Snapshot>> {
    let has_effects = overlay.doc.as_ref().is_some_and(|doc| {
        doc.film.atmosphere.is_some()
            || doc.film.color_config.is_some()
            || !doc.film.smoke.is_empty()
    });
    if !has_effects {
        return Ok(snapshot);
    }
    let mut scene = ba_core::scene::rebuild(&snapshot)
        .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
    let mut changed = false;
    let doc = overlay.ensure_doc();
    if let Some(params) = doc.film.atmosphere {
        crate::scene::atmosphere(&mut scene, params).map_err(engine)?;
        changed = true;
    }
    if let Some(color) = &doc.film.color_config {
        let view = scene
            .resources
            .string(&color.view_transform)
            .map_err(|error| (BaStatus::Engine, error.to_string()))?;
        let look = if color.look.is_empty() || color.look == "None" {
            ba_scene_graph::NULL
        } else {
            scene
                .resources
                .string(&color.look)
                .map_err(|error| (BaStatus::Engine, error.to_string()))?
        };
        scene.color.view = view;
        scene.color.look = look;
        scene.color.exposure = color.exposure;
        scene.color.gamma = color.gamma;
        changed = true;
    }
    for (index, source) in doc.film.smoke.iter().enumerate() {
        let mut guard = source
            .lock()
            .map_err(|_| (BaStatus::Engine, "smoke source poisoned".to_owned()))?;
        guard
            .append(&mut scene, index, frame)
            .map_err(|error| (BaStatus::Engine, format!("{error:#}")))?;
        changed = true;
    }
    if !changed {
        return Ok(snapshot);
    }
    scene.frame = i32::try_from(frame).unwrap_or(i32::MAX);
    let built = scene
        .build()
        .map_err(|error| (BaStatus::Engine, error.to_string()))?;
    Ok(Arc::new(built))
}

pub fn engine_qa_summary(engine: &NativeEngine) -> serde_json::Value {
    let blend = engine.document();
    let mut object_count = 0u64;
    let mut mesh_count = 0u64;
    let mut light_count = 0u64;
    let mut camera_count = 0u64;
    let mut total_vertices = 0u64;
    let mut total_faces = 0u64;
    let mut total_loops = 0u64;
    for object in blend.ids("OB") {
        object_count += 1;
        match object.int("type") {
            1 => {
                mesh_count += 1;
                if let Some(mesh) = object.follow("data").filter(|mesh| mesh.ty() == "Mesh") {
                    let vertices = mesh.int("totvert").max(mesh.int("verts_num")).max(0) as u64;
                    let faces = mesh.int("totpoly").max(mesh.int("faces_num")).max(0) as u64;
                    let loops = mesh.int("totloop").max(mesh.int("corners_num")).max(0) as u64;
                    total_vertices += vertices;
                    total_faces += faces;
                    total_loops += loops;
                }
            }
            10 => light_count += 1,
            11 => camera_count += 1,
            _ => {}
        }
    }
    let triangles = total_loops.saturating_sub(total_faces.saturating_mul(2));
    let shots = engine
        .active_scene()
        .ok()
        .and_then(|scene| engine.collection_items(scene, "timeline_markers").ok())
        .map_or(0u64, |markers| markers.len() as u64);
    serde_json::json!({
        "frame": engine.frame(),
        "objects": object_count,
        "meshes": mesh_count,
        "vertices": total_vertices,
        "faces": total_faces,
        "triangles": triangles,
        "materials": blend.ids("MA").count(),
        "lights": light_count,
        "cameras": camera_count,
        "collections": blend.ids("GR").count(),
        "shots": shots,
        "fluid_sources": 0u64,
        "smoke_sources": 0u64,
        "assets": 0u64,
        "bounds": serde_json::Value::Null,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn engine_render_still(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    width: u32,
    height: u32,
    samples: u32,
    device: &str,
    frame: u32,
    out_png: &Path,
) -> std::result::Result<f64, String> {
    spatial_render::render_still_direct(
        engine, overlay, width, height, samples, device, frame, out_png,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn engine_render_views(
    engine: &mut NativeEngine,
    overlay: &mut EngineOverlay,
    preset: &str,
    width: u32,
    height: u32,
    samples: u32,
    columns: u32,
    device: &str,
    frame: u32,
    rulers: bool,
    steps: u32,
    targets: &[String],
    out_png: &Path,
) -> std::result::Result<(), String> {
    spatial_render::render_views_direct(
        engine, overlay, preset, width, height, samples, columns, device, frame, rulers, steps,
        targets, out_png,
    )
}
