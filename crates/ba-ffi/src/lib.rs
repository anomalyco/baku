//! Baku's standalone C interface. See `include/baku.h` for the ABI contract.
//! Handles are integer keys, never addresses. Calls take a strong reference
//! before releasing the table lock, so concurrent free cannot invalidate them.
#![deny(unsafe_op_in_unsafe_fn)]

mod eval;
pub mod farm;
mod film;
mod fluid;
mod liquid;
mod scene;
mod worker;
pub use farm::*;
pub use film::*;
pub use fluid::*;
pub use liquid::*;

use ba_blend::writer::{Geometry, MeshObject, Scene, Transform};
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, CString, c_char},
    fs,
    io::Read,
    panic::{AssertUnwindSafe, catch_unwind},
    process::Command,
    ptr::NonNull,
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
    (BaStatus::Io, e.to_string())
}

thread_local! {
    static ERROR: RefCell<CString> = RefCell::default();
}

pub(crate) fn set_thread_error(msg: &str) {
    let text = CString::new(msg.replace('\0', "\\0")).unwrap_or_default();
    let _ = ERROR.try_with(|e| e.replace(text));
}

pub(crate) fn boundary(f: impl FnOnce() -> Result) -> BaStatus {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let (status, message) = match f() {
            Ok(()) => (BaStatus::Ok, String::new()),
            Err(pair) => pair,
        };
        let text = CString::new(message.replace('\0', "\\0")).unwrap_or_default();
        let _ = ERROR.try_with(|e| e.replace(text));
        status
    }));
    match result {
        Ok(status) => status,
        Err(payload) => {
            // A user-supplied panic payload can itself panic on drop.
            if let Err(nested) = catch_unwind(AssertUnwindSafe(|| {
                let _ = ERROR.try_with(|e| e.replace(c"engine panic".to_owned()));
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

fn pointer<T>(p: *mut T) -> Result<NonNull<T>> {
    if !p.is_aligned() {
        return Err(invalid("misaligned pointer"));
    }
    NonNull::new(p).ok_or_else(|| invalid("null pointer"))
}
unsafe fn text(p: *const c_char) -> Result<String> {
    pointer(p.cast_mut())?;
    // SAFETY: caller guarantees a readable NUL-terminated string.
    let s = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| invalid("invalid UTF-8"))?;
    if s.is_empty() {
        return Err(invalid("empty string"));
    }
    Ok(s.to_owned())
}

struct Document {
    film: film::Timeline,
    scene: Scene,
    textures: scene::Textures,
    source: Option<Vec<u8>>,
    edited: bool,
}
static SCENES: Table<Document> = table();
const MESH_BUDGET: usize = 8_000_000;

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_new(out: *mut u64) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        let id = insert(
            &SCENES,
            Document {
                film: film::Timeline::default(),
                scene: Scene::default(),
                textures: scene::Textures::default(),
                source: None,
                edited: false,
            },
        )?;
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_open_blend(path: *const c_char, out: *mut u64) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        let path = unsafe { text(path) }?;
        // Bound the source as well as the blend decoder's inflated input.
        const MAX_SOURCE: u64 = 512 << 20;
        let file = fs::File::open(&path).map_err(io)?;
        let info = file.metadata().map_err(io)?;
        if !info.is_file() || info.len() > MAX_SOURCE {
            return Err(invalid("expected a blend file of at most 512 MiB"));
        }
        let mut bytes = Vec::new();
        file.take(MAX_SOURCE + 1)
            .read_to_end(&mut bytes)
            .map_err(io)?;
        if bytes.len() as u64 > MAX_SOURCE {
            return Err(invalid("blend input exceeds 512 MiB"));
        }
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
                edited: false,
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
        let path = unsafe { text(path) }?;
        with(&SCENES, scene, |doc| {
            if !doc.edited
                && let Some(bytes) = &doc.source
            {
                return fs::write(path, bytes).map_err(io);
            }
            if !doc.textures.assets.0.is_empty() {
                return Err(engine("edited image textures require BSG1 export"));
            }
            let bytes = doc
                .film
                .sample(&doc.scene, doc.film.frame)?
                .scene
                .encode(ba_blend::Compression::Raw)
                .map_err(engine)?;
            fs::write(path, bytes).map_err(io)
        })
    })
}

/// # Safety
/// See `include/baku.h` for required buffer lengths, alignment and string lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_free(scene: u64) -> BaStatus {
    boundary(|| remove(&SCENES, scene))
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
        if name.len() > 63
            || matches!(name.as_str(), "Camera" | "Light")
            || !(3..=MESH_BUDGET).contains(&vertex_count)
            || !(1..=MESH_BUDGET).contains(&triangle_count)
        {
            return Err(invalid("invalid mesh name or counts"));
        }
        pointer(xyz.cast_mut())?;
        pointer(indices.cast_mut())?;
        with(&SCENES, scene, |doc| {
            let meshes = &mut doc.scene.meshes;
            if meshes.iter().any(|m| m.name == name) {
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
        let (descriptor, arena) = unsafe { (text(descriptor)?, text(arena)?) };
        if descriptor == arena {
            return Err(invalid("descriptor and arena must differ"));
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
                worker::requested(worker)?,
                text(descriptor)?,
                text(arena)?,
                text(out_exr)?,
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
            if index >= 4096 || !passes.split(',').any(|p| p == "holdout") {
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
mod tests {
    use super::*;
    #[test]
    fn panic_stays_inside_boundary() {
        assert_eq!(boundary(|| panic!("test unwind")), BaStatus::Panic);
        assert_eq!(unsafe { CStr::from_ptr(ba_last_error()) }, c"engine panic");
        assert_eq!(boundary(|| Ok(())), BaStatus::Ok);
        assert_eq!(unsafe { CStr::from_ptr(ba_last_error()) }, c"");
    }
}
