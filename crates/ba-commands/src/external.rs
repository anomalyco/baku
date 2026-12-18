//! One-shot, main-thread hand-off for native solver renders. No external
//! handle can be constructed by opening a .blend or invoking an MCP command.
pub use ba_fluid_gpu::interop::Export;
use blender_sys::{BlenderEngine, ShimError, external::*};
use std::ffi::CString;

pub struct Surface<'a> {
    pub object: &'a str,
    pub count: u32,
    /// Zero selects sphere points.
    pub triangles: u32,
    /// Conservative world bounds, including the full radius of every point.
    pub bounds: [f32; 6],
}

// Invalidate only the proxy ID before rendering and when returning it to
// ordinary playback. BlenderSync sees the data recalc on the next sync;
// unaffected objects, shaders, pipelines and the device stay resident.
fn dirty_proxy(name: &str) -> Result<(), String> {
    use crate::handlers::asset::{Handles, rna::R};
    let _handles = Handles::acquire()?;
    let ob = R::context()?
        .ptr("scene")?
        .ptr("objects")?
        .named(name)?
        .ok_or("missing proxy")?;
    let data = ob.ptr("data")?;
    if ob.opt("library")?.is_some() || data.opt("library")?.is_some() || data.int("users")? != 1 {
        return Err("a render proxy must be local and unshared".into());
    }
    data.exec("update_tag", &[])
}

struct Registration<'a>(&'a BlenderEngine);

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        // SAFETY: a successful registration owns the sole render slot.
        unsafe { ba_ccl_release_external() };
        let _ = self.0.gpu_release();
    }
}

/// Returns `None` when the regular datablock path must render the frame.
/// The caller publishes the temporary result only when this returns `Some`.
///
/// # Safety
/// Requires an isolated synchronous offline render with a single local proxy
/// at identity, no instancing, modifiers, motion, shader attributes, emission,
/// displacement, or CPU geometry consumers. The producer must guarantee finite,
/// bounded coordinates, valid local indices and the V1 packed layout. `render`
/// must not recurse, change the document or retain the result in Cycles.
pub unsafe fn with_surface<T>(
    engine: &BlenderEngine,
    surface: Surface<'_>,
    export: Export,
    render: impl FnOnce() -> Result<T, ShimError>,
) -> Result<Option<T>, ShimError> {
    registered(engine, surface, export, false, render)
}

/// Render with an immutable solver texture in place of an existing named
/// float image. A missed import returns None; publish only the accepted
/// render. The caller must supply a unique, local, scene-linear RGBA32F
/// image with the same dimensions, and one synchronous Cycles render.
pub fn with_image<T>(
    engine: &BlenderEngine,
    name: &str,
    atlas: ba_fluid_gpu::interop::Atlas,
    render: impl FnOnce() -> Result<T, ShimError>,
) -> Result<Option<T>, ShimError> {
    let [width, height] = atlas.size();
    let image = Surface {
        object: name,
        count: width,
        triangles: height,
        bounds: [0.; 6],
    };
    registered(engine, image, atlas.into_export(), true, render)
}
fn registered<T>(
    engine: &BlenderEngine,
    surface: Surface<'_>,
    export: Export,
    image: bool,
    render: impl FnOnce() -> Result<T, ShimError>,
) -> Result<Option<T>, ShimError> {
    let Ok(name) = CString::new(surface.object) else {
        return Ok(None);
    };
    let bounds = surface.bounds;
    if !engine.gpu_enabled()
        || surface.count < 2
        || !bounds.iter().all(|x| x.is_finite())
        || (0..3).any(|i| bounds[i] > bounds[i + 3])
    {
        return Ok(None);
    }
    let (backend, handle, bytes) = export.handle();
    #[cfg(target_os = "linux")]
    let Some(fence) = export.fence_fd() else {
        return Ok(None);
    };
    let raw = External {
        device_id: export.device_id(),
        version: 1,
        backend,
        count: surface.count,
        triangles: surface.triangles,
        handle,
        bytes,
        bounds,
        object: name.as_ptr(),
        #[cfg(target_os = "linux")]
        wait: Some(cuda::wait),
        #[cfg(target_os = "linux")]
        fence,
        #[cfg(target_os = "macos")]
        wait: None,
        #[cfg(target_os = "macos")]
        fence: -1,
    };
    if image {
        // The ImageManager may otherwise reuse the last cached texture
        // across calls without running its full-image loader.
        engine.gpu_release()?;
    } else if dirty_proxy(surface.object).is_err() {
        return Ok(None);
    }
    // SAFETY: export and name are borrowed until the render has joined all
    // its work. Registration only copies raw; neither handle is transferred.
    let accepted = unsafe {
        if image {
            ba_ccl_import_image_gpu(&raw)
        } else if surface.triangles == 0 {
            ba_ccl_import_pointcloud_gpu(&raw)
        } else {
            ba_ccl_import_mesh_gpu(&raw)
        }
    };
    if accepted == 0 {
        return Ok(None);
    }
    let guard = Registration(engine);
    let value = render()?;
    // SAFETY: synchronous render has returned; guard handles unwind/errors.
    let complete = unsafe { ba_ccl_release_external() } != 0;
    std::mem::forget(guard);
    if image || !complete || dirty_proxy(surface.object).is_err() {
        engine.gpu_release()?;
    }
    Ok(complete.then_some(value))
}

#[cfg(target_os = "linux")]
mod cuda {
    use libloading::Library;
    use std::{
        ffi::c_void,
        os::fd::{AsRawFd, BorrowedFd, IntoRawFd},
    };

    // Linux x86_64 CUDA driver API. The union also accommodates two Win32
    // pointers. A timeline wait sets only params.fence.value; all other bytes are zero.
    #[repr(C)]
    struct Handle {
        kind: u32,
        handle: [u64; 2],
        flags: u32,
        reserved: [u32; 16],
    }
    type Semaphore = *mut c_void;
    type Import = unsafe extern "C" fn(*mut Semaphore, *const Handle) -> i32;
    type Wait = unsafe extern "C" fn(*const Semaphore, *const u64, u32, *mut c_void) -> i32;
    type Sync = unsafe extern "C" fn(*mut c_void) -> i32;
    type Destroy = unsafe extern "C" fn(Semaphore) -> i32;

    pub(super) unsafe extern "C" fn wait(fd: i32) -> i32 {
        if fd < 0 {
            return 0;
        }
        // SAFETY: OptiX has entered its CUDA context. Borrow the original FD
        // while the synchronous render keeps its owner alive. CUDA consumes
        // only the duplicate, and only when the import succeeds.
        let Ok(copy) = (unsafe { BorrowedFd::borrow_raw(fd) }).try_clone_to_owned() else {
            return 0;
        };
        let desc = Handle {
            kind: 9, // CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD
            handle: [copy.as_raw_fd() as u64, 0],
            flags: 0,
            reserved: [0; 16],
        };
        // SAFETY: the already-loaded driver owns these ABI symbols. Load
        // every operation before import so cleanup never needs symbol lookup.
        unsafe {
            let Ok(lib) = Library::new("libcuda.so.1") else {
                return 0;
            };
            let (Ok(import), Ok(wait), Ok(sync), Ok(destroy)) = (
                lib.get::<Import>(b"cuImportExternalSemaphore\0"),
                lib.get::<Wait>(b"cuWaitExternalSemaphoresAsync\0"),
                lib.get::<Sync>(b"cuStreamSynchronize\0"),
                lib.get::<Destroy>(b"cuDestroyExternalSemaphore\0"),
            ) else {
                return 0;
            };
            let mut sem = std::ptr::null_mut();
            if import(&mut sem, &desc) != 0 {
                return 0;
            }
            let _ = copy.into_raw_fd();
            let stream = std::ptr::null_mut();
            let mut params = [0u64; 32];
            params[0] = 1;
            let ok = wait(&sem, params.as_ptr(), 1, stream) == 0 && sync(stream) == 0;
            i32::from(destroy(sem) == 0 && ok)
        }
    }
}
