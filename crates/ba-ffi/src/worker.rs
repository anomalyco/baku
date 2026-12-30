//! Finds the Cycles worker for a render call: the caller's explicit path, or
//! the one a release ships beside this library.
use crate::{BaStatus, Result, text};
use std::{ffi::c_char, path::PathBuf, sync::LazyLock};

/// An address inside this library's image, to ask the loader where it is.
static ANCHOR: u8 = 0;

/// Where a release keeps the worker for the file this library was loaded
/// from: `cycles` beside it (the Unix SDK's `lib/libba_ffi` and
/// `lib/cycles`), and `lib/cycles` beside a `bin` directory that holds it
/// (the Windows SDK's `bin/ba_ffi.dll`). No other directory around the
/// library is searched: they may belong to someone else.
static BUNDLED: LazyLock<Vec<PathBuf>> = LazyLock::new(|| {
    let Some(library) = module_path() else {
        return Vec::new();
    };
    // A library reached through a link is still part of the SDK the link
    // points into. Windows reports the path it loaded, and a verbatim
    // (`\\?\`) one would reach the worker's resource lookup.
    #[cfg(unix)]
    let Ok(library) = std::fs::canonicalize(library) else {
        return Vec::new();
    };
    let Some(dir) = library.parent() else {
        return Vec::new();
    };
    let mut bundled = vec![dir.join("cycles")];
    if let (Some(name), Some(prefix)) = (dir.file_name(), dir.parent())
        && name.eq_ignore_ascii_case("bin")
    {
        bundled.push(prefix.join("lib").join("cycles"));
    }
    bundled
});

/// The absolute path of the file that holds this code, or nothing when the
/// platform cannot name it reliably.
#[cfg(unix)]
fn module_path() -> Option<PathBuf> {
    use std::{
        ffi::{CStr, OsStr, c_int, c_void},
        os::unix::ffi::OsStrExt,
        ptr,
    };
    #[repr(C)]
    struct DlInfo {
        fname: *const c_char,
        fbase: *mut c_void,
        sname: *const c_char,
        saddr: *mut c_void,
    }
    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }
    let mut info = DlInfo {
        fname: ptr::null(),
        fbase: ptr::null_mut(),
        sname: ptr::null(),
        saddr: ptr::null_mut(),
    };
    // SAFETY: dladdr compares the address with the loaded images without
    // reading through it, and writes only the four pointers of `info`.
    let found = unsafe { dladdr((&raw const ANCHOR).cast(), &raw mut info) };
    if found == 0 || info.fname.is_null() {
        return None;
    }
    // SAFETY: on success fname is the loader's NUL-terminated path of the
    // image holding ANCHOR. That image is running this code, so it stays
    // mapped while the bytes are copied.
    let name = unsafe { CStr::from_ptr(info.fname) };
    let path = PathBuf::from(OsStr::from_bytes(name.to_bytes()));
    if path.is_absolute() {
        return Some(path);
    }
    // The loader repeats a relative name as it was given: a relative library
    // search path, or argv[0] for a program that links this crate statically.
    // The working directory may have changed since, and argv[0] need not be a
    // path at all. Only the kernel still knows which file was mapped.
    mapped_file((&raw const ANCHOR).addr())
}

/// The file mapped at `address`, from `/proc/self/maps`:
/// `start-end perms offset dev inode   /absolute/path`.
#[cfg(target_os = "linux")]
fn mapped_file(address: usize) -> Option<PathBuf> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines().find_map(|line| {
        let mut fields = line.splitn(6, ' ');
        let (start, end) = fields.next()?.split_once('-')?;
        let start = usize::from_str_radix(start, 16).ok()?;
        let end = usize::from_str_radix(end, 16).ok()?;
        let path = fields.nth(4)?.trim_start();
        ((start..end).contains(&address) && path.starts_with('/')).then(|| PathBuf::from(path))
    })
}

#[cfg(all(unix, not(target_os = "linux")))]
fn mapped_file(_address: usize) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn module_path() -> Option<PathBuf> {
    use std::{
        ffi::{OsString, c_void},
        os::windows::ffi::OsStringExt,
        ptr,
    };
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x2;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x4;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleExW(flags: u32, name: *const u16, module: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(module: *mut c_void, name: *mut u16, size: u32) -> u32;
    }
    let mut module = ptr::null_mut();
    // SAFETY: with FROM_ADDRESS the name is an address to look up, never read
    // as a string. The handle is not retained: this module is running.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (&raw const ANCHOR).cast(),
            &raw mut module,
        )
    };
    if found == 0 {
        return None;
    }
    // Windows paths end at 32,767 UTF-16 units; a full buffer was truncated.
    let mut name = vec![0u16; 260];
    loop {
        let size = u32::try_from(name.len()).ok()?;
        // SAFETY: `name` holds `size` writable units and `module` is the
        // handle of the running module.
        let written = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), size) } as usize;
        if written == 0 {
            return None;
        }
        if written < name.len() {
            name.truncate(written);
            let path = PathBuf::from(OsString::from_wide(&name));
            return path.is_absolute().then_some(path);
        }
        if name.len() > 32_767 {
            return None;
        }
        name.resize(name.len() * 2, 0);
    }
}

#[cfg(not(any(unix, windows)))]
fn module_path() -> Option<PathBuf> {
    None
}

/// The worker argument of a render call: `None` for NULL or "".
///
/// # Safety
/// `worker` is NULL or a readable NUL-terminated string.
pub(crate) unsafe fn requested(worker: *const c_char) -> Result<Option<String>> {
    // SAFETY: a non-null pointer is readable up to its terminator.
    if worker.is_null() || unsafe { *worker } == 0 {
        return Ok(None);
    }
    unsafe { text(worker) }.map(Some)
}

/// An explicit path wins. Otherwise the environment overrides, the worker
/// bundled with this library, `PATH` and the locations around the host
/// executable are searched, in that order.
fn installed_home_worker() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    if home.is_empty() {
        return None;
    }
    let candidate = PathBuf::from(home)
        .join(".local")
        .join("share")
        .join("baku")
        .join("current")
        .join("lib")
        .join("cycles")
        .join(ba_core::cycles_live::executable_name());
    ba_core::cycles_live::is_executable_file(&candidate).then_some(candidate)
}

pub(crate) fn resolve(requested: Option<String>) -> Result<PathBuf> {
    match requested {
        Some(path) => Ok(PathBuf::from(path)),
        None => {
            let env_selected = [
                "BA_CORE_CYCLES_WORKER",
                "BA_CYCLES_WORKER",
                "BA_CCL_WORKER",
                "BA_BLOOD_CYCLES",
            ]
            .iter()
            .any(|key| std::env::var_os(key).is_some_and(|value| !value.is_empty()));
            match ba_core::cycles_live::discover_worker(&BUNDLED) {
                Ok(path) => Ok(path),
                Err(error) if !env_selected => {
                    installed_home_worker().ok_or_else(|| (BaStatus::Io, format!("{error:#}")))
                }
                Err(error) => Err((BaStatus::Io, format!("{error:#}"))),
            }
        }
    }
}

// The standalone worker accepts scene slabs by path. Keep the transport on
// tmpfs on Linux, including raw texture bytes and intermediate proof frames.
pub(super) fn scratch() -> Result<tempfile::TempDir> {
    #[cfg(target_os = "linux")]
    if std::path::Path::new("/dev/shm").is_dir() {
        return tempfile::tempdir_in("/dev/shm").map_err(crate::io);
    }
    tempfile::tempdir().map_err(crate::io)
}

pub(super) fn png(
    dir: &std::path::Path,
    (desc, data): (Vec<u8>, Vec<u8>),
    device: &str,
    path: &std::path::Path,
) -> Result {
    use crate::{engine, invalid, io};
    if !matches!(device, "CPU" | "METAL" | "OPTIX" | "CUDA" | "HIP" | "ONEAPI") {
        return Err(invalid(&format!("the render worker has no device \"{device}\"")));
    }
    let descriptor = dir.join("scene.bsg");
    let arena = dir.join("scene.bin");
    std::fs::write(&descriptor, desc).map_err(io)?;
    std::fs::write(&arena, data).map_err(io)?;
    let mut cmd = std::process::Command::new(resolve(None)?);
    ba_protocol::platform::suppress_console_window(&mut cmd);
    let output = cmd
        .arg("--scene")
        .arg(descriptor)
        .arg("--arena")
        .arg(arena)
        .arg("--out-png")
        .arg(path)
        .arg("--device")
        .arg(device)
        .output()
        .map_err(io)?;
    if !output.status.success() {
        return Err(engine(format!(
            "{device}: {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(())
}

/// Owned output of one Cycles frame from the persistent warm worker:
/// both display-referred AgX RGBA8 (for PNG/contact sheets) and scene-linear
/// RGBA32F (for EXR), plus render wall time in milliseconds.
pub struct RenderedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub linear: Vec<[f32; 4]>,
    pub elapsed_ms: f64,
}

#[derive(Copy, Clone)]
struct ErasedLiveHook(*mut ());

type LiveTrampoline = unsafe fn(
    ErasedLiveHook,
    std::sync::Arc<ba_scene_graph::Snapshot>,
    u32,
    u32,
    u32,
    &str,
) -> anyhow::Result<image::RgbaImage>;

type LiveFullTrampoline = unsafe fn(
    ErasedLiveHook,
    std::sync::Arc<ba_scene_graph::Snapshot>,
    u32,
    u32,
    u32,
    &str,
    bool,
) -> anyhow::Result<RenderedFrame>;

type LiveHookSlot = Option<(ErasedLiveHook, LiveTrampoline)>;
type LiveFullHookSlot = Option<(ErasedLiveHook, LiveFullTrampoline)>;

thread_local! {
    static LIVE_HOOK: std::cell::Cell<LiveHookSlot> = const { std::cell::Cell::new(None) };
    static LIVE_FULL_HOOK: std::cell::Cell<LiveFullHookSlot> = const { std::cell::Cell::new(None) };
}

pub(crate) fn has_live_hook() -> bool {
    LIVE_FULL_HOOK.with(|s| s.get().is_some()) || LIVE_HOOK.with(|s| s.get().is_some())
}

pub(crate) fn has_live_full_hook() -> bool {
    LIVE_FULL_HOOK.with(|s| s.get().is_some())
}

pub(crate) fn register_edit_lib_dirs() {
    static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ONCE.get_or_init(|| {
        if let Some(library) = module_path() {
            #[cfg(unix)]
            let library = std::fs::canonicalize(&library).unwrap_or(library);
            if let Some(dir) = library.parent() {
                ba_edit::codec::sys::register_lib_dir(dir.join("edit"));
                if let Some(prefix) = dir.parent() {
                    ba_edit::codec::sys::register_lib_dir(prefix.join("lib").join("edit"));
                }
            }
        }
    });
}

/// Scoped persistent warm Cycles worker for multi-frame sequences and beat sheets.
/// Spawns one `ba-cycles-worker --serve` process on first frame, reuses it across
/// all subsequent frames with zero respawn, and shuts it down cleanly on drop.
pub(crate) struct WarmCycles {
    store: ba_core::SceneStore,
    live: Option<ba_core::cycles_live::LiveRenderer>,
    shader_limits: ba_core::shader_limits::Ledger,
    /// Shader limit warnings already printed.
    warned: std::collections::BTreeSet<String>,
}

impl WarmCycles {
    pub(crate) fn new() -> Self {
        let snap = ba_scene_graph::Scene::default()
            .build()
            .expect("empty BSG1 snapshot");
        Self {
            store: ba_core::SceneStore::new(snap),
            live: None,
            shader_limits: Default::default(),
            warned: Default::default(),
        }
    }

    #[cfg(feature = "test-hooks")]
    pub(crate) fn worker_pid(&self) -> Option<u32> {
        self.live.as_ref().and_then(ba_core::cycles_live::LiveRenderer::worker_pid)
    }

    pub(crate) fn render(
        &mut self,
        snapshot: std::sync::Arc<ba_scene_graph::Snapshot>,
        width: u32,
        height: u32,
        samples: u32,
        device: &str,
        denoise: bool,
    ) -> Result<RenderedFrame> {
        use ba_core::cycles_live::{LiveConfig, LiveRenderer};
        use std::time::{Duration, Instant};

        let target = samples.max(1);
        let binary = resolve(None)?;
        let cfg = LiveConfig::new(binary, width, height, vec![target])
            .with_device(device)
            .with_denoise(denoise);
        let compatible = self
            .live
            .as_ref()
            .is_some_and(|l| l.is_compatible(&cfg).unwrap_or(false));
        if !compatible {
            self.live = Some(LiveRenderer::start_idle(&self.store, cfg).map_err(crate::engine)?);
        }
        let request_id = self
            .live
            .as_ref()
            .unwrap()
            .submit_render(snapshot.clone(), width, height, vec![target], denoise)
            .map_err(crate::engine)?;
        let started = Instant::now();
        let timeout = Duration::from_secs(600);
        let res = {
            let live = self.live.as_ref().unwrap();
            loop {
                let left = timeout.saturating_sub(started.elapsed());
                if left.is_zero() {
                    break Err(anyhow::anyhow!("warm Cycles worker timed out"));
                }
                match live.recv_request_timeout(request_id, left.min(Duration::from_millis(100))) {
                    Ok(frame) => {
                        if frame.samples_done >= target {
                            break Ok(frame);
                        }
                    }
                    Err(e) if e.to_string() == "timed out waiting for live frame" => continue,
                    Err(e) => break Err(e),
                }
            }
        };
        match res {
            Ok(frame) => {
                if let Some(live) = &self.live {
                    self.shader_limits.observe(live, &snapshot);
                }
                for warning in self.shader_limits.take_warnings(Default::default) {
                    if self.warned.insert(warning.clone()) {
                        eprintln!("[baku] {warning}");
                    }
                }
                Ok(RenderedFrame {
                    width: frame.width,
                    height: frame.height,
                    rgba8: frame.rgba8,
                    linear: frame.linear,
                    elapsed_ms: frame.elapsed_ms,
                })
            }
            Err(err) => {
                self.live.take();
                Err(crate::engine(err))
            }
        }
    }
}

pub(crate) fn with_live_render_full<F, T>(hook: Option<&mut F>, f: impl FnOnce() -> T) -> T
where
    F: FnMut(
        std::sync::Arc<ba_scene_graph::Snapshot>,
        u32,
        u32,
        u32,
        &str,
        bool,
    ) -> anyhow::Result<RenderedFrame>,
{
    unsafe fn trampoline<F>(
        erased: ErasedLiveHook,
        snapshot: std::sync::Arc<ba_scene_graph::Snapshot>,
        w: u32,
        h: u32,
        spp: u32,
        device: &str,
        denoise: bool,
    ) -> anyhow::Result<RenderedFrame>
    where
        F: FnMut(
            std::sync::Arc<ba_scene_graph::Snapshot>,
            u32,
            u32,
            u32,
            &str,
            bool,
        ) -> anyhow::Result<RenderedFrame>,
    {
        // SAFETY: `erased` points to a live `&mut F` guarded on this thread's stack until `Guard::drop`.
        let cb = unsafe { &mut *erased.0.cast::<F>() };
        cb(snapshot, w, h, spp, device, denoise)
    }

    struct Guard(LiveFullHookSlot);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = LIVE_FULL_HOOK.try_with(|slot| slot.set(self.0));
        }
    }

    let next: LiveFullHookSlot = hook.map(|cb| {
        (
            ErasedLiveHook((cb as *mut F).cast::<()>()),
            trampoline::<F> as LiveFullTrampoline,
        )
    });
    let prev = LIVE_FULL_HOOK.with(|slot| slot.replace(next));
    let _guard = Guard(prev);
    f()
}

pub(crate) fn with_live_render<F, T>(hook: Option<&mut F>, f: impl FnOnce() -> T) -> T
where
    F: FnMut(
        std::sync::Arc<ba_scene_graph::Snapshot>,
        u32,
        u32,
        u32,
        &str,
    ) -> anyhow::Result<image::RgbaImage>,
{
    unsafe fn trampoline<F>(
        erased: ErasedLiveHook,
        snapshot: std::sync::Arc<ba_scene_graph::Snapshot>,
        w: u32,
        h: u32,
        spp: u32,
        device: &str,
    ) -> anyhow::Result<image::RgbaImage>
    where
        F: FnMut(
            std::sync::Arc<ba_scene_graph::Snapshot>,
            u32,
            u32,
            u32,
            &str,
        ) -> anyhow::Result<image::RgbaImage>,
    {
        // SAFETY: `erased` points to a live `&mut F` guarded on this thread's stack until `Guard::drop`.
        let cb = unsafe { &mut *erased.0.cast::<F>() };
        cb(snapshot, w, h, spp, device)
    }

    struct Guard(LiveHookSlot);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = LIVE_HOOK.try_with(|slot| slot.set(self.0));
        }
    }

    let next: LiveHookSlot = hook.map(|cb| {
        (
            ErasedLiveHook((cb as *mut F).cast::<()>()),
            trampoline::<F> as LiveTrampoline,
        )
    });
    let prev = LIVE_HOOK.with(|slot| slot.replace(next));
    let _guard = Guard(prev);
    f()
}

pub(crate) fn normalize_device(raw: &str) -> Result<String> {
    let up = raw.trim().to_ascii_uppercase();
    match up.as_str() {
        "CPU" | "OPTIX" | "METAL" | "CUDA" | "HIP" | "ONEAPI" => return Ok(up),
        "GPU" | "AUTO" => {}
        _ => return Err(crate::invalid(&format!(
            "device \"{raw}\" does not exist | fix: pass \"CPU\", \"GPU\", \"AUTO\", \"OPTIX\", \"CUDA\", \"HIP\", \"METAL\" or \"ONEAPI\""
        ))),
    }
    if std::env::var("BAKU_GPU").as_deref() == Ok("0") {
        return Ok("CPU".to_owned());
    }
    static DEVICES: LazyLock<std::sync::Mutex<std::collections::HashMap<PathBuf, Vec<String>>>> =
        LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let Ok(bin) = resolve(None) else {
        return Ok(if cfg!(target_os = "macos") {
            "METAL".to_owned()
        } else {
            "OPTIX".to_owned()
        });
    };
    let list = {
        let mut cache = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cache.get(&bin) {
            existing.clone()
        } else {
            let mut cmd = std::process::Command::new(&bin);
            ba_protocol::platform::suppress_console_window(&mut cmd);
            let detected = cmd
                .arg("--list-devices")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .find_map(|l| l.trim().strip_prefix("devices="))
                        .map(|s| {
                            s.split(',')
                                .map(|d| d.trim().to_ascii_uppercase())
                                .filter(|d| !d.is_empty())
                                .collect::<Vec<_>>()
                        })
                })
                .unwrap_or_else(|| vec!["CPU".to_owned()]);
            cache.insert(bin, detected.clone());
            detected
        }
    };
    for want in ["METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"] {
        if list.iter().any(|d| d == want) {
            return Ok(want.to_owned());
        }
    }
    Ok("CPU".to_owned())
}

pub(super) fn render_snapshot_full(
    snapshot: ba_scene_graph::Snapshot,
    width: u32,
    height: u32,
    samples: u32,
    device: &str,
    denoise: bool,
) -> Result<RenderedFrame> {
    render_snapshot_full_arc(std::sync::Arc::new(snapshot), width, height, samples, device, denoise)
}

pub(super) fn render_snapshot_full_arc(
    snapshot: std::sync::Arc<ba_scene_graph::Snapshot>,
    width: u32,
    height: u32,
    samples: u32,
    device: &str,
    denoise: bool,
) -> Result<RenderedFrame> {
    let device = normalize_device(device)?;
    if let Some((erased, call)) = LIVE_FULL_HOOK.with(|slot| slot.get()) {
        // SAFETY: `erased` and `call` were installed together on this thread by `with_live_render_full`.
        return unsafe { call(erased, snapshot, width, height, samples, &device, denoise) }
            .map_err(crate::engine);
    }
    if let Some((erased, call)) = LIVE_HOOK.with(|slot| slot.get()) {
        let t0 = std::time::Instant::now();
        // SAFETY: `erased` and `call` were installed together on this thread by `with_live_render`.
        let img =
            unsafe { call(erased, snapshot, width, height, samples, &device) }.map_err(crate::engine)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (w, h) = img.dimensions();
        let rgba8 = img.into_raw();
        let linear = rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| {
                [
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                    p[3] as f32 / 255.0,
                ]
            })
            .collect();
        return Ok(RenderedFrame {
            width: w,
            height: h,
            rgba8,
            linear,
            elapsed_ms,
        });
    }
    let mut warm = WarmCycles::new();
    warm.render(snapshot, width, height, samples, &device, denoise)
}

pub(super) fn render_snapshot_opts(
    snapshot: ba_scene_graph::Snapshot,
    width: u32,
    height: u32,
    samples: u32,
    device: &str,
    denoise: bool,
) -> Result<image::RgbaImage> {
    let device = normalize_device(device)?;
    if let Some((erased, call)) = LIVE_FULL_HOOK.with(|slot| slot.get()) {
        // SAFETY: `erased` and `call` were installed together on this thread by `with_live_render_full`.
        let frame = unsafe {
            call(
                erased,
                std::sync::Arc::new(snapshot),
                width,
                height,
                samples,
                &device,
                denoise,
            )
        }
        .map_err(crate::engine)?;
        return image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba8)
            .ok_or_else(|| crate::engine("malformed RGBA8 framebuffer from live Cycles worker"));
    }
    if denoise {
        let mut warm = WarmCycles::new();
        let frame = warm.render(
            std::sync::Arc::new(snapshot),
            width,
            height,
            samples,
            &device,
            true,
        )?;
        return image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba8)
            .ok_or_else(|| crate::engine("malformed RGBA8 framebuffer from warm Cycles worker"));
    }
    if let Some((erased, call)) = LIVE_HOOK.with(|slot| slot.get()) {
        // SAFETY: `erased` and `call` were installed together on this thread by `with_live_render`.
        return unsafe { call(erased, std::sync::Arc::new(snapshot), width, height, samples, &device) }
            .map_err(crate::engine);
    }
    let job = crate::scene::encode_snapshot(&snapshot).map_err(crate::engine)?;
    let dir = scratch()?;
    let path = dir.path().join("preview.png");
    png(dir.path(), job, &device, &path)?;
    Ok(image::open(path).map_err(crate::engine)?.into_rgba8())
}

pub(super) fn render_snapshot(
    snapshot: ba_scene_graph::Snapshot,
    width: u32,
    height: u32,
    samples: u32,
    device: &str,
) -> Result<image::RgbaImage> {
    render_snapshot_opts(snapshot, width, height, samples, device, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    // Tests link this crate statically, so its image is the test executable.
    #[test]
    fn module_path_names_the_loaded_image() {
        let exe = fs::canonicalize(std::env::current_exe().unwrap()).unwrap();
        let image = module_path().expect("the loader names this image");
        assert!(image.is_absolute());
        assert_eq!(fs::canonicalize(image).unwrap(), exe);
        // The kernel's answer does not depend on how the program was started.
        #[cfg(target_os = "linux")]
        {
            let mapped = mapped_file((&raw const ANCHOR).addr()).expect("this image is mapped");
            assert_eq!(fs::canonicalize(mapped).unwrap(), exe);
            assert_eq!(mapped_file(0), None);
        }
        // Only `cycles` beside the image: its directory is not a `bin`.
        let dir = exe.parent().unwrap();
        assert_eq!(BUNDLED.len(), 1);
        #[cfg(unix)]
        assert_eq!(BUNDLED[0], dir.join("cycles"));
        #[cfg(windows)]
        assert_eq!(fs::canonicalize(BUNDLED[0].parent().unwrap()).unwrap(), dir);
    }

    #[test]
    fn explicit_worker_is_not_searched() {
        assert_eq!(unsafe { requested(std::ptr::null()) }.unwrap(), None);
        assert_eq!(unsafe { requested(c"".as_ptr()) }.unwrap(), None);
        let explicit = unsafe { requested(c"some/worker".as_ptr()) }.unwrap();
        assert_eq!(explicit.as_deref(), Some("some/worker"));
        assert_eq!(resolve(explicit).unwrap(), Path::new("some/worker"));
    }

    /// The process that renders stays from one picture to the next. One with denoising
    /// after one without used to come back black.
    #[test]
    fn a_denoised_picture_follows_a_noisy_one() -> Result<()> {
        // As elsewhere: without a worker there is nothing to render with.
        if std::env::var_os("BA_CYCLES_WORKER").is_none() {
            return Ok(());
        }
        let mut engine = ba_core::dom::NativeEngine::new().map_err(crate::engine::shim_err)?;
        let view = crate::BaCamera {
            eye: [0.0, -7.0, 2.4],
            target: [0.0, 0.0, 1.0],
            lens_mm: 40.0,
            focus_m: 0.0,
            fstop: 0.0,
            shutter: 0.0,
            shutter_open: 0.0,
            shutter_close: 0.0,
            continuous: 0,
        };
        let (snapshot, _) = crate::with_engine_scene(&mut engine, |scene| {
            let shot = unsafe { crate::ba_scene_shot(scene, 0, c"View".as_ptr(), &view) };
            assert_eq!(shot, BaStatus::Ok);
            assert_eq!(crate::ba_scene_sky(scene, 0.4, 0.4, 0.45), BaStatus::Ok);
            crate::engine::with_engine(scene, |ctx| ctx.snapshot_for_render(Some(0)))
        });
        let snapshot = snapshot?;
        let mut warm = WarmCycles::new();
        let mut means = Vec::new();
        for denoise in [false, true, false, true] {
            let frame = warm.render(snapshot.clone(), 48, 32, 4, "CPU", denoise)?;
            let sum: u64 = frame.rgba8.iter().map(|&v| u64::from(v)).sum();
            means.push(sum / frame.rgba8.len() as u64);
        }
        assert!(means[0] > 100 && means.iter().all(|mean| mean.abs_diff(means[0]) < 3), "{means:?}");
        Ok(())
    }
}
