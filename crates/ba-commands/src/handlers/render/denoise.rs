//! Select GPU OpenImageDenoise for an unconfigured Cycles render only.
//! Keep the RNA default stock: it is also read by CPU sessions, scripts and file saves.
use super::{cycles_device_state, render_console, rna_str};
use crate::handlers::{
    asset::{Handles, rna::R},
    jobs,
};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::{BlenderEngine, rna};

#[path = "denoise_policy.rs"]
mod policy;

const KEY: &str = "denoising_use_gpu";

struct Override {
    _handles: Handles,
    cycles: R,
    installed: Vec<&'static str>,
}

impl Override {
    fn install(eng: &BlenderEngine, engine: Option<&str>, preview: bool) -> Option<Self> {
        if !eng.gpu_enabled()
            || !engine.map_or_else(
                || rna_str(eng, "scene.render.engine").as_deref() == Some("CYCLES"),
                |name| name == "CYCLES",
            )
        {
            return None;
        }
        let state = cycles_device_state(eng);
        if !policy::supported(
            &state.compute_type,
            &state.scene_device,
            state.devices_enabled,
        ) {
            return None;
        }
        let handles = Handles::acquire().ok()?;
        let cycles = R::context().ok()?.ptr("scene").ok()?.ptr("cycles").ok()?;
        if !policy::prefer_gpu(
            cycles.boolean("use_denoising").ok()?,
            &cycles.string("denoiser").ok()?,
            rna::is_property_set(cycles.0, KEY).ok()?,
        ) {
            return None;
        }
        let mut guard = Self {
            _handles: handles,
            cycles,
            installed: Vec::with_capacity(3),
        };
        cycles.set_bool(KEY, true).ok()?;
        guard.installed.push(KEY);
        if preview {
            // Only the private watch image may trade quality for latency.
            // Leave explicit .blend preferences alone, even explicit defaults.
            for key in ["denoising_quality", "denoising_prefilter"] {
                if matches!(rna::is_property_set(cycles.0, key), Ok(false))
                    && cycles.set_str(key, "FAST").is_ok()
                {
                    guard.installed.push(key);
                }
            }
        }
        Some(guard)
    }

    fn restore(&mut self) -> Result<(), CommandError> {
        if self.installed.is_empty() {
            return Ok(());
        }
        // RenderSettingsGuard replaces the scene's Cycles IDProperty group.
        // Re-resolve handles through their parent before touching that copy,
        // even when the last preview setting was explicit (no setter epoch bump).
        rna::sync(true);
        // Try every key even on failure. Drop retries any failed removals.
        let mut result = Ok(());
        self.installed
            .retain(|key| match rna::idprop_remove(self.cycles.0, key) {
                Ok(()) => false,
                Err(e) => {
                    result = Err(super::map_err(e));
                    true
                }
            });
        result
    }
}

impl Drop for Override {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

thread_local! {
    static FALLBACKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    // Timing vectors are drained before the attempt returns, even on error.
    static EMITTED: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    static REPLAY_PREFIX: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

pub(super) fn fallbacks() -> u64 {
    FALLBACKS.get()
}

pub(super) fn replayed(done: i32) -> bool {
    EMITTED.set(EMITTED.get().max(done));
    done <= REPLAY_PREFIX.get()
}

struct Replay(i32);
impl Drop for Replay {
    fn drop(&mut self) {
        REPLAY_PREFIX.set(self.0);
    }
}

pub(super) fn render<T>(
    eng: &BlenderEngine,
    engine: Option<&str>,
    draw: impl FnMut() -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    run(eng, engine, false, draw)
}

pub(super) fn preview<T>(
    eng: &BlenderEngine,
    engine: &str,
    draw: impl FnMut() -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    run(eng, Some(engine), true, draw)
}

fn run<T>(
    eng: &BlenderEngine,
    engine: Option<&str>,
    preview: bool,
    mut draw: impl FnMut() -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let metal = super::local_metal(eng, engine);
    let mut draw = || super::retry_cold_metal(metal, &mut draw);
    let Some(mut guard) = Override::install(eng, engine, preview) else {
        return draw();
    };
    // A failed attempt's console diagnostics must not contaminate the CPU retry.
    // Both draws stay inside GPU admission, before any public file is published.
    EMITTED.set(0);
    let (result, log) = render_console::attempt(&mut draw);
    guard.restore()?;
    if retry(&result, &log, jobs::is_cancelled()) {
        drop(result);
        FALLBACKS.set(fallbacks().wrapping_add(1));
        // Session::last_error suppresses identical errors on a persistent
        // engine. Never retry against the device that failed allocation.
        if let Err(e) = eng.gpu_release() {
            render_console::copy_to_console(&log);
            return Err(super::map_err(e));
        }
        if jobs::is_cancelled() {
            return Err(super::cancelled_render());
        }
        let done = EMITTED.get();
        let _replay = Replay(REPLAY_PREFIX.replace(done));
        eprintln!("[baku] GPU denoising unavailable; retrying on CPU");
        let (second, retry_log) = render_console::attempt(&mut draw);
        if second.is_err() || render_console::is_out_of_memory(&String::from_utf8_lossy(&retry_log))
        {
            render_console::copy_to_console(&log);
            render_console::copy_to_console(&retry_log);
            return second.and_then(|_| {
                Err(CommandError::new(
                    ErrorCode::BlenderError,
                    "Out of memory after CPU denoising retry",
                ))
            });
        }
        render_console::copy_to_console(&retry_log);
        return second;
    }
    render_console::copy_to_console(&log);
    result
}

fn retry<T>(result: &Result<T, CommandError>, log: &[u8], cancelled: bool) -> bool {
    if cancelled {
        return false;
    }
    match result {
        Err(e) if e.code != ErrorCode::BlenderError || e.details.is_some() => false,
        Err(e) if render_console::is_out_of_memory(&e.message) => true,
        _ => render_console::is_out_of_memory(&String::from_utf8_lossy(log)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_only_memory_failures_and_never_after_cancellation() {
        let oom = b"OpenImageDenoise: out of memory";
        let fail = |code| Err::<(), _>(CommandError::new(code, "out of GPU memory"));
        assert!(retry(&Ok(()), oom, false));
        assert!(retry(&fail(ErrorCode::BlenderError), b"", false));
        assert!(!retry(&Ok(()), b"Rendering", false));
        assert!(!retry(&fail(ErrorCode::BlenderError), oom, true));
        assert!(!retry(&fail(ErrorCode::JobCancelled), oom, false));
        assert!(!retry(&fail(ErrorCode::InternalError), oom, false));
    }

    // Run alone: Blender init and console capture both own process-wide state.
    #[test]
    #[ignore = "requires an isolated GPU process"]
    fn gpu_oom_restores_unset_before_cpu_retry_and_respects_opt_out() {
        // Other lib tests use a shared CPU engine. Blender cannot be restarted
        // after shutdown or initialized twice in one process.
        const CHILD: &str = "BA_TEST_GPU_OIDN_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--ignored",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success(), "isolated GPU OIDN test failed: {status}");
            return;
        }

        let eng = BlenderEngine::init_default(true).unwrap();
        eng.file_reset(64, 64, 1, 24).unwrap();
        eng.op_call_json("OBJECT_OT_camera_add", r#"{"location":[0,0,6]}"#, None)
            .unwrap();
        eng.rna_set_any_json("scene.camera", r#""Camera""#).unwrap();
        super::super::activate_cycles_device(&eng, "AUTO").unwrap();
        eng.rna_set_str("scene.render.engine", "CYCLES").unwrap();
        eng.rna_set_str("scene.cycles.device", "GPU").unwrap();
        eng.rna_set_bool("scene.cycles.use_denoising", true)
            .unwrap();
        let _handles = Handles::acquire().unwrap();
        let cycles = R::context()
            .unwrap()
            .ptr("scene")
            .unwrap()
            .ptr("cycles")
            .unwrap();
        let state = || {
            (
                cycles.boolean(KEY).unwrap(),
                rna::is_property_set(cycles.0, KEY).unwrap(),
            )
        };
        assert_eq!(state(), (false, false));

        let quality = "denoising_quality";
        let prefilter = "denoising_prefilter";
        let settings = || {
            [quality, prefilter].map(|key| {
                (
                    cycles.string(key).unwrap(),
                    rna::is_property_set(cycles.0, key).unwrap(),
                )
            })
        };
        let defaults = settings();
        assert_eq!(
            defaults,
            [("HIGH".into(), false), ("ACCURATE".into(), false)]
        );
        preview(&eng, "CYCLES", || {
            assert_eq!(settings(), [("FAST".into(), true), ("FAST".into(), true)]);
            Ok(())
        })
        .unwrap();
        assert_eq!(settings(), defaults);
        cycles.set_str(quality, "HIGH").unwrap();
        let failed = preview(&eng, "CYCLES", || {
            assert_eq!(settings(), [("HIGH".into(), true), ("FAST".into(), true)]);
            Err::<(), _>(CommandError::new(ErrorCode::JobCancelled, "cancelled"))
        });
        assert!(failed.is_err());
        assert_eq!(
            settings(),
            [("HIGH".into(), true), ("ACCURATE".into(), false)]
        );
        rna::idprop_remove(cycles.0, quality).unwrap();
        // The native draw replaces the original group. Reading an explicit
        // prefilter is the final operation before drawing; it doesn't write.
        cycles.set_str(prefilter, "ACCURATE").unwrap();
        preview(&eng, "CYCLES", || {
            eng.render_result_pixels(Some("CYCLES"), None, 64, 64, 2, 0)
                .map_err(super::super::render_err)
        })
        .unwrap();
        assert_eq!(state(), (false, false));
        assert_eq!(
            settings(),
            [("HIGH".into(), false), ("ACCURATE".into(), true)]
        );
        rna::idprop_remove(cycles.0, prefilter).unwrap();
        let previous = fallbacks();

        let mut attempts = Vec::new();
        let result = render(&eng, None, || {
            assert_eq!(settings(), defaults);
            attempts.push(state());
            if attempts.len() == 1 {
                for frame in 1..=2 {
                    unsafe {
                        super::super::on_timed_frame(
                            frame,
                            frame,
                            4,
                            frame as f32 / 4.,
                            std::ptr::null_mut(),
                        )
                    };
                }
                // Both native drivers consume timing marks before returning.
                super::super::FRAME_MARKS.with_borrow_mut(Vec::clear);
                return Err(CommandError::new(
                    ErrorCode::BlenderError,
                    "OIDN error: out of memory",
                ));
            }
            assert!(replayed(1) && replayed(2) && !replayed(3));
            Ok(42)
        });
        assert_eq!(result.unwrap(), 42);
        assert_eq!(fallbacks(), previous + 1);
        assert!(!replayed(1));
        assert_eq!(attempts, [(true, true), (false, false)]);
        assert_eq!(state(), (false, false));

        cycles.set_bool(KEY, false).unwrap();
        let mut attempts = 0;
        let result: Result<(), _> = render(&eng, None, || {
            attempts += 1;
            assert_eq!(state(), (false, true));
            Err(CommandError::new(ErrorCode::BlenderError, "out of memory"))
        });
        assert!(result.is_err());
        assert_eq!(attempts, 1);
        assert_eq!(state(), (false, true));
    }
}
