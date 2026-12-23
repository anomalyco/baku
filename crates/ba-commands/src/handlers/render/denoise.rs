//! Select GPU OpenImageDenoise for an unconfigured Cycles render only.
//! Uses an owned checkpoint on `NativeEngine` so callers can pass `&mut NativeEngine`
//! into the render closure and restore exact prior scene state on exit.
use super::{cycles_device_state, render_console, rna_str};
use crate::handlers::jobs;
use ba_core::dom::{Checkpoint, NativeEngine};
use ba_protocol::{CommandError, ErrorCode};

#[path = "denoise_policy.rs"]
mod policy;

struct Override {
    checkpoint: Option<Checkpoint>,
}

impl Override {
    fn install(eng: &mut NativeEngine, engine: Option<&str>) -> Option<Self> {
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
        let scene = eng.active_scene().ok()?;
        let explicitly_set = eng
            .scene_cycles_setting(scene, "denoising_use_gpu")
            .ok()
            .flatten()
            .is_some();
        let use_denoising = eng
            .get_json(scene, "cycles.use_denoising")
            .ok()
            .and_then(|v| v.as_bool())?;
        let denoiser = eng
            .get_json(scene, "cycles.denoiser")
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))?;
        if !policy::prefer_gpu(use_denoising, &denoiser, explicitly_set) {
            return None;
        }
        let checkpoint = eng.checkpoint();
        if eng.set_bool(scene, "cycles.denoising_use_gpu", true).is_err() {
            let _ = eng.restore(&checkpoint);
            return None;
        }
        Some(Self {
            checkpoint: Some(checkpoint),
        })
    }

    fn restore(&mut self, eng: &mut NativeEngine) -> Result<(), CommandError> {
        if let Some(cp) = self.checkpoint.take() {
            eng.restore(&cp).map_err(super::map_err)?;
        }
        Ok(())
    }
}

fn cpu_retry_checkpoint(eng: &mut NativeEngine) -> Result<Checkpoint, CommandError> {
    let scene = eng.active_scene().map_err(super::map_err)?;
    let checkpoint = eng.checkpoint();
    if let Err(e) = eng.set_bool(scene, "cycles.denoising_use_gpu", false) {
        let _ = eng.restore(&checkpoint);
        return Err(super::map_err(e));
    }
    Ok(checkpoint)
}

thread_local! {
    static FALLBACKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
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
    eng: &mut NativeEngine,
    engine: Option<&str>,
    mut draw: impl FnMut(&mut NativeEngine) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let mut tile_cap = super::metal_watchdog::TileCapGuard::apply(eng, engine)?;
    let metal = super::local_metal(eng, engine);
    let outcome = (|| {
        let Some(mut guard) = Override::install(eng, engine) else {
            if metal {
                let (result, log) = render_console::attempt(|| {
                    super::retry_cold_metal(metal, || draw(eng))
                });
                render_console::copy_to_console(&log);
                return super::metal_watchdog::annotate_from_log(result, &log);
            }
            return super::retry_cold_metal(metal, || draw(eng));
        };
        EMITTED.set(0);
        let (result, log) =
            render_console::attempt(|| super::retry_cold_metal(metal, || draw(eng)));
        guard.restore(eng)?;
        if retry(&result, &log, jobs::is_cancelled()) {
            drop(result);
            FALLBACKS.set(fallbacks().wrapping_add(1));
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
            let cpu_checkpoint = match cpu_retry_checkpoint(eng) {
                Ok(checkpoint) => checkpoint,
                Err(error) => {
                    render_console::copy_to_console(&log);
                    return Err(error);
                }
            };
            let (second, retry_log) =
                render_console::attempt(|| super::retry_cold_metal(metal, || draw(eng)));
            if let Err(error) = eng.restore(&cpu_checkpoint) {
                render_console::copy_to_console(&retry_log);
                return Err(super::map_err(error));
            }
            if second.is_err()
                || render_console::is_out_of_memory(&String::from_utf8_lossy(&retry_log))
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
            return if metal {
                super::metal_watchdog::annotate_from_log(second, &retry_log)
            } else {
                second
            };
        }
        render_console::copy_to_console(&log);
        super::metal_watchdog::annotate_from_log(result, &log)
    })();
    if let Some(ref mut cap) = tile_cap {
        let _ = cap.restore(eng);
    }
    outcome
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

    #[test]
    fn override_install_sets_denoising_use_gpu_and_restore_reverts() {
        let mut eng = NativeEngine::init_default(true).unwrap();
        let scene = eng.active_scene().unwrap();
        eng.set_str(scene, "render.engine", "CYCLES").unwrap();
        eng.set_bool(scene, "cycles.use_denoising", true).unwrap();
        eng.set_str(scene, "cycles.denoiser", "OPENIMAGEDENOISE").unwrap();
        eng.set_str(scene, "cycles.device", "GPU").unwrap();
        let prev = super::super::last_cycles_device();
        super::super::record_cycles_device("OPTIX", None);
        assert!(
            eng.scene_cycles_setting(scene, "denoising_use_gpu")
                .unwrap()
                .is_none()
        );
        let mut guard = Override::install(&mut eng, Some("CYCLES"))
            .expect("Override::install should arm GPU OIDN");
        assert_eq!(
            eng.get_json(scene, "cycles.denoising_use_gpu")
                .unwrap()
                .as_bool(),
            Some(true),
            "Override::install must set cycles.denoising_use_gpu = true"
        );
        guard.restore(&mut eng).unwrap();
        assert!(
            eng.scene_cycles_setting(scene, "denoising_use_gpu")
                .unwrap()
                .is_none(),
            "Override::restore must revert denoising_use_gpu to unset"
        );
        match prev {
            Some(dev) => super::super::record_cycles_device(&dev, None),
            None => super::super::clear_last_cycles_device(),
        }
    }
}