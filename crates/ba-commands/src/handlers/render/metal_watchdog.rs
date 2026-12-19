//! Reactive macOS Metal GPU interactivity-watchdog detection, adaptive tiling
//! and worker-recovery helpers.
//!
//! Normal renders never apply a tile cap (`active_tile_cap() == None`), so the
//! normal macOS Metal render path runs at 100% full speed with zero RNA or
//! tiling overhead. Only after an actual macOS Metal GPU reset/timeout
//! (`ImpactingInteractivity` / `InnocentVictim`) does Baku retire the wedged
//! worker, respawn a fresh worker, and retry the affected work with a bounded
//! reactive tile-size ladder (`512`, then `256`).

use super::{find_anim_file, frame_png_path, local_metal, map_err, render_console};
use crate::handlers::{
    asset::{Handles, rna::R},
    jobs,
};
use ba_protocol::{CommandError, ErrorBody, ErrorCode};
use blender_sys::{BlenderEngine, rna};
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Bounded reactive tile-size ladder applied *only* after an actual macOS Metal
/// watchdog error (`ImpactingInteractivity` / `InnocentVictim`).
pub const TILE_CAP_LADDER: &[i32] = &[512, 256];

/// Structured detail key set on a `CommandError` when Metal watchdog failure is
/// detected in either the Blender report message or captured console output.
pub const DETAIL_KEY: &str = "metal_watchdog";

/// Private directory inside session scratch holding completed sequence frames
/// across a Metal watchdog worker-respawn retry.
pub const RESUME_DIR_NAME: &str = ".metal-resume";

const KEY_AUTO_TILE: &str = "use_auto_tile";
const KEY_TILE_SIZE: &str = "tile_size";

const WATCHDOG_HINT: &str = "macOS Metal reset the GPU command buffer (ImpactingInteractivity / \
    InnocentVictim). The wedged render worker was retired; retry the render or reduce scene \
    complexity / tile_size if macOS continues throttling the GPU.";

thread_local! {
    static ACTIVE_TILE_CAP: Cell<Option<i32>> = const { Cell::new(None) };
}

/// Active reactive Metal tile-size cap for the current render task (`None` on
/// all normal renders).
#[inline]
pub fn active_tile_cap() -> Option<i32> {
    ACTIVE_TILE_CAP.get()
}

/// Run `f` with a scoped reactive Metal tile-size cap, restoring the previous
/// thread-local cap on both normal return and unwind.
pub fn with_tile_cap<T>(cap: Option<i32>, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<i32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE_TILE_CAP.set(self.0);
        }
    }
    let _reset = Reset(ACTIVE_TILE_CAP.replace(cap));
    f()
}

/// Compute the tile cap for retry `retry_index` (0-based retry after an initial
/// failure), strictly bounded so recovery can never loop infinitely:
/// - Starting from `None` (normal full-speed render): retry 0 -> `Some(512)`,
///   retry 1 -> `Some(256)`, retry >= 2 -> `None`.
/// - Starting from `Some(512)` (already stepped down in this session): retry 0
///   -> `Some(256)`, retry >= 1 -> `None`.
/// - Starting from `Some(256)` (at floor): retry 0 -> `Some(256)` (one fresh
///   worker respawn for transient `InnocentVictim`), retry >= 1 -> `None`.
pub fn retry_tile_cap(current: Option<i32>, retry_index: usize) -> Option<i32> {
    let floor = *TILE_CAP_LADDER.last()?;
    match current {
        None => TILE_CAP_LADDER.get(retry_index).copied(),
        Some(cap) if cap > floor => TILE_CAP_LADDER
            .iter()
            .copied()
            .filter(|&c| c < cap)
            .nth(retry_index),
        Some(cap) => (retry_index == 0).then_some(cap),
    }
}

fn has_metal_error_code(text: &str, code: &str) -> bool {
    let needle = format!("Code={code}");
    let mut rest = text;
    while let Some(pos) = rest.find(&needle) {
        let after = &rest[pos + needle.len()..];
        if !after.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            return true;
        }
        rest = after;
    }
    false
}

/// Returns `true` when `text` names a permanent GPU fault (OOM or page fault).
/// A collateral `InnocentVictim` line on the same Metal queue must never turn
/// a permanent OOM or page fault into a watchdog retry.
pub fn is_permanent_gpu_fault(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    if render_console::is_out_of_memory(text) {
        return true;
    }
    const PERMANENT_MARKERS: &[&str] = &[
        "kIOGPUCommandBufferCallbackErrorOutOfMemory",
        "Insufficient Memory",
        "kIOGPUCommandBufferCallbackErrorPageFault",
    ];
    if PERMANENT_MARKERS.iter().any(|marker| text.contains(marker)) {
        return true;
    }
    text.contains("MTLCommandBufferErrorDomain")
        && (has_metal_error_code(text, "3") || has_metal_error_code(text, "8"))
}

/// Returns `true` when `text` reports a transient macOS Metal interactivity
/// watchdog or collateral GPU recovery error (`ImpactingInteractivity`,
/// `InnocentVictim`, or Metal command buffer timeout). Explicitly excludes OOM
/// (`Code=8`) and page faults (`Code=3`).
pub fn is_metal_watchdog_text(text: &str) -> bool {
    if text.is_empty() || is_permanent_gpu_fault(text) {
        return false;
    }
    const EXACT_MARKERS: &[&str] = &[
        "kIOGPUCommandBufferCallbackErrorImpactingInteractivity",
        "Impacting Interactivity",
        "kIOGPUCommandBufferCallbackErrorInnocentVictim",
        "victim of GPU error/recovery",
        "kIOGPUCommandBufferCallbackErrorTimeout",
        "IOGPUCommandQueueErrorDomain Code=14",
    ];
    if EXACT_MARKERS.iter().any(|marker| text.contains(marker)) {
        return true;
    }
    text.contains("MTLCommandBufferErrorDomain")
        && has_metal_error_code(text, "2")
        && text.contains("Command buffer not completed")
}

fn details_flagged(details: Option<&Value>, key: &str) -> bool {
    details.and_then(|d| d.get(key)).and_then(Value::as_bool) == Some(true)
}

/// Returns `true` when `err` represents a transient macOS Metal GPU watchdog
/// reset that should retire the wedged render worker and trigger bounded retry.
pub fn is_metal_watchdog_error(err: &CommandError) -> bool {
    err.code == ErrorCode::BlenderError
        && !details_flagged(err.details.as_ref(), "gpu_out_of_memory")
        && !is_permanent_gpu_fault(&err.message)
        && (details_flagged(err.details.as_ref(), DETAIL_KEY)
            || is_metal_watchdog_text(&err.message))
}

/// Wire-side check for [`ErrorBody`] returned by a `--render-worker`.
pub fn is_metal_watchdog_body(err: &ErrorBody) -> bool {
    err.code == ErrorCode::BlenderError
        && !details_flagged(err.details.as_ref(), "gpu_out_of_memory")
        && !is_permanent_gpu_fault(&err.message)
        && (details_flagged(err.details.as_ref(), DETAIL_KEY)
            || is_metal_watchdog_text(&err.message))
}

/// Mark `err` with `details.metal_watchdog = true` and a clear Metal watchdog
/// hint while preserving any existing error details.
pub fn tag_error(error: CommandError, messages: &[String]) -> CommandError {
    if error.code != ErrorCode::BlenderError {
        return error;
    }
    let mut details = match error.details.clone() {
        Some(Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    details.insert(DETAIL_KEY.into(), json!(true));
    if !messages.is_empty() && !details.contains_key("gpu_messages") {
        details.insert("gpu_messages".into(), json!(messages));
    }
    CommandError {
        fix_hint: Some(WATCHDOG_HINT.into()),
        details: Some(Value::Object(details)),
        ..error
    }
}

/// Inspect captured console output from a render attempt (such as inside
/// `denoise::render` for farm units) so stderr-only Metal watchdog errors are
/// surfaced and never silently return a corrupt frame.
pub fn annotate_from_log<T>(
    result: Result<T, CommandError>,
    log: &[u8],
) -> Result<T, CommandError> {
    if jobs::is_cancelled() || log.is_empty() {
        return result;
    }
    let text = String::from_utf8_lossy(log);
    // A permanent OOM or page fault anywhere in the attempt's log (or in the
    // error itself) disqualifies collateral InnocentVictim lines from retry.
    if is_permanent_gpu_fault(&text) {
        return result;
    }
    if let Err(err) = &result
        && (details_flagged(err.details.as_ref(), "gpu_out_of_memory")
            || is_permanent_gpu_fault(&err.message))
    {
        return result;
    }
    let matches: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|line| is_metal_watchdog_text(line))
        .take(8)
        .map(ToOwned::to_owned)
        .collect();
    if matches.is_empty() {
        return result;
    }
    match result {
        Err(err) if err.code == ErrorCode::BlenderError => Err(tag_error(err, &matches)),
        Err(err) => Err(err),
        Ok(_) => Err(tag_error(
            CommandError::new(
                ErrorCode::BlenderError,
                format!("macOS Metal GPU command buffer error: {}", matches[0]),
            ),
            &matches,
        )),
    }
}

/// RAII guard applying a reactive Cycles tile-size cap (`use_auto_tile = true`,
/// `tile_size = min(scene_tile_size, cap)`) and restoring the exact prior RNA
/// property values and IDProperty presence on drop — leaving zero scene
/// pollution.
///
/// When [`active_tile_cap`] is `None` (every normal render), [`Self::apply`]
/// returns `Ok(None)` immediately without acquiring RNA handles or touching
/// scene state.
pub struct TileCapGuard {
    _handles: Handles,
    cycles: R,
    orig_auto_tile: Option<(bool, bool)>,
    orig_tile_size: Option<(bool, i32)>,
}

impl TileCapGuard {
    /// Apply the active reactive tile cap if one is set and this render uses
    /// macOS Cycles Metal. Zero-cost no-op on normal renders.
    pub fn apply(eng: &BlenderEngine, engine: Option<&str>) -> Result<Option<Self>, CommandError> {
        let Some(cap) = active_tile_cap() else {
            return Ok(None);
        };
        if !local_metal(eng, engine) {
            return Ok(None);
        }
        Self::apply_cap(cap)
    }

    fn apply_cap(cap: i32) -> Result<Option<Self>, CommandError> {
        let cap = cap.clamp(8, 8192);
        let handles = Handles::acquire()
            .map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;
        let cycles = R::context()
            .and_then(|ctx| ctx.ptr("scene"))
            .and_then(|scene| scene.ptr("cycles"))
            .map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;

        let auto_was_set = rna::is_property_set(cycles.0, KEY_AUTO_TILE).map_err(map_err)?;
        let auto_val = cycles
            .boolean(KEY_AUTO_TILE)
            .map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;
        let tile_was_set = rna::is_property_set(cycles.0, KEY_TILE_SIZE).map_err(map_err)?;
        let tile_val = cycles
            .int(KEY_TILE_SIZE)
            .map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;

        let need_auto = !auto_val;
        let need_tile = tile_val > cap;
        if !need_auto && !need_tile {
            return Ok(None);
        }

        let mut guard = Self {
            _handles: handles,
            cycles,
            orig_auto_tile: None,
            orig_tile_size: None,
        };
        if need_auto {
            cycles
                .set_bool(KEY_AUTO_TILE, true)
                .map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;
            guard.orig_auto_tile = Some((auto_was_set, auto_val));
        }
        if need_tile {
            cycles
                .set_int(KEY_TILE_SIZE, cap)
                .map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;
            guard.orig_tile_size = Some((tile_was_set, tile_val));
        }
        Ok(Some(guard))
    }

    /// Explicitly restore original scene settings; also runs automatically on drop.
    pub fn restore(&mut self) -> Result<(), CommandError> {
        if let Some((was_set, value)) = self.orig_tile_size.take() {
            if was_set {
                self.cycles
                    .set_int(KEY_TILE_SIZE, value)
                    .map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;
            } else {
                rna::idprop_remove(self.cycles.0, KEY_TILE_SIZE).map_err(map_err)?;
            }
        }
        if let Some((was_set, value)) = self.orig_auto_tile.take() {
            if was_set {
                self.cycles
                    .set_bool(KEY_AUTO_TILE, value)
                    .map_err(|e| CommandError::new(ErrorCode::BlenderError, e))?;
            } else {
                rna::idprop_remove(self.cycles.0, KEY_AUTO_TILE).map_err(map_err)?;
            }
        }
        Ok(())
    }
}

impl Drop for TileCapGuard {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

fn resume_dir(scratch: &Path) -> PathBuf {
    scratch.join(RESUME_DIR_NAME)
}

fn move_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    if std::fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    // Cross-filesystem fallback: copy to a private sibling and rename atomically
    // so an interrupted/ENOSPC copy never leaves a truncated file at `dst`.
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    let name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("frame.png");
    let tmp = parent.join(format!(".{name}.tmp-{}", std::process::id()));
    let copy_res = std::fs::copy(src, &tmp).and_then(|_| std::fs::rename(&tmp, dst));
    if copy_res.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return copy_res;
    }
    let _ = std::fs::remove_file(src);
    Ok(())
}

/// Preserve already-completed sequence PNGs from `stage` into the private
/// scratch resume directory before `ba_frames::Stage` cleans up on error.
pub fn save_completed_frames(scratch: &Path, stage: &Path, completed: &BTreeSet<i32>) {
    if completed.is_empty() {
        return;
    }
    let dir = resume_dir(scratch);
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    for &frame in completed {
        let src = {
            let exact = frame_png_path(stage, frame);
            if exact.is_file() {
                exact
            } else if let Some(found) = find_anim_file(stage, "frame_", frame) {
                found
            } else {
                continue;
            }
        };
        if std::fs::metadata(&src).is_ok_and(|m| m.is_file() && m.len() > 0) {
            let dst = frame_png_path(&dir, frame);
            let _ = move_file(&src, &dst);
        }
    }
}

/// Move a previously completed sequence PNG from the private scratch resume
/// directory into `stage`, returning `true` when present and non-empty.
pub fn take_resumed_frame(scratch: &Path, stage: &Path, frame: i32) -> bool {
    let src = frame_png_path(&resume_dir(scratch), frame);
    if !std::fs::metadata(&src).is_ok_and(|m| m.is_file() && m.len() > 0) {
        return false;
    }
    let dst = frame_png_path(stage, frame);
    move_file(&src, &dst).is_ok()
}

/// Remove the private Metal sequence resume directory from session scratch.
pub fn cleanup_resume(scratch: &Path) {
    let dir = resume_dir(scratch);
    if let Err(err) = std::fs::remove_dir_all(&dir)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        eprintln!("[baku] metal resume cleanup: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIVE_IMPACTING: &str = "04:44.862 cycles | ERROR Command buffer not completed. status = 5. \
        (PSO_GENERIC.integrator_queued_shadow_paths_array): Error Domain=MTLCommandBufferErrorDomain \
        Code=1 \"Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)\"";

    const LIVE_VICTIM: &str = "02:07.620 cycles | ERROR Command buffer not completed. status = 5. \
        (PSO_GENERIC.integrator_intersect_shadow): Error Domain=MTLCommandBufferErrorDomain \
        Code=1 \"Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)\"";

    #[test]
    fn detects_live_metal_watchdog_errors_and_excludes_permanent_failures() {
        assert!(is_metal_watchdog_text(LIVE_IMPACTING));
        assert!(is_metal_watchdog_text(LIVE_VICTIM));
        assert!(is_metal_watchdog_text(
            "Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=2 \"Timeout\""
        ));
        assert!(is_metal_watchdog_text(
            "NSUnderlyingError=0x7d3763f00 {Error Domain=IOGPUCommandQueueErrorDomain Code=14 \"(null)\"}"
        ));

        // Permanent / non-watchdog errors must NOT trigger Metal watchdog retry.
        assert!(!is_metal_watchdog_text(""));
        assert!(!is_metal_watchdog_text(
            "Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=8 \"Out of memory\""
        ));
        assert!(!is_metal_watchdog_text(
            "Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=3 \"Page Fault\""
        ));
        assert!(!is_metal_watchdog_text("Out of GPU memory"));
        assert!(!is_metal_watchdog_text(
            "Metal kernel shader_eval_volume_density was not compiled for this scene"
        ));
        assert!(!is_metal_watchdog_text("No active camera"));

        let err = CommandError::new(ErrorCode::BlenderError, LIVE_IMPACTING);
        assert!(is_metal_watchdog_error(&err));
        assert!(is_metal_watchdog_body(&err.to_body()));

        let cancelled = CommandError::new(ErrorCode::JobCancelled, LIVE_IMPACTING);
        assert!(!is_metal_watchdog_error(&cancelled));

        let tagged = tag_error(
            CommandError::new(ErrorCode::BlenderError, "Error preprocessing guiding passes."),
            &[LIVE_VICTIM.to_string()],
        );
        assert!(is_metal_watchdog_error(&tagged));
        assert!(is_metal_watchdog_body(&tagged.to_body()));
    }

    #[test]
    fn reactive_tile_cap_ladder_is_strictly_bounded() {
        // Fresh session (None): 512 -> 256 -> stop (max 2 retries).
        assert_eq!(retry_tile_cap(None, 0), Some(512));
        assert_eq!(retry_tile_cap(None, 1), Some(256));
        assert_eq!(retry_tile_cap(None, 2), None);
        assert_eq!(retry_tile_cap(None, 99), None);

        // Session already stepped down to 512: 256 -> stop (max 1 retry).
        assert_eq!(retry_tile_cap(Some(512), 0), Some(256));
        assert_eq!(retry_tile_cap(Some(512), 1), None);

        // Session already at floor 256: one fresh-worker retry at 256 -> stop.
        assert_eq!(retry_tile_cap(Some(256), 0), Some(256));
        assert_eq!(retry_tile_cap(Some(256), 1), None);
    }

    #[test]
    fn tile_cap_guard_restores_exact_rna_state_with_zero_scene_pollution() {
        blender_sys::shared_engine(|eng| {
            eng.file_reset(64, 64, 1, 24).unwrap();
            let state = || -> (bool, bool, bool, i32) {
                let _h = Handles::acquire().unwrap();
                let cycles = R::context()
                    .unwrap()
                    .ptr("scene")
                    .unwrap()
                    .ptr("cycles")
                    .unwrap();
                (
                    rna::is_property_set(cycles.0, KEY_AUTO_TILE).unwrap(),
                    cycles.boolean(KEY_AUTO_TILE).unwrap(),
                    rna::is_property_set(cycles.0, KEY_TILE_SIZE).unwrap(),
                    cycles.int(KEY_TILE_SIZE).unwrap(),
                )
            };

            // Case 1: unset defaults (auto_tile=true, tile_size=2048).
            let before_mirror = crate::mirror::RenderState::capture(eng);
            let before = state();
            assert_eq!(before, (false, true, false, 2048));
            {
                let _guard = TileCapGuard::apply_cap(512).unwrap().unwrap();
                let during = state();
                assert!(during.1);
                assert_eq!(during.3, 512);
            }
            assert_eq!(state(), before);
            assert_eq!(crate::mirror::RenderState::capture(eng), before_mirror);

            // Case 2: explicit user opt-out (auto_tile=false, tile_size=1024).
            {
                let _h = Handles::acquire().unwrap();
                let cycles = R::context()
                    .unwrap()
                    .ptr("scene")
                    .unwrap()
                    .ptr("cycles")
                    .unwrap();
                cycles.set_bool(KEY_AUTO_TILE, false).unwrap();
                cycles.set_int(KEY_TILE_SIZE, 1024).unwrap();
            }
            let explicit_before = state();
            assert_eq!(explicit_before, (true, false, true, 1024));
            {
                let _guard = TileCapGuard::apply_cap(512).unwrap().unwrap();
                let during = state();
                assert!(during.1);
                assert_eq!(during.3, 512);
            }
            assert_eq!(state(), explicit_before);

            // Case 3: user already set smaller tile_size (128) with auto_tile=true -> no-op.
            {
                let _h = Handles::acquire().unwrap();
                let cycles = R::context()
                    .unwrap()
                    .ptr("scene")
                    .unwrap()
                    .ptr("cycles")
                    .unwrap();
                cycles.set_bool(KEY_AUTO_TILE, true).unwrap();
                cycles.set_int(KEY_TILE_SIZE, 128).unwrap();
            }
            assert!(TileCapGuard::apply_cap(512).unwrap().is_none());
            assert_eq!(state(), (true, true, true, 128));
            eng.file_reset(64, 64, 1, 24).unwrap();
        });
    }

    #[test]
    fn collateral_innocent_victim_with_oom_or_page_fault_never_retries() {
        let oom_plus_victim = format!(
            "Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=8 \"Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)\"\n{LIVE_VICTIM}"
        );
        assert!(is_permanent_gpu_fault(&oom_plus_victim));
        assert!(!is_metal_watchdog_text(&oom_plus_victim));

        let err = annotate_from_log::<()>(
            Err(CommandError::new(
                ErrorCode::BlenderError,
                "Command buffer failed",
            )),
            oom_plus_victim.as_bytes(),
        )
        .unwrap_err();
        assert!(!is_metal_watchdog_error(&err));

        let pf_plus_victim = format!(
            "Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=3 \"Page Fault (00000003:kIOGPUCommandBufferCallbackErrorPageFault)\"\n{LIVE_VICTIM}"
        );
        assert!(is_permanent_gpu_fault(&pf_plus_victim));
        let pf_err = annotate_from_log::<()>(
            Err(CommandError::new(
                ErrorCode::BlenderError,
                "Command buffer failed",
            )),
            pf_plus_victim.as_bytes(),
        )
        .unwrap_err();
        assert!(!is_metal_watchdog_error(&pf_err));
    }

    #[test]
    fn resume_helpers_preserve_only_completed_frames_and_clean_up() {
        let scratch = tempfile::tempdir().unwrap();
        let stage1 = tempfile::tempdir().unwrap();
        let stage2 = tempfile::tempdir().unwrap();

        std::fs::write(frame_png_path(stage1.path(), 1), b"png-1").unwrap();
        std::fs::write(frame_png_path(stage1.path(), 2), b"png-2").unwrap();
        // Frame 3 was partial / failed (not in completed set).
        std::fs::write(frame_png_path(stage1.path(), 3), b"corrupt").unwrap();

        let completed: BTreeSet<i32> = [1, 2].into_iter().collect();
        save_completed_frames(scratch.path(), stage1.path(), &completed);

        assert!(take_resumed_frame(scratch.path(), stage2.path(), 1));
        assert!(take_resumed_frame(scratch.path(), stage2.path(), 2));
        assert!(!take_resumed_frame(scratch.path(), stage2.path(), 3));
        assert_eq!(
            std::fs::read(frame_png_path(stage2.path(), 1)).unwrap(),
            b"png-1"
        );
        assert_eq!(
            std::fs::read(frame_png_path(stage2.path(), 2)).unwrap(),
            b"png-2"
        );
        assert!(!frame_png_path(stage2.path(), 3).exists());

        cleanup_resume(scratch.path());
        assert!(!resume_dir(scratch.path()).exists());
    }
}