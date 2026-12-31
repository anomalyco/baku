//! Farm plan: the injected render-lane client and the normalized intent for farm units
//! (PLAN §6–§8).
//!
//! A daemon actor (or a renderer) installs a [`FarmClient`] on the thread that runs render
//! handlers. Nothing here touches Blender, the network or the filesystem: the handler decides
//! what is eligible, [`crate::render_export`] seals the scene and the client schedules the
//! units. A process that never installs a client, or whose `config.farm` is off, renders exactly
//! as before.
//!
//! Progress belongs to the client: it publishes the run's aggregate `JobScope::record_frame`
//! from verified commits. The local lane renders through the farm primitive, whose frame
//! callback keeps frame timing and cancellation but never publishes a 1-of-1 partial slice.

use crate::farm_abi::{Device, FarmClient, Outcome, Product, Recipe, RenderLane, RunSpec};
use ba_core::engine_abi::{CommandError, ErrorCode};
use std::cell::RefCell;
use std::rc::Rc;

pub type PublicationCallback =
    Box<dyn FnOnce(bool) -> Result<Option<serde_json::Value>, CommandError>>;

thread_local! {
    /// The farm client of the thread running render handlers.
    static CLIENT: RefCell<Option<Rc<dyn FarmClient>>> = const { RefCell::new(None) };
    /// Publication acknowledgement for the farm run that produced this invocation's frames.
    static PUBLICATION: RefCell<Option<PublicationCallback>> = const { RefCell::new(None) };
}

/// Arm the calling thread's publication acknowledgement. The render client installs this only
/// after the broker has delivered every verified unit; [`published`] consumes it after the
/// destination files are durably in place, while dropping it without publication fails closed.
pub fn install_publication(callback: PublicationCallback) -> Result<(), CommandError> {
    PUBLICATION.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_some() {
            return Err(CommandError::new(
                ErrorCode::InternalError,
                "A farm publication acknowledgement is already pending",
            ));
        }
        *slot = Some(callback);
        Ok(())
    })
}

/// Acknowledge that the invocation's stage has been published durably. A no-op when the run did
/// not use the farm. Errors mean the broker did not confirm completion.
pub fn published() -> Result<Option<serde_json::Value>, CommandError> {
    let callback = PUBLICATION.with(|slot| slot.borrow_mut().take());
    match callback {
        Some(callback) => callback(true),
        None => Ok(None),
    }
}

fn cancel_publication() {
    let callback = PUBLICATION.with(|slot| slot.borrow_mut().take());
    if let Some(callback) = callback {
        let _ = callback(false);
    }
}

/// Bound one public render invocation. If it returns without publishing (failure, cancellation or
/// an early exit), the pending acknowledgement is withdrawn and the broker fails closed.
#[must_use]
pub struct PublicationScope;

impl PublicationScope {
    pub fn new() -> Self {
        cancel_publication();
        Self
    }
}

impl Default for PublicationScope {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for PublicationScope {
    fn drop(&mut self) {
        cancel_publication();
    }
}

/// Install (or remove, with `None`) the farm client of the calling thread.
///
/// The daemon actor calls it for an eligible session; a renderer calls it on its own render
/// thread. The client is used only on this thread, where the Blender main thread renders, so it
/// need not be `Send`.
pub fn install(client: Option<Box<dyn FarmClient>>) {
    CLIENT.with(|slot| *slot.borrow_mut() = client.map(Rc::from));
}

fn client() -> Option<Rc<dyn FarmClient>> {
    CLIENT.with(|slot| slot.borrow().clone())
}

/// Run `f` with this thread's client, if one is installed.
pub fn with_client<R>(f: impl FnOnce(&dyn FarmClient) -> R) -> Option<R> {
    client().map(|client| f(&*client))
}

/// Whether `session` may use the farm right now: a client is installed and reports the session
/// eligible. Cheap: it never starts a broker or exports a scene.
pub fn available(session: &str) -> bool {
    with_client(|client| client.available(session)).unwrap_or(false)
}

/// Whether the active invocation skips local Home frame rendering (`--cloud-only`).
pub fn skip_home() -> bool {
    with_client(|client| client.skip_home()).unwrap_or(false)
}

/// The activation bit is the first check, before even accessing the
/// thread-local client, cloning the session name or preparing a scene.
#[inline]
pub fn active(config: &ba_core::engine_abi::BaConfig, session: &str) -> bool {
    config.farm && available(session)
}

/// Record that a unit of `session` stayed on the ordinary local path for `reason` (a closed,
/// filename-free reason code the client owns).
pub fn local_only(session: &str, reason: &'static str) {
    with_client(|client| client.local_only(session, reason));
}

/// Start `spec` for the sealed `scene`, letting the client lease this thread's lane.
pub fn run(
    spec: &RunSpec,
    scene: &[u8],
    lane: &mut dyn RenderLane,
) -> Result<Outcome, CommandError> {
    run_as_waiter(spec, scene, lane, None)
}

/// Like [`run`], carrying an optional pinned-worker FIFO `waiter` ticket.
pub fn run_as_waiter(
    spec: &RunSpec,
    scene: &[u8],
    lane: &mut dyn RenderLane,
    waiter: Option<[u8; 16]>,
) -> Result<Outcome, CommandError> {
    let Some(client) = client() else {
        return Err(CommandError::new(
            ErrorCode::InternalError,
            "The farm client is not installed on this thread",
        )
        .with_hint("Render locally, or start the daemon with the farm role enabled."));
    };
    let start = std::time::Instant::now();
    let outcome = client.run_as_waiter(spec, scene, lane, waiter)?;
    if !matches!(outcome, Outcome::Local(_)) {
        // Remote-only work never enters the local render device path.
        crate::phases::start_at(start);
    }
    Ok(outcome)
}

/// Execute a packed `BRRB0001` Blood program bundle on a remote farm worker
/// and return its pinned in-DC CAS manifest without downloading the bake.
pub fn run_remote_program(
    session: &str,
    worker: Option<&str>,
    spec: &crate::farm_abi::remote_run::RemoteRunSpec,
    bundle_path: &std::path::Path,
) -> Result<crate::farm_abi::remote_run::RemoteRunResult, CommandError> {
    let Some(client) = client() else {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "The farm client is not installed on this thread",
        )
        .with_hint("Run the daemon with the farm role enabled to execute remote Blood programs."));
    };
    client.run_remote_program(session, worker, spec, bundle_path)
}

/// Dispatch a render run against an already-pinned remote CAS manifest.
pub fn run_pinned(
    spec: &RunSpec,
    pin: &crate::farm_abi::remote_run::RemoteScenePin,
    lane: &mut dyn RenderLane,
    waiter: Option<[u8; 16]>,
) -> Result<Outcome, CommandError> {
    let Some(client) = client() else {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "The farm client is not installed on this thread",
        )
        .with_hint("Run the daemon with the farm role enabled to render a pinned remote scene."));
    };
    let start = std::time::Instant::now();
    let outcome = client.run_pinned(spec, pin, lane, waiter)?;
    if !matches!(outcome, Outcome::Local(_)) {
        // Remote-only work never enters the local render device path.
        crate::phases::start_at(start);
    }
    Ok(outcome)
}

/// Explicitly stream a pinned remote scene back to Home (`--pull-scene`).
pub fn pull_remote_scene(
    session: &str,
    pin: &crate::farm_abi::remote_run::RemoteScenePin,
    dest_path: &std::path::Path,
) -> Result<(u64, [u8; 32]), CommandError> {
    let Some(client) = client() else {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "The farm client is not installed on this thread",
        )
        .with_hint("Run the daemon with the farm role enabled to pull a pinned remote scene."));
    };
    client.pull_remote_scene(session, pin, dest_path)
}

/// The normalized recipe for effective render settings, or `None` when they cannot be described
/// (a size, percentage or sample count Blender would not render); the caller then renders locally.
pub fn recipe(
    product: Product,
    device: Device,
    width: i32,
    height: i32,
    percentage: i32,
    samples: i32,
) -> Option<Recipe> {
    let recipe = Recipe {
        product,
        device,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        percentage: u32::try_from(percentage).ok()?,
        samples: u32::try_from(samples).ok()?,
    };
    recipe.dimensions()?;
    Some(recipe)
}

/// Check that `png` decodes and has exactly the pixels `dims` names: a unit is staged only after.
pub fn checked_png(png: &[u8], [width, height]: [u32; 2]) -> Result<(), String> {
    let (w, h, _) = ba_imaging::decode_rgba8(png)?;
    if (w, h) != (width, height) {
        return Err(format!(
            "the farm returned a {w}x{h} image, expected {width}x{height}"
        ));
    }
    Ok(())
}

/// Check that `exr` strictly validates, fully decodes, and matches `dims`.
pub fn checked_exr(exr: &[u8], dims: [u32; 2], multilayer: bool) -> Result<(), String> {
    let info = ba_imaging::verify_exr(exr, Some(dims), |_| {})?;
    if multilayer && !info.has_named_layers {
        return Err("the farm returned an unnamed single-layer EXR for OPEN_EXR_MULTILAYER".into());
    }
    Ok(())
}

/// Actionable warning for a farm-eligible render that the farm declined or could not take.
pub fn local_warning(reason: &str) -> String {
    format!(
        "Rendered locally: the farm did not take this run ({reason}). These frames are the \
         ordinary local render; `ba status` shows the farm's workers and why they yielded."
    )
}

/// Actionable warning for a render class the farm deliberately leaves local.
pub fn skip_warning(reason: &str) -> String {
    let why = match reason {
        "preview" => {
            "preview presets stay local; pass preset scene to distribute the full-quality tiles"
        }
        "warmup" => "a warm-up render stays local; drop warmup to distribute the tiles",
        "cameras" => {
            "a per-camera sheet stays local, because each cell renders through its own camera"
        }
        "not_cycles" => {
            "only Cycles renders are distributed; render with engine CYCLES for the farm"
        }
        "png_settings" => "farm sequences require 8- or 16-bit RGB or RGBA PNG output",
        "multiview" => "multiview renders stay local; render one view at a time",
        "border" => "a partial border stays local; use the full frame to distribute the render",
        "single_frame" => "a one-frame sequence is one unit, so it renders here",
        "small" => "small renders stay local, where transferring them costs more than the render",
        "settings" => "the effective render settings cannot be described as a farm recipe",
        "unknown_device" => "the Cycles compute backend could not be identified",
        _ => return local_warning(reason),
    };
    format!("Rendered locally: {why}. `ba status` shows the farm's workers and why they yielded.")
}

/// Actionable warning for a scene that cannot be sealed exactly for a worker.
pub fn export_warning(reason: &str) -> String {
    export_warning_detail(reason, None)
}

/// Like [`export_warning`], optionally including a local-only diagnostic detail
/// (such as the offending host path refused by the sensitive-path denylist).
pub fn export_warning_detail(reason: &str, detail: Option<&str>) -> String {
    let next = match reason {
        "asset_outside_root" => {
            "Sensitive credential, Baku state, or system paths cannot be shared with farm workers."
        }
        "library_override" => {
            "Linked library overrides require a bundled export; check the linked .blend paths."
        }
        "missing_data" => "Restore missing libraries and assets, then reopen the shot.",
        "simulation" | "cache" => {
            "Convert simulations to self-contained geometry or render locally."
        }
        "dirty_image" => "Save and pack edited images.",
        "scene_action" => "Scene-level animation is not portable; render locally.",
        "fluid_staging_limit" => {
            "A fluid file or frame exceeds worker scratch capacity. Reduce the sample size or simultaneous volume tracks."
        }
        "too_large" => "The exact copy exceeds the 64 GiB wire envelope.",
        "exact_save_failed" | "export_open_failed" | "export_map_failed" => {
            "Check the session scratch directory and free space."
        }
        _ => "Check scene.validate and the farm eligibility rules.",
    };
    match detail {
        Some(detail) if !detail.is_empty() => {
            format!("Rendered locally: scene export refused ({reason}: {detail}). {next}")
        }
        _ => format!("Rendered locally: scene export refused ({reason}). {next}"),
    }
}

#[cfg(test)]
mod publication_tests {
    use super::*;

    #[test]
    fn publication_ack_is_consumed_before_scope_drop() {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let seen = calls.clone();
        {
            let _scope = PublicationScope::new();
            install_publication(Box::new(move |ok| {
                seen.borrow_mut().push(ok);
                Ok(None)
            }))
            .unwrap();
            published().unwrap();
            published().unwrap();
        }
        assert_eq!(*calls.borrow(), vec![true]);
    }

    #[test]
    fn dropping_scope_without_publish_fails_closed() {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let seen = calls.clone();
        {
            let _scope = PublicationScope::new();
            install_publication(Box::new(move |ok| {
                seen.borrow_mut().push(ok);
                Ok(None)
            }))
            .unwrap();
        }
        assert_eq!(*calls.borrow(), vec![false]);
        published().unwrap();
    }
}
