//! Restricted render-child bootstrap for a single sealed scene.
//!
//! Each child verifies the OS boundary, reads a typed task from the
//! inherited pipe, opens the fixed sealed scene, and
//! calls the farm render primitive directly. It never dispatches a Baku
//! command, builds a request, reads a path/settings/parameter from the wire, or
//! starts another process. The parent owns admission, transfer and cancellation.
//!
//! Every unit writes the same fixed output basename in a private job
//! directory. Only Metal retains its factory probe process across units and
//! launcher-replaced sealed scenes. Any failed proof, malformed task,
//! unsupported scene, wrong backend or oversized frame is an error; the
//! parent discards the scratch.

use anyhow::{Context, Result, anyhow, bail};
use ba_commands::NativeEngine;
use ba_commands::handlers::render::{
    FarmFrameFormat, activate_cycles_device, cycles_kernels_state, enabled_cycles_devices,
    farm_unit_format, metal_watchdog, render_farm_unit, retry_cold_metal,
};
use ba_commands::render_export::fluids::Bundle;
use ba_commands::shots::MAX_FRAME;
use ba_core::dom::ResetSpec;
use ba_farm::wire::Reason;
use ba_protocol::farm::{Device, Recipe, Unit};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// The only task shape the child accepts. Unknown fields are refused so a
/// newer parent cannot smuggle a second command, extra paths or settings in.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Task {
    pub recipe: Recipe,
    pub unit: Unit,
    /// Only the local launcher constructs the fixed factory-scene probe.
    #[serde(default)]
    pub probe: bool,
    /// The trusted launcher replaced the private sealed input in place. A
    /// retained Metal child must drop its previous scene and reopen the new
    /// bytes before rendering. Never accepted on other lanes.
    #[serde(default)]
    pub reload: bool,
    /// Monotonic generation of the optional per-lease `sim_slice.basim` sidecar
    /// placed beside `scene.blend` by the trusted launcher. When non-zero, the
    /// child mmaps/re-mmaps `sim_slice.basim` on generation change and binds
    /// per-frame sim payloads from it (with shared static chunks resolved from
    /// the base `scene.blend`) without ever reopening the base `.blend`.
    #[serde(default)]
    pub slice_gen: u64,
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[serde(default)]
    pub retain: bool,
    /// Reactive Cycles tile-size cap set by the local Metal pool only after an
    /// actual `ImpactingInteractivity` / `InnocentVictim` watchdog reset.
    #[cfg(target_os = "macos")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_cap: Option<i32>,
}

impl Task {
    // Both the factory probe and retained units must finish the one Metal
    // retry before the parent sees a failure and retires this lane.
    fn render<T>(
        &self,
        run: impl FnMut() -> Result<T, ba_protocol::CommandError>,
    ) -> Result<T, ba_protocol::CommandError> {
        #[cfg(target_os = "macos")]
        let cap = self.tile_cap;
        #[cfg(not(target_os = "macos"))]
        let cap = None;
        metal_watchdog::with_tile_cap(cap, || {
            retry_cold_metal(self.recipe.device == Device::Metal, run)
        })
    }

    pub fn probe(device: Device) -> Self {
        Self {
            recipe: Recipe {
                product: ba_protocol::farm::Product::Sequence,
                device,
                width: 64,
                height: 64,
                percentage: 100,
                samples: 1,
            },
            unit: Unit {
                ordinal: 0,
                frame: 1,
                recipe_index: 0,
            },
            probe: true,
            reload: false,
            slice_gen: 0,
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            retain: cfg!(target_os = "macos") && device == Device::Metal,
            #[cfg(target_os = "macos")]
            tile_cap: None,
        }
    }
}


/// A run cannot hold more units than Blender's frame range has positions.
const MAX_ORDINAL: u32 = (MAX_FRAME as u32) * 2;
/// A recipe table index is bounded to a small u16-sized table in v1.
const MAX_RECIPE_INDEX: u32 = 0;

/// Private process status, never supplied by a peer. A failed containment
/// proof, slot denial, timeout or lost pipe must not select a different GPU.
pub(super) const BACKEND_UNAVAILABLE: i32 = 78;

/// Private process status for a transient macOS Metal interactivity watchdog
/// reset (`ImpactingInteractivity` / `InnocentVictim`). Never exposed on the
/// network wire; handled only by the local Metal child pool.
pub(super) const METAL_WATCHDOG: i32 = 77;

#[derive(Debug)]
pub(super) struct MetalWatchdog;

impl std::fmt::Display for MetalWatchdog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("macOS Metal command buffer reset (ImpactingInteractivity / InnocentVictim)")
    }
}

#[derive(Debug)]
pub(super) struct BackendUnavailable;

impl std::fmt::Display for BackendUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("factory probe could not initialize the requested GPU")
    }
}

// Maps a render failure to its structured exit status while the full error
// chain and backtrace are emitted verbatim on stderr.
#[derive(Debug)]
pub(super) struct Failure(pub Reason);

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            self.0
                .render_failure()
                .map_or("render failed", |(_, detail)| detail),
        )
    }
}

pub(super) fn exit_error(code: Option<i32>, probe: bool) -> anyhow::Error {
    if probe && code == Some(BACKEND_UNAVAILABLE) {
        return anyhow!(BackendUnavailable);
    }
    let reason = match code {
        None | Some(..=-1) => Reason::RenderCrash,
        // bubblewrap reaps the namespace child and exits with 128 + signal.
        #[cfg(target_os = "linux")]
        Some(129..=192) => Reason::RenderCrash,
        Some(code) => u8::try_from(code)
            .ok()
            .and_then(Reason::from_code)
            .filter(|r| r.render_failure().is_some())
            .unwrap_or(Reason::Failed),
    };
    anyhow!(Failure(reason))
}

/// One renderer call at a time owns the launcher. This slot is cleared at
/// admission and consumed exactly once when reporting the failure to Home.
#[derive(Clone, Default)]
pub(super) struct Diagnostic(Arc<Mutex<Option<ba_farm::wire::RenderChildDiagnostic>>>);

impl Diagnostic {
    pub(super) fn take(&self) -> Option<ba_farm::wire::RenderChildDiagnostic> {
        self.0.lock().unwrap().take()
    }
    pub(super) fn record(&self, code: Option<i32>, signal: Option<i32>, tail: &[u8]) {
        let d = ba_farm::wire::RenderChildDiagnostic::new(code, signal, tail);
        eprintln!("ba-daemon: {d}");
        *self.0.lock().unwrap() = Some(d);
    }
    #[cfg(unix)]
    pub(super) async fn exited(
        &self,
        status: std::process::ExitStatus,
        pipe: Option<StderrCapture>,
        wrapped: bool,
        probe: bool,
    ) -> anyhow::Error {
        use std::os::unix::process::ExitStatusExt;
        let tail = match pipe {
            Some(p) => p.finish().await,
            None => Vec::new(),
        };
        // Only bubblewrap encodes namespace-child signals as 128 + signal.
        let signal = status.signal().or_else(|| {
            status
                .code()
                .filter(|c| wrapped && (129..=192).contains(c))
                .map(|c| c - 128)
        });
        self.record(status.code(), signal, &tail);
        exit_error(status.code(), probe)
    }
}

/// Continuously drains a child stderr pipe so the child can never block on a
/// full pipe, retaining the complete stderr output and stack trace.
#[cfg(any(unix, test))]
pub(super) struct StderrCapture {
    buf: Arc<Mutex<Vec<u8>>>,
    task: tokio::task::JoinHandle<()>,
}

#[cfg(any(unix, test))]
impl StderrCapture {
    pub(super) fn spawn<R>(mut reader: R) -> Self
    where
        R: tokio::io::AsyncRead + Unpin + Send + 'static,
    {
        use tokio::io::AsyncReadExt;
        let buf = Arc::new(Mutex::new(Vec::new()));
        let retained = buf.clone();
        let task = tokio::spawn(async move {
            let mut chunk = [0u8; 8192];
            loop {
                match reader.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut buf = retained.lock().unwrap_or_else(|e| e.into_inner());
                        buf.extend_from_slice(&chunk[..n]);
                    }
                }
            }
        });
        Self { buf, task }
    }

    pub(super) async fn finish(mut self) -> Vec<u8> {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut self.task).await;
        self.task.abort();
        self.buf.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[cfg(any(unix, test))]
impl Drop for StderrCapture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn render_failure(task: &Task, error: ba_protocol::CommandError, kernels: &str) -> anyhow::Error {
    let message = error.message.to_ascii_lowercase();
    let kernel = kernels == "failed"
        || message.contains("kernel")
            && ["gpu", "cuda", "optix", "hip", "metal", "oneapi", "cycles"]
                .iter()
                .any(|backend| message.contains(backend));
    let failed = task.probe
        && task.recipe.device != Device::Cpu
        && error.code == ba_protocol::ErrorCode::BlenderError
        && kernel;
    let reason = if kernel {
        Reason::Kernels
    } else if error.code == ba_protocol::ErrorCode::InvalidState {
        Reason::RenderState
    } else {
        Reason::CyclesRender
    };
    let watchdog = !task.probe
        && task.recipe.device == Device::Metal
        && metal_watchdog::is_metal_watchdog_error(&error);
    let error = anyhow!("farm render failed: {error}");
    if failed {
        error.context(BackendUnavailable)
    } else if watchdog {
        error.context(Failure(reason)).context(MetalWatchdog)
    } else {
        error.context(Failure(reason))
    }
}

#[test]
fn render_child_statuses_preserve_failures_and_reject_policy_codes() {
    for code in 0..=u8::MAX {
        let error = exit_error(Some(i32::from(code)), false)
            .downcast::<Failure>()
            .unwrap();
        let expected = match code {
            80..=94 => Reason::from_code(code).unwrap(),
            #[cfg(target_os = "linux")]
            129..=192 => Reason::RenderCrash,
            _ => Reason::Failed,
        };
        assert_eq!(error.0, expected, "exit {code}");
    }
    for status in [None, Some(-1)] {
        assert_eq!(
            exit_error(status, false).downcast::<Failure>().unwrap().0,
            Reason::RenderCrash
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn exit_diagnostic_reports_redacted_signals_and_allowlisted_codes() {
    use std::os::unix::process::ExitStatusExt;
    let diag = Diagnostic::default();
    let status = std::process::ExitStatus::from_raw(libc::SIGKILL);
    let _ = diag.exited(status, None, false, false).await;
    let actual = diag.take().unwrap();
    assert_eq!(actual.signal(), Some(libc::SIGKILL as u8));
    assert!(diag.take().is_none());
    let status = std::process::ExitStatus::from_raw(137 << 8);
    let _ = diag.exited(status, None, false, false).await;
    assert_eq!(diag.take().unwrap().exit_code(), Some(137));
    let _ = diag.exited(status, None, true, false).await;
    assert_eq!(diag.take().unwrap().signal(), Some(9));
}

#[tokio::test]
async fn stderr_capture_drains_and_retains_full_output() {
    use tokio::io::AsyncWriteExt;
    let (mut writer, reader) = tokio::io::duplex(16 * 1024);
    let capture = StderrCapture::spawn(reader);
    let payload = format!(
        "first: /in/scene.blend failed\n{}\nStack backtrace:\n   0: ba_daemon::farm::child::serve\nlast\n",
        "x".repeat(64 * 1024)
    );
    writer.write_all(payload.as_bytes()).await.unwrap();
    drop(writer);
    let raw = capture.finish().await;
    assert_eq!(raw, payload.as_bytes());

    let diag = Diagnostic::default();
    diag.record(Some(89), None, &raw);
    let recorded = diag.take().unwrap();
    assert_eq!(recorded.stderr(), payload.trim_end_matches('\n'));
    assert!(recorded.detail().contains("/in/scene.blend failed"));
    assert!(recorded.detail().contains("ba_daemon::farm::child::serve"));
}

#[test]
fn scene_failure_exports_only_the_allowlisted_code() {
    let mut task = Task::probe(Device::Optix);
    task.probe = false;
    let raw = ba_protocol::CommandError::new(
        ba_protocol::ErrorCode::BlenderError,
        "OptiX kernel failed: sensitive scene and operator text",
    );
    let failure = render_failure(&task, raw, "failed")
        .downcast::<Failure>()
        .unwrap();
    let decoded = exit_error(Some(failure.0.code().into()), false)
        .downcast::<Failure>()
        .unwrap();
    assert_eq!(decoded.0, Reason::Kernels);
    assert_eq!(
        decoded.to_string(),
        "Cycles kernels failed or are not ready"
    );
    // A unit cannot manufacture a warmup refusal or policy outcome.
    for code in [
        BACKEND_UNAVAILABLE,
        Reason::LocalPriority.code().into(),
        341,
    ] {
        assert_eq!(
            exit_error(Some(code), false)
                .downcast::<Failure>()
                .unwrap()
                .0,
            Reason::Failed
        );
    }
}

#[test]
fn cold_metal_kernel_retries_before_probe_or_unit_failure() {
    use ba_protocol::{CommandError, ErrorCode};
    for device in [Device::Metal, Device::Optix, Device::Cpu] {
        for probe in [true, false] {
            let mut task = Task::probe(device);
            task.probe = probe;
            let mut attempts = 0;
            let result = task.render(|| {
                attempts += 1;
                if attempts == 1 {
                    Err(CommandError::new(
                        ErrorCode::BlenderError,
                        "Metal kernel shader_eval_volume_density was not compiled for this scene",
                    ))
                } else {
                    Ok(())
                }
            });
            assert_eq!(result.is_ok(), device == Device::Metal);
            assert_eq!(attempts, if device == Device::Metal { 2 } else { 1 });
        }
    }
}

#[test]
fn only_gpu_factory_kernel_errors_advance_candidates() {
    use ba_protocol::{CommandError, ErrorCode};
    let kernel = || {
        CommandError::new(
            ErrorCode::BlenderError,
            "Cycles GPU kernel compilation failed",
        )
    };
    let mut task = Task::probe(Device::Optix);
    assert!(render_failure(&task, kernel(), "ready").is::<BackendUnavailable>());
    assert!(
        !render_failure(
            &task,
            CommandError::new(ErrorCode::BlenderError, "write failed"),
            "ready"
        )
        .is::<BackendUnavailable>()
    );
    task.probe = false;
    assert!(!render_failure(&task, kernel(), "failed").is::<BackendUnavailable>());
    assert!(
        !render_failure(&Task::probe(Device::Cpu), kernel(), "failed").is::<BackendUnavailable>()
    );
}

#[test]
fn metal_watchdog_errors_mark_only_non_probe_metal_units() {
    use ba_protocol::{CommandError, ErrorCode};
    let impacting = CommandError::new(
        ErrorCode::BlenderError,
        r#"Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=1 "Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)""#,
    );
    let victim = CommandError::new(
        ErrorCode::BlenderError,
        r#"Command buffer not completed. status = 5. Error Domain=MTLCommandBufferErrorDomain Code=1 "Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)""#,
    );
    let mut metal_unit = Task::probe(Device::Metal);
    metal_unit.probe = false;
    assert!(render_failure(&metal_unit, impacting.clone(), "ready").is::<MetalWatchdog>());
    assert!(render_failure(&metal_unit, victim, "ready").is::<MetalWatchdog>());

    // Probes, non-Metal backends and OOM errors must NOT classify as MetalWatchdog.
    assert!(
        !render_failure(&Task::probe(Device::Metal), impacting.clone(), "ready")
            .is::<MetalWatchdog>()
    );
    let mut optix_unit = Task::probe(Device::Optix);
    optix_unit.probe = false;
    assert!(!render_failure(&optix_unit, impacting, "ready").is::<MetalWatchdog>());
    let oom = CommandError::new(
        ErrorCode::BlenderError,
        r#"Error Domain=MTLCommandBufferErrorDomain Code=8 "Out of memory""#,
    );
    assert!(!render_failure(&metal_unit, oom, "ready").is::<MetalWatchdog>());
}

#[test]
fn validate_frame_enforces_png_and_exr_contracts() {
    use ba_imaging::{
        ExrChannels, ExrCodec, ExrDepth, ExrOptions, ExrPass, ExrWindow, PngChannels,
        encode_exr_multilayer, encode_exr_single, encode_png_rgba8,
    };
    let dims = [4u32, 2u32];
    let rgba = vec![128u8; (dims[0] * dims[1] * 4) as usize];
    let png = encode_png_rgba8(dims[0], dims[1], &rgba, PngChannels::Rgba).unwrap();
    let pixels = vec![[0.5f32, 0.25, 0.75, 1.0]; (dims[0] * dims[1]) as usize];
    let single = encode_exr_single(
        &pixels,
        ExrOptions {
            depth: ExrDepth::Half,
            channels: ExrChannels::Rgba,
            codec: ExrCodec::Zip,
            window: ExrWindow::full(dims[0], dims[1]),
        },
    )
    .unwrap();
    let n = (dims[0] * dims[1]) as usize;
    let one_named = encode_exr_multilayer(
        &[ExrPass {
            name: "ViewLayer.Combined",
            channels: vec![
                ("R", vec![0.25; n]),
                ("G", vec![0.5; n]),
                ("B", vec![0.75; n]),
            ],
        }],
        ExrDepth::Half,
        ExrCodec::Zip,
        ExrWindow::full(dims[0], dims[1]),
    )
    .unwrap();
    let two_layers = encode_exr_multilayer(
        &[
            ExrPass {
                name: "ViewLayer.Combined",
                channels: vec![("R", vec![0.25; n])],
            },
            ExrPass {
                name: "ViewLayer.Depth",
                channels: vec![("Z", vec![1.0; n])],
            },
        ],
        ExrDepth::Half,
        ExrCodec::Zip,
        ExrWindow::full(dims[0], dims[1]),
    )
    .unwrap();

    for format in [
        FarmFrameFormat::Png,
        FarmFrameFormat::OpenExr,
        FarmFrameFormat::OpenExrMultilayer,
    ] {
        assert!(validate_frame(&[], dims, format).is_err());
    }

    assert!(validate_frame(&png, dims, FarmFrameFormat::Png).is_ok());
    assert!(validate_frame(&png, [dims[0] + 1, dims[1]], FarmFrameFormat::Png).is_err());
    assert!(validate_frame(&png, dims, FarmFrameFormat::OpenExr).is_err());
    assert!(validate_frame(&png, dims, FarmFrameFormat::OpenExrMultilayer).is_err());
    let mut bad_chunk = png.clone();
    bad_chunk[8..12].copy_from_slice(&14u32.to_be_bytes());
    assert!(validate_frame(&bad_chunk, dims, FarmFrameFormat::Png).is_err());
    let mut bad_ihdr = png.clone();
    bad_ihdr[12..16].copy_from_slice(b"XXXX");
    assert!(validate_frame(&bad_ihdr, dims, FarmFrameFormat::Png).is_err());
    let mut wrong_dims = png;
    wrong_dims[16..20].copy_from_slice(&(dims[0] + 1).to_be_bytes());
    assert!(validate_frame(&wrong_dims, dims, FarmFrameFormat::Png).is_err());

    assert!(validate_frame(&single, dims, FarmFrameFormat::OpenExr).is_ok());
    assert!(validate_frame(&single, dims, FarmFrameFormat::Png).is_err());
    assert!(validate_frame(&single, dims, FarmFrameFormat::OpenExrMultilayer).is_err());
    assert!(validate_frame(&one_named, dims, FarmFrameFormat::OpenExrMultilayer).is_ok());
    assert!(validate_frame(&two_layers, dims, FarmFrameFormat::OpenExrMultilayer).is_ok());

    let mut bad_magic = single.clone();
    bad_magic[0] ^= 0xff;
    assert!(validate_frame(&bad_magic, dims, FarmFrameFormat::OpenExr).is_err());
    let mut bad_version = single.clone();
    bad_version[4] = 3;
    assert!(validate_frame(&bad_version, dims, FarmFrameFormat::OpenExr).is_err());
    assert!(validate_frame(&single[..16], dims, FarmFrameFormat::OpenExr).is_err());

    let cropped = encode_exr_single(
        &vec![[0.5f32; 4]; ((dims[0] - 1) * dims[1]) as usize],
        ExrOptions {
            depth: ExrDepth::Half,
            channels: ExrChannels::Rgba,
            codec: ExrCodec::Zip,
            window: ExrWindow {
                display_size: dims,
                data_origin: [0, 0],
                data_size: [dims[0] - 1, dims[1]],
            },
        },
    )
    .unwrap();
    assert!(validate_frame(&cropped, dims, FarmFrameFormat::OpenExr).is_err());

    let mismatched_display = encode_exr_single(
        &pixels,
        ExrOptions {
            depth: ExrDepth::Half,
            channels: ExrChannels::Rgba,
            codec: ExrCodec::Zip,
            window: ExrWindow {
                display_size: [dims[0] + 1, dims[1]],
                data_origin: [0, 0],
                data_size: dims,
            },
        },
    )
    .unwrap();
    assert!(validate_frame(&mismatched_display, dims, FarmFrameFormat::OpenExr).is_err());
}

/// Read the initial task and render it. A retained Metal probe can then
/// acknowledge more units of its one sealed offer.
pub(super) fn serve() -> Result<()> {
    // Containment is proved before Blender, its plugins, drivers or any file
    // from the bundle can run. The child never relaxes this if a proof fails.
    let prepared = platform::prepare_outputs()?;

    let mut stdin = std::io::stdin().lock();
    let task: Task = ba_protocol::read_frame(&mut stdin)
        .context("render child could not read its task frame")?
        .ok_or_else(|| anyhow!("render child received no task"))?;
    let dimensions = validate_task(&task)?;
    drop(stdin);
    #[cfg(target_os = "macos")]
    let control = metal::start()?;
    #[cfg(target_os = "linux")]
    let linux_control = if task.retain {
        anyhow::ensure!(!task.probe, "probes cannot be retained on linux");
        Some(linux_warm::start()?)
    } else {
        platform::silence_stdout()?;
        None
    };
    let input = if task.probe {
        let reference = Task::probe(task.recipe.device);
        if task.recipe != reference.recipe || task.unit != reference.unit {
            bail!("invalid reference probe");
        }
        None
    } else {
        Some(input_bundle(prepared.input()).context(Failure(Reason::SceneInput))?)
    };

    let gpu = !matches!(task.recipe.device, Device::Cpu);
    let backend = |error: anyhow::Error| {
        if task.probe && gpu {
            error.context(BackendUnavailable)
        } else {
            error
        }
    };
    ba_ffi::install_actors();
    let mut engine = NativeEngine::init_default(gpu)
        .context(Failure(Reason::DeviceInit))
        .map_err(backend)?;

    // The native engine never executes embedded scripts.
    if let Some(bundle) = &input {
        open_scene(&mut engine, bundle, prepared.input())?;
    } else {
        // The bundled factory document has a camera, cube and light. No peer
        // data is opened on this branch and both RNA keys are fixed.
        engine.reset(ResetSpec {
            width: 64,
            height: 64,
            samples: 1,
            fps: 24,
            factory: true,
        })?;
        engine.rna_set_str("scene.render.engine", "CYCLES")?;
        engine.rna_set_str("scene.cycles.device", if gpu { "GPU" } else { "CPU" })?;
    }
    ensure_backend(&mut engine, task.recipe)
        .context(Failure(Reason::DeviceActivation))
        .map_err(backend)?;

    let first_slice = if !task.probe && task.slice_gen != 0 {
        Some(
            input_bundle(&sim_slice_path(prepared.input()))
                .context(Failure(Reason::SceneInput))?,
        )
    } else {
        None
    };

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    let started = super::timestamp_us();
    let bound = match (first_slice.as_ref(), input.as_ref()) {
        (Some(slice), base) => Some(
            slice
                .bind_with_shared(&mut engine, task.unit.frame, prepared.scratch(), base)
                .context(Failure(Reason::FrameAssets))?,
        ),
        (None, Some(bundle)) => Some(
            bundle
                .bind(&mut engine, task.unit.frame, prepared.scratch())
                .context(Failure(Reason::FrameAssets))?,
        ),
        (None, None) => None,
    };
    if input.is_some() {
        ba_ffi::actor::verify_bound_evaluators(&engine).context(Failure(Reason::FrameAssets))?;
    }
    let expected_format = farm_unit_format(&engine, task.recipe.product);
    let frame = task
        .render(|| render_farm_unit(&mut engine, task.recipe, task.unit, prepared.scratch()))
        .map_err(|e| render_failure(&task, e, cycles_kernels_state()))?;
    if let Some(bound) = bound {
        bound
            .finish(&mut engine)
            .context(Failure(Reason::FrameAssets))?;
    }
    if gpu && !matches!(cycles_kernels_state(), "none" | "ready") {
        return Err(backend(anyhow!(Failure(Reason::Kernels))));
    }
    validate_frame(&frame, dimensions, expected_format).context(Failure(Reason::FrameOutput))?;
    prepared
        .write_frame(&frame)
        .context(Failure(Reason::FrameOutput))?;
    #[cfg(target_os = "macos")]
    if task.retain {
        return control.finish(&mut engine, &prepared, &task, started);
    }
    #[cfg(target_os = "linux")]
    if let Some(control) = linux_control {
        let bundle = input.as_ref().context("missing sealed scene")?;
        return control.finish(&mut engine, &prepared, bundle, first_slice, &task, started);
    }
    Ok(())
}

/// Strictly single-offer warm loop for a contained Linux render child (both
/// `bwrap` and direct unprivileged container). Never reopens a different scene,
/// never changes recipes, and exits immediately on stdin EOF (`_exit(125)`).
#[cfg(target_os = "linux")]
mod linux_warm {
    use super::*;
    use anyhow::ensure;
    use std::{
        fs::{self, File},
        os::fd::{AsRawFd, FromRawFd},
        sync::mpsc::{self, Receiver},
    };

    pub(super) struct Control {
        replies: File,
        tasks: Receiver<Task>,
    }

    pub(super) fn start() -> Result<Control> {
        let sink = fs::OpenOptions::new().write(true).open("/dev/null")?;
        // SAFETY: stdout is the inherited reply pipe; duplicate it privately
        // before redirecting Blender diagnostics to /dev/null.
        let replies = unsafe {
            let fd = libc::dup(libc::STDOUT_FILENO);
            ensure!(fd >= 0, "missing reply pipe");
            let file = File::from_raw_fd(fd);
            ensure!(
                libc::dup2(sink.as_raw_fd(), libc::STDOUT_FILENO) >= 0,
                "cannot redirect renderer"
            );
            file
        };
        let (tx, tasks) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("farm-parent".into())
            .spawn(move || {
                let mut reader = std::io::stdin().lock();
                while let Ok(Some(task)) =
                    ba_protocol::read_frame(&mut reader)
                {
                    if tx.try_send(task).is_err() {
                        break;
                    }
                }
                // SAFETY: EOF fences this disposable lane even inside Blender.
                unsafe { libc::_exit(125) }
            })?;
        Ok(Control { replies, tasks })
    }

    impl Control {
        pub(super) fn finish(
            mut self,
            engine: &mut NativeEngine,
            prepared: &platform::Prepared,
            bundle: &Bundle,
            mut slice_bundle: Option<Bundle>,
            first: &Task,
            started: u64,
        ) -> Result<()> {
            ensure!(!first.probe && first.retain, "invalid retained linux task");
            self.reply(first.unit, started)?;
            let gpu = !matches!(first.recipe.device, Device::Cpu);
            let mut active_slice_gen = first.slice_gen;
            loop {
                let task = self.tasks.recv().context("launcher closed")?;
                let dimensions = validate_task(&task)?;
                ensure!(
                    !task.probe && task.retain && !task.reload && task.recipe == first.recipe,
                    "invalid retained task"
                );
                if task.slice_gen != active_slice_gen {
                    drop(slice_bundle.take());
                    if task.slice_gen != 0 {
                        slice_bundle = Some(
                            input_bundle(&sim_slice_path(prepared.input()))
                                .context(Failure(Reason::SceneInput))?,
                        );
                    }
                    active_slice_gen = task.slice_gen;
                }
                fs::remove_dir_all(prepared.scratch())?;
                fs::create_dir(prepared.scratch())?;
                let started = super::super::timestamp_us();
                let bound = if let Some(slice) = slice_bundle.as_ref() {
                    slice
                        .bind_with_shared(engine, task.unit.frame, prepared.scratch(), Some(bundle))
                        .context(Failure(Reason::FrameAssets))?
                } else {
                    bundle
                        .bind(engine, task.unit.frame, prepared.scratch())
                        .context(Failure(Reason::FrameAssets))?
                };
                ba_ffi::actor::verify_bound_evaluators(engine).context(Failure(Reason::FrameAssets))?;
                let expected_format = farm_unit_format(engine, task.recipe.product);
                let frame = task
                    .render(|| render_farm_unit(engine, task.recipe, task.unit, prepared.scratch()))
                    .map_err(|e| render_failure(&task, e, cycles_kernels_state()))?;
                bound.finish(engine).context(Failure(Reason::FrameAssets))?;
                if gpu && !matches!(cycles_kernels_state(), "none" | "ready") {
                    bail!(Failure(Reason::Kernels));
                }
                validate_frame(&frame, dimensions, expected_format)
                    .context(Failure(Reason::FrameOutput))?;
                prepared
                    .write_frame(&frame)
                    .context(Failure(Reason::FrameOutput))?;
                self.reply(task.unit, started)?;
            }
        }

        fn reply(&mut self, unit: Unit, started_us: u64) -> Result<()> {
            ba_protocol::write_frame(
                &mut self.replies,
                &super::super::linux_pool::Done {
                    unit,
                    started_us,
                    ended_us: super::super::timestamp_us(),
                },
            )?;
            Ok(())
        }
    }
}

/// The only long-lived lane is a Metal child, since compiling a cold
/// Metal library can take minutes. It starts on the bundled reference scene
/// and opens the fixed sealed input path once per launcher-announced reload.
/// No path, settings or arbitrary daemon invocation travels on this channel;
/// every reopened scene is verified and reset before another unit renders.
#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use anyhow::ensure;
    use std::{
        fs::{self, File},
        os::fd::{AsRawFd, FromRawFd},
        sync::mpsc::{self, Receiver},
    };

    pub(super) struct Control {
        replies: File,
        tasks: Receiver<Task>,
    }

    pub(super) fn start() -> Result<Control> {
        let sink = fs::OpenOptions::new().write(true).open("/dev/null")?;
        // SAFETY: stdout is the inherited result pipe. Keep a private copy
        // and redirect Blender diagnostics before it is initialized.
        let replies = unsafe {
            let fd = libc::dup(libc::STDOUT_FILENO);
            ensure!(fd >= 0, "missing reply pipe");
            let file = File::from_raw_fd(fd);
            ensure!(
                libc::dup2(sink.as_raw_fd(), libc::STDOUT_FILENO) >= 0,
                "cannot redirect renderer"
            );
            file
        };
        let (tx, tasks) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("farm-parent".into())
            .spawn(move || {
                let mut reader = std::io::stdin().lock();
                while let Ok(Some(task)) =
                    ba_protocol::read_frame(&mut reader)
                {
                    if tx.try_send(task).is_err() {
                        break;
                    }
                }
                // SAFETY: EOF fences this disposable lane even inside Blender.
                // No other processes can be created under the Seatbelt policy.
                unsafe { libc::_exit(125) }
            })?;
        Ok(Control { replies, tasks })
    }

    impl Control {
        pub(super) fn finish(
            mut self,
            engine: &mut NativeEngine,
            prepared: &platform::Prepared,
            first: &Task,
            started: u64,
        ) -> Result<()> {
            ensure!(
                first.probe && first.recipe.device == Device::Metal,
                "expected trusted warmup"
            );
            self.reply(first.unit, started)?;
            let mut sealed: Option<Bundle> = None;
            let mut slice_bundle: Option<Bundle> = None;
            let mut active_slice_gen = 0u64;
            loop {
                let task = self.tasks.recv().context("launcher closed")?;
                let dimensions = validate_task(&task)?;
                ensure!(
                    !task.probe && task.retain && task.recipe.device == Device::Metal,
                    "invalid retained task"
                );
                if task.reload || sealed.is_none() {
                    // Drop the old mmap before replacing anything, clear old
                    // scratch, then reset and open the launcher's new sealed
                    // input. A failed reopen exits the child; the parent kills
                    // and reaps it and a later demand performs a true restart.
                    drop(slice_bundle.take());
                    active_slice_gen = 0;
                    drop(sealed.take());
                    let bundle =
                        input_bundle(prepared.input()).context(Failure(Reason::SceneInput))?;
                    open_scene(engine, &bundle, prepared.input())?;
                    ensure_backend(engine, task.recipe)
                        .context(Failure(Reason::DeviceActivation))?;
                    sealed = Some(bundle);
                }
                if task.slice_gen != active_slice_gen {
                    drop(slice_bundle.take());
                    if task.slice_gen != 0 {
                        slice_bundle = Some(
                            input_bundle(&sim_slice_path(prepared.input()))
                                .context(Failure(Reason::SceneInput))?,
                        );
                    }
                    active_slice_gen = task.slice_gen;
                }
                fs::remove_dir_all(prepared.scratch())?;
                fs::create_dir(prepared.scratch())?;
                let started = super::super::timestamp_us();
                let base = sealed.as_ref().context("missing scene")?;
                let bound = if let Some(slice) = slice_bundle.as_ref() {
                    slice
                        .bind_with_shared(engine, task.unit.frame, prepared.scratch(), Some(base))
                        .context(Failure(Reason::FrameAssets))?
                } else {
                    base.bind(engine, task.unit.frame, prepared.scratch())
                        .context(Failure(Reason::FrameAssets))?
                };
                ba_ffi::actor::verify_bound_evaluators(engine).context(Failure(Reason::FrameAssets))?;
                let expected_format = farm_unit_format(engine, task.recipe.product);
                let frame = task
                    .render(|| render_farm_unit(engine, task.recipe, task.unit, prepared.scratch()))
                    .map_err(|e| render_failure(&task, e, cycles_kernels_state()))?;
                bound.finish(engine).context(Failure(Reason::FrameAssets))?;
                if !matches!(cycles_kernels_state(), "none" | "ready") {
                    bail!(Failure(Reason::Kernels));
                }
                validate_frame(&frame, dimensions, expected_format)
                    .context(Failure(Reason::FrameOutput))?;
                prepared
                    .write_frame(&frame)
                    .context(Failure(Reason::FrameOutput))?;
                self.reply(task.unit, started)?;
            }
        }
        fn reply(&mut self, unit: Unit, started_us: u64) -> Result<()> {
            ba_protocol::write_frame(
                &mut self.replies,
                &super::super::metal::Done {
                    unit,
                    started_us,
                    ended_us: super::super::timestamp_us(),
                },
            )?;
            Ok(())
        }
    }
}

fn validate_task(task: &Task) -> Result<[u32; 2]> {
    if task.reload
        && (cfg!(not(target_os = "macos")) || task.recipe.device != Device::Metal || task.probe)
    {
        bail!("scene reload is only supported for retained Metal children");
    }
    let dimensions = task.recipe.dimensions().ok_or_else(|| {
        anyhow!(
            "recipe is outside the farm budget: {}x{} at {}% and {} samples",
            task.recipe.width,
            task.recipe.height,
            task.recipe.percentage,
            task.recipe.samples
        )
    })?;
    if !(-MAX_FRAME..=MAX_FRAME).contains(&task.unit.frame) {
        bail!("unit frame {} is outside Blender's range", task.unit.frame);
    }
    if task.unit.ordinal > MAX_ORDINAL {
        bail!(
            "unit ordinal {} is outside the run bound",
            task.unit.ordinal
        );
    }
    if task.unit.recipe_index > MAX_RECIPE_INDEX {
        bail!(
            "recipe index {} is outside the bound",
            task.unit.recipe_index
        );
    }
    Ok(dimensions)
}

pub(super) fn sim_slice_path(input: &std::path::Path) -> std::path::PathBuf {
    input.with_file_name("sim_slice.basim")
}

fn input_bundle(input: &std::path::Path) -> Result<Bundle> {
    let file = std::fs::File::open(input)?;
    // SAFETY: the launcher has sealed this private read-only input for the
    // lifetime of the child; no writer or peer-supplied path is exposed.
    let bytes = unsafe { memmap2::Mmap::map(&file)? };
    Bundle::parse(bytes)
}

fn open_scene(engine: &mut NativeEngine, bundle: &Bundle, path: &std::path::Path) -> Result<()> {
    let objects = super::linked::open(engine, bundle, path)?;
    verify_reload(engine, objects).context(Failure(Reason::SceneOpen))
}

// The spool is already dual-hash verified and linked::open rechecks the
// complete dependency set inside containment. Check the actual live scene,
// not a second serialization of evaluated runtime state.
fn verify_reload(engine: &NativeEngine, objects: i32) -> Result<()> {
    anyhow::ensure!(objects > 0, "empty scene");
    for key in ["scene.name", "scene.camera.name", "scene.camera.data.name"] {
        let name: String = serde_json::from_str(&engine.rna_get_json(key)?)?;
        anyhow::ensure!(!name.is_empty(), "missing scene or camera");
    }
    anyhow::ensure!(
        engine.rna_get_json("scene.camera.type")? == "\"CAMERA\"",
        "invalid camera"
    );
    Ok(())
}


/// Make the requested compute backend exact. A CPU recipe runs in a GPU-free
/// process; a GPU recipe must have brought the backend up and switched on at
/// least one device of exactly the requested kind.
fn ensure_backend(engine: &mut NativeEngine, recipe: Recipe) -> Result<()> {
    let requested = recipe.device.backend();
    if matches!(recipe.device, Device::Cpu) {
        if engine.gpu_enabled() {
            bail!("a CPU recipe cannot run in a GPU-initialised child");
        }
        let (chosen, _) =
            activate_cycles_device(engine, "CPU").context("cannot pin Cycles to the CPU")?;
        if chosen != "CPU" {
            bail!("Cycles chose {chosen} for a CPU recipe");
        }
        return Ok(());
    }

    if !engine.gpu_enabled() {
        bail!("a {requested} recipe needs a GPU, but the child came up GPU-free");
    }
    // A GPU override can refer to a sealed copy whose saved device is CPU.
    // Change only this disposable scene, after reload verification.
    engine.rna_set_str("scene.cycles.device", "GPU")?;
    let (chosen, _) = activate_cycles_device(engine, requested)
        .with_context(|| format!("cannot activate the {requested} compute backend"))?;
    if chosen != requested {
        bail!("Cycles chose {chosen} for a {requested} recipe");
    }
    let state = enabled_cycles_devices().context("cannot read the Cycles devices")?;
    if state.get("compute_device_type").and_then(|v| v.as_str()) != Some(requested) {
        bail!("Cycles compute device is not {requested}: {state}");
    }
    if state
        .get("devices")
        .and_then(|v| v.as_array())
        .is_none_or(|devices| devices.is_empty())
    {
        bail!("Cycles has no enabled {requested} device");
    }
    if let Some(choice) = scene_cycles_device(engine) {
        let expected = "GPU";
        if choice != expected {
            bail!("scene.cycles.device is {choice}, but the recipe is {requested}");
        }
    }
    Ok(())
}

/// The scene's own Cycles device switch, when the property exists.
fn scene_cycles_device(engine: &NativeEngine) -> Option<String> {
    engine
        .rna_get_json("scene.cycles.device")
        .ok()
        .and_then(|raw| serde_json::from_str::<String>(&raw).ok())
}

fn validate_frame(
    frame: &[u8],
    dimensions: [u32; 2],
    format: FarmFrameFormat,
) -> Result<()> {
    if frame.is_empty() {
        bail!("render produced an empty frame");
    }
    match format {
        FarmFrameFormat::Png => {
            const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
            if frame.get(..8) != Some(PNG_SIGNATURE.as_slice())
                || frame.get(12..16) != Some(b"IHDR".as_slice())
                || frame.len() < 24
            {
                bail!("render did not return a PNG frame");
            }
            let chunk_length = u32::from_be_bytes([frame[8], frame[9], frame[10], frame[11]]);
            if chunk_length != 13 {
                bail!("PNG IHDR chunk has length {chunk_length}, expected 13");
            }
            let width = u32::from_be_bytes([frame[16], frame[17], frame[18], frame[19]]);
            let height = u32::from_be_bytes([frame[20], frame[21], frame[22], frame[23]]);
            if [width, height] != dimensions {
                bail!(
                    "render produced {width}x{height}, expected {}x{}",
                    dimensions[0],
                    dimensions[1]
                );
            }
            Ok(())
        }
        FarmFrameFormat::OpenExr => {
            if !frame.starts_with(&ba_farm::png::EXR_MAGIC) {
                bail!("render did not return an OpenEXR frame");
            }
            ba_farm::png::validate_exr_header(frame, Some(dimensions))
        }
        FarmFrameFormat::OpenExrMultilayer => {
            if !frame.starts_with(&ba_farm::png::EXR_MAGIC) {
                bail!("render did not return an OpenEXR frame");
            }
            ba_farm::png::validate_exr_multilayer_header(frame, Some(dimensions))
        }
    }
}

mod platform {
    use anyhow::{Context, Result, ensure};
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::{Path, PathBuf};

    /// Per-job input scene, output directory, and scratch directory (removed on drop).
    pub(super) struct Prepared {
        input: PathBuf,
        output: PathBuf,
        scratch: PathBuf,
    }

    impl Prepared {
        pub(super) fn input(&self) -> &Path {
            &self.input
        }
        pub(super) fn scratch(&self) -> &Path {
            &self.scratch
        }
        pub(super) fn write_frame(&self, frame: &[u8]) -> Result<()> {
            let path = self.output.join(ba_farm::sandbox::FRAME_FILE);
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .with_context(|| format!("opening output frame {}", path.display()))?;
            file.write_all(frame)?;
            file.sync_all()?;
            Ok(())
        }
    }

    impl Drop for Prepared {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.scratch);
        }
    }

    pub(super) fn prepare_outputs() -> Result<Prepared> {
        let (input, output) = ba_farm::sandbox::child_paths()?;
        let meta = fs::metadata(&input)
            .with_context(|| format!("cannot inspect render input {}", input.display()))?;
        ensure!(
            meta.is_file() && meta.len() > 0,
            "render input is missing or empty: {}",
            input.display()
        );
        fs::create_dir_all(&output)
            .with_context(|| format!("cannot create output dir {}", output.display()))?;
        let scratch = ba_farm::sandbox::child_scratch(&output);
        if scratch.exists() {
            let _ = fs::remove_dir_all(&scratch);
        }
        fs::create_dir_all(&scratch)
            .with_context(|| format!("cannot create scratch dir {}", scratch.display()))?;
        Ok(Prepared {
            input,
            output,
            scratch,
        })
    }

    #[cfg(target_os = "linux")]
    pub(super) fn silence_stdout() -> Result<()> {
        use std::os::fd::AsRawFd;
        let sink = OpenOptions::new().write(true).open("/dev/null")?;
        // SAFETY: sink is a live descriptor and the child is single-threaded.
        if unsafe { libc::dup2(sink.as_raw_fd(), libc::STDOUT_FILENO) } < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(())
    }
}
