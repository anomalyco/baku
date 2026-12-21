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
use ba_commands::handlers::render::{
    activate_cycles_device, enabled_cycles_devices, metal_watchdog, render_farm_unit,
    retry_cold_metal,
};
use ba_commands::render_export::fluids::Bundle;
use ba_commands::shots::MAX_FRAME;
use ba_farm::wire::Reason;
use ba_protocol::farm::{Device, Recipe, Unit};
use blender_sys::BlenderEngine;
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
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            retain: cfg!(target_os = "macos") && device == Device::Metal,
            #[cfg(target_os = "macos")]
            tile_cap: None,
        }
    }
}

/// Largest task frame accepted from the typed pipe (2 KiB).
const TASK_BYTES: usize = 2 * 1024;
/// The sealed scene is always opened from here, never from a wire value.
#[cfg(target_os = "linux")]
const INPUT: &str = "/in/scene.blend";
/// The only output directory the child may write.
#[cfg(target_os = "linux")]
const OUTPUT_DIR: &str = "/out";
/// The only committed output file.
#[cfg(target_os = "linux")]
const OUTPUT: &str = "/out/frame.png";
/// The worker's input-bundle cap, checked before any allocation.
#[cfg(target_os = "linux")]
const MAX_INPUT_BYTES: u64 = ba_farm::MAX_SCENE as u64;
/// The worker's returned-image cap (256 MiB), checked before writing.
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;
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

// Only an allowlisted child exit status crosses the process boundary. In
// particular, never forward the underlying exception (it may contain paths).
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

#[cfg(any(unix, test))]
const MAX_STDERR_TAIL: usize = 4096;

/// Continuously drains a child stderr pipe so the child can never block on a
/// full pipe, while retaining only a bounded tail in parent memory.
#[cfg(any(unix, test))]
pub(super) struct StderrCapture {
    tail: Arc<Mutex<Vec<u8>>>,
    task: tokio::task::JoinHandle<()>,
}

#[cfg(any(unix, test))]
impl StderrCapture {
    pub(super) fn spawn<R>(mut reader: R) -> Self
    where
        R: tokio::io::AsyncRead + Unpin + Send + 'static,
    {
        use tokio::io::AsyncReadExt;
        let tail = Arc::new(Mutex::new(Vec::new()));
        let retained = tail.clone();
        let task = tokio::spawn(async move {
            let mut chunk = [0u8; 4096];
            loop {
                match reader.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut tail = retained.lock().unwrap_or_else(|e| e.into_inner());
                        push_stderr_tail(&mut tail, &chunk[..n]);
                    }
                }
            }
        });
        Self { tail, task }
    }

    pub(super) async fn finish(mut self) -> Vec<u8> {
        let _ = tokio::time::timeout(std::time::Duration::from_millis(250), &mut self.task).await;
        self.task.abort();
        self.tail.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[cfg(any(unix, test))]
impl Drop for StderrCapture {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[cfg(any(unix, test))]
fn push_stderr_tail(tail: &mut Vec<u8>, chunk: &[u8]) {
    if chunk.len() >= MAX_STDERR_TAIL {
        tail.clear();
        tail.extend_from_slice(&chunk[chunk.len() - MAX_STDERR_TAIL..]);
        return;
    }
    let excess = tail
        .len()
        .saturating_add(chunk.len())
        .saturating_sub(MAX_STDERR_TAIL);
    if excess > 0 {
        tail.drain(..excess);
    }
    tail.extend_from_slice(chunk);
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

#[test]
fn stderr_tail_is_bounded_and_keeps_the_end() {
    let mut tail = Vec::new();
    push_stderr_tail(&mut tail, b"first\n");
    push_stderr_tail(&mut tail, &vec![b'a'; MAX_STDERR_TAIL]);
    push_stderr_tail(&mut tail, b"last\n");
    assert_eq!(tail.len(), MAX_STDERR_TAIL);
    assert!(tail.ends_with(b"last\n"));
    assert!(!tail.windows(5).any(|window| window == b"first"));
}

#[tokio::test]
async fn stderr_capture_drains_and_retains_a_bounded_tail() {
    use tokio::io::AsyncWriteExt;
    let (mut writer, reader) = tokio::io::duplex(MAX_STDERR_TAIL * 2);
    let capture = StderrCapture::spawn(reader);
    writer.write_all(b"first\n").await.unwrap();
    writer
        .write_all(&vec![b'x'; MAX_STDERR_TAIL + 1024])
        .await
        .unwrap();
    drop(writer);
    let raw = capture.finish().await;
    assert_eq!(raw.len(), MAX_STDERR_TAIL);
    assert!(raw.ends_with(b"xxxx"));
    assert!(!raw.windows(5).any(|window| window == b"first"));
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

/// Read the initial task and render it. A retained Metal probe can then
/// acknowledge more units of its one sealed offer.
pub(super) fn serve() -> Result<()> {
    // Containment is proved before Blender, its plugins, drivers or any file
    // from the bundle can run. The child never relaxes this if a proof fails.
    let prepared = platform::prepare_outputs()?;

    let mut stdin = std::io::stdin().lock();
    let task: Task = ba_protocol::read_frame_with_limit(&mut stdin, TASK_BYTES)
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
    if task.recipe.device == Device::Cpu {
        #[cfg(target_os = "linux")]
        {
            // Bound the sealed mapping, loaded scene and render working set.
            let bytes = std::fs::metadata(prepared.input())?.len();
            let address_space = ba_farm::sandbox::render_memory_limit(bytes);
            let limit = libc::rlimit {
                rlim_cur: address_space,
                rlim_max: address_space,
            };
            // SAFETY: the trusted bootstrap only lowers its own address-space limit.
            if unsafe { libc::setrlimit(libc::RLIMIT_AS, &limit) } != 0 {
                bail!("cannot bound render memory");
            }
        }
    }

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
    // Like the local GPU replica, defer viewport evaluation on load.
    let engine = if cfg!(target_os = "linux") && gpu {
        BlenderEngine::init_render_worker()
    } else {
        BlenderEngine::init_default(gpu)
    }
    .context(Failure(Reason::DeviceInit))
    .map_err(backend)?;

    // Baku always compiles auto-run off, but verify what this library reports
    // before opening a file: a mismatched build must not run scene scripts.
    if let Some(bundle) = &input {
        open_scene(&engine, bundle, prepared.input())?;
    } else {
        require_autorun_disabled()?;
        // The bundled factory document has a camera and geometry. No peer
        // data is opened on this branch and both RNA keys are fixed.
        engine.rna_set_str("scene.render.engine", "CYCLES")?;
        engine.rna_set_str("scene.cycles.device", if gpu { "GPU" } else { "CPU" })?;
    }
    ensure_backend(&engine, task.recipe)
        .context(Failure(Reason::DeviceActivation))
        .map_err(backend)?;

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    let started = super::timestamp_us();
    let bound = input
        .as_ref()
        .map(|bundle| bundle.bind(&engine, task.unit.frame, prepared.scratch()))
        .transpose()
        .context(Failure(Reason::FrameAssets))?;
    let frame = task
        .render(|| render_farm_unit(&engine, task.recipe, task.unit, prepared.scratch()))
        .map_err(|e| render_failure(&task, e, blender_sys::cycles_kernels_state()))?;
    if let Some(bound) = bound {
        bound.finish().context(Failure(Reason::FrameAssets))?;
    }
    if gpu && !matches!(blender_sys::cycles_kernels_state(), "none" | "ready") {
        return Err(backend(anyhow!(Failure(Reason::Kernels))));
    }
    validate_frame(&frame, dimensions).context(Failure(Reason::FrameOutput))?;
    prepared
        .write_frame(&frame)
        .context(Failure(Reason::FrameOutput))?;
    #[cfg(target_os = "macos")]
    if task.retain {
        return control.finish(&engine, &prepared, &task, started);
    }
    #[cfg(target_os = "linux")]
    if let Some(control) = linux_control {
        let bundle = input.as_ref().context("missing sealed scene")?;
        return control.finish(&engine, &prepared, bundle, &task, started);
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
                    ba_protocol::read_frame_with_limit(&mut reader, TASK_BYTES)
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
            engine: &BlenderEngine,
            prepared: &platform::Prepared,
            bundle: &Bundle,
            first: &Task,
            started: u64,
        ) -> Result<()> {
            ensure!(!first.probe && first.retain, "invalid retained linux task");
            self.reply(first.unit, started)?;
            let gpu = !matches!(first.recipe.device, Device::Cpu);
            loop {
                let task = self.tasks.recv().context("launcher closed")?;
                let dimensions = validate_task(&task)?;
                ensure!(
                    !task.probe && task.retain && !task.reload && task.recipe == first.recipe,
                    "invalid retained task"
                );
                fs::remove_dir_all(prepared.scratch())?;
                fs::create_dir(prepared.scratch())?;
                let started = super::super::timestamp_us();
                let bound = bundle
                    .bind(engine, task.unit.frame, prepared.scratch())
                    .context(Failure(Reason::FrameAssets))?;
                let png = task
                    .render(|| render_farm_unit(engine, task.recipe, task.unit, prepared.scratch()))
                    .map_err(|e| render_failure(&task, e, blender_sys::cycles_kernels_state()))?;
                bound.finish().context(Failure(Reason::FrameAssets))?;
                if gpu && !matches!(blender_sys::cycles_kernels_state(), "none" | "ready") {
                    bail!(Failure(Reason::Kernels));
                }
                validate_frame(&png, dimensions).context(Failure(Reason::FrameOutput))?;
                prepared
                    .write_frame(&png)
                    .context(Failure(Reason::FrameOutput))?;
                self.reply(task.unit, started)?;
            }
        }

        fn reply(&mut self, unit: Unit, started_us: u64) -> Result<()> {
            ba_protocol::write_frame_with_limit(
                &mut self.replies,
                &super::super::linux_pool::Done {
                    unit,
                    started_us,
                    ended_us: super::super::timestamp_us(),
                },
                TASK_BYTES,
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
                    ba_protocol::read_frame_with_limit(&mut reader, TASK_BYTES)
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
            engine: &BlenderEngine,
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
                    drop(sealed.take());
                    let bundle =
                        input_bundle(prepared.input()).context(Failure(Reason::SceneInput))?;
                    open_scene(engine, &bundle, prepared.input())?;
                    ensure_backend(engine, task.recipe)
                        .context(Failure(Reason::DeviceActivation))?;
                    sealed = Some(bundle);
                }
                fs::remove_dir_all(prepared.scratch())?;
                fs::create_dir(prepared.scratch())?;
                let started = super::super::timestamp_us();
                let bound = sealed
                    .as_ref()
                    .context("missing scene")?
                    .bind(engine, task.unit.frame, prepared.scratch())
                    .context(Failure(Reason::FrameAssets))?;
                let png = task
                    .render(|| render_farm_unit(engine, task.recipe, task.unit, prepared.scratch()))
                    .map_err(|e| render_failure(&task, e, blender_sys::cycles_kernels_state()))?;
                bound.finish().context(Failure(Reason::FrameAssets))?;
                if !matches!(blender_sys::cycles_kernels_state(), "none" | "ready") {
                    bail!(Failure(Reason::Kernels));
                }
                validate_frame(&png, dimensions).context(Failure(Reason::FrameOutput))?;
                prepared
                    .write_frame(&png)
                    .context(Failure(Reason::FrameOutput))?;
                self.reply(task.unit, started)?;
            }
        }
        fn reply(&mut self, unit: Unit, started_us: u64) -> Result<()> {
            ba_protocol::write_frame_with_limit(
                &mut self.replies,
                &super::super::metal::Done {
                    unit,
                    started_us,
                    ended_us: super::super::timestamp_us(),
                },
                TASK_BYTES,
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

fn input_bundle(input: &std::path::Path) -> Result<Bundle> {
    let file = std::fs::File::open(input)?;
    // SAFETY: the launcher has sealed this private read-only input for the
    // lifetime of the child; no writer or peer-supplied path is exposed.
    let bytes = unsafe { memmap2::Mmap::map(&file)? };
    Bundle::parse(bytes)
}

fn open_scene(engine: &BlenderEngine, bundle: &Bundle, path: &std::path::Path) -> Result<()> {
    require_autorun_disabled()?;
    let objects = super::linked::open(engine, bundle, path)?;
    verify_reload(engine, objects).context(Failure(Reason::SceneOpen))
}

// The spool is already dual-hash verified and linked::open rechecks the
// complete dependency set inside containment. Check the actual live scene,
// not a second serialization of Blender's evaluated runtime state.
fn verify_reload(engine: &BlenderEngine, objects: i32) -> Result<()> {
    require_autorun_disabled()?;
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

#[cfg(all(test, feature = "script"))]
#[test]
fn exact_ik_rig_reload_preserves_authored_pose() {
    blender_sys::shared_engine(|engine| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pose.blend");
        let mut state = ba_commands::SessionState::new("farm-ik");
        engine.file_reset(64, 64, 1, 24).unwrap();
        let run = |state: &mut ba_commands::SessionState, code: &str| {
            ba_commands::HandlerRegistry::new()
                .dispatch(
                    "script.run",
                    &serde_json::json!({"code":code}),
                    engine,
                    state,
                    &mut ba_protocol::BaConfig::default(),
                    &ba_spec::SpecRegistry::load_all(),
                )
                .unwrap()["result"]
                .clone()
        };
        run(
            &mut state,
            r#"
            const arm=D.armatures.new("Skeleton"), rig=D.objects.new("Rig",arm);
            const goal=D.objects.new("Goal",null);
            C.scene.collection.objects.link(rig); C.scene.collection.objects.link(goal);
            const cam=D.objects.new("Camera",D.cameras.new("Camera"));
            C.scene.collection.objects.link(cam); C.scene.camera=cam;
            goal.location=[0.4,0.7,0.2];
            C.view_layer.objects.active=rig; rig.select_set(true);
            await bpy.ops.object.mode_set({mode:"EDIT"},{object:rig});
            const bone=arm.edit_bones.new("Joint"); bone.tail=[0,0,1];
            await bpy.ops.object.mode_set({mode:"OBJECT"},{object:rig});
            const joint=rig.pose.bones.get("Joint");
            joint.location=[0.25,0,0];
            const ik=joint.constraints.new("IK"); ik.target=goal; ik.chain_count=1;
            C.view_layer.update();
        "#,
        );
        let pose = r#"
            const joint=D.objects.get("Rig").pose.bones.get("Joint");
            const ik=joint.constraints[0];
            return [joint.location[0],ik.type,ik.target.name,ik.chain_count];
        "#;
        let authored = run(&mut state, pose);
        assert_eq!(authored, serde_json::json!([0.25, "IK", "Goal", 1]));
        engine.file_save_exact(&path).unwrap();
        let count = engine.file_open_copy(&path).unwrap();
        verify_reload(engine, count).unwrap();
        assert_eq!(run(&mut state, pose), authored);
        run(
            &mut state,
            r#"D.objects.get("Rig").pose.bones.get("Joint").location=[0.125,0,0];"#,
        );
        assert_ne!(run(&mut state, pose), authored);
        run(&mut state, "C.scene.camera=null;");
        assert!(verify_reload(engine, count).is_err());
        engine.file_reset(64, 64, 1, 24).unwrap();
    });
}

fn require_autorun_disabled() -> Result<()> {
    let raw = blender_sys::app::values_json().context("cannot read bpy.app values")?;
    let values: serde_json::Value =
        serde_json::from_str(&raw).context("bpy.app values are not JSON")?;
    match values.get("autoexec") {
        Some(serde_json::Value::Bool(false)) => {}
        _ => bail!("Blender reports script auto-run enabled"),
    }
    if matches!(
        values.get("autoexec_override"),
        Some(serde_json::Value::Bool(true))
    ) {
        bail!("Blender reports a script auto-run override");
    }
    Ok(())
}

/// Make the requested compute backend exact. A CPU recipe runs in a GPU-free
/// process; a GPU recipe must have brought the backend up and switched on at
/// least one device of exactly the requested kind.
fn ensure_backend(engine: &BlenderEngine, recipe: Recipe) -> Result<()> {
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
fn scene_cycles_device(engine: &BlenderEngine) -> Option<String> {
    engine
        .rna_get_json("scene.cycles.device")
        .ok()
        .and_then(|raw| serde_json::from_str::<String>(&raw).ok())
}

fn validate_frame(frame: &[u8], dimensions: [u32; 2]) -> Result<()> {
    if frame.is_empty() {
        bail!("render produced an empty frame");
    }
    if frame.len() > MAX_FRAME_BYTES {
        bail!(
            "render produced {} bytes, over the {MAX_FRAME_BYTES} byte frame cap",
            frame.len()
        );
    }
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

#[cfg(target_os = "linux")]
mod platform {
    use super::{INPUT, MAX_INPUT_BYTES, OUTPUT, OUTPUT_DIR};
    use anyhow::{Context, Result, anyhow, bail};
    use std::fs::{self, OpenOptions};
    use std::io::{ErrorKind, Write};
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::{Path, PathBuf};

    /// A private scratch directory inside `/out`, removed on every exit path.
    pub(super) struct Prepared {
        input: PathBuf,
        output: PathBuf,
        scratch: PathBuf,
    }

    impl Prepared {
        pub(super) fn input(&self) -> &Path {
            &self.input
        }
        pub(super) fn write_frame(&self, frame: &[u8]) -> Result<()> {
            write_frame(&self.output, frame)
        }
        pub(super) fn scratch(&self) -> &Path {
            &self.scratch
        }
    }

    impl Drop for Prepared {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.scratch);
        }
    }

    /// Prove that this process is already inside the broker's Linux containment.
    ///
    /// The checks are deliberately about the running process, not about an
    /// environment variable or a wire claim: a private PID namespace with this
    /// process as init, no-new-privs, only loopback networking, a typed stdin
    /// pipe and no inherited sockets, no Baku/user environment, a regular
    /// non-symlinked sealed scene on a read-only mount, a writable `/out`, and
    /// no visible home directories. Anything unprovable is a hard error.
    fn prove() -> Result<Option<PathBuf>> {
        require_no_new_privs()?;
        require_pipe_and_no_sockets()?;
        if std::env::current_dir()? != Path::new(OUTPUT_DIR) {
            let lib = blender_sys::loaded_lib_path();
            return ba_farm::sandbox::linux::prove_container(lib.parent().context("runtime")?)
                .map(Some);
        }
        require_bwrap_init()?;
        require_no_network()?;
        require_scrubbed_environment()?;
        require_paths()?;
        require_mounts()?;
        require_no_user_dirs()?;
        Ok(None)
    }

    pub(super) fn silence_stdout() -> Result<()> {
        use std::os::fd::AsRawFd;
        let sink = OpenOptions::new().write(true).open("/dev/null")?;
        // SAFETY: sink is a live descriptor and the child is single threaded.
        if unsafe { libc::dup2(sink.as_raw_fd(), libc::STDOUT_FILENO) } < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(())
    }

    fn status_field<'a>(status: &'a str, name: &str) -> Option<&'a str> {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name)?.strip_prefix(':').map(str::trim))
    }

    /// Require bubblewrap's PID-1 reaper, which owns process-tree teardown.
    fn require_bwrap_init() -> Result<()> {
        let comm = fs::read_to_string("/proc/1/comm").context("cannot read /proc/1/comm")?;
        if !comm.trim().starts_with("bwrap") {
            bail!("PID 1 is {:?}, not bubblewrap's init", comm.trim());
        }
        Ok(())
    }

    fn require_no_new_privs() -> Result<()> {
        let status =
            fs::read_to_string("/proc/self/status").context("cannot read /proc/self/status")?;
        if status_field(&status, "Seccomp") != Some("2")
            || status_field(&status, "CapEff") != Some("0000000000000000")
        {
            bail!("missing syscall filter or ambient capabilities");
        }
        match status_field(&status, "NoNewPrivs") {
            Some("1") => Ok(()),
            other => bail!("NoNewPrivs is {other:?}, not 1"),
        }
    }

    fn require_no_network() -> Result<()> {
        let devices = fs::read_to_string("/proc/net/dev").context("cannot read /proc/net/dev")?;
        let mut interfaces = Vec::new();
        for line in devices.lines().skip(2) {
            if let Some((name, _)) = line.split_once(':') {
                interfaces.push(name.trim().to_string());
            }
        }
        if interfaces.len() != 1 || interfaces[0] != "lo" {
            bail!("private network namespace still has interfaces {interfaces:?}");
        }

        let routes =
            fs::read_to_string("/proc/net/route").context("cannot read /proc/net/route")?;
        for line in routes.lines().skip(1) {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if let Some(interface) = fields.first()
                && *interface != "lo"
            {
                bail!("IPv4 route leaves the private network through {interface}");
            }
        }
        let routes6 = fs::read_to_string("/proc/net/ipv6_route")
            .context("cannot read /proc/net/ipv6_route")?;
        for line in routes6.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if let Some(interface) = fields.last()
                && *interface != "lo"
            {
                bail!("IPv6 route leaves the private network through {interface}");
            }
        }
        Ok(())
    }

    fn require_pipe_and_no_sockets() -> Result<()> {
        let stdin = fs::read_link("/proc/self/fd/0").context("cannot inspect stdin")?;
        if !stdin.to_string_lossy().starts_with("pipe:[") {
            bail!("stdin is not the typed task pipe: {}", stdin.display());
        }
        for entry in fs::read_dir("/proc/self/fd").context("cannot list inherited descriptors")? {
            let entry = entry.context("cannot read an inherited descriptor entry")?;
            let Ok(descriptor) = entry.file_name().to_string_lossy().parse::<i32>() else {
                continue;
            };
            if descriptor <= 2 {
                continue;
            }
            let Ok(target) = fs::read_link(entry.path()) else {
                continue;
            };
            if target.to_string_lossy().starts_with("socket:[") {
                bail!(
                    "child inherited a socket at descriptor {descriptor}: {}",
                    target.display()
                );
            }
        }
        Ok(())
    }

    fn require_scrubbed_environment() -> Result<()> {
        const FORBIDDEN: &[&str] = &[
            "DBUS_SESSION_BUS_ADDRESS",
            "DISPLAY",
            "LD_AUDIT",
            "LD_PRELOAD",
            "PYTHONHOME",
            "PYTHONPATH",
            "SSH_AUTH_SOCK",
            "WAYLAND_DISPLAY",
            "XAUTHORITY",
        ];
        for name in FORBIDDEN {
            if std::env::var_os(name).is_some() {
                bail!("environment still carries {name}");
            }
        }
        for (name, value) in std::env::vars_os() {
            let name = name.to_string_lossy();
            if name == "BAKU_LIB_DIR" && value == "/app/lib" {
                continue;
            }
            if name.to_ascii_uppercase().starts_with("BAKU_") {
                bail!("environment still carries {name}");
            }
        }
        for name in [
            "HOME",
            "TMPDIR",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_RUNTIME_DIR",
        ] {
            if let Some(value) = std::env::var_os(name) {
                let path = PathBuf::from(value);
                if !path.starts_with("/jobs")
                    || path
                        .components()
                        .any(|c| c == std::path::Component::ParentDir)
                {
                    bail!(
                        "{name} points outside the private scratch: {}",
                        path.display()
                    );
                }
            }
        }
        if let Ok(current) = std::env::current_dir()
            && (current.starts_with("/home") || current.starts_with("/root"))
        {
            bail!(
                "child working directory is a user directory: {}",
                current.display()
            );
        }
        Ok(())
    }

    fn require_paths() -> Result<()> {
        let input_dir = fs::symlink_metadata("/in").context("cannot inspect /in")?;
        if input_dir.file_type().is_symlink() || !input_dir.is_dir() {
            bail!("/in is not a plain directory");
        }
        let input =
            fs::symlink_metadata(INPUT).with_context(|| format!("cannot inspect {INPUT}"))?;
        if input.file_type().is_symlink() || !input.is_file() {
            bail!("{INPUT} is not a regular file");
        }
        if input.len() == 0 || input.len() > MAX_INPUT_BYTES {
            bail!("{INPUT} is {} bytes, outside the input budget", input.len());
        }
        let output = fs::symlink_metadata(OUTPUT_DIR)
            .with_context(|| format!("cannot inspect {OUTPUT_DIR}"))?;
        if output.file_type().is_symlink() || !output.is_dir() {
            bail!("{OUTPUT_DIR} is not a plain directory");
        }
        Ok(())
    }

    struct Mount {
        id: String,
        point: PathBuf,
        options: String,
        fstype: String,
    }

    fn unescape_mountinfo(value: &str) -> String {
        let mut out = String::with_capacity(value.len());
        let mut rest = value;
        while let Some(character) = rest.chars().next() {
            if character == '\\'
                && let Some(code) = rest.get(1..4)
            {
                let escaped = match code {
                    "040" => Some(' '),
                    "011" => Some('\t'),
                    "012" => Some('\n'),
                    "134" => Some('\\'),
                    _ => None,
                };
                if let Some(escaped) = escaped {
                    out.push(escaped);
                    rest = &rest[4..];
                    continue;
                }
            }
            out.push(character);
            rest = &rest[character.len_utf8()..];
        }
        out
    }

    fn mounts() -> Result<Vec<Mount>> {
        let info = fs::read_to_string("/proc/self/mountinfo")
            .context("cannot read /proc/self/mountinfo")?;
        let mut mounts = Vec::new();
        for line in info.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 6 {
                continue;
            }
            let Some(separator) = fields.iter().position(|field| *field == "-") else {
                continue;
            };
            mounts.push(Mount {
                id: fields[0].to_string(),
                point: PathBuf::from(unescape_mountinfo(fields[4])),
                options: fields[5].to_string(),
                fstype: fields
                    .get(separator + 1)
                    .copied()
                    .unwrap_or_default()
                    .to_string(),
            });
        }
        if mounts.is_empty() {
            bail!("no mount entries were visible");
        }
        Ok(mounts)
    }

    fn covering<'a>(mounts: &'a [Mount], path: &Path) -> Option<&'a Mount> {
        mounts
            .iter()
            .filter(|mount| path.starts_with(&mount.point))
            .max_by_key(|mount| mount.point.as_os_str().len())
    }

    fn require_mounts() -> Result<()> {
        let mounts = mounts()?;
        let root = covering(&mounts, Path::new("/")).ok_or_else(|| anyhow!("no mount covers /"))?;
        if !root.options.split(',').any(|option| option == "ro")
            && !matches!(root.fstype.as_str(), "tmpfs" | "ramfs")
        {
            bail!(
                "root filesystem is not a private read-only or tmpfs mount ({}, {})",
                root.fstype,
                root.options
            );
        }

        let input =
            covering(&mounts, Path::new(INPUT)).ok_or_else(|| anyhow!("no sealed mount"))?;
        if input.point != Path::new(INPUT) {
            bail!("missing sealed input");
        }
        if !input.options.split(',').any(|option| option == "ro") {
            bail!("/in is not mounted read-only ({})", input.options);
        }
        if let Some(tree) = mounts.iter().find(|m| m.point == Path::new("/in/linked"))
            && !tree.options.split(',').any(|opt| opt == "ro")
        {
            bail!("linked scene input must be read-only");
        }
        let output = covering(&mounts, Path::new(OUTPUT))
            .ok_or_else(|| anyhow!("no mount covers {OUTPUT_DIR}"))?;
        if output.point != Path::new(OUTPUT)
            || output.options.split(',').any(|option| option == "ro")
        {
            bail!("{OUTPUT_DIR} is mounted read-only ({})", output.options);
        }
        if input.id == output.id {
            bail!("/in and /out are the same mount");
        }

        // A host /tmp bind must not become writable scratch. A separate /tmp
        // is accepted only as a private tmpfs/ramfs, or when it resolves into
        // the private output tree.
        if fs::symlink_metadata("/tmp").is_ok() {
            let path = fs::canonicalize("/tmp").unwrap_or_else(|_| PathBuf::from("/tmp"));
            let temporary =
                covering(&mounts, &path).ok_or_else(|| anyhow!("no mount covers /tmp"))?;
            if temporary.id != root.id
                && !matches!(temporary.fstype.as_str(), "tmpfs" | "ramfs")
                && !path.starts_with(OUTPUT_DIR)
            {
                bail!(
                    "/tmp is a separate writable {} filesystem",
                    temporary.fstype
                );
            }
        }
        Ok(())
    }

    fn require_no_user_dirs() -> Result<()> {
        for path in ["/home", "/root"] {
            match fs::symlink_metadata(path) {
                Ok(metadata) if metadata.file_type().is_symlink() => {
                    bail!("{path} is a symlink");
                }
                Ok(metadata) if !metadata.is_dir() => {
                    bail!("{path} is not a directory");
                }
                Ok(_) => match fs::read_dir(path) {
                    Ok(mut entries) => {
                        if entries.next().is_some() {
                            bail!("{path} still has visible entries");
                        }
                    }
                    Err(error) if error.kind() == ErrorKind::PermissionDenied => {}
                    Err(error) => {
                        return Err(error).with_context(|| format!("cannot list {path}"));
                    }
                },
                Err(error)
                    if matches!(
                        error.kind(),
                        ErrorKind::NotFound | ErrorKind::PermissionDenied
                    ) => {}
                Err(error) => {
                    return Err(error).with_context(|| format!("cannot inspect {path}"));
                }
            }
        }
        if fs::symlink_metadata("/run/user").is_ok() {
            bail!("/run/user is visible inside the render child");
        }
        Ok(())
    }

    pub(super) fn prepare_outputs() -> Result<Prepared> {
        let (input, output, scratch) = match prove()? {
            Some(job) => (
                job.join("scene.blend"),
                job.join("out/frame.png"),
                job.join("jobs/render"),
            ),
            None => (
                PathBuf::from(INPUT),
                PathBuf::from(OUTPUT),
                PathBuf::from("/jobs/render"),
            ),
        };
        let metadata = fs::symlink_metadata(&output)?;
        if !metadata.file_type().is_file() || metadata.len() != 0 {
            bail!("sealed output is not a fresh, empty regular file");
        }
        fs::create_dir(&scratch)?;
        Ok(Prepared {
            input,
            output,
            scratch,
        })
    }

    fn write_frame(output: &Path, frame: &[u8]) -> Result<()> {
        // Only this precreated inode is writable outside the private tmpfs.
        // The broker accepts it only after a successful exit and a fresh,
        // anchored read of exactly one regular file.
        let mut file = OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(output)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() != 0 {
            bail!("unexpected output");
        }
        file.write_all(frame)?;
        file.sync_all()?;
        Ok(())
    }
}

#[cfg(any(target_os = "macos", windows))]
mod platform {
    use anyhow::{Result, ensure};
    use std::{
        fs,
        io::Write,
        path::{Path, PathBuf},
    };

    pub(super) struct Prepared {
        pub input: PathBuf,
        output: PathBuf,
        scratch: PathBuf,
    }

    pub(super) fn prepare_outputs() -> Result<Prepared> {
        #[cfg(target_os = "macos")]
        let (input, output) = ba_farm::sandbox::macos::child_paths()?;
        #[cfg(windows)]
        let (input, output) = ba_farm::sandbox::windows::child_paths()?;
        let meta = fs::symlink_metadata(&input)?;
        ensure!(
            meta.is_file() && (1..=ba_farm::MAX_SCENE as u64).contains(&meta.len()),
            "invalid input"
        );
        let scratch = output.join("pixels");
        fs::create_dir(&scratch)?;
        Ok(Prepared {
            input,
            output,
            scratch,
        })
    }

    impl Prepared {
        pub fn scratch(&self) -> &Path {
            &self.scratch
        }
        pub fn input(&self) -> &Path {
            &self.input
        }
        pub fn write_frame(&self, frame: &[u8]) -> Result<()> {
            let output = self.output.join(ba_farm::sandbox::FRAME_FILE);
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output)?;
            file.write_all(frame)?;
            file.sync_all()?;
            Ok(())
        }
    }
}
