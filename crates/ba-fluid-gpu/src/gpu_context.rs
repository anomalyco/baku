//! Lazily created, process-wide `wgpu` device shared by every GPU fluid session.
//!
//! GPU fluids are an optional feature of Baku: a scene that only uses the CPU
//! solver, or a headless node that only exports caches, must never touch a
//! graphics driver. This module therefore keeps **all** `wgpu` work behind
//! [`GpuContext::acquire`]: no instance, adapter or device is created until the
//! first caller asks for one, and [`is_gpu_initialized`] latches to `true` only
//! after a [`wgpu::Device`] actually exists.
//!
//! Tests can therefore prove the zero-initialisation guarantee directly:
//!
//! ```no_run
//! # use ba_fluid_gpu::gpu_context::{GpuContext, gpu_instance_probe_count, is_gpu_initialized};
//! // Building a domain configuration, presets or a CPU solver never gets here.
//! assert!(!is_gpu_initialized());
//! assert_eq!(gpu_instance_probe_count(), 0);
//! let _gpu = GpuContext::acquire()?;
//! assert!(is_gpu_initialized());
//! assert!(gpu_instance_probe_count() > 0);
//! # Ok::<(), ba_fluid_gpu::FluidError>(())
//! ```
//!
//! A single device is shared by every live context: [`GpuContext::acquire`]
//! caches a weak reference to the last context it built, so concurrent sessions
//! reuse the same device (and its pipelines/buffers stay in the same memory
//! pool) while an idle application still releases the GPU once the last
//! [`std::sync::Arc`] is dropped.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::Duration;

use bytemuck::Pod;
use serde::{Deserialize, Serialize};

use crate::error::{FluidError, FluidResult};

/// Latches to `true` the first time a [`wgpu::Device`] is created.
///
/// It is only ever written by [`GpuContext::acquire`], through a successful
/// device request, and it is never cleared, so a `false` reading is a hard
/// proof that this process has not initialised `wgpu` at all.
static GPU_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Number of `wgpu::Instance` objects this process ever created.
///
/// Every adapter probe and every device acquisition has to build an instance
/// first, so a `0` reading is a hard proof that a CPU-only path never touched a
/// graphics driver at all — not even for a capability query. Tear's lazy-init
/// oracles assert exactly that.
static GPU_INSTANCE_PROBES: AtomicU64 = AtomicU64::new(0);

/// Adapter probing has not been attempted yet.
const PROBE_UNKNOWN: u8 = 0;
/// An adapter matching the solver's requirements was found.
const PROBE_AVAILABLE: u8 = 1;
/// No usable adapter was found; remembered so UI polls stay cheap.
const PROBE_UNAVAILABLE: u8 = 2;

/// Cached outcome of [`gpu_available`].
static GPU_PROBE: AtomicU8 = AtomicU8::new(PROBE_UNKNOWN);

/// Weak cache of the most recently acquired context, so concurrent sessions
/// share one device instead of each allocating its own `wgpu` device.
static SHARED_CONTEXT: OnceLock<Mutex<Option<Weak<GpuContext>>>> = OnceLock::new();

/// Debug label applied to the device, queue and encoder created by this module.
const DEVICE_LABEL: &str = "ba-fluid-gpu";

pub(crate) fn timing_features() -> Option<wgpu::Features> {
    let requested = cfg!(target_os = "linux")
        && matches!(
            std::env::var("BA_FLUID_TIMINGS").as_deref(),
            Ok("1" | "true" | "on")
        );
    requested
        .then_some(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES)
}

/// Default blocking read-back timeout (`None` waits without a deadline).
pub const DEFAULT_READBACK_TIMEOUT: Option<Duration> = None;
const CANCEL_POLL_SLICE: Duration = Duration::from_millis(50);

/// Returns `true` once a `wgpu` device has been created by [`GpuContext::acquire`].
///
/// This is a pure atomic load: it never creates an instance, adapter or
/// device, which is what lets tests assert that CPU-only fluid work performs
/// zero GPU initialisation.
#[must_use]
pub fn is_gpu_initialized() -> bool {
    GPU_INITIALIZED.load(Ordering::SeqCst)
}

/// Returns `true` when a `wgpu` adapter capable of running the solver exists.
///
/// The first call probes the instance once (this allocates a `wgpu` instance
/// but **no** device, so [`is_gpu_initialized`] stays `false`) and caches the
/// answer for the lifetime of the process; a later successful
/// [`GpuContext::acquire`] overrides a cached negative result. Use this for UI
/// affordances and pre-flight checks; run the solver through
/// [`GpuContext::acquire`] so real failures surface as errors.
#[must_use]
pub fn gpu_available() -> bool {
    if is_gpu_initialized() {
        return true;
    }
    match GPU_PROBE.load(Ordering::Relaxed) {
        PROBE_AVAILABLE => true,
        PROBE_UNAVAILABLE => false,
        _ => {
            let _turn = driver_turn();
            let available = pollster::block_on(request_adapter(shared_instance())).is_ok();
            GPU_PROBE.store(
                if available {
                    PROBE_AVAILABLE
                } else {
                    PROBE_UNAVAILABLE
                },
                Ordering::Relaxed,
            );
            available
        }
    }
}

/// Number of `wgpu::Instance` objects created by this process so far.
///
/// This is the strongest available proof of lazy GPU initialisation: the
/// instance is the first `wgpu` object in existence, it is built for every
/// adapter probe as well as every device request, and nothing in the crate
/// builds one outside `create_instance`. A CPU-only scene (presets,
/// configuration, validation, the CPU voxelizer, `.vdb`/`.bfluid` export) must
/// leave this at `0`.
#[must_use]
pub fn gpu_instance_probe_count() -> u64 {
    GPU_INSTANCE_PROBES.load(Ordering::SeqCst)
}

/// Build a headless `wgpu::Instance` honoring `WGPU_BACKEND` (defaulting to DX12 on Windows,
/// Metal on macOS, Vulkan on Linux for maximum stability across headless drivers).
fn create_instance(legacy_intel: bool) -> wgpu::Instance {
    GPU_INSTANCE_PROBES.fetch_add(1, Ordering::SeqCst);
    let default_backends = if cfg!(target_os = "windows") {
        wgpu::Backends::DX12
    } else if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else {
        wgpu::Backends::VULKAN
    };
    let backends = wgpu::Backends::from_env().unwrap_or(default_backends);
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    if !cfg!(debug_assertions) && backends == wgpu::Backends::VULKAN {
        // Every indirect count is written by our own kernels. Validating it
        // would add a dispatch and two barriers to each of hundreds per frame.
        desc.flags
            .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    }
    if legacy_intel {
        // wgpu 30 maps DEBUG to D3DCOMPILE_SKIP_OPTIMIZATION for FXC.
        // This is separate from the DX12 validation layer.
        desc.flags.insert(wgpu::InstanceFlags::DEBUG);
    }
    #[cfg(windows)]
    if let Some(compiler) = wgpu::Dx12Compiler::from_env() {
        desc.backend_options.dx12.shader_compiler = compiler;
    }
    wgpu::Instance::new(desc)
}

/// Held while looking for an adapter or opening a device. NVIDIA's Vulkan
/// driver sets itself up on the first query and crashes when threads race there.
fn driver_turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The one instance of this process. The Vulkan loader walks its list of open
/// instances on many calls and crashes if another thread closes one meanwhile.
fn shared_instance() -> &'static wgpu::Instance {
    static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
    INSTANCE.get_or_init(|| create_instance(false))
}

/// Stable, serialisable description of the GPU that backs a [`GpuContext`].
///
/// Every number is the limit the **device** was actually created with (the
/// adapter limits are negotiated against a portable baseline and then raised
/// where the adapter allows it), so allocators can trust these values without
/// querying `wgpu` themselves.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterSummary {
    /// Human readable adapter name, e.g. `"NVIDIA GeForce RTX 4090"`.
    pub name: String,
    /// Graphics backend that was selected: `"Vulkan"`, `"Metal"`, `"Dx12"`, `"Gl"`, ...
    pub backend: String,
    /// Physical device class: `"DiscreteGpu"`, `"IntegratedGpu"`, `"Cpu"`, ...
    pub device_type: String,
    /// Storage buffers usable per shader stage (`max_storage_buffers_per_shader_stage`).
    pub max_storage_buffers: u32,
    /// Largest single buffer the device will allocate, in bytes.
    pub max_buffer_size: u64,
    /// Largest storage-buffer binding the device will accept, in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Total device-local VRAM reported by the backend, in bytes (`0` when unavailable).
    #[serde(default)]
    pub device_local_vram_bytes: u64,
}

impl GpuAdapterSummary {
    /// Default VRAM budget derived from the adapter when `MemoryBudgetConfig` is auto.
    ///
    /// Uses 90% of reported device-local VRAM (leaving headroom for the driver,
    /// OS and renderer), or falls back to `max_buffer_size` when the backend
    /// does not expose physical heap sizes.
    #[must_use]
    pub fn default_vram_budget_bytes(&self) -> u64 {
        if self.device_local_vram_bytes > 0 {
            self.device_local_vram_bytes.saturating_mul(9) / 10
        } else {
            self.max_buffer_size.max(4 * 1024 * 1024 * 1024)
        }
    }
}

struct PersistentPipelineCache {
    cache: wgpu::PipelineCache,
    path: PathBuf,
    saved_hash: Option<blake3::Hash>,
    dirty: bool,
}

impl PersistentPipelineCache {
    fn flush(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        let Some(data) = self.cache.get_data() else {
            return;
        };
        if data.is_empty() {
            return;
        }
        let hash = blake3::hash(&data);
        if self.saved_hash == Some(hash) {
            return;
        }
        let Some(parent) = self.path.parent() else {
            return;
        };
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
        let Ok(mut tmp) = tempfile::NamedTempFile::new_in(parent) else {
            return;
        };
        if tmp.write_all(&data).is_ok() && tmp.persist(&self.path).is_ok() {
            self.saved_hash = Some(hash);
        }
    }
}

fn pipeline_cache_dir(name: &str) -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".cache"))
        })
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })?;
    Some(base.join("baku").join(name))
}

/// The shared `wgpu` device and queue used by every GPU fluid pipeline.
///
/// Construct one through [`GpuContext::acquire`]; the struct is cheap to clone
/// behind its [`Arc`] and safe to share across threads (`wgpu::Device` and
/// `wgpu::Queue` are `Send + Sync`).
pub struct GpuContext {
    /// Device that owns every pipeline, buffer and bind group of the solver.
    pub device: wgpu::Device,
    /// Queue used to submit compute work and buffer uploads.
    pub queue: wgpu::Queue,
    /// Description of the adapter/device, for diagnostics and capacity planning.
    pub summary: GpuAdapterSummary,
    /// Raw adapter metadata (backend, driver, pipeline cache key).
    pub adapter_info: wgpu::AdapterInfo,
    /// Reusable `MAP_READ` staging buffer for blocking read-backs, grown as needed.
    readback_staging: Mutex<Option<wgpu::Buffer>>,
    /// Persistent pipeline caches keyed by caller namespace.
    pipeline_caches: Mutex<HashMap<String, PersistentPipelineCache>>,
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        let caches = self
            .pipeline_caches
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        for entry in caches.values_mut() {
            entry.flush();
        }
    }
}

impl GpuContext {
    /// Returns the process-wide GPU context, creating the device on first use.
    ///
    /// Selection prefers a high-performance (discrete) adapter and falls back
    /// to the platform default. The device is requested with the adapter's own
    /// limits for `max_buffer_size`, `max_storage_buffer_binding_size` and
    /// `max_storage_buffers_per_shader_stage`, and with every other limit
    /// negotiated between the portable WebGPU baseline and what the adapter
    /// supports, so a larger-than-baseline GPU is used in full while downlevel
    /// devices still create successfully.
    ///
    /// # Errors
    ///
    /// Returns [`FluidError::GpuUnavailable`] when no compatible adapter exists
    /// or the device request is rejected (for example by a driver that cannot
    /// satisfy the negotiated limits).
    pub fn acquire() -> FluidResult<Arc<Self>> {
        let mut slot = SHARED_CONTEXT
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(context) = slot.as_ref().and_then(Weak::upgrade) {
            return Ok(context);
        }
        // Build the device while holding the slot so two threads racing on the
        // first call cannot create two devices; the lock is never held for the
        // lifetime of the context.
        let context = Arc::new(Self::create(false)?);
        *slot = Some(Arc::downgrade(&context));
        Ok(context)
    }

    /// Request an export-capable queue. Keep the ordinary solver cache lazy and
    /// independent so unsupported drivers still have the normal readback path.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub fn for_interop() -> FluidResult<Arc<Self>> {
        Self::create(true).map(Arc::new)
    }

    /// Creates a fresh device, bypassing the shared cache.
    fn create(_interop: bool) -> FluidResult<Self> {
        let _turn = driver_turn();
        let adapter = pollster::block_on(request_adapter(shared_instance()))?;
        // Intel UHD loses the drift dispatch with optimized FXC bytecode
        // (even a collider-free jet reads back zero spray). Use the same
        // compiler settings as debug builds on this legacy path only.
        // Auto can select DXC; subgroup support rules out FXC (SM 5.1).
        #[cfg(windows)]
        let adapter = {
            let info = adapter.get_info();
            let legacy = match wgpu::Dx12Compiler::from_env().unwrap_or_default() {
                wgpu::Dx12Compiler::Fxc => true,
                wgpu::Dx12Compiler::Auto => !adapter.features().contains(wgpu::Features::SUBGROUP),
                _ => false,
            };
            if !cfg!(debug_assertions)
                && legacy
                && info.backend == wgpu::Backend::Dx12
                && info.vendor == 0x8086
                && info.device_type == wgpu::DeviceType::IntegratedGpu
            {
                pollster::block_on(request_adapter(&create_instance(true)))?
            } else {
                adapter
            }
        };
        let info = adapter.get_info();
        let adapter_info = info.clone();
        let adapter_limits = adapter.limits();
        let required_limits = negotiate_limits(&adapter_limits);

        // Timestamps are optional, even when requested. Negotiate both flags
        // before caching the shared device, without raising the solver baseline.
        let mut required_features = wgpu::Features::empty();
        if let Some(timestamps) = timing_features() {
            if adapter.features().contains(timestamps) {
                required_features = timestamps;
            } else {
                eprintln!("BA_FLUID_TIMINGS: {} lacks in-pass timestamps", info.name);
            }
        }
        // Bake and compositor timings share this device, irrespective of which
        // consumer created it first. Passthrough shaders and pipeline caching
        // are likewise enabled opportunistically when the adapter supports them.
        required_features |= adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::PASSTHROUGH_SHADERS
                | wgpu::Features::PIPELINE_CACHE);
        let descriptor = wgpu::DeviceDescriptor {
            label: Some(DEVICE_LABEL),
            required_features,
            required_limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        };

        let request = || {
            pollster::block_on(adapter.request_device(&descriptor)).map_err(|error| {
                FluidError::GpuUnavailable(format!(
                    "could not create a wgpu device on adapter '{}' ({}): {error}",
                    info.name, info.backend
                ))
            })
        };

        #[cfg(target_os = "linux")]
        let (device, queue) = if _interop {
            crate::interop::open(&adapter, &descriptor).ok_or_else(|| {
                FluidError::GpuUnavailable("no Vulkan external memory/semaphore support".into())
            })?
        } else {
            request()?
        };
        #[cfg(not(target_os = "linux"))]
        let (device, queue) = request()?;
        let limits = device.limits();
        let device_local_vram_bytes = query_device_local_vram(&adapter);
        let summary = GpuAdapterSummary {
            name: info.name,
            backend: info.backend.to_string(),
            device_type: device_type_label(info.device_type).to_string(),
            max_storage_buffers: limits.max_storage_buffers_per_shader_stage,
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            device_local_vram_bytes,
        };

        // Only now, with a live device in hand, does the process count as
        // GPU-initialised.
        GPU_PROBE.store(PROBE_AVAILABLE, Ordering::Relaxed);
        GPU_INITIALIZED.store(true, Ordering::SeqCst);

        Ok(Self {
            device,
            queue,
            summary,
            adapter_info,
            readback_staging: Mutex::new(None),
            pipeline_caches: Mutex::new(HashMap::new()),
        })
    }

    /// Compiles one standalone WGSL source into a shader module.
    ///
    /// `label` is used for validation messages and pipeline-cache keys, so pass
    /// the shader stem (`"liquid_p2g"`, `"marching_cubes"`, ...). The returned
    /// module owns its compiled code; it can be reused by many pipelines and is
    /// released when dropped.
    #[must_use]
    pub fn create_shader(&self, label: &str, wgsl: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(wgsl)),
            })
    }

    /// Blocking read-back of up to `size` bytes from `src`.
    ///
    /// The copy is staged through a `MAP_READ` buffer, submitted on this
    /// context's queue, and completes before the call returns. `src` must have
    /// been created with [`wgpu::BufferUsages::COPY_SRC`].
    ///
    /// The returned vector holds `min(size, src.size())` bytes, truncated to
    /// `size`. `wgpu` copies in four-byte units, so the tail of a buffer whose
    /// size is not a multiple of four is not readable and the result may be up
    /// to three bytes shorter; every buffer this crate creates is 16-byte
    /// aligned, so that never happens for solver data.
    ///
    /// # Errors
    ///
    /// * [`FluidError::GpuExecution`] if `src` lacks `COPY_SRC`, the device poll
    ///   fails, the mapping fails or is rejected, or the GPU does not complete
    ///   the copy within the internal read-back timeout.
    pub fn read_buffer_bytes(&self, src: &wgpu::Buffer, size: u64) -> FluidResult<Vec<u8>> {
        self.with_buffer_bytes(src, size, |view| Ok(view.to_vec()))
    }

    /// Consume the mapped view before releasing the staging allocation.
    pub(crate) fn with_buffer_bytes<T>(
        &self,
        src: &wgpu::Buffer,
        size: u64,
        decode: impl FnOnce(&[u8]) -> FluidResult<T>,
    ) -> FluidResult<T> {
        if !src.usage().contains(wgpu::BufferUsages::COPY_SRC) {
            return Err(FluidError::GpuExecution(format!(
                "read-back source buffer was not created with BufferUsages::COPY_SRC (usage: {:?})",
                src.usage()
            )));
        }

        let source_size = src.size();
        let requested = size.min(source_size);
        let output_len = usize::try_from(requested).map_err(|_| {
            FluidError::GpuExecution(format!(
                "read-back of {requested} bytes exceeds the platform address space"
            ))
        })?;

        // Copy ranges must be a multiple of `COPY_BUFFER_ALIGNMENT`; round the
        // copy up and trim the result back to `requested`.
        let alignment = wgpu::COPY_BUFFER_ALIGNMENT;
        let align_down = |bytes: u64| bytes & !(alignment - 1);
        let copy_size =
            align_down(requested.saturating_add(alignment - 1)).min(align_down(source_size));
        if copy_size == 0 {
            return decode(&[]);
        }

        let mut slot = self
            .readback_staging
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // Take ownership out of the slot while mapping so an error or panic
        // never leaves a mapped or map-pending buffer behind for the next call.
        let staging = match slot.take() {
            Some(buf) if buf.size() >= copy_size => buf,
            _ => self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ba-fluid-gpu read-back staging"),
                size: copy_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ba-fluid-gpu read-back"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, copy_size);
        self.queue.submit(Some(encoder.finish()));

        match self.with_mapped_staging(
            &staging,
            copy_size,
            output_len,
            DEFAULT_READBACK_TIMEOUT,
            None,
            decode,
        ) {
            Ok(result) => {
                *slot = Some(staging);
                result
            }
            Err(error) => Err(error),
        }
    }

    /// Map an already submitted staging copy, e.g. several disjoint mesh
    /// columns recorded in the same encoder as their producing dispatch.
    pub(crate) fn with_staging_bytes<T>(
        &self,
        staging: &wgpu::Buffer,
        copy_size: u64,
        decode: impl FnOnce(&[u8]) -> FluidResult<T>,
    ) -> FluidResult<T> {
        self.with_mapped_staging(
            staging,
            copy_size,
            usize::MAX,
            DEFAULT_READBACK_TIMEOUT,
            None,
            decode,
        )?
    }

    /// Maps `staging[..copy_size]`, runs `decode` on up to `output_len` bytes,
    /// and unmaps `staging` before returning. The outer `Err` signals a poll,
    /// cancellation or mapping failure; the inner `FluidResult` is `decode`'s
    /// outcome after a clean unmap.
    fn with_mapped_staging<T>(
        &self,
        staging: &wgpu::Buffer,
        copy_size: u64,
        output_len: usize,
        timeout: Option<Duration>,
        cancel: Option<&AtomicBool>,
        decode: impl FnOnce(&[u8]) -> FluidResult<T>,
    ) -> Result<FluidResult<T>, FluidError> {
        let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Acquire));
        if cancelled() {
            return Err(FluidError::GpuExecution(format!(
                "cancelled {copy_size}-byte GPU read-back"
            )));
        }
        let deadline = timeout.and_then(|limit| std::time::Instant::now().checked_add(limit));
        let remaining = || -> Result<Option<Duration>, FluidError> {
            let Some(end) = deadline else {
                return Ok(None);
            };
            let left = end.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(FluidError::GpuExecution(format!(
                    "timed out after {:?} waiting for the GPU to finish a {copy_size}-byte read-back",
                    timeout.unwrap_or_default()
                )));
            }
            Ok(Some(left))
        };
        let slice = staging.slice(..copy_size);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            // The receiver is alive until the wait below reports; a closed
            // channel only means the caller already gave up.
            let _ = sender.send(result);
        });
        loop {
            if cancelled() {
                return Err(FluidError::GpuExecution(format!(
                    "cancelled {copy_size}-byte GPU read-back"
                )));
            }
            let left = remaining()?;
            let wait = if cancel.is_some() {
                Some(left.map_or(CANCEL_POLL_SLICE, |d| d.min(CANCEL_POLL_SLICE)))
            } else {
                left
            };
            match self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: wait,
            }) {
                Ok(status) if status.wait_finished() => break,
                Ok(status) => {
                    return Err(FluidError::GpuExecution(format!(
                        "device poll did not complete the {copy_size}-byte GPU read-back ({status:?})"
                    )));
                }
                Err(wgpu::PollError::Timeout) => {
                    if cancelled() {
                        return Err(FluidError::GpuExecution(format!(
                            "cancelled {copy_size}-byte GPU read-back"
                        )));
                    }
                    if cancel.is_none() {
                        if deadline.is_some() {
                            return Err(FluidError::GpuExecution(format!(
                                "timed out after {:?} waiting for the GPU to finish a {copy_size}-byte read-back",
                                timeout.unwrap_or_default()
                            )));
                        }
                        continue;
                    }
                    let _ = remaining()?;
                }
                Err(error) => {
                    return Err(FluidError::GpuExecution(format!(
                        "device poll failed during read-back of {copy_size} bytes: {error}"
                    )));
                }
            }
        }

        loop {
            if cancelled() {
                return Err(FluidError::GpuExecution(format!(
                    "cancelled {copy_size}-byte GPU read-back"
                )));
            }
            let left = remaining()?;
            let recv = match (cancel.is_some(), left) {
                (true, Some(d)) => receiver.recv_timeout(d.min(CANCEL_POLL_SLICE)),
                (true, None) => receiver.recv_timeout(CANCEL_POLL_SLICE),
                (false, Some(d)) => receiver.recv_timeout(d),
                (false, None) => receiver
                    .recv()
                    .map_err(|_| std::sync::mpsc::RecvTimeoutError::Disconnected),
            };
            match recv {
                Ok(Ok(())) => break,
                Ok(Err(error)) => {
                    return Err(FluidError::GpuExecution(format!(
                        "buffer mapping failed during read-back of {copy_size} bytes: {error}"
                    )));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if cancel.is_none() {
                        if deadline.is_some() {
                            return Err(FluidError::GpuExecution(format!(
                                "timed out after {:?} waiting for a {copy_size}-byte GPU read-back",
                                timeout.unwrap_or_default()
                            )));
                        }
                        continue;
                    }
                    let _ = remaining()?;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(FluidError::GpuExecution(
                        "read-back mapping callback was dropped before reporting completion"
                            .to_string(),
                    ));
                }
            }
        }

        let view = match slice.get_mapped_range() {
            Ok(view) => view,
            Err(error) => {
                staging.unmap();
                return Err(FluidError::GpuExecution(format!(
                    "mapped range of {copy_size} bytes was unavailable: {error}"
                )));
            }
        };
        let result = decode(&view[..output_len.min(view.len())]);
        drop(view);
        staging.unmap();
        Ok(result)
    }

    /// Returns a persistent [`wgpu::PipelineCache`] for `name` (stored under
    /// `$XDG_CACHE_HOME/baku/<name>/<key>` or `~/.cache/baku/<name>/<key>`),
    /// marking it dirty so a subsequent [`Self::save_pipeline_cache`] persists
    /// any newly compiled pipelines.
    #[must_use]
    pub fn pipeline_cache(&self, name: &str) -> Option<wgpu::PipelineCache> {
        if !self
            .device
            .features()
            .contains(wgpu::Features::PIPELINE_CACHE)
        {
            return None;
        }
        let mut caches = self
            .pipeline_caches
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = caches.get_mut(name) {
            entry.dirty = true;
            return Some(entry.cache.clone());
        }
        let key = wgpu::util::pipeline_cache_key(&self.adapter_info)?;
        let path = pipeline_cache_dir(name)?.join(key);
        let existing = std::fs::read(&path).ok().filter(|bytes| !bytes.is_empty());
        let saved_hash = existing.as_deref().map(blake3::hash);
        // SAFETY: `path` is keyed by `wgpu::util::pipeline_cache_key` and written
        // atomically only from `PipelineCache::get_data`; `fallback: true` lets
        // wgpu discard stale or incompatible cache blobs cleanly.
        let cache = unsafe {
            self.device
                .create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some(name),
                    data: existing.as_deref(),
                    fallback: true,
                })
        };
        caches.insert(
            name.to_owned(),
            PersistentPipelineCache {
                cache: cache.clone(),
                path,
                saved_hash,
                dirty: true,
            },
        );
        Some(cache)
    }

    /// Atomically writes the named pipeline cache to disk if new pipelines were
    /// added since it was last loaded or saved.
    pub fn save_pipeline_cache(&self, name: &str) {
        let mut caches = self
            .pipeline_caches
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = caches.get_mut(name) {
            entry.flush();
        }
    }

    /// Blocking, type-checked read-back of `count` `Pod` elements from a
    /// caller-owned `MAP_READ` buffer whose copy has already been submitted on
    /// this context's queue.
    pub fn map_read_typed<T: Pod>(
        &self,
        staging: &wgpu::Buffer,
        count: usize,
    ) -> FluidResult<Vec<T>> {
        self.map_read_typed_with(staging, count, DEFAULT_READBACK_TIMEOUT, None)
    }

    /// Blocking, type-checked read-back with a caller-configured timeout
    /// (`None` waits without a deadline) and optional cancellation flag.
    pub fn map_read_typed_with<T: Pod>(
        &self,
        staging: &wgpu::Buffer,
        count: usize,
        timeout: Option<Duration>,
        cancel: Option<&AtomicBool>,
    ) -> FluidResult<Vec<T>> {
        if !staging.usage().contains(wgpu::BufferUsages::MAP_READ) {
            return Err(FluidError::GpuExecution(format!(
                "mapped read-back buffer was not created with BufferUsages::MAP_READ (usage: {:?})",
                staging.usage()
            )));
        }
        let stride = u64::try_from(std::mem::size_of::<T>()).unwrap_or(u64::MAX);
        if stride == 0 {
            return Err(FluidError::InvalidConfig(format!(
                "read-back of {count} zero-sized elements is not a GPU buffer layout"
            )));
        }
        let needed = stride.checked_mul(count as u64).ok_or_else(|| {
            FluidError::InvalidConfig(format!(
                "read-back of {count} elements of {stride} bytes overflows a u64 byte count"
            ))
        })?;
        if needed > staging.size() {
            return Err(FluidError::BufferOverflow {
                kind: "map_read_typed",
                needed,
                capacity: staging.size(),
            });
        }
        if needed == 0 {
            return Ok(Vec::new());
        }
        let output_len = usize::try_from(needed).map_err(|_| {
            FluidError::GpuExecution(format!(
                "read-back of {needed} bytes exceeds the platform address space"
            ))
        })?;
        let alignment = wgpu::COPY_BUFFER_ALIGNMENT;
        let map_size = needed.saturating_add(alignment - 1) & !(alignment - 1);
        if map_size > staging.size() {
            return Err(FluidError::GpuExecution(format!(
                "mapped read-back of {needed} bytes requires a four-byte aligned buffer"
            )));
        }
        match self.with_mapped_staging(staging, map_size, output_len, timeout, cancel, |bytes| {
            let mut values = vec![T::zeroed(); count];
            bytemuck::cast_slice_mut(&mut values).copy_from_slice(bytes);
            Ok(values)
        }) {
            Ok(result) => result,
            Err(error) => {
                staging.unmap();
                Err(error)
            }
        }
    }

    /// Blocking, type-checked read-back of `count` `Pod` elements from `src`.
    ///
    /// `src` must have been created with [`wgpu::BufferUsages::COPY_SRC`] and
    /// hold at least `count * size_of::<T>()` bytes.
    ///
    /// # Errors
    ///
    /// * [`FluidError::InvalidConfig`] for a zero-sized `T` or an element count
    ///   that overflows a `u64`.
    /// * [`FluidError::BufferOverflow`] when the requested elements do not fit
    ///   in `src`.
    /// * Any error from [`GpuContext::read_buffer_bytes`], plus
    ///   [`FluidError::GpuExecution`] if the bytes returned are not a whole
    ///   number of `T` values.
    pub fn read_buffer_typed<T: Pod>(
        &self,
        src: &wgpu::Buffer,
        count: usize,
    ) -> FluidResult<Vec<T>> {
        let stride = u64::try_from(std::mem::size_of::<T>()).unwrap_or(u64::MAX);
        if stride == 0 {
            return Err(FluidError::InvalidConfig(format!(
                "read-back of {count} zero-sized elements is not a GPU buffer layout"
            )));
        }
        let needed = stride.checked_mul(count as u64).ok_or_else(|| {
            FluidError::InvalidConfig(format!(
                "read-back of {count} elements of {stride} bytes overflows a u64 byte count"
            ))
        })?;
        if needed > src.size() {
            return Err(FluidError::BufferOverflow {
                kind: "read_buffer_typed",
                needed,
                capacity: src.size(),
            });
        }

        // Decode from the mapped staging view, avoiding an intermediate
        // byte vector. Copy into aligned storage even for an unaligned view.
        self.with_buffer_bytes(src, needed, |bytes| {
            if bytes.len() as u64 != needed {
                return Err(FluidError::GpuExecution(format!(
                    "read-back returned {} of {needed} requested bytes (buffers must be four-byte aligned)",
                    bytes.len()
                )));
            }
            let mut values=vec![T::zeroed();count];
            bytemuck::cast_slice_mut(&mut values).copy_from_slice(bytes);
            Ok(values)
        })
    }
}

/// Asks `instance` for a high-performance adapter, then for the default one.
async fn request_adapter(instance: &wgpu::Instance) -> FluidResult<wgpu::Adapter> {
    let preferred = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    };
    match instance.request_adapter(&preferred).await {
        Ok(adapter) => Ok(adapter),
        Err(high_performance_error) => {
            let fallback = wgpu::RequestAdapterOptions::default();
            instance
                .request_adapter(&fallback)
                .await
                .map_err(|default_error| {
                    FluidError::GpuUnavailable(format!(
                        "no compatible wgpu adapter: high-performance request failed \
                         ({high_performance_error}); default request failed ({default_error})"
                    ))
                })
        }
    }
}

/// Negotiates device limits between the portable baseline and `adapter_limits`.
///
/// Every limit starts at the WebGPU default and is clamped to what the adapter
/// supports (so a device that reports a *smaller* value than the baseline still
/// creates), then the three limits that drive the solver's buffer pool are
/// raised to the adapter maximum: large grids need single allocations well past
/// 256 MiB and large storage-buffer bindings for the sparse brick table.
fn negotiate_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    let mut limits = wgpu::Limits::defaults().or_worse_values_from(adapter_limits);
    limits.max_buffer_size = adapter_limits.max_buffer_size;
    limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
    limits.max_storage_buffers_per_shader_stage =
        adapter_limits.max_storage_buffers_per_shader_stage;
    limits.max_texture_dimension_1d = adapter_limits.max_texture_dimension_1d;
    limits.max_texture_dimension_2d = adapter_limits.max_texture_dimension_2d;
    limits.max_texture_dimension_3d = adapter_limits.max_texture_dimension_3d;
    limits.max_compute_workgroups_per_dimension =
        adapter_limits.max_compute_workgroups_per_dimension;
    limits.max_uniform_buffer_binding_size = adapter_limits.max_uniform_buffer_binding_size;
    if limits.check_limits(adapter_limits) {
        limits
    } else {
        // Defensive: never hand a device request limits its adapter rejected.
        limits.or_worse_values_from(adapter_limits)
    }
}

/// Queries the largest `DEVICE_LOCAL` Vulkan memory heap on Linux; returns `0`
/// when running on another backend or when the HAL handle is unavailable.
fn query_device_local_vram(adapter: &wgpu::Adapter) -> u64 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: read-only query of Vulkan physical device memory properties
        // on the live adapter handle while the adapter is borrowed.
        unsafe {
            if let Some(hal) = adapter.as_hal::<wgpu::hal::api::Vulkan>() {
                let instance = hal.shared_instance().raw_instance();
                let props =
                    instance.get_physical_device_memory_properties(hal.raw_physical_device());
                let count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
                let mut best = 0_u64;
                for heap in &props.memory_heaps[..count] {
                    if heap.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL) {
                        best = best.max(heap.size);
                    }
                }
                return best;
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = adapter;
    0
}

/// Stable string form of a `wgpu` adapter class for [`GpuAdapterSummary`].
fn device_type_label(device_type: wgpu::DeviceType) -> &'static str {
    match device_type {
        wgpu::DeviceType::Other => "Other",
        wgpu::DeviceType::IntegratedGpu => "IntegratedGpu",
        wgpu::DeviceType::DiscreteGpu => "DiscreteGpu",
        wgpu::DeviceType::VirtualGpu => "VirtualGpu",
        wgpu::DeviceType::Cpu => "Cpu",
    }
}
