//! Trusted half of a render lane. Only this process can see the user slot
//! domain. The sandbox waits for a typed frame until admission succeeds.
use super::child;
use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Hash, Recipe, Unit, broker::Cohort, sandbox, wire::Reason,
    worker::Renderer,
};
use ba_protocol::BaConfig;
use ba_supervisor::{Permit, gpu_slot};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
#[cfg(unix)]
use tokio::io::AsyncWriteExt;

#[cfg(unix)]
pub(super) fn signal_process_group(child: &tokio::process::Child, sig: libc::c_int) {
    let Some(pid) = child.id() else {
        return;
    };
    if let Ok(pgid) = libc::pid_t::try_from(pid)
        && pgid > 1
    {
        // SAFETY: `child` is still unreaped, so `pid` cannot have been reused.
        // Signalling `-pgid` reaches only the child's own process group (or
        // returns ESRCH if it is not a group leader).
        unsafe {
            libc::kill(-pgid, sig);
        }
    }
}

#[cfg(unix)]
pub(super) async fn kill_process_tree(child: &mut tokio::process::Child) {
    let pgid = child
        .id()
        .and_then(|pid| libc::pid_t::try_from(pid).ok())
        .filter(|&pid| pid > 1);
    signal_process_group(child, libc::SIGKILL);
    let _ = child.kill().await;
    let _ = child.wait().await;
    if let Some(pgid) = pgid {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            // SAFETY: signal 0 only checks whether any process remains in `pgid`.
            let rc = unsafe { libc::kill(-pgid, 0) };
            if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}

/// Kills the spawned child's process group if the owning future is dropped
/// before the child is explicitly stopped or reaped. Must be declared after
/// `tokio::process::Child` so it drops while the child is still unreaped.
#[cfg(unix)]
struct GroupGuard(Option<libc::pid_t>);

#[cfg(unix)]
impl GroupGuard {
    fn new(child: &tokio::process::Child) -> Self {
        Self(
            child
                .id()
                .and_then(|pid| libc::pid_t::try_from(pid).ok())
                .filter(|&pid| pid > 1),
        )
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

#[cfg(unix)]
impl Drop for GroupGuard {
    fn drop(&mut self) {
        if let Some(pgid) = self.0.take() {
            // SAFETY: dropped before `Child`, so `pgid` is still unreaped.
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
        }
    }
}

fn fingerprint(h: &mut Sha256, path: &Path) -> Result<()> {
    let mut file = fs::File::open(path)?;
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && metadata.len() > 0,
        "missing runtime resource"
    );
    h.update(metadata.len().to_be_bytes());
    let mut buf = vec![0; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(())
}

pub(super) fn cycles_runtime_dir() -> Result<PathBuf> {
    crate::cycles_runtime_dir().map_err(anyhow::Error::msg)
}

pub(super) fn known_release() -> bool {
    let commit = env!("BA_FARM_COMMIT");
    commit.len() == 40
        && commit.bytes().all(|b| b.is_ascii_hexdigit())
        && !env!("BA_BUILD_COMMIT").ends_with("-dirty")
}

fn base_abi_hasher(ocio: &Path) -> Result<Sha256> {
    let mut h = Sha256::new();
    h.update(b"baku/render/2:bundle/2:");
    let commit = env!("BA_FARM_COMMIT");
    h.update(commit);
    h.update(env!("BA_BUILD_VERSION"));
    h.update([0u8]);
    fingerprint(&mut h, ocio)?;
    Ok(h)
}

pub(super) fn mixed_gpu_abi_for_ocio(ocio: &Path) -> Result<Hash> {
    let mut h = base_abi_hasher(ocio)?;
    h.update(b"mixed-gpu/1");
    Ok(h.finalize().into())
}

/// Deterministic `mixed-gpu/1` common ABI digest for this clean release.
/// Requires zero local GPU hardware or drivers, enabling CPU-only Home hosts
/// to admit and schedule cloud GPU workers (`OptiX`, `CUDA`, `Metal`).
pub(super) fn mixed_gpu_abi() -> Result<Hash> {
    ensure!(known_release(), "unknown release identity");
    let runtime = crate::cycles_runtime().map_err(anyhow::Error::msg)?;
    mixed_gpu_abi_for_ocio(&runtime.ocio_config)
}

/// Common source, exact shim and colour resources bind the preview ABI.
/// Native executables, driver and device class remain in the lane profile.
/// Different native profiles require a common release and a paired-frame
/// comparison on this scene before a worker can receive a production lease.
pub(super) fn cohort(device: Device, mixed: bool) -> Result<Cohort> {
    let runtime = crate::cycles_runtime().map_err(anyhow::Error::msg)?;
    let worker = runtime.worker;
    let ocio = runtime.ocio_config;
    let mut h = base_abi_hasher(&ocio)?;
    if mixed {
        ensure!(known_release(), "unknown release identity");
        h.update(if device == Device::Cpu {
            b"mixed-cpu/1"
        } else {
            b"mixed-gpu/1"
        });
    }
    let common: Hash = h.clone().finalize().into();
    h.update(std::env::consts::OS);
    h.update(std::env::consts::ARCH);
    fingerprint(&mut h, &std::env::current_exe()?)?;
    fingerprint(&mut h, &worker)?;
    let native: Hash = h.finalize().into();
    let abi = if mixed { common } else { native };
    let mut profile = Sha256::new();
    profile.update(native);
    profile.update(device.backend());
    #[cfg(target_os = "macos")]
    apple_profile(&mut profile)?;
    #[cfg(target_os = "linux")]
    if device == Device::Cpu {
        let info = fs::read_to_string("/proc/cpuinfo")?;
        for line in info.lines().take_while(|l| !l.is_empty()).filter(|l| {
            l.starts_with("model name") || l.starts_with("flags") || l.starts_with("Features")
        }) {
            profile.update(line);
        }
    } else if matches!(device, Device::Optix | Device::Cuda) {
        // Deliberately omit serial numbers, UUIDs and PCI addresses.
        // A runtime can omit the proc driver inventory. It cannot claim
        // an exact hardware match; require the mixed-lane calibration.
        if !Path::new("/proc/driver/nvidia/gpus").try_exists()?
            || !Path::new("/proc/driver/nvidia/version").try_exists()?
        {
            ensure!(
                !ba_protocol::platform::nvidia_cards(Path::new("/dev")).is_empty(),
                "no accessible NVIDIA GPU"
            );
            return Ok(Cohort {
                abi,
                device,
                profile: Cohort::UNKNOWN_GPU,
            });
        }
        profile.update(fs::read_to_string("/proc/driver/nvidia/version")?);
        for model in sandbox::linux::nvidia_models()? {
            profile.update(model);
        }
    }
    #[cfg(windows)]
    if device != Device::Cpu {
        let adapters = super::windows_gpu::adapters().unwrap_or_default();
        return Ok(Cohort {
            abi,
            device,
            profile: super::windows_gpu::profile(profile, device, &adapters),
        });
    }
    Ok(Cohort {
        abi,
        device,
        profile: profile.finalize().into(),
    })
}

#[cfg(target_os = "macos")]
fn apple_profile(profile: &mut Sha256) -> Result<()> {
    for key in [c"machdep.cpu.brand_string", c"kern.osversion"] {
        let mut value = [0u8; 256];
        let mut n = value.len();
        // SAFETY: the supplied read-only sysctl name and bounded destination
        // are valid for the call, and no replacement value is passed.
        ensure!(
            unsafe {
                libc::sysctlbyname(
                    key.as_ptr(),
                    value.as_mut_ptr().cast(),
                    &mut n,
                    std::ptr::null_mut(),
                    0,
                )
            } == 0
                && n <= value.len(),
            "unknown Apple GPU profile"
        );
        profile.update(&value[..n]);
    }
    Ok(())
}

// Invalidate the one retained generation when the runtime or Apple
// compiler changes, without rehashing hundreds of MB on every reconnect.
#[cfg(target_os = "macos")]
pub(super) fn metal_cache_key() -> Result<Hash> {
    let mut hash = Sha256::new();
    apple_profile(&mut hash)?;
    hash.update(env!("BA_FARM_COMMIT"));
    let runtime = crate::cycles_runtime().map_err(anyhow::Error::msg)?;
    for path in [runtime.worker, runtime.ocio_config] {
        let meta = fs::metadata(path)?;
        hash.update(meta.len().to_le_bytes());
        hash.update(
            meta.modified()?
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
                .to_le_bytes(),
        );
    }
    Ok(hash.finalize().into())
}

pub(super) struct Launcher {
    pub diagnostic: child::Diagnostic,
    #[cfg(target_os = "linux")]
    pub linux_pool: super::linux_pool::Pool,
    #[cfg(target_os = "macos")]
    pub pool: super::metal::Pool,
    pub exe: PathBuf,
    pub ready: AtomicBool,
    pub demand: fs::File,
    pub config: BaConfig,
    pub state: PathBuf,
    pub device: Device,
    pub running: Arc<AtomicBool>,
    /// Farm-cached native v2 extension directories for the active offer.
    pub ext_dirs: Arc<std::sync::Mutex<Vec<PathBuf>>>,
    /// Optional active per-lease delta sim-slice sidecar (`BASIM001`/`BAFLUID1`
    /// with `blend == 0`) paired with a monotonically increasing generation.
    pub sim_slice: Arc<std::sync::Mutex<(u64, Option<Arc<tempfile::TempPath>>)>>,
    /// Warm persistent `--remote-run-child` processes keyed by session ID.
    pub remote_pool: super::remote_child::RemoteRunPool,
    // The spawned child supervisor owns this guard until the child is
    // reaped, even if its caller (including warmup) drops the JoinHandle.
    pub reaping: Arc<tokio::sync::Mutex<()>>,
}

impl Renderer for Launcher {
    fn take_failure_diagnostic(&self) -> Option<ba_farm::wire::RenderChildDiagnostic> {
        self.diagnostic.take()
    }
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        *self.ext_dirs.lock().unwrap_or_else(|e| e.into_inner()) = dirs;
    }
    fn set_offer_sim_slice(&self, slice: Option<Arc<tempfile::TempPath>>) {
        let mut guard = self.sim_slice.lock().unwrap_or_else(|e| e.into_inner());
        let next_gen = if slice.is_some() {
            guard.0.wrapping_add(1).max(1)
        } else {
            0
        };
        *guard = (next_gen, slice);
    }
    async fn run_remote(
        &self,
        bundle_path: PathBuf,
        ext_dirs: Vec<PathBuf>,
        progress: tokio::sync::mpsc::UnboundedSender<(u8, u64)>,
        stop: CancellationToken,
    ) -> std::result::Result<
        ba_farm::worker::RemoteRunChildOutput,
        ba_protocol::farm::remote_run::RemoteRunErr,
    > {
        self.remote_pool
            .run(
                &self.exe,
                &self.state,
                self.device,
                bundle_path,
                ext_dirs,
                progress,
                stop,
            )
            .await
    }
    fn warm_after_offer(&self) -> bool {
        cfg!(target_os = "macos")
            && self.device == Device::Metal
            && self.ready.load(Ordering::Acquire)
    }

    async fn retire(&self) {
        let _drained = self.reaping.lock().await;
        #[cfg(target_os = "linux")]
        self.linux_pool.retire().await;
        #[cfg(target_os = "macos")]
        if self.device == Device::Metal {
            self.ready.store(false, Ordering::Release);
            self.pool.retire().await;
        }
    }
    async fn warmup(&self) -> Result<(), Reason> {
        self.diagnostic.take();
        if self.ready.load(Ordering::Acquire) {
            return self.residency_credit();
        }
        let task = child::Task::probe(self.device);
        let stop = CancellationToken::new();
        let _guard = stop.clone().drop_guard();
        let result = self.launch(None, task, stop).await?;
        ba_farm::png::validate(&result, [64, 64]).map_err(|_| Reason::NoSandbox)?;
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    fn contained(&self) -> bool {
        // Device nodes can appear after login. Recheck on each connection.
        sandbox::available(self.device)
    }

    fn busy(&self) -> bool {
        #[cfg(target_os = "linux")]
        if self.linux_pool.pressure() {
            return true;
        }
        #[cfg(target_os = "macos")]
        if self.pool.pressure() {
            return true;
        }
        let gpu = self.device != Device::Cpu;
        !self.contained()
            || ba_supervisor::farm::local_priority(&self.demand)
            || if self.running.load(Ordering::Acquire) {
                gpu_slot::farm_pressure(&self.config, gpu)
            } else {
                gpu_slot::farm_busy(&self.config, gpu) || self.residency_credit().is_err()
            }
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        self.diagnostic.take();
        if !self.contained() || self.device != recipe.device {
            return Err(Reason::NoSandbox);
        }
        if !self.ready.load(Ordering::Acquire) {
            return Err(Reason::Warming);
        }
        let slice_gen = self.sim_slice.lock().unwrap_or_else(|e| e.into_inner()).0;
        self.launch(
            Some(scene),
            child::Task {
                recipe,
                unit,
                probe: false,
                reload: false,
                slice_gen,
                #[cfg(any(target_os = "macos", target_os = "linux"))]
                retain: cfg!(target_os = "linux") || self.device == Device::Metal,
                #[cfg(target_os = "macos")]
                tile_cap: None,
            },
            stop,
        )
        .await
    }
}

impl Launcher {
    fn residency_credit(&self) -> Result<(), Reason> {
        #[cfg(target_os = "linux")]
        if self.linux_pool.holds_permit() {
            return Ok(());
        }
        if !matches!(self.device, Device::Cpu | Device::Metal)
            && !Permit::has_idle_capacity(
                self.config.max_gpu_sessions,
                &ba_supervisor::gpu_slot_prefix(&self.config),
            )
            .unwrap_or(false)
        {
            return Err(Reason::LocalPriority);
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    pub fn busy_during_render(&self) -> bool {
        ba_supervisor::farm::local_priority(&self.demand)
            || gpu_slot::farm_pressure(&self.config, true)
    }

    async fn launch(
        &self,
        scene: Option<Arc<tempfile::TempPath>>,
        task: child::Task,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        #[cfg(target_os = "linux")]
        if !task.probe && task.retain {
            let scene = scene.ok_or(Reason::Failed)?;
            return self.linux_pool.run(self, scene, task, stop).await;
        }
        #[cfg(target_os = "macos")]
        if self.device == Device::Metal {
            return self.pool.run(self, scene, task, stop).await;
        }
        let exe = self.exe.clone();
        let cfg = self.config.clone();
        let dir = self.state.clone();
        let running = self.running.clone();
        let diagnostic = self.diagnostic.clone();
        let ext_dirs = self.ext_dirs.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let sim_slice = self.sim_slice.lock().unwrap_or_else(|e| e.into_inner()).1.clone();
        // A dropped connection cancels the task, but never drops its kernel
        // admission handles while the child might still be alive.
        let _cancel = stop.clone().drop_guard();
        let probe = task.probe;
        let failure = if probe {
            Reason::NoSandbox
        } else {
            Reason::Failed
        };
        let reaping = self.reaping.clone().lock_owned().await;
        tokio::spawn(async move {
            let _reaping = reaping;
            let result = render(
                &cfg,
                &dir,
                &exe,
                (scene, sim_slice, task, diagnostic, ext_dirs),
                stop,
                &running,
            )
            .await;
            running.store(false, Ordering::Release);
            match result {
                Ok(Some(png)) => Ok(png),
                Ok(None) => Err(Reason::LocalPriority),
                Err(e) if disk_full(&e) => Err(Reason::CacheFull),
                Err(e) if e.is::<child::BackendUnavailable>() => Err(Reason::Failed),
                Err(e) if !probe => {
                    if let Some(f) = e.downcast_ref::<child::Failure>() {
                        Err(f.0)
                    } else {
                        eprintln!("ba-daemon: render launch failed: {e:?}");
                        Err(failure)
                    }
                }
                Err(e) => {
                    if !e.is::<child::Failure>() {
                        eprintln!("ba-daemon: render probe launch failed: {e:?}");
                    }
                    Err(failure)
                }
            }
        })
        .await
        .map_err(|_| failure)?
    }
}

pub(super) fn disk_full(error: &anyhow::Error) -> bool {
    error.chain().any(|e| {
        e.downcast_ref::<std::io::Error>().is_some_and(|e| {
            e.kind() == std::io::ErrorKind::StorageFull
                || (cfg!(windows) && matches!(e.raw_os_error(), Some(39 | 112)))
        })
    })
}

#[test]
fn staging_disk_full_survives_context() {
    assert!(disk_full(
        &anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::StorageFull))
            .context("copy DLL")
    ));
    assert!(!disk_full(&anyhow::anyhow!("render failed")));
}

pub(super) async fn stage_sim_slice(
    input_path: &Path,
    sim_slice: Option<&Arc<tempfile::TempPath>>,
) -> Result<()> {
    let dst = super::child::sim_slice_path(input_path);
    match sim_slice {
        Some(src) => {
            let tmp = input_path.with_file_name("sim_slice.next");
            let _ = tokio::fs::remove_file(&tmp).await;
            if tokio::fs::hard_link(&**src, &tmp).await.is_err() {
                tokio::fs::copy(&**src, &tmp).await?;
            }
            tokio::fs::rename(&tmp, &dst).await?;
        }
        None => {
            let _ = tokio::fs::remove_file(&dst).await;
        }
    }
    Ok(())
}

type RenderInputs = (
    Option<Arc<tempfile::TempPath>>,
    Option<Arc<tempfile::TempPath>>,
    child::Task,
    child::Diagnostic,
    Vec<PathBuf>,
);

async fn render(
    cfg: &BaConfig,
    state: &Path,
    exe: &Path,
    (scene, sim_slice, task, diagnostic, ext_dirs): RenderInputs,
    stop: CancellationToken,
    running: &AtomicBool,
) -> Result<Option<Vec<u8>>> {
    let scratch = super::scratch::create(state)?;
    let output = scratch.path().join("out");
    let input = match &scene {
        #[cfg(unix)]
        Some(path) => {
            let input = scratch.path().join("scene.blend");
            if tokio::fs::hard_link(&**path, &input).await.is_err() {
                tokio::fs::copy(&**path, &input).await?;
            }
            if task.slice_gen != 0 {
                stage_sim_slice(&input, sim_slice.as_ref()).await?;
            }
            input
        }
        #[cfg(not(unix))]
        Some(path) => {
            if task.slice_gen != 0 {
                let input = scratch.path().join("scene.blend");
                if tokio::fs::hard_link(&**path, &input).await.is_err() {
                    tokio::fs::copy(&**path, &input).await?;
                }
                stage_sim_slice(&input, sim_slice.as_ref()).await?;
                input
            } else {
                path.to_path_buf()
            }
        }
        None => {
            let input = scratch.path().join("scene.blend");
            tokio::fs::write(&input, b"baku/reference/1").await?;
            input
        }
    };
    let lib = cycles_runtime_dir()?;
    #[cfg(unix)]
    let linked = scene.is_some() && super::linked::stage(&input, scratch.path()).await?;
    #[cfg(unix)]
    let mut command =
        sandbox::command_with_tree(exe, &lib, &input, &output, task.recipe.device, linked)?;
    #[cfg(unix)]
    sandbox::prepend_ext_dirs(&mut command, &ext_dirs);
    #[cfg(unix)]
    super::shader::apply_worker_kernel_cache(&mut command, cfg, state, task.recipe.device);
    let gpu = task.recipe.device != Device::Cpu;
    let permit = if gpu {
        let prefix = ba_supervisor::gpu_slot_prefix(cfg);
        let Some(p) = Permit::try_acquire_idle_capacity(cfg.max_gpu_sessions, &prefix)
            .map_err(anyhow::Error::msg)?
        else {
            return Ok(None);
        };
        // Staging now owns this permit. Do not count ourselves as local
        // pressure while the private runtime is being copied.
        running.store(true, Ordering::Release);
        Some(p)
    } else {
        None
    };
    #[cfg(windows)]
    {
        // Staging the private DLL tree can take seconds. Keep the control
        // runtime free for heartbeats and cancellation. Neither the source
        // scene nor the broker's receiving directory gets a container ACE.
        let frame = ba_protocol::encode_frame(&task)?;
        let daemon = exe.to_owned();
        let destination = output.clone();
        let mut job = tokio::task::spawn_blocking(move || {
            fs::create_dir(&destination)?;
            sandbox::windows::Job::spawn_with_ext_dirs(&daemon, &lib, &input, &destination, task.recipe.device, &ext_dirs)
        })
        .await??;
        // Job::spawn returns a suspended process already in its kill-on-close
        // job. Do not start it if the lease expired during staging.
        if stop.is_cancelled() {
            job.kill()?;
            return Ok(None);
        }
        let slot = gpu_slot::farm_try_acquire(cfg, gpu, job.id()).map_err(anyhow::Error::msg)?;
        let Some(slot) = slot else {
            job.kill()?;
            return Ok(None);
        };
        running.store(true, Ordering::Release);
        if let Err(error) = job.start(&frame) {
            job.kill()?;
            return Err(error);
        }
        loop {
            if let Some(success) = job.try_wait()? {
                if !success {
                    let code = job.exit_code().map(|v| v as i32);
                    let stderr = job.stderr();
                    diagnostic.record(code, None, &stderr);
                    return Err(child::exit_error(code, task.probe));
                }
                break;
            }
            if stop.is_cancelled()
                || permit
                    .as_ref()
                    .is_some_and(|p| p.contended() || p.requested())
            {
                job.kill()?;
                return Ok(None);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        drop(slot);
        drop(permit);
        Ok(Some(sandbox::read_output(&output)?))
    }
    #[cfg(unix)]
    {
        let mut cmd = tokio::process::Command::from(command);
        cmd.kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(target_os = "linux")]
        let (mut process, _parent) = super::linux_pool::spawn(cmd).await?;
        #[cfg(not(target_os = "linux"))]
        let mut process = cmd.spawn()?;
        let mut group = GroupGuard::new(&process);
        let mut stderr = process.stderr.take().map(child::StderrCapture::spawn);
        let pid = match process.id().context("child exited before admission") {
            Ok(pid) => pid,
            Err(error) => {
                kill_process_tree(&mut process).await;
                group.disarm();
                drop(stderr.take());
                return Err(error);
            }
        };
        let slot = gpu_slot::farm_try_acquire(cfg, gpu, pid);
        let Ok(Some(slot)) = slot else {
            kill_process_tree(&mut process).await;
            group.disarm();
            return Ok(None);
        };
        running.store(true, Ordering::Release);
        let frame = ba_protocol::encode_frame(&task)?;
        let mut pipe = process.stdin.take().context("sandbox pipe")?;
        if let Err(error) = pipe.write_all(&frame).await {
            kill_process_tree(&mut process).await;
            group.disarm();
            return Err(error.into());
        }
        // Darwin uses EOF to fence an orphaned renderer. The other launchers
        // have kernel lifetime handles (PID namespace or Job Object).
        #[cfg(not(target_os = "macos"))]
        drop(pipe);
        let pressure = async {
            loop {
                tokio::time::sleep(Duration::from_millis(250)).await;
                if permit
                    .as_ref()
                    .is_some_and(|p| p.contended() || p.requested())
                {
                    break;
                }
            }
        };
        let success = tokio::select! {
            biased;
            _ = stop.cancelled() => { kill_process_tree(&mut process).await; group.disarm(); false }
            _ = pressure, if gpu => { kill_process_tree(&mut process).await; group.disarm(); return Ok(None); }
            result = process.wait() => {
                group.disarm();
                let status = result?;
                if !status.success() {
                    return Err(diagnostic.exited(status, stderr.take(), false, task.probe).await);
                }
                true
            },
        };
        drop(stderr);
        drop(slot);
        drop(permit);
        ensure!(success, "render child refused unit");
        let png = sandbox::read_output(&output)?;
        Ok(Some(png))
    }
}

/// The broker doesn't decode remote containers inside a live Blender process.
/// Only losslessly re-encoded bytes enter the journal and home finishing path.
pub(super) fn decode(png: &[u8], dimensions: [u32; 2]) -> Result<Vec<u8>> {
    let mut command = Command::new(std::env::current_exe()?);
    ba_protocol::platform::suppress_console_window(&mut command);
    command
        .arg("--farm-verify")
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut process = command.spawn()?;
    let mut input = process.stdin.take().context("decoder input")?;
    let sent = (|| -> std::io::Result<()> {
        for n in dimensions {
            input.write_all(&n.to_be_bytes())?;
        }
        input.write_all(png)
    })();
    drop(input);
    let mut out = Vec::new();
    process
        .stdout
        .take()
        .context("decoder output")?
        .read_to_end(&mut out)?;
    let status = process.wait()?;
    sent?;
    ensure!(status.success() && !out.is_empty(), "invalid PNG");
    Ok(out)
}

pub(super) fn verify() -> Result<()> {
    let mut input = std::io::stdin().lock();
    let mut dims = [0; 2];
    for n in &mut dims {
        let mut bytes = [0; 4];
        input.read_exact(&mut bytes)?;
        *n = u32::from_be_bytes(bytes);
    }
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    let canonical = ba_farm::png::canonical(&bytes, dims)?;
    let mut out = std::io::stdout().lock();
    out.write_all(&canonical)?;
    // Pure-Blood `ba-daemon` exits without running Rust's `std::rt` stdout
    // cleanup, so flush the `LineWriter` explicitly or binary PNG/EXR output
    // is truncated at the last `0x0a` byte.
    out.flush()?;
    Ok(())
}

#[tokio::test]
async fn cached_warmup_withholds_credit_until_residency_returns() {
    let root = tempfile::tempdir().unwrap();
    let prefix = root.path().join("gpu");
    let lane = Launcher {
        #[cfg(target_os = "linux")]
        linux_pool: Default::default(),
        #[cfg(target_os = "macos")]
        pool: Default::default(),
        config: BaConfig {
            max_gpu_sessions: 1,
            gpu_slot_prefix: Some(prefix.clone()),
            ..Default::default()
        },
        device: Device::Cuda,
        state: root.path().into(),
        exe: PathBuf::new(),
        running: Default::default(),
        ext_dirs: Default::default(),
        sim_slice: Default::default(),
        remote_pool: Default::default(),
        ready: AtomicBool::new(true),
        diagnostic: Default::default(),
        reaping: Default::default(),
        demand: ba_supervisor::farm::demand_file(root.path()).unwrap(),
    };
    let held = Permit::try_acquire_idle_capacity(1, &prefix)
        .unwrap()
        .unwrap();
    for _ in 0..2 {
        assert_eq!(lane.warmup().await, Err(Reason::LocalPriority));
    }
    drop(held);
    assert_eq!(lane.warmup().await, Ok(()));
}

#[cfg(all(test, unix))]
#[tokio::test]
async fn kill_process_tree_terminates_grandchild_in_process_group() -> Result<()> {
    use tokio::io::AsyncBufReadExt;
    let mut std_cmd = Command::new("/bin/sh");
    std::os::unix::process::CommandExt::process_group(&mut std_cmd, 0);
    std_cmd
        .args(["-c", "sleep 30 & echo $!; wait"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = tokio::process::Command::from(std_cmd).spawn()?;
    let stdout = child.stdout.take().context("stdout")?;
    let mut line = String::new();
    tokio::io::BufReader::new(stdout)
        .read_line(&mut line)
        .await?;
    let grandchild: libc::pid_t = line.trim().parse().context("grandchild pid")?;
    // SAFETY: signal 0 only checks liveness of the grandchild we just spawned.
    assert_eq!(unsafe { libc::kill(grandchild, 0) }, 0);
    kill_process_tree(&mut child).await;
    // SAFETY: signal 0 only checks liveness.
    let alive = unsafe { libc::kill(grandchild, 0) };
    assert!(
        alive != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH),
        "grandchild {grandchild} survived kill_process_tree"
    );
    Ok(())
}
