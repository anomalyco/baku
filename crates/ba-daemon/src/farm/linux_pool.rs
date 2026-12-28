//! One warm contained Linux render child strictly scoped to a single sealed
//! offer (supports both `bwrap` and direct unprivileged container isolation).
//!
//! Zero cross-session or cross-offer reuse: the warm child is killed and
//! reaped immediately on offer change, `retire()`, cancel, local GPU
//! pressure, timeout, error, or disconnect. Execution runs inside a detached
//! supervisor task owning `reaping` and `FarmSlot` so dropping the caller's
//! future can never orphan a live GPU process or release `FarmSlot` early.
use super::{
    child::{self, Task},
    launcher::Launcher,
};
use anyhow::{Context, Result, ensure};
use ba_farm::{CancellationToken, Device, Recipe, Unit, sandbox, wire::Reason};
use ba_protocol::BaConfig;
use ba_supervisor::{Permit, gpu_slot};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::PathBuf,
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
};

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Done {
    pub unit: Unit,
    pub started_us: u64,
    pub ended_us: u64,
}

#[derive(Default)]
pub(super) struct Pool {
    lane: Arc<tokio::sync::Mutex<Option<Lane>>>,
    /// True from the instant this pool acquires a GPU residency `Permit` until
    /// that `Permit` is dropped, preventing `Launcher::residency_credit()` from
    /// treating the pool's own held permit as external contention.
    permit_held: Arc<AtomicBool>,
}

/// Drops AFTER `Lane.permit` (declaration order) so `permit_held` only clears
/// once the OS residency permit has actually been released.
struct PermitFlag(Arc<AtomicBool>);

impl PermitFlag {
    fn acquire(flag: Arc<AtomicBool>) -> Self {
        flag.store(true, Ordering::Release);
        Self(flag)
    }
}

impl Drop for PermitFlag {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct Lane {
    child: Child,
    _parent: Parent,
    pid: u32,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    dir: tempfile::TempDir,
    // Keep `permit` declared before `_permit_flag` so `Permit` drops first.
    permit: Option<Permit>,
    _permit_flag: Option<PermitFlag>,
    scene: Arc<tempfile::TempPath>,
    recipe: Recipe,
    ext_dirs: Vec<PathBuf>,
    slice_gen: u64,
    frames: u32,
    stderr: Option<child::StderrCapture>,
}

struct Running(Arc<AtomicBool>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct SpawnCtx {
    diagnostic: child::Diagnostic,
    exe: PathBuf,
    config: BaConfig,
    state: PathBuf,
    demand: fs::File,
    running: Arc<AtomicBool>,
    permit_held: Arc<AtomicBool>,
    ext_dirs: Vec<PathBuf>,
    sim_slice: (u64, Option<Arc<tempfile::TempPath>>),
}

impl SpawnCtx {
    fn busy_during_render(&self, gpu: bool) -> bool {
        ba_supervisor::farm::local_priority(&self.demand)
            || gpu_slot::farm_pressure(&self.config, gpu)
    }
}

impl Lane {
    async fn start(
        ctx: &SpawnCtx,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
    ) -> Result<Option<Self>> {
        let cfg = &ctx.config;
        let gpu = recipe.device != Device::Cpu;
        let (permit, permit_flag) = if gpu {
            let prefix = ba_supervisor::gpu_slot_prefix(cfg);
            let Some(p) = Permit::try_acquire_idle_capacity(cfg.max_gpu_sessions, &prefix)
                .map_err(anyhow::Error::msg)?
            else {
                return Ok(None);
            };
            // Mark permit_held immediately before linked::stage / resolve_pid so
            // 250 ms pressure ticks during startup never self-preempt.
            (Some(p), Some(PermitFlag::acquire(ctx.permit_held.clone())))
        } else {
            (None, None)
        };

        let dir = super::scratch::create(&ctx.state)?;
        let output_dir = dir.path().join("out");
        let input_path = dir.path().join("scene.blend");
        if tokio::fs::hard_link(&*scene, &input_path).await.is_err() {
            tokio::fs::copy(&*scene, &input_path).await?;
        }
        if ctx.sim_slice.0 != 0 {
            super::launcher::stage_sim_slice(&input_path, ctx.sim_slice.1.as_ref()).await?;
        }
        let lib = super::launcher::cycles_runtime_dir()?;
        let linked = super::linked::stage(&input_path, dir.path()).await?;
        let mut cmd = sandbox::command_with_tree(
            &ctx.exe,
            &lib,
            &input_path,
            &output_dir,
            recipe.device,
            linked,
        )?;
        sandbox::prepend_ext_dirs(&mut cmd, &ctx.ext_dirs);
        super::shader::apply_worker_kernel_cache(&mut cmd, cfg, &ctx.state, recipe.device);
        let mut command = Command::from(cmd);
        command
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let (mut child, parent) = spawn(command).await?;
        let mut stderr = child.stderr.take().map(child::StderrCapture::spawn);

        let stdout = child.stdout.take().context("reply pipe")?;
        let output = BufReader::new(stdout);
        let pid = match child.id().context("child exited before admission") {
            Ok(pid) => pid,
            Err(err) => {
                super::launcher::signal_process_group(&child, libc::SIGKILL);
                let _ = child.kill().await;
                if let Ok(status) = child.wait().await
                    && !status.success()
                {
                    return Err(ctx
                        .diagnostic
                        .exited(status, stderr.take(), false, false)
                        .await);
                }
                return Err(err);
            }
        };
        let input = child.stdin.take().context("input pipe")?;

        Ok(Some(Self {
            child,
            _parent: parent,
            pid,
            input,
            output,
            dir,
            permit,
            _permit_flag: permit_flag,
            scene,
            recipe,
            ext_dirs: ctx.ext_dirs.clone(),
            slice_gen: ctx.sim_slice.0,
            frames: 0,
            stderr,
        }))
    }

    fn matches(
        &mut self,
        scene: &Arc<tempfile::TempPath>,
        recipe: Recipe,
        ext_dirs: &[PathBuf],
    ) -> bool {
        Arc::ptr_eq(&self.scene, scene)
            && self.recipe == recipe
            && self.ext_dirs == ext_dirs
            && self.child.try_wait().ok().flatten().is_none()
    }

    fn pressure(&self) -> bool {
        self.permit
            .as_ref()
            .is_some_and(|p| p.requested() || p.contended())
    }

    async fn stop(&mut self) {
        super::launcher::kill_process_tree(&mut self.child).await;
        self.stderr.take();
    }

    async fn run(
        &mut self,
        ctx: &SpawnCtx,
        task: &Task,
        stop: CancellationToken,
    ) -> Result<Option<(Vec<u8>, Done)>> {
        if stop.is_cancelled() {
            self.stop().await;
            return Ok(None);
        }
        let out = self.dir.path().join("out");
        if self.frames > 0 {
            // Reset the pre-created frame inode in place so the sandboxed child
            // sees an empty regular file without needing unlink/truncate rights.
            sandbox::reset_output(&out)?;
        }
        if task.slice_gen != self.slice_gen {
            let input_path = self.dir.path().join("scene.blend");
            super::launcher::stage_sim_slice(&input_path, ctx.sim_slice.1.as_ref()).await?;
            self.slice_gen = task.slice_gen;
        }
        let gpu = task.recipe.device != Device::Cpu;
        let Some(slot) =
            gpu_slot::farm_try_acquire(&ctx.config, gpu, self.pid).map_err(anyhow::Error::msg)?
        else {
            return Ok(None);
        };
        let request = ba_protocol::encode_frame(task)?;
        let pressure = async {
            loop {
                tokio::time::sleep(Duration::from_millis(250)).await;
                if self
                    .permit
                    .as_ref()
                    .is_some_and(|p| p.requested() || p.contended())
                    || ctx.busy_during_render(gpu)
                {
                    break;
                }
            }
        };
        let exchange = async {
            let transfer = async {
                self.input.write_all(&request).await?;
                self.input.flush().await?;
                let len = self.output.read_u32().await?;
                ensure!((1..=2048).contains(&len), "bad Linux warm reply");
                let mut body = vec![0u8; len as usize];
                self.output.read_exact(&mut body).await?;
                Ok::<_, anyhow::Error>(body)
            };
            let body = match transfer.await {
                Ok(body) => body,
                Err(error)
                    if error.downcast_ref::<std::io::Error>().is_some_and(|e| {
                        matches!(
                            e.kind(),
                            std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::BrokenPipe
                        )
                    }) =>
                {
                    let status = self.child.wait().await?;
                    return Err(ctx
                        .diagnostic
                        .exited(status, self.stderr.take(), false, false)
                        .await);
                }
                Err(error) => return Err(error),
            };
            let reply: Done = serde_json::from_slice(&body)?;
            ensure!(
                reply.unit == task.unit && reply.ended_us >= reply.started_us,
                "invalid Linux warm receipt"
            );
            Ok::<_, anyhow::Error>(reply)
        };
        let result = tokio::select! {
            biased;
            _ = stop.cancelled() => Ok(None),
            _ = pressure => Ok(None),
            result = exchange => result.map(Some),
        };
        if !matches!(result, Ok(Some(_))) {
            // Always kill and reap BEFORE dropping `slot` (`FarmSlot`)!
            self.stop().await;
        }
        drop(slot);
        let Some(done) = result? else {
            return Ok(None);
        };
        let png = sandbox::read_output(&out)?;
        self.frames = self.frames.saturating_add(1);
        Ok(Some((png, done)))
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        super::launcher::signal_process_group(&self.child, libc::SIGKILL);
    }
}

impl Pool {
    pub fn holds_permit(&self) -> bool {
        self.permit_held.load(Ordering::Acquire)
    }

    pub fn pressure(&self) -> bool {
        self.lane
            .try_lock()
            .is_ok_and(|slot| slot.as_ref().is_some_and(Lane::pressure))
    }

    pub async fn retire(&self) {
        let mut slot = self.lane.lock().await;
        if let Some(mut lane) = slot.take() {
            lane.stop().await;
        }
    }

    pub async fn run(
        &self,
        launcher: &Launcher,
        scene: Arc<tempfile::TempPath>,
        task: Task,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        // Dropping this future immediately cancels `stop` while the spawned
        // supervisor task owns `reaping`, `Lane`, and `FarmSlot` until the
        // child is killed and reaped.
        let _cancel = stop.clone().drop_guard();
        let demand = launcher.demand.try_clone().map_err(|_| Reason::Failed)?;
        let ctx = SpawnCtx {
            diagnostic: launcher.diagnostic.clone(),
            exe: launcher.exe.clone(),
            config: launcher.config.clone(),
            state: launcher.state.clone(),
            demand,
            running: launcher.running.clone(),
            permit_held: self.permit_held.clone(),
            ext_dirs: launcher.ext_dirs.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            sim_slice: launcher.sim_slice.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        };
        let pool_lane = self.lane.clone();
        let reaping = launcher.reaping.clone().lock_owned().await;

        tokio::spawn(async move {
            let _reaping = reaping;
            // Take the lane out of `pool_lane` for the duration of the frame so
            // it can never remain stale/desynchronized on cancel or panic.
            let existing = { pool_lane.lock().await.take() };
            let mut lane = match existing {
                Some(mut prev) => {
                    if prev.matches(&scene, task.recipe, &ctx.ext_dirs) {
                        prev
                    } else {
                        prev.stop().await;
                        drop(prev);
                        if stop.is_cancelled() {
                            return Err(Reason::LocalPriority);
                        }
                        match Lane::start(&ctx, scene, task.recipe).await {
                            Ok(Some(fresh)) => fresh,
                            Ok(None) => return Err(Reason::LocalPriority),
                            Err(err) if super::launcher::disk_full(&err) => {
                                return Err(Reason::CacheFull);
                            }
                            Err(err) => {
                                eprintln!("ba-daemon: warm render lane start failed: {err:?}");
                                return Err(Reason::Failed);
                            }
                        }
                    }
                }
                None => {
                    if stop.is_cancelled() {
                        return Err(Reason::LocalPriority);
                    }
                    match Lane::start(&ctx, scene, task.recipe).await {
                        Ok(Some(fresh)) => fresh,
                        Ok(None) => return Err(Reason::LocalPriority),
                        Err(err) if super::launcher::disk_full(&err) => {
                            return Err(Reason::CacheFull);
                        }
                        Err(err) => {
                            eprintln!("ba-daemon: warm render lane start failed: {err:?}");
                            return Err(Reason::Failed);
                        }
                    }
                }
            };

            ctx.running.store(true, Ordering::Release);
            let _running = Running(ctx.running.clone());
            match lane.run(&ctx, &task, stop).await {
                Ok(Some((png, _done))) => {
                    *pool_lane.lock().await = Some(lane);
                    Ok(png)
                }
                Ok(None) => {
                    lane.stop().await;
                    Err(Reason::LocalPriority)
                }
                Err(err) => {
                    lane.stop().await;
                    if super::launcher::disk_full(&err) {
                        Err(Reason::CacheFull)
                    } else {
                        Err(err
                            .downcast_ref::<super::child::Failure>()
                            .map_or(Reason::Failed, |f| f.0))
                    }
                }
            }
        })
        .await
        .map_err(|_| Reason::Failed)?
    }
}

/// Linux delivers PR_SET_PDEATHSIG when the *thread* that forked exits.
/// A Tokio worker can be retired even while its runtime and the child are
/// healthy (e.g. following block_in_place during the kernel cache restore).
/// Keep the spawning thread alive exactly as long as this child. The thread
/// owns no child handle, so cancellation still kills and reaps normally.
pub(super) struct Parent(std::sync::mpsc::Sender<()>);

pub(super) async fn spawn(mut command: Command) -> Result<(Child, Parent)> {
    let handle = tokio::runtime::Handle::current();
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("render-parent".into())
        .spawn(move || {
            let child = {
                let _enter = handle.enter();
                command.spawn()
            };
            let (hold, done) = std::sync::mpsc::channel();
            let result = child.map(|child| (child, Parent(hold)));
            if tx.send(result).is_ok() {
                let _ = done.recv();
            }
        })?;
    Ok(rx.await??)
}

impl Drop for Parent {
    fn drop(&mut self) {
        let _ = self.0.send(());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parent_death_fence_tracks_lane_not_request_thread() -> Result<()> {
    use std::os::unix::process::ExitStatusExt;
    let mut cmd = Command::new("/bin/cat");
    cmd.kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::null());
    // SAFETY: prctl sets the calling child's process-local parent-death signal.
    unsafe {
        cmd.pre_exec(|| {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let handle = tokio::runtime::Handle::current();
    let (mut child, guard) = std::thread::spawn(move || handle.block_on(spawn(cmd)))
        .join()
        .unwrap()?;
    let _stdin = child.stdin.take();
    assert!(
        tokio::time::timeout(Duration::from_millis(80), child.wait())
            .await
            .is_err()
    );
    drop(guard);
    let status = tokio::time::timeout(Duration::from_secs(3), child.wait()).await??;
    assert_eq!(status.signal(), Some(libc::SIGKILL));
    Ok(())
}

#[tokio::test]
async fn lane_matches_rejects_changed_ext_dirs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let scene_file = tempfile::NamedTempFile::new_in(dir.path())?;
    let scene = Arc::new(scene_file.into_temp_path());
    let mut cmd = Command::new("/bin/cat");
    cmd.kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    let (mut child, parent) = spawn(cmd).await?;
    let pid = child.id().context("pid")?;
    let input = child.stdin.take().context("stdin")?;
    let output = BufReader::new(child.stdout.take().context("stdout")?);
    let recipe = Recipe {
        product: ba_farm::Product::Sequence,
        device: Device::Cpu,
        width: 16,
        height: 16,
        percentage: 100,
        samples: 1,
    };
    let ext_v1 = vec![PathBuf::from("/cache/ext/baku.demo/aaaa")];
    let ext_v2 = vec![PathBuf::from("/cache/ext/baku.demo/bbbb")];
    let mut lane = Lane {
        child,
        _parent: parent,
        pid,
        input,
        output,
        dir: tempfile::tempdir()?,
        permit: None,
        _permit_flag: None,
        scene: scene.clone(),
        recipe,
        ext_dirs: ext_v1.clone(),
        slice_gen: 0,
        frames: 1,
        stderr: None,
    };
    assert!(lane.matches(&scene, recipe, &ext_v1));
    assert!(!lane.matches(&scene, recipe, &ext_v2));
    assert!(!lane.matches(&scene, recipe, &[]));
    lane.stop().await;
    Ok(())
}
