//! One warm Metal process, reused across scenes and offers. All mutable
//! resource decisions are made here, outside Seatbelt. No live document or
//! CAS is mounted: the child sees one private work directory whose sealed
//! scene and linked tree are replaced between offers, never the worker spool.
use super::{child::Task, launcher::Launcher};
use anyhow::{Context, Result, ensure};
use ba_farm::{CancellationToken, Device, Unit, sandbox, wire::Reason};
use ba_supervisor::{Permit, gpu_slot};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    fs,
    process::Stdio,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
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
struct PoolSlot {
    lane: Option<Lane>,
    offer_scene: Option<Arc<tempfile::TempPath>>,
    /// Reactive tile-size cap remembered only for the current sealed offer
    /// after an actual Metal watchdog reset.
    tile_cap: Option<i32>,
}

#[derive(Default)]
pub(super) struct Pool {
    // Retain the process across cancellation of an in-flight command.
    // Retirement always sees it and reaps it before the permit drops.
    lane: tokio::sync::Mutex<PoolSlot>,
    pub history: Arc<Mutex<VecDeque<Done>>>,
}

struct Lane {
    child: Child,
    stderr: Option<super::child::StderrCapture>,
    // A cancelled exchange still owns the child until retire() reaps it.
    admission: Option<gpu_slot::FarmSlot>,
    cache_key: Option<ba_farm::Hash>,
    input: ChildStdin,
    output: ChildStdout,
    dir: tempfile::TempDir,
    permit: Permit,
    /// Identity of the verified scene bytes currently staged in this private
    /// work directory. None right after a fresh probe, before the first scene.
    scene: Option<Arc<tempfile::TempPath>>,
    slice_gen: u64,
    ext_dirs: Vec<std::path::PathBuf>,
}

// Connection loss can drop the warm-up future while the Metal compiler
// is running. Restore the idle admission check even on that exit path.
struct Running<'a>(&'a AtomicBool);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Lane {
    fn start(launcher: &Launcher) -> Result<Option<Self>> {
        let cfg = &launcher.config;
        let prefix = ba_supervisor::gpu_slot_prefix(cfg);
        let Some(permit) = Permit::try_acquire_idle_capacity(cfg.max_gpu_sessions, &prefix)
            .map_err(anyhow::Error::msg)?
        else {
            return Ok(None);
        };
        let dir = super::scratch::create(&launcher.state)?;
        let scene = dir.path().join("scene.blend");
        fs::write(&scene, b"baku/reference/1")?;
        let library = super::launcher::cycles_runtime_dir()?;
        let budget = cfg.shader_cache_size;
        let ext_dirs = launcher.ext_dirs.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut command = sandbox::macos::command(
            &launcher.exe,
            &library,
            &scene,
            &dir.path().join("out"),
            Device::Metal,
            budget > 0,
        )?;
        sandbox::prepend_ext_dirs(&mut command, &ext_dirs);
        let persistent_cache = super::shader::apply_worker_kernel_cache(
            &mut command,
            cfg,
            &launcher.state,
            Device::Metal,
        );
        let cache_key = if let Some(root) = persistent_cache {
            let cache =
                ba_supervisor::ShaderCache::resolve(cfg, &ba_protocol::platform::runtime_dir());
            let _ = super::shader::repair_metal(&root.join("cycles"), &cache.root, budget);
            None
        } else if budget > 0 {
            let key = super::launcher::metal_cache_key()?;
            // Fallback when the persistent kernel cache directory is unavailable.
            super::shader::restore(
                &launcher.state,
                &dir.path().join("out/cache/cycles"),
                super::shader::METAL,
                budget,
                &key,
            );
            let cache =
                ba_supervisor::ShaderCache::resolve(cfg, &ba_protocol::platform::runtime_dir());
            let _ = super::shader::repair_metal(
                &dir.path().join("out/cache/cycles"),
                &cache.root,
                budget,
            );
            Some(key)
        } else {
            None
        };
        let mut child = Command::from(command)
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stderr = child.stderr.take().map(super::child::StderrCapture::spawn);
        let input = child.stdin.take().context("input pipe")?;
        let output = child.stdout.take().context("reply pipe")?;
        Ok(Some(Self {
            child,
            stderr,
            admission: None,
            cache_key,
            input,
            output,
            dir,
            permit,
            scene: None,
            slice_gen: 0,
            ext_dirs,
        }))
    }

    fn pressure(&self) -> bool {
        self.permit.requested() || self.permit.contended()
    }

    async fn stop(&mut self) {
        super::launcher::kill_process_tree(&mut self.child).await;
    }

    /// Replace the one private sealed input and its linked tree before the
    /// child is told to reopen. The old linked tree is removed first so even
    /// a malicious replacement cannot reach a sibling offer's assets through
    /// Seatbelt's fixed LINKED path. A failure here poisons this lane: the
    /// caller stops it and a later demand performs a true restart.
    async fn prepare_scene(&mut self, scene: &Arc<tempfile::TempPath>) -> Result<()> {
        let work = self.dir.path();
        let linked = work.join("linked");
        match tokio::fs::symlink_metadata(&linked).await {
            Ok(meta) => {
                ensure!(
                    meta.file_type().is_dir() && !meta.file_type().is_symlink(),
                    "invalid linked input tree"
                );
                tokio::fs::remove_dir_all(&linked).await?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let next = work.join("scene.next");
        match tokio::fs::remove_file(&next).await {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        tokio::fs::copy(&**scene, &next).await?;
        let metadata = tokio::fs::metadata(&next).await?;
        ensure!(
            metadata.is_file() && metadata.len() > 0 && metadata.len() <= ba_farm::MAX_SCENE as u64,
            "invalid sealed scene copy"
        );
        tokio::fs::rename(&next, work.join("scene.blend")).await?;
        super::linked::stage(&work.join("scene.blend"), work).await?;
        Ok(())
    }

    async fn run(
        &mut self,
        launcher: &Launcher,
        task: &Task,
        stop: CancellationToken,
    ) -> Result<Option<(Vec<u8>, Done)>> {
        if task.probe {
            ensure!(self.scene.is_none(), "duplicate warmup");
        } else {
            ensure!(self.scene.is_some(), "missing sealed scene");
        }
        let work = self.dir.path();
        let pid = self.child.id().context("child exited")?;
        ensure!(self.admission.is_none(), "interrupted Metal exchange");
        let Some(slot) =
            gpu_slot::farm_try_acquire(&launcher.config, true, pid).map_err(anyhow::Error::msg)?
        else {
            return Ok(None);
        };
        let request = ba_protocol::encode_frame(task)?;
        self.admission = Some(slot);
        let pressure = async {
            loop {
                tokio::time::sleep(Duration::from_millis(250)).await;
                if self.permit.requested()
                    || self.permit.contended()
                    || launcher.busy_during_render()
                {
                    break;
                }
            }
        };
        let exchange = async {
            let transfer = async {
                self.input.write_all(&request).await?;
                let len = self.output.read_u32().await?;
                ensure!((1..=2048).contains(&len), "bad Metal reply");
                let mut body = vec![0; len as usize];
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
                    if !task.probe && status.code() == Some(super::child::METAL_WATCHDOG) {
                        return Err(anyhow::anyhow!(super::child::MetalWatchdog));
                    }
                    return Err(launcher
                        .diagnostic
                        .exited(status, self.stderr.take(), false, task.probe)
                        .await);
                }
                Err(error) => return Err(error),
            };
            let reply: Done = serde_json::from_slice(&body)?;
            ensure!(
                reply.unit == task.unit && reply.ended_us >= reply.started_us,
                "invalid Metal receipt"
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
            super::launcher::kill_process_tree(&mut self.child).await;
        }
        self.admission = None;
        let Some(done) = result? else { return Ok(None) };
        let out = work.join("out");
        let png = sandbox::read_output(&out)?;
        if task.probe {
            if ba_farm::png::validate(&png, [64, 64]).is_ok() {
                if let Some(key) = self.cache_key
                    && super::shader::try_save_probe(
                        &launcher.state,
                        &out.join("cache/cycles"),
                        super::shader::METAL,
                        launcher.config.shader_cache_size,
                        &key,
                    )
                {
                    self.cache_key = None;
                }
            } else {
                self.cache_key = None;
            }
        }
        fs::remove_file(out.join(sandbox::FRAME_FILE))?;
        Ok(Some((png, done)))
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        super::launcher::signal_process_group(&self.child, libc::SIGKILL);
    }
}

impl Pool {
    pub fn pressure(&self) -> bool {
        self.lane
            .try_lock()
            .is_ok_and(|slot| slot.lane.as_ref().is_some_and(Lane::pressure))
    }

    pub async fn retire(&self) {
        let mut slot = self.lane.lock().await;
        if let Some(lane) = slot.lane.as_mut() {
            lane.stop().await;
            slot.lane = None;
        }
        slot.offer_scene = None;
        slot.tile_cap = None;
    }

    pub async fn run(
        &self,
        launcher: &Launcher,
        scene: Option<Arc<tempfile::TempPath>>,
        mut task: Task,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        if !task.probe && scene.is_none() {
            return Err(Reason::Failed);
        }
        let mut slot = self.lane.lock().await;
        if task.probe {
            if let Some(lane) = slot.lane.as_mut() {
                lane.stop().await;
            }
            *slot = PoolSlot::default();
            slot.lane = match Lane::start(launcher) {
                Ok(lane) => lane,
                Err(_) => {
                    launcher.ready.store(false, Ordering::Release);
                    return Err(Reason::NoSandbox);
                }
            };
            if slot.lane.is_none() {
                launcher.ready.store(false, Ordering::Release);
                return Err(Reason::LocalPriority);
            }
            task.reload = false;
        } else if let Some(current_scene) = &scene {
            let same_offer = slot
                .offer_scene
                .as_ref()
                .is_some_and(|prev| Arc::ptr_eq(prev, current_scene));
            let want_ext_dirs = launcher.ext_dirs.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if slot.lane.as_ref().is_some_and(|l| l.ext_dirs != want_ext_dirs) {
                if let Some(lane) = slot.lane.as_mut() {
                    lane.stop().await;
                }
                slot.lane = None;
                launcher.ready.store(false, Ordering::Release);
                return Err(Reason::Warming);
            }
            if !same_offer {
                slot.offer_scene = Some(Arc::clone(current_scene));
                slot.tile_cap = None;
            }
            task.tile_cap = slot.tile_cap;
        }
        let initial_tile_cap = task.tile_cap;
        let mut retry_index = 0usize;
        launcher.running.store(true, Ordering::Release);
        let _running = Running(&launcher.running);
        loop {
            if stop.is_cancelled() {
                if let Some(lane) = slot.lane.as_mut() {
                    lane.stop().await;
                }
                slot.lane = None;
                launcher.ready.store(false, Ordering::Release);
                return Err(Reason::LocalPriority);
            }
            let Some(lane) = slot.lane.as_mut() else {
                launcher.ready.store(false, Ordering::Release);
                return Err(Reason::Warming);
            };
            if !task.probe
                && lane.scene.is_none()
                && let Some(key) = lane.cache_key
                && super::shader::try_save_probe(
                    &launcher.state,
                    &lane.dir.path().join("out/cache/cycles"),
                    super::shader::METAL,
                    launcher.config.shader_cache_size,
                    &key,
                )
            {
                lane.cache_key = None;
            }
            if let Some(current_scene) = &scene {
                if !lane
                    .scene
                    .as_ref()
                    .is_some_and(|prev| Arc::ptr_eq(prev, current_scene))
                {
                    let replaced = lane.scene.is_some();
                    if let Err(error) = lane.prepare_scene(current_scene).await {
                        lane.stop().await;
                        slot.lane = None;
                        launcher.ready.store(false, Ordering::Release);
                        return Err(if super::launcher::disk_full(&error) {
                            Reason::CacheFull
                        } else {
                            Reason::Failed
                        });
                    }
                    lane.scene = Some(Arc::clone(current_scene));
                    lane.slice_gen = 0;
                    task.reload = replaced;
                } else {
                    task.reload = false;
                }
                let (want_gen, want_slice) = launcher
                    .sim_slice
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if want_gen != lane.slice_gen {
                    let input_path = lane.dir.path().join("scene.blend");
                    if let Err(error) =
                        super::launcher::stage_sim_slice(&input_path, want_slice.as_ref()).await
                    {
                        lane.stop().await;
                        slot.lane = None;
                        launcher.ready.store(false, Ordering::Release);
                        return Err(if super::launcher::disk_full(&error) {
                            Reason::CacheFull
                        } else {
                            Reason::Failed
                        });
                    }
                    lane.slice_gen = want_gen;
                }
                task.slice_gen = want_gen;
            } else {
                task.reload = false;
                task.slice_gen = 0;
            }
            let result = lane.run(launcher, &task, stop.clone()).await;
            match result {
                Ok(Some((bytes, done))) => {
                    if !task.probe {
                        slot.tile_cap = task.tile_cap;
                        let mut history = self.history.lock().unwrap();
                        history.push_back(done);
                        if history.len() > 48 {
                            history.pop_front();
                        }
                    }
                    return Ok(bytes);
                }
                Err(error)
                    if !task.probe
                        && !stop.is_cancelled()
                        && error.is::<super::child::MetalWatchdog>() =>
                {
                    lane.stop().await;
                    slot.lane = None;
                    launcher.ready.store(false, Ordering::Release);
                    let Some(next_cap) =
                        ba_commands::handlers::render::metal_watchdog::retry_tile_cap(
                            initial_tile_cap,
                            retry_index,
                        )
                    else {
                        return Err(Reason::CyclesRender);
                    };
                    eprintln!(
                        "[baku] farm Metal watchdog reset on frame {}; respawning child with tile_size={next_cap} (retry {})",
                        task.unit.frame,
                        retry_index + 1
                    );
                    retry_index += 1;
                    task.tile_cap = Some(next_cap);
                    let mut fresh = match Lane::start(launcher) {
                        Ok(Some(lane)) => lane,
                        Ok(None) => return Err(Reason::LocalPriority),
                        Err(_) => return Err(Reason::NoSandbox),
                    };
                    let probe = Task::probe(Device::Metal);
                    match fresh.run(launcher, &probe, stop.clone()).await {
                        Ok(Some(_)) => {
                            slot.lane = Some(fresh);
                            launcher.ready.store(true, Ordering::Release);
                            continue;
                        }
                        other => {
                            fresh.stop().await;
                            return Err(match other {
                                Err(err) if !err.is::<super::child::BackendUnavailable>() => {
                                    Reason::NoSandbox
                                }
                                Err(err) => err
                                    .downcast_ref::<super::child::Failure>()
                                    .map_or(Reason::Failed, |f| f.0),
                                Ok(_) => Reason::LocalPriority,
                            });
                        }
                    }
                }
                other => {
                    lane.stop().await;
                    slot.lane = None;
                    launcher.ready.store(false, Ordering::Release);
                    return Err(match other {
                        Err(error)
                            if task.probe && !error.is::<super::child::BackendUnavailable>() =>
                        {
                            Reason::NoSandbox
                        }
                        Err(error) if error.is::<super::child::MetalWatchdog>() => {
                            Reason::CyclesRender
                        }
                        Err(error) => error
                            .downcast_ref::<super::child::Failure>()
                            .map_or(Reason::Failed, |f| f.0),
                        Ok(_) => Reason::LocalPriority,
                    });
                }
            }
        }
    }
}


