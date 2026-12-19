//! One warm Metal process per sealed offer. All mutable resource decisions
//! are made here, outside Seatbelt. No live document or CAS is mounted.
use super::{child::Task, launcher::Launcher};
use anyhow::{Context, Result, ensure};
use ba_farm::{CancellationToken, Device, Recipe, Unit, sandbox, wire::Reason};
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
    input: ChildStdin,
    output: ChildStdout,
    dir: tempfile::TempDir,
    permit: Permit,
    sealed: Option<(Arc<tempfile::TempPath>, Recipe)>,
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
        let library = blender_sys::loaded_lib_path();
        let command = sandbox::command(
            &launcher.exe,
            library.parent().context("runtime")?,
            &scene,
            &dir.path().join("out"),
            Device::Metal,
        )?;
        let mut child = Command::from(command)
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(if cfg!(test) {
                Stdio::inherit()
            } else {
                Stdio::null()
            })
            .spawn()?;
        let input = child.stdin.take().context("input pipe")?;
        let output = child.stdout.take().context("reply pipe")?;
        Ok(Some(Self {
            child,
            input,
            output,
            dir,
            permit,
            sealed: None,
        }))
    }

    fn pressure(&self) -> bool {
        self.permit.requested() || self.permit.contended()
    }

    async fn stop(&mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }

    async fn run(
        &mut self,
        launcher: &Launcher,
        scene: Option<Arc<tempfile::TempPath>>,
        task: &Task,
        stop: CancellationToken,
    ) -> Result<Option<(Vec<u8>, Done)>> {
        let work = self.dir.path();
        if let Some(bytes) = scene {
            if let Some((previous, recipe)) = &self.sealed {
                ensure!(
                    Arc::ptr_eq(previous, &bytes) && *recipe == task.recipe,
                    "different sealed job"
                );
            } else {
                tokio::fs::copy(&*bytes, work.join("scene.blend")).await?;
                super::linked::stage(&work.join("scene.blend"), work).await?;
                self.sealed = Some((bytes, task.recipe));
            }
        } else {
            ensure!(task.probe && self.sealed.is_none(), "duplicate warmup");
        }
        let pid = self.child.id().context("child exited")?;
        let Some(slot) =
            gpu_slot::farm_try_acquire(&launcher.config, true, pid).map_err(anyhow::Error::msg)?
        else {
            return Ok(None);
        };
        let request = ba_protocol::encode_frame(task)?;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(600);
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
                    use std::os::unix::process::ExitStatusExt;
                    let status = self.child.wait().await?;
                    let code = status.code();
                    eprintln!(
                        "ba-daemon: {}",
                        super::child::exit_diagnostic(code, status.signal(), task.probe)
                    );
                    if !task.probe && code == Some(super::child::METAL_WATCHDOG) {
                        return Err(anyhow::anyhow!(super::child::MetalWatchdog));
                    }
                    return Err(super::child::exit_error(code, task.probe));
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
            _ = tokio::time::sleep_until(deadline) => Err(anyhow::anyhow!(super::child::Failure(Reason::RenderTimeout))),
            result = exchange => result.map(Some),
        };
        if !matches!(result, Ok(Some(_))) {
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
        }
        drop(slot);
        let Some(done) = result? else { return Ok(None) };
        let out = work.join("out");
        let png = sandbox::read_output(&out)?;
        fs::remove_file(out.join(sandbox::FRAME_FILE))?;
        Ok(Some((png, done)))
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
        if task.probe {
            self.retire().await;
        }
        let mut slot = self.lane.lock().await;
        if task.probe {
            slot.lane = Lane::start(launcher).map_err(|_| Reason::NoSandbox)?;
            if slot.lane.is_none() {
                return Err(Reason::LocalPriority);
            }
        } else if let Some(current_scene) = &scene {
            let same_offer = slot
                .offer_scene
                .as_ref()
                .is_some_and(|prev| Arc::ptr_eq(prev, current_scene));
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
            let lane = slot.lane.as_mut().ok_or(Reason::Warming)?;
            let result = lane
                .run(launcher, scene.clone(), &task, stop.clone())
                .await;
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
                    let Some(next_cap) = ba_commands::handlers::render::metal_watchdog::retry_tile_cap(
                        initial_tile_cap,
                        retry_index,
                    ) else {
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
                    match fresh.run(launcher, None, &probe, stop.clone()).await {
                        Ok(Some(_)) => {
                            slot.lane = Some(fresh);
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
