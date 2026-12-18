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
pub(super) struct Pool {
    // Retain the process across cancellation of an in-flight command.
    // Retirement always sees it and reaps it before the permit drops.
    lane: tokio::sync::Mutex<Option<Lane>>,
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
                    return Err(super::child::exit_error(
                        self.child.wait().await?.code(),
                        task.probe,
                    ));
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
            .is_ok_and(|slot| slot.as_ref().is_some_and(Lane::pressure))
    }

    pub async fn retire(&self) {
        let mut slot = self.lane.lock().await;
        if let Some(lane) = slot.as_mut() {
            lane.stop().await;
            *slot = None;
        }
    }

    pub async fn run(
        &self,
        launcher: &Launcher,
        scene: Option<Arc<tempfile::TempPath>>,
        task: Task,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        if task.probe {
            self.retire().await;
        }
        let mut slot = self.lane.lock().await;
        if task.probe {
            *slot = Lane::start(launcher).map_err(|_| Reason::NoSandbox)?;
            if slot.is_none() {
                return Err(Reason::LocalPriority);
            }
        }
        let lane = slot.as_mut().ok_or(Reason::Warming)?;
        launcher.running.store(true, Ordering::Release);
        let _running = Running(&launcher.running);
        let result = lane.run(launcher, scene, &task, stop).await;
        match result {
            Ok(Some((bytes, done))) => {
                if !task.probe {
                    let mut history = self.history.lock().unwrap();
                    history.push_back(done);
                    if history.len() > 48 {
                        history.pop_front();
                    }
                }
                Ok(bytes)
            }
            other => {
                lane.stop().await;
                *slot = None;
                Err(match other {
                    Err(error) if task.probe && !error.is::<super::child::BackendUnavailable>() => {
                        Reason::NoSandbox
                    }
                    Err(error) => error
                        .downcast_ref::<super::child::Failure>()
                        .map_or(Reason::Failed, |f| f.0),
                    Ok(_) => Reason::LocalPriority,
                })
            }
        }
    }
}
