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
        let command = sandbox::macos::command(
            &launcher.exe,
            &library,
            &scene,
            &dir.path().join("out"),
            Device::Metal,
            budget > 0,
        )?;
        let cache_key = if budget > 0 {
            let key = super::launcher::metal_cache_key()?;
            // A restored snapshot still gets refreshed after the trusted
            // probe: background specialization may have completed expensive
            // pipelines that an older persisted generation did not contain.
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
        // The first factory probe also serializes the generic pipelines.
        // Under compiler contention that one-time build can exceed 600 s.
        let budget = if task.probe { 1200 } else { 600 };
        let deadline = tokio::time::Instant::now() + Duration::from_secs(budget);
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
            _ = tokio::time::sleep_until(deadline) => Err(anyhow::anyhow!(super::child::Failure(Reason::RenderTimeout))),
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
                    task.reload = replaced;
                } else {
                    task.reload = false;
                }
            } else {
                task.reload = false;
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

/// P-FR-3: start from an empty worker state. Kill the first child after
/// its verified probe, discard the launcher, and time a genuine cold PID.
#[cfg(all(test, feature = "script"))]
#[tokio::test]
#[ignore = "requires isolated Metal test capacity and BA_METAL_DAEMON"]
async fn metal_probe_survives_sigkill() -> Result<()> {
    use ba_farm::worker::Renderer;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().canonicalize()?;
    if let Some(seed) = std::env::var_os("BA_METAL_PROBE_SEED") {
        let key = super::launcher::metal_cache_key()?;
        super::shader::save_probe(
            &root,
            std::path::Path::new(&seed),
            super::shader::METAL,
            512 << 20,
            &key,
        );
    }
    let mut previous = None;
    for round in 0..2 {
        let mut config = ba_protocol::BaConfig::default();
        if round == 0 {
            config.cache_dir = std::env::var_os("BAKU_CACHE_DIR").map(Into::into);
        }
        let mut launcher = super::worker_launcher(&root, &root, config, Device::Metal)?;
        launcher.exe = std::path::PathBuf::from(
            std::env::var_os("BA_METAL_DAEMON").context("BA_METAL_DAEMON")?,
        )
        .canonicalize()?;
        let start = std::time::Instant::now();
        launcher
            .warmup()
            .await
            .map_err(|e| anyhow::anyhow!("probe: {e:?}"))?;
        let elapsed = start.elapsed();
        let mut slot = launcher.pool.lane.lock().await;
        let child = &mut slot.lane.as_mut().unwrap().child;
        let pid = child.id().unwrap();
        eprintln!("P-FR-3 round={round} pid={pid} warmup={elapsed:?}");
        assert_ne!(previous, Some(pid));
        previous = Some(pid);
        child.kill().await?;
        drop(slot);
        launcher.retire().await;
        // The marker can only be published with non-empty generic binaries.
        assert!(root.join("cycles-metal-cache/data/kernels").is_dir());
        assert!(root.join("cycles-metal-cache/version").is_file());
        let mut stack = vec![root.join("cycles-metal-cache/data/kernels")];
        let mut bins = Vec::new();
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(dir)? {
                let path = entry?.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "bin") {
                    bins.push(path);
                }
            }
        }
        let generic = bins
            .iter()
            .filter(|p| p.parent().is_some_and(|p| p.ends_with("PSO_GENERIC")))
            .count();
        eprintln!("archive: {} binaries ({generic} generic)", bins.len());
        for shader in ["integrator_shade_shadow", "integrator_shade_surface"] {
            ensure!(
                bins.iter()
                    .any(|p| p.components().any(|v| v.as_os_str() == shader)),
                "missing {shader}"
            );
        }
        if round == 1 {
            ensure!(elapsed < Duration::from_secs(25), "cold restart");
        }
    }
    Ok(())
}

/// P-CH-5 physical check: both real sealed inputs must be reopened by the
/// same Seatbelt child. Run alone with BA_METAL_DAEMON set to the sibling
/// ba-daemon binary and a free Metal slot.
#[cfg(all(test, feature = "script"))]
#[tokio::test]
#[ignore = "requires isolated Metal test capacity and BA_METAL_DAEMON"]
async fn retained_child_reopens_distinct_sealed_inputs() -> Result<()> {
    use ba_commands::{HandlerRegistry, SessionState, render_export};
    use ba_farm::{Product, Recipe, worker::Renderer};
    use serde_json::json;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().canonicalize()?;
    let mut launcher = super::worker_launcher(&root, &root, Default::default(), Device::Metal)?;
    launcher.exe =
        std::path::PathBuf::from(std::env::var_os("BA_METAL_DAEMON").context("BA_METAL_DAEMON")?)
            .canonicalize()?;
    let scenes = {
        let mut engine = ba_commands::NativeEngine::init_default(false)?;
        let registry = HandlerRegistry::new();
        let specs = ba_spec::SpecRegistry::load_all();
        let mut scenes = vec![];
        for transparent in [false, true] {
            engine.file_reset(64, 64, 1, 24)?;
            registry
                .dispatch(
                    "script.run",
                    &json!({"params":{"transparent":transparent}, "code":r#"
                const sc=C.scene;
                sc.render.engine='CYCLES';
                sc.cycles.device='GPU';
                sc.cycles.use_denoising=false;
                sc.render.film_transparent=params.transparent;
                sc.render.image_settings.file_format='PNG';
                sc.render.image_settings.color_mode='RGBA';
                const cam=D.objects.new('Cam',D.cameras.new('Cam'));
                sc.collection.objects.link(cam);
                sc.camera=cam;
                return true;"#}),
                    &mut engine,
                    &mut SessionState::new("metal-reload"),
                    &mut Default::default(),
                    &specs,
                )
                .unwrap();
            let bytes = render_export::seal_detailed(&engine, &root)?;
            let path = tempfile::NamedTempFile::new_in(&root)?.into_temp_path();
            fs::write(&path, bytes)?;
            scenes.push(Arc::new(path));
        }
        scenes
    };
    launcher
        .warmup()
        .await
        .map_err(|e| anyhow::anyhow!("probe: {e:?}"))?;
    let pid = || {
        launcher
            .pool
            .lane
            .try_lock()
            .unwrap()
            .lane
            .as_ref()
            .unwrap()
            .child
            .id()
            .unwrap()
    };
    let original = pid();
    let recipe = Recipe {
        product: Product::Sequence,
        device: Device::Metal,
        width: 64,
        height: 64,
        percentage: 100,
        samples: 1,
    };
    let unit = Unit {
        ordinal: 0,
        frame: 1,
        recipe_index: 0,
    };
    for i in [0, 1, 0] {
        let bytes = launcher
            .render(scenes[i].clone(), recipe, unit, CancellationToken::new())
            .await
            .map_err(|e| anyhow::anyhow!("render {i}: {e:?}"))?;
        assert_eq!(pid(), original);
        assert!(launcher.warm_after_offer());
        let pixels = image::load_from_memory(&bytes)?.to_rgba8();
        assert_eq!(pixels.get_pixel(0, 0).0[3], if i == 0 { 255 } else { 0 });
        eprintln!("P-CH-5 Metal pid {original}, scene {i}, verified alpha");
    }
    launcher.retire().await;
    Ok(())
}
