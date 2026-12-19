//! One-device physical verification. Both endpoints execute the production
//! launcher, but share one test-only mutex so the home and worker subprocesses
//! cannot hold two GPU contexts on the same card. No throughput claim.
use super::launcher::{Launcher, cohort};
use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Product, Recipe, Unit,
    broker::{Event, Home},
    endpoint::Network,
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::{BaConfig, farm::RunSpec};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    sync::Mutex,
    time::{sleep, timeout},
};

#[derive(Clone)]
struct SingleCard(Arc<Mutex<Launcher>>);

impl Renderer for SingleCard {
    // Worker::shutdown and offer completion reap the warm child through this.
    async fn retire(&self) {
        self.0.lock().await.retire().await
    }
    fn busy(&self) -> bool {
        false
    }
    async fn warmup(&self) -> Result<(), Reason> {
        self.0.lock().await.warmup().await
    }
    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let launcher = self.0.lock().await;
        if stop.is_cancelled() {
            return Err(Reason::Cancelled);
        }
        launcher.render(scene, recipe, unit, stop).await
    }
}

#[test]
#[ignore = "needs a built sibling ba-daemon; CPU preflight of the single-card harness"]
fn serialized_cpu_sequence() -> Result<()> {
    sequence(Device::Cpu)
}

#[test]
#[ignore = "requires one team GPU token; serializes all GPU-holding children"]
fn serialized_optix_sequence() -> Result<()> {
    reserved_sequence(Device::Optix)
}

#[test]
#[ignore = "requires one team GPU token; exercises the non-OptiX NVIDIA lane"]
fn serialized_cuda_sequence() -> Result<()> {
    reserved_sequence(Device::Cuda)
}

#[test]
#[ignore = "requires one AMD GPU and ROCm; also run with user namespaces disabled"]
fn hip_home_discovery_is_independent_of_worker_containment() -> Result<()> {
    let policy = super::Policy::default();
    let cfg = BaConfig::default();
    let home = policy.home_cohorts(&cfg, cohort)?;
    ensure!(
        home.iter().any(|c| c.device == Device::Hip),
        "Home skipped HIP"
    );
    let worker = policy.devices(&cfg)?;
    assert_eq!(
        worker.contains(&Device::Hip),
        ba_farm::sandbox::available(Device::Hip)
    );
    assert_eq!(worker.last(), Some(&Device::Cpu));
    Ok(())
}

#[test]
#[ignore = "requires one team GPU token; pins the AMD HIP lane to one worker offer"]
fn serialized_hip_sequence() -> Result<()> {
    let auto = super::Policy::default().devices(&BaConfig::default())?;
    ensure!(auto.contains(&Device::Hip), "AUTO discovery skipped HIP");
    reserved_sequence(Device::Hip)
}

fn reserved_sequence(device: Device) -> Result<()> {
    ensure!(
        std::env::var("BAKU_GPU").as_deref() == Ok("1")
            || std::env::var("GATE4_TOKENS").as_deref() == Ok("2"),
        "reserve GPU before this test"
    );
    sequence(device)
}

fn sequence(device: Device) -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path();
    let test = std::env::current_exe()?;
    let exe = std::env::var_os("BAKU_DAEMON_BIN")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            test.ancestors()
                .find(|p| p.ends_with("release") || p.ends_with("debug"))
                .map(|p| p.join("ba-daemon"))
        })
        .filter(|p| p.is_file())
        .context("build the matching ba-daemon first")?;
    ensure!(
        ba_farm::sandbox::available(device),
        "no verified containment"
    );
    // The editor only creates a sealed fixture. Neither it nor the broker
    // owns a GPU. All pixels are computed under the one physical reservation.
    let fixture = path.to_owned();
    let bytes = blender_sys::shared_engine(move |engine| {
        engine.file_reset(256, 144, 4, 24)?;
        let mut state = ba_commands::SessionState::new("farm-physical");
        let mut cfg = BaConfig::default();
        let specs = ba_spec::SpecRegistry::load_all();
        let handlers = ba_commands::HandlerRegistry::new();
        handlers
            .dispatch(
                "script.run",
                &serde_json::json!({"code":r#"
            const cam=D.objects.new("Cam",D.cameras.new("Cam"));
            C.scene.collection.objects.link(cam);
            cam.location=[4,-4,3];
            cam.rotation_euler=Vector([0,0,0]).sub(cam.location).to_track_quat("-Z","Y").to_euler();
            C.scene.camera=cam;
            C.scene.cycles.use_denoising=false;
            await bpy.ops.mesh.primitive_cube_add({size:1.4});
            const l=D.objects.new("Key",D.lights.new("Key","POINT"));
            C.scene.collection.objects.link(l);
            l.data.energy=800; l.location=[3,-2,4];
            return true;"#}),
                engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .map_err(|e| anyhow::anyhow!(e.message))?;
        engine.rna_set_str("scene.render.engine", "CYCLES")?;
        if matches!(device, Device::Optix | Device::Cuda) {
            // Only NVIDIA hosts can author the OptiX denoiser setting.
            engine.rna_set_str("scene.cycles.denoiser", "OPTIX")?;
            engine.rna_set_bool("scene.cycles.use_denoising", true)?;
        }
        engine.rna_set_str(
            "scene.cycles.device",
            if device == Device::Cpu { "CPU" } else { "GPU" },
        )?;
        ba_commands::render_export::seal(engine, &fixture).map_err(anyhow::Error::msg)
    })?;
    let cfg = BaConfig {
        max_gpu_sessions: 1,
        gpu_slots: 1,
        gpu_slot_prefix: Some(path.join("slots/gpu")),
        gpu_slots_for_cpu_renders: true,
        ..Default::default()
    };
    let lane = SingleCard(Arc::new(Mutex::new(Launcher {
        isolation: Default::default(),
        linux_pool: Default::default(),
        config: cfg,
        device,
        state: path.to_owned(),
        exe,
        running: Default::default(),
        ready: Default::default(),
        reaping: Default::default(),
        demand: ba_supervisor::farm::demand_file(path)?,
    })));
    let cohort = cohort(device, false)?;
    let recipe = Recipe {
        device,
        product: Product::Sequence,
        width: 256,
        height: 144,
        percentage: 100,
        samples: 4,
    };
    let mut spec = RunSpec {
        worker: None,
        calibration: Default::default(),
        session: "film".into(),
        job: Some("physical".into()),
        recipe,
        frames: vec![-2, 0, 2, 4, 6, 8],
        chunk_size: 1,
    };
    let generation = [3; 16];
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(3)
        .enable_all()
        .build()?;
    rt.block_on(async move {
        // Use the same admission and kernel gate for the local reference
        // and the remote render. A failed backend must not fall back to CPU.
        lane.warmup().await.map_err(|r|anyhow::anyhow!("contained reference failed: {r:?}"))?;
        let home=Home::new(Trust::open(&path.join("home"),Role::Home)?,path.join("journal"),vec![cohort])?;
        let server=home.listen(net).await?;
        let worker=Arc::new(Worker::bind(Trust::open(&path.join("worker"),Role::Worker)?,net,path.join("cas"),cohort,lane.clone()).await?);
        let ticket=home.host(worker.id(),generation,server.address()?)?.context("missing invite")?;
        let link=worker.connect(Some(&ticket.encode())).await?;
        let client=worker.clone();
        let serve=tokio::spawn(async move {client.serve(link).await});
        timeout(Duration::from_secs(15),async {
            while !home.ready(generation,device) {sleep(Duration::from_millis(10)).await;}
        }).await?;
        let staged = tempfile::NamedTempFile::new_in(path)?.into_temp_path();
        std::fs::write(&staged, &bytes)?;
        // HIP pins the whole sequence to one exact worker, so the home renders
        // nothing and a single sealed offer carries every frame.
        if device == Device::Hip {
            let id = worker.id().to_string();
            ensure!(home.exact_worker(&id, device), "HIP worker cohort is not exact");
            spec.worker = Some(id);
        }
        let mut run=home.start(spec,generation,bytes)?.context("farm stayed local")?;
        let scene=Arc::new(staged);
        let mut frames=std::collections::BTreeSet::new();
        let mut first = None;
        loop {
            match run.next().await? {
                Event::Complete=>break,
                Event::Render{attempt,unit}=>{
                    let start=Instant::now();
                    let rendering=lane.render(scene.clone(),recipe,unit,CancellationToken::new());
                    tokio::pin!(rendering);
                    let image=loop {
                        tokio::select! {
                            result=&mut rendering=>break result.map_err(|r|anyhow::anyhow!("home failed: {r:?}"))?,
                            _=sleep(Duration::from_secs(3))=>ensure!(run.renew(attempt),"lost local lease"),
                        }
                    };
                    run.rendered(attempt,unit,image,start.elapsed().as_millis() as u64).await?;
                }
                Event::Verified{unit,done,png,..}=>{
                    ba_farm::png::validate(&png,[256,144])?;
                    ensure!(frames.insert(unit.frame) && done as usize==frames.len(),"duplicate receipt");
                    if device == Device::Hip {
                        let hash = ba_farm::sha256(&png);
                        ensure!(*first.get_or_insert(hash) == hash, "static HIP frame changed");
                    }
                }
            }
        }
        let status=home.snapshot();
        let job=&status["jobs"][0];
        eprintln!("{}: {job}",device.backend());
        ensure!(frames.len() == 6 && job["retries"] == 0 && job["verified"] == 6, "incomplete run");
        if device == Device::Hip {
            ensure!(job["home_frames"] == 0 && job["cycles"] == device.backend()
                && job["lanes"][0]["verified"] == 6, "expected six remote HIP frames");
        } else {
            ensure!(job["home_frames"].as_u64().is_some_and(|n| (1..6).contains(&n)), "expected distributed commits");
        }
        drop(run);
        serve.abort();
        let _=serve.await;
        worker.shutdown().await?;
        server.shutdown().await
    })
}
