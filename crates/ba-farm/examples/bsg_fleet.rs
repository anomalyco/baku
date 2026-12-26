//! Paired LAN proof. Exchange the public ID then the private one-use invite via
//! stdin. stdout contains only the pairing line; metrics go to stderr.
use anyhow::{Context, Result, ensure};
use ba_farm::{
    Device, Product, Recipe,
    broker::{Cohort, Event, Home},
    bsg,
    cycles::CyclesRenderer,
    endpoint::Network,
    trust::{Role, Trust},
    worker::Worker,
};
use ba_protocol::farm::RunSpec;
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::time::{sleep, timeout};
const GENERATION: [u8; 16] = [19; 16];
const WAIT: Duration = Duration::from_secs(180);
fn cohort(device: Device) -> Cohort {
    Cohort {
        abi: bsg::SCHEMA_HASH,
        profile: ba_farm::sha256(device.backend().as_bytes()),
        device,
    }
}
fn send(line: &str) -> Result<()> {
    println!("{line}");
    io::stdout().flush()?;
    Ok(())
}
fn receive() -> Result<String> {
    let mut s = String::new();
    ensure!(io::stdin().read_line(&mut s)? > 0, "missing pairing line");
    Ok(s.trim().into())
}
async fn sequence(
    home: &Home,
    id: String,
    dir: &Path,
    device: Device,
    ocio: ba_farm::Hash,
) -> Result<()> {
    let backend = device.backend();
    let mut prev = 0;
    let mut cached = 0;
    for frame in 1..=4 {
        let peer = || {
            home.snapshot()["workers"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["id"] == id)
                .cloned()
        };
        timeout(WAIT, async {
            while !peer().is_some_and(|p| p["state"] == "idle") {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .context("waiting for credit")?;
        let spec = RunSpec {
            session: "fleet".into(),
            worker: Some(id.clone()),
            calibration: Default::default(),
            job: None,
            chunk_size: 1,
            frames: vec![frame],
            recipe: Recipe {
                device,
                product: Product::Sequence,
                width: 512,
                height: 512,
                percentage: 100,
                samples: 64,
            },
            extensions: Default::default(),
        };
        let desc = std::fs::read(dir.join(format!("{frame}.bsg")))?;
        let arena = std::fs::read(dir.join(format!("{frame}.bin")))?;
        let start = Instant::now();
        let mut run = home
            .start_bsg1(spec, GENERATION, &desc, &arena, ocio)?
            .context("incompatible lane")?;
        let Event::Verified { png, unit, .. } = timeout(WAIT, run.next()).await?? else {
            anyhow::bail!("no remote receipt");
        };
        ensure!(
            unit.frame == frame && matches!(timeout(WAIT, run.next()).await??, Event::Complete)
        );
        let elapsed = start.elapsed();
        drop(run);
        std::fs::write(dir.join(format!("{frame}.{backend}.png")), png)?;
        let p = peer().context("peer disconnected")?;
        let input = p["input_bytes_sent"].as_u64().unwrap();
        let hits = p["cache_hit_bytes"].as_u64().unwrap();
        let logical = (desc.len() + arena.len() + 24) as u64;
        let transferred = logical - (hits - cached);
        ensure!(
            transferred <= input - prev && (frame == 1 || transferred < 16384),
            "unexpected cold transfer"
        );
        eprintln!(
            "{backend} frame={frame} cas={transferred} total_input={} hits={} seconds={:.4}",
            input - prev,
            hits - cached,
            elapsed.as_secs_f64()
        );
        prev = input;
        cached = hits;
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let role = args.next().context("home WORKER DIR | metal WORKER")?;
    let exe = PathBuf::from(args.next().context("worker path")?).canonicalize()?;
    let device = if role == "home" {
        Device::Optix
    } else {
        ensure!(role == "metal");
        Device::Metal
    };
    let net = Network::default();
    let ocio = bsg::ocio_hash(&exe)?;
    let root = tempfile::tempdir()?;
    let root = root.path();
    let lane = Arc::new(
        Worker::bind(
            Trust::open(&root.join("worker"), Role::Worker)?,
            net,
            root.join("cas"),
            cohort(device),
            CyclesRenderer::new(exe, device.backend().into())?,
        )
        .await?,
    );
    if device == Device::Metal {
        send(&lane.id().to_string())?;
        let session = lane.connect(Some(&receive()?)).await?;
        let _ = timeout(Duration::from_secs(900), lane.serve(session)).await?;
        lane.shutdown().await?;
    } else {
        let dir = PathBuf::from(args.next().context("frames directory")?);
        let home = Home::new(
            Trust::open(&root.join("home"), Role::Home)?,
            root.join("jobs"),
            vec![cohort(device), cohort(Device::Metal)],
        )?;
        let server = home.listen(net).await?;
        let remote = receive()?.parse()?;
        let invite = |id| -> Result<String> {
            Ok(home
                .host(id, GENERATION, server.address()?)?
                .context("no invite")?
                .encode())
        };
        send(&invite(remote)?)?;
        let session = lane.connect(Some(&invite(lane.id())?)).await?;
        let peer = lane.clone();
        let task = tokio::spawn(async move { peer.serve(session).await });
        let start = Instant::now();
        tokio::try_join!(
            sequence(&home, lane.id().to_string(), &dir, device, ocio),
            sequence(&home, remote.to_string(), &dir, Device::Metal, ocio)
        )?;
        eprintln!(
            "8 receipts in {:.4}s, {:.4} frames/s",
            start.elapsed().as_secs_f64(),
            8. / start.elapsed().as_secs_f64()
        );
        lane.shutdown().await?;
        server.shutdown().await?;
        let _ = timeout(WAIT, task).await??;
    }
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::uninit();
        // SAFETY: getrusage fills the entire struct on success. The standalone
        // renderer is the only subprocess spawned by this worker.
        ensure!(unsafe { libc::getrusage(libc::RUSAGE_CHILDREN, usage.as_mut_ptr()) } == 0);
        let peak = unsafe { usage.assume_init() }.ru_maxrss;
        eprintln!(
            "{} child_peak_rss_bytes={}",
            device.backend(),
            if cfg!(target_os = "macos") {
                peak
            } else {
                peak * 1024
            }
        );
    }
    Ok(())
}
