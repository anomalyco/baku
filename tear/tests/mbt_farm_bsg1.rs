//! M-FARM-9..11. An independent writer, real FsStore, and the paired GPU
//! harness in `ba-farm/examples/bsg_fleet.rs` share only public farm APIs.
#[allow(dead_code)]
#[path = "../../native/ba-cycles-worker/tests/fixture.rs"]
mod fixture;
#[path = "../../native/ba-cycles-worker/tests/oracle.rs"]
mod oracle;

use anyhow::{Result, ensure};
use ba_farm::{
    Device, Product, Recipe, bsg,
    manifest::{CHUNK_SIZE, Manifest},
    store::Store,
};
use std::{collections::HashSet, fs, path::Path};

// UVs are per triangle corner.
fn mesh(name: &str) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    assert_eq!(name, "plane");
    (
        vec![-1., -1., 0., 1., -1., 0., 1., 1., 0., -1., 1., 0.],
        vec![0, 1, 2, 0, 2, 3],
        vec![0., 0., 1., 0., 1., 1., 0., 0., 1., 1., 0., 1.],
    )
}

fn recipe() -> Recipe {
    Recipe {
        device: Device::Cpu,
        product: Product::Sequence,
        width: 64,
        height: 64,
        percentage: 100,
        samples: 64,
    }
}

fn scene(dir: &Path, revision: u64) -> Result<Vec<u8>> {
    fixture::live(dir, revision, 0., revision as f32 * 0.05, 0., 0., 2);
    bsg::pack(
        &fs::read(dir.join("scene.bsg"))?,
        &fs::read(dir.join("scene.bin"))?,
    )
}

#[tokio::test]
async fn revisions_transfer_only_new_leaves() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let store = Store::open(&dir.path().join("cas")).await?;
    let mut known = HashSet::new();
    let mut previous = None;
    for revision in 1..=4 {
        let data = scene(dir.path(), revision)?;
        let manifest = Manifest::from_bsg1(&data, recipe(), [7; 32])?;
        let encoded = manifest.encode()?;
        assert_eq!(encoded[0], 4);
        let table = Manifest::decode(&encoded)?;
        assert_eq!(table.bsg1_ocio(), Some([7; 32]));
        let mut received = 0;
        let mut assembled = Vec::new();
        for (i, leaf) in table.chunks.iter().enumerate() {
            assert!((1..=CHUNK_SIZE).contains(&leaf.len));
            let cached = store.get(leaf).await?;
            assert_eq!(cached.is_some(), known.contains(leaf));
            if let Some(bytes) = cached {
                assembled.extend(bytes);
            } else {
                let bytes = manifest.chunk(i as u32, &data)?;
                store.put(leaf, bytes).await?;
                known.insert(*leaf);
                received += bytes.len();
                assembled.extend(bytes);
            }
        }
        table.verify(&assembled)?;
        assert_eq!(assembled, data);
        assert_ne!(previous.replace(table.sha256), Some(table.sha256));
        if revision > 1 {
            assert!((1..16 * 1024).contains(&received), "{received} bytes");
            assert!(received < data.len() / 2);
        }
        assert_eq!(store.stats().await.pinned, 0);
    }
    store.close().await
}

#[test]
fn corruption_and_legacy_separation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut data = scene(dir.path(), 1)?;
    let table = Manifest::from_bsg1(&data, recipe(), [7; 32])?;
    let leaf = table.chunks.last().unwrap();
    let bytes = table.chunk((table.chunks.len() - 1) as u32, &data)?;
    let mut wrong = *leaf;
    wrong.sha256[0] ^= 1;
    assert!(wrong.check(bytes).is_err());
    wrong = *leaf;
    wrong.blake3[0] ^= 1;
    assert!(wrong.check(bytes).is_err());
    *data.last_mut().unwrap() ^= 1;
    assert!(table.verify(&data).is_err());
    assert!(Manifest::from_bsg1(&data, recipe(), [7; 32]).is_err());
    let legacy = Manifest::from_bytes(b"BLENDER-v300", recipe())?.encode()?;
    assert_eq!(legacy[0], 1);
    assert!(Manifest::decode(&legacy)?.bsg1_ocio().is_none());
    Ok(())
}

/// The fleet harness writes PNGs only after the home commits a worker result.
/// Compare RGB, not the constant alpha channel, and reject a frozen animation.
#[test]
#[ignore = "requires BSG_FLEET_DIR with dev-77 oracles and both fleet receipts"]
fn fleet_matches_dev77() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("BSG_FLEET_DIR")?);
    let mut previous = None;
    for frame in 1..=4 {
        let oracle = image::open(dir.join(format!("{frame}.png")))?.to_rgb8();
        ensure!(previous.as_ref() != Some(&oracle), "frozen frame {frame}");
        for backend in ["OPTIX", "METAL"] {
            let actual = image::open(dir.join(format!("{frame}.{backend}.png")))?.to_rgb8();
            ensure!(oracle.dimensions() == actual.dimensions());
            let mse = oracle
                .as_raw()
                .iter()
                .zip(actual.as_raw())
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum::<f64>()
                / oracle.as_raw().len() as f64;
            let psnr = 10. * (255_f64.powi(2) / mse).log10();
            eprintln!("{backend} frame {frame}: {psnr:.4} dB");
            ensure!(psnr >= 60., "parity failed for {backend} frame {frame}");
        }
        previous = Some(oracle);
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn crash_fences_a_real_native_lease() -> Result<()> {
    use ba_farm::{
        broker::{Cohort, Home},
        cycles::CyclesRenderer,
        endpoint::Network,
        trust::{Role, Trust},
        wire::Reason,
        worker::{Renderer, Worker},
    };
    use ba_protocol::farm::RunSpec;
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::{os::unix::fs::PermissionsExt, sync::Arc, time::Duration};
    use tokio::time::timeout;

    // A retired lane must be probed again before advertising new credit.
    struct Probed(CyclesRenderer, AtomicBool);
    impl Renderer for Probed {
        fn busy(&self) -> bool {
            false
        }
        fn bsg1(&self) -> Option<bsg::Capabilities> {
            self.0.bsg1()
        }
        async fn warmup(&self) -> Result<(), Reason> {
            self.0.warmup().await?;
            self.1.store(true, SeqCst);
            Ok(())
        }
        async fn retire(&self) {
            self.1.store(false, SeqCst);
            self.0.retire().await;
        }
        async fn render(
            &self,
            scene: Arc<tempfile::TempPath>,
            recipe: Recipe,
            unit: ba_farm::Unit,
            stop: ba_farm::CancellationToken,
        ) -> Result<Vec<u8>, Reason> {
            assert!(self.1.load(SeqCst), "credit without a fresh probe");
            self.0.render(scene, recipe, unit, stop).await
        }
    }
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let exe = root.join("crash");
    // Die only after receiving a real serve request. Record the pid so that
    // a failure to start the subprocess cannot look like a passing crash test.
    fs::write(
        &exe,
        "#!/bin/sh\nread -r request || exit 2\necho $$ > \"${0%/*}/pid\"\nkill -KILL $$\n",
    )?;
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o700))?;
    let net = Network {
        loopback: true,
        ..Default::default()
    };
    let cpu = Cohort {
        abi: [4; 32],
        profile: [6; 32],
        device: Device::Cpu,
    };
    let home = Home::new(
        Trust::open(&root.join("home"), Role::Home)?,
        root.join("jobs"),
        vec![cpu],
    )?;
    let server = home.listen(net).await?;
    let cas = root.join("cas");
    fs::create_dir(root.join("colormanagement"))?;
    fs::write(root.join("colormanagement/config.ocio"), "test")?;
    let ocio = bsg::ocio_hash(&exe)?;
    let worker = Arc::new(
        Worker::bind(
            Trust::open(&root.join("worker"), Role::Worker)?,
            net,
            cas.clone(),
            cpu,
            Probed(
                CyclesRenderer::new(exe, "CPU".into())?,
                AtomicBool::new(false),
            ),
        )
        .await?,
    );
    let generation = [2; 16];
    let invite = home
        .host(worker.id(), generation, server.address()?)?
        .unwrap();
    let session = worker.connect(Some(&invite.encode())).await?;
    let peer = worker.clone();
    let task = tokio::spawn(async move { peer.serve(session).await });
    let wait = Duration::from_secs(20);
    let idle = || async {
        timeout(wait, async {
            while home.snapshot()["workers"][1]["state"] != "idle" {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
    };
    idle().await?;
    let spec = RunSpec {
        session: "animation".into(),
        job: None,
        worker: Some(worker.id().to_string()),
        calibration: Default::default(),
        frames: vec![1],
        chunk_size: 1,
        recipe: recipe(),
    };
    assert!(
        home.start(spec.clone(), generation, b"BLENDER".to_vec())?
            .is_none()
    );
    for revision in 1..=2 {
        let packed = scene(root, revision)?;
        let (desc, arena) = bsg::unpack(&packed)?;
        assert!(
            home.start_bsg1(spec.clone(), generation, desc, arena, [9; 32])?
                .is_none()
        );
        let mut run = home
            .start_bsg1(spec.clone(), generation, desc, arena, ocio)?
            .unwrap();
        assert!(timeout(wait, run.next()).await?.is_err());
        drop(run);
        idle().await?;
        let pid: i32 = fs::read_to_string(root.join("pid"))?.trim().parse()?;
        fs::remove_file(root.join("pid"))?;
        // SAFETY: signal zero only queries process existence.
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        assert_eq!(
            home.snapshot()["workers"][1]["leased"],
            serde_json::json!([])
        );
        timeout(wait, home.drain()).await?;
        assert_eq!(home.snapshot()["jobs"][0]["in_flight"], 0);
        assert!(
            !fs::read_dir(&cas)?
                .flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with("scene-"))
        );
        #[cfg(target_os = "linux")]
        for entry in fs::read_dir("/proc/self/fd")? {
            if let Ok(target) = fs::read_link(entry?.path()) {
                assert!(
                    !target.starts_with(&cas) || !target.to_string_lossy().contains("/scene-"),
                    "leaked spool FD: {target:?}"
                );
            }
        }
        assert_eq!(worker.cache_pins().await, 0);
    }
    worker.shutdown().await?;
    let _ = timeout(wait, task).await??;
    server.shutdown().await
}

/// Run in a fresh test process per frame using the dev-77 runtime. Only
/// the oracle process links the authoring engine; the fleet driver never does.
#[test]
#[ignore = "requires dev-77 runtime, BSG_FLEET_DIR and BSG_FRAME=1..4"]
fn make_dev77_reference() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("BSG_FLEET_DIR")?);
    fs::create_dir_all(&dir)?;
    let dir = dir.canonicalize()?;
    let frame: u64 = std::env::var("BSG_FRAME")?.parse()?;
    ensure!((1..=4).contains(&frame));
    let shift = (frame as f32 - 2.5) * 0.25;
    let mut state = 12345_u32;
    image::RgbImage::from_fn(1536, 1536, |x, y| {
        // A deterministic dithered texture spanning a full leaf plus a tail.
        let mut noise = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state & 63) as u8
        };
        image::Rgb([
            (x / 8) as u8 + noise(),
            (y / 8) as u8 + noise(),
            if (x / 192 + y / 192) % 2 == 0 {
                32
            } else {
                160
            } + noise(),
        ])
    })
    .save(dir.join("texture.png"))?;
    fixture::farm_frame(&dir, frame, shift);
    for ext in ["bin", "bsg"] {
        fs::copy(
            dir.join(format!("scene.{ext}")),
            dir.join(format!("{frame}.{ext}")),
        )?;
    }
    oracle::render_position(&dir, "plane", "OPTIX", false, 64, shift);
    fs::copy(dir.join("oracle.png"), dir.join(format!("{frame}.png")))?;
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn aborting_a_live_request_reaps_before_reuse() -> Result<()> {
    use ba_farm::{CancellationToken, Unit, cycles::CyclesRenderer, worker::Renderer};
    use std::{os::unix::fs::PermissionsExt, sync::Arc, time::Duration};
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let spool = root.join("spool");
    fs::create_dir(&spool)?;
    fs::create_dir(root.join("colormanagement"))?;
    fs::write(root.join("colormanagement/config.ocio"), "test")?;
    let exe = root.join("hold");
    fs::write(
        &exe,
        r#"#!/bin/sh
read -r request || exit 2
echo "$request" > "${0%/*}/line"
echo "$$" > "${0%/*}/pid"
read -r next
"#,
    )?;
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o700))?;
    let renderer = Arc::new(CyclesRenderer::new(exe, "CPU".into())?);
    let path = tempfile::NamedTempFile::new_in(&spool)?.into_temp_path();
    fs::write(&path, scene(root, 1)?)?;
    let active = renderer.clone();
    let task = tokio::spawn(async move {
        active
            .render(
                Arc::new(path),
                recipe(),
                Unit {
                    frame: 1,
                    ordinal: 0,
                    recipe_index: 0,
                },
                CancellationToken::new(),
            )
            .await
    });
    let pid = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(text) = fs::read_to_string(root.join("pid"))
                && let Ok(pid) = text.trim().parse::<i32>()
            {
                break pid;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await?;
    let msg: serde_json::Value = serde_json::from_slice(&fs::read(root.join("line"))?)?;
    for key in ["bsg_path", "arena_path"] {
        let path = Path::new(msg[key].as_str().unwrap());
        assert!(path.starts_with(spool.canonicalize()?));
        assert!(path.metadata()?.permissions().readonly());
    }
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    // SAFETY: signal zero only queries process existence.
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    );
    assert_eq!(fs::read_dir(&spool)?.count(), 0);
    renderer.retire().await;
    Ok(())
}
