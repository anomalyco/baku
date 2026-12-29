//! End-to-end loopback and unit tests for generic farm extension capability
//! advertisement, deterministic BLAKE3 bundling, single-upload + P2P swarm
//! distribution, real native v2 extension loading/execution on workers,
//! 5-step automatic resolution (including public HTTP provenance), and strict
//! fail-fast preflight.

use anyhow::{Context, Result};
use ba_ext::native_v2::{NativeExtRegistry, decode_eval_v2, target_lib_filenames};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{Cohort, Event, Home},
    endpoint::Network,
    ext::{
        ExtBundleKind, ExtCaps, ExtProvenance, ExtRequirement, ExtRunSpec, ExtSource,
        ExtSourcesConfig, InstalledExt, MissingExtensionsError, ResolveOptions,
        cached_ext_build_dir, cached_ext_dir, discover_host_caps, find_cached_ext_dir,
        hash_binary_dir, host_target_abi, host_target_triple, is_blood_available, pack_binary_dir,
        pack_source_dir,
        probe_shared_library, resolve_for_targets, unpack_and_cache,
    },
    sandbox,
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::RunSpec;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{Read, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
    time::Duration,
};
use tokio::time::{sleep, timeout};

const LAN: Network = Network {
    relay: false,
    mdns: false,
    loopback: true,
};
const CPU: Cohort = Cohort {
    abi: [11; 32],
    profile: [22; 32],
    device: Device::Cpu,
};
const GENERATION: Id = [7; 16];
const WAIT: Duration = Duration::from_secs(20);

fn pixels(n: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut e = png::Encoder::new(&mut bytes, 16, 16);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()
            .unwrap()
            .write_image_data(&[n as u8, 41, 53, 255].repeat(256))
            .unwrap();
    }
    bytes
}

fn make_scene(tag: u8) -> Vec<u8> {
    let mut data = vec![tag; 40_000];
    data[0..7].copy_from_slice(b"BLENDER");
    data
}

fn make_spec(frames: Vec<i32>, extensions: ExtRunSpec) -> RunSpec {
    RunSpec {
        worker: None,
        calibration: Default::default(),
        session: "shot".into(),
        job: Some("job-ext-1".into()),
        recipe: Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 16,
            height: 16,
            percentage: 100,
            samples: 4,
        },
        frames,
        chunk_size: 1,
        extensions,
    }
}

async fn wait(f: impl Fn() -> bool) -> Result<()> {
    timeout(WAIT, async {
        while !f() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("timed out waiting for farm condition")
}

#[cfg(unix)]
fn blood_version(path: &Path) -> (u32, u32, u32) {
    let out = Command::new(path)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {} --version: {e}", path.display()));
    assert!(
        out.status.success(),
        "{} --version failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("blood "))
        .unwrap_or_else(|| panic!("unexpected blood --version output: {text:?}"));
    let token = line
        .trim_start_matches("blood")
        .split_whitespace()
        .next()
        .expect("missing version token");
    let mut parts = token.split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("major version");
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .expect("minor version");
    let patch = parts
        .next()
        .map(|s| s.split(|c: char| !c.is_ascii_digit()).next().unwrap_or(""))
        .and_then(|s| s.parse::<u32>().ok())
        .expect("patch version");
    (major, minor, patch)
}

#[cfg(unix)]
fn find_blood() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        assert!(
            path.is_file(),
            "BLOOD_BIN points to a missing file: {}",
            path.display()
        );
        let version = blood_version(&path);
        assert!(
            version >= (0, 0, 26),
            "BLOOD_BIN {} is blood {}.{}.{}, require >= 0.0.26",
            path.display(),
            version.0,
            version.1,
            version.2
        );
        return Some(path);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let candidate = dir.join(if cfg!(windows) { "blood.exe" } else { "blood" });
        if candidate.is_file() && blood_version(&candidate) >= (0, 0, 26) {
            return Some(candidate);
        }
    }
    None
}

/// Compile the pure-Blood `ba-ext` v3 `test_ext` fixture into `out_dir/test_ext`
/// along with an `assets/marker.bin` file (and optional extra asset payload).
#[cfg(unix)]
fn compile_real_test_ext(out_dir: &Path, extra_asset_bytes: usize) -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ext_crate = manifest_dir.parent().unwrap().join("ba-ext");
    let src_dir = ext_crate.join("testdata").join("test_ext");
    let ext_dir = out_dir.join("test_ext");
    std::fs::create_dir_all(ext_dir.join("assets")).unwrap();
    std::fs::create_dir_all(ext_dir.join("src")).unwrap();
    std::fs::copy(
        src_dir.join("extension.toml"),
        ext_dir.join("extension.toml"),
    )
    .unwrap();
    std::fs::copy(src_dir.join("package.blood"), ext_dir.join("package.blood")).unwrap();
    std::fs::copy(
        src_dir.join("src/test_ext.blood"),
        ext_dir.join("src/test_ext.blood"),
    )
    .unwrap();
    std::fs::write(ext_dir.join("assets/marker.bin"), b"BAKU_EXT_ASSET_OK").unwrap();
    if extra_asset_bytes > 0 {
        let mut blob = vec![0u8; extra_asset_bytes];
        for (i, b) in blob.iter_mut().enumerate() {
            *b = ((i * 31 + 17) & 0xff) as u8;
        }
        std::fs::write(ext_dir.join("assets/weights.bin"), blob).unwrap();
    }
    let blood = find_blood().expect("blood >= 0.0.26 is required to compile test_ext");
    let target = host_target_triple();
    let filename = target_lib_filenames("baku_test_ext", &target)
        .into_iter()
        .next()
        .expect("host target library filename");
    let out_lib = ext_dir.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(out_lib.parent().unwrap()).unwrap();
    let output = Command::new(&blood)
        .args([
            "--no-color",
            "build",
            "test_ext",
            "--release",
            "--emit",
            "cdylib",
            "-o",
        ])
        .arg(&out_lib)
        .current_dir(&ext_dir)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .expect("spawn blood build");
    assert!(
        output.status.success(),
        "failed to compile pure-Blood test_ext:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
    ext_dir
}

#[derive(Default)]
struct ExtCheckingState {
    ext_dirs: Mutex<Vec<PathBuf>>,
    seen_ext_dirs: Mutex<Vec<PathBuf>>,
    expected_scene: Mutex<Vec<u8>>,
    calls: AtomicUsize,
    eval_verts: AtomicUsize,
    errors: Mutex<Vec<String>>,
    require_test_ext: bool,
}

struct ExtCheckingRenderer(Arc<ExtCheckingState>);

impl Renderer for ExtCheckingRenderer {
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        if !dirs.is_empty() {
            *self.0.seen_ext_dirs.lock().unwrap() = dirs.clone();
        }
        *self.0.ext_dirs.lock().unwrap() = dirs;
    }

    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        _recipe: Recipe,
        unit: Unit,
        _stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        self.0.calls.fetch_add(1, SeqCst);
        let actual_scene = std::fs::read(&*scene).map_err(|_| Reason::Failed)?;
        let expected = self.0.expected_scene.lock().unwrap().clone();
        if !expected.is_empty() && actual_scene != expected {
            self.0.errors.lock().unwrap().push(format!(
                "staged scene mismatch: got {} bytes, expected {}",
                actual_scene.len(),
                expected.len()
            ));
            return Err(Reason::Failed);
        }
        if self.0.require_test_ext {
            let dirs = self.0.ext_dirs.lock().unwrap().clone();
            if dirs.is_empty() {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push("renderer received no offer ext_dirs".into());
                return Err(Reason::Failed);
            }
            // Verify sandbox::prepend_ext_dirs wires BA_EXTENSIONS_DIR for the render child.
            let mut cmd = Command::new("true");
            sandbox::prepend_ext_dirs(&mut cmd, &dirs);
            let env_val = cmd
                .get_envs()
                .find(|(k, _)| *k == "BA_EXTENSIONS_DIR")
                .and_then(|(_, v)| v)
                .map(|v| v.to_os_string());
            let Some(env_val) = env_val else {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push("BA_EXTENSIONS_DIR not set on child command".into());
                return Err(Reason::Failed);
            };
            let first = std::env::split_paths(&env_val).next();
            if first.as_deref() != Some(dirs[0].as_path()) {
                self.0.errors.lock().unwrap().push(format!(
                    "BA_EXTENSIONS_DIR did not prepend cached dir: {first:?} vs {:?}",
                    dirs[0]
                ));
                return Err(Reason::Failed);
            }
            // Verify asset file arrived intact.
            let marker = std::fs::read(dirs[0].join("assets/marker.bin")).unwrap_or_default();
            if marker != b"BAKU_EXT_ASSET_OK" {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push("missing or corrupt assets/marker.bin".into());
                return Err(Reason::Failed);
            }
            // Actually dlopen & execute the real native v3 extension!
            if let Ok(Some(lib_file)) = ba_ext::native_v2::resolve_library_path_for_target(
                &dirs[0],
                "baku_test_ext",
                &host_target_triple(),
                true,
            ) {
                let _ = ba_ext::native_v2::probe_library_loadable(&lib_file);
            }
            let reg = NativeExtRegistry::new();
            // SAFETY: loading the pure-Blood test_ext fixture compiled by this test.
            let info = match unsafe { reg.load_path(&dirs[0]) } {
                Ok(info) => info,
                Err(e) => {
                    self.0
                        .errors
                        .lock()
                        .unwrap()
                        .push(format!("load_path failed: {e}"));
                    return Err(Reason::Failed);
                }
            };
            if info.ext_id != "baku.test_ext" {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push(format!("unexpected ext_id {}", info.ext_id));
                return Err(Reason::Failed);
            }
            let state = reg
                .default_state("baku.test_ext.box.v1")
                .map_err(|_| Reason::Failed)?;
            let out = reg
                .eval("baku.test_ext.eval", &state, unit.frame as f32, &[])
                .map_err(|_| Reason::Failed)?;
            let decoded = decode_eval_v2(&out).map_err(|_| Reason::Failed)?;
            let verts: usize = decoded.meshes.iter().map(|m| m.positions.len()).sum();
            if verts != 8 {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push(format!("expected 8 box verts, got {verts}"));
                return Err(Reason::Failed);
            }
            self.0.eval_verts.store(verts, SeqCst);
        }
        // Small delay so sibling workers also pick up frames in multi-worker tests.
        sleep(Duration::from_millis(15)).await;
        Ok(pixels(unit.ordinal))
    }
}

#[tokio::test]
async fn worker_advertises_target_triple_blood_and_installed_extensions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let home = Home::new(
        Trust::open(&dir.path().join("home"), Role::Home)?,
        dir.path().join("jobs"),
        vec![CPU],
    )?;
    let server = home.listen(LAN).await?;

    let advertised = ExtCaps {
        target: "linux-x86_64".into(),
        has_blood: true,
        installed: vec![InstalledExt {
            id: "baku.humanoid".into(),
            version: "1.2.3".into(),
            blake3: [0x5a; 32],
        }],
    };
    let state = Arc::new(ExtCheckingState::default());
    let worker = Arc::new(
        Worker::bind(
            Trust::open(&dir.path().join("w1"), Role::Worker)?,
            LAN,
            dir.path().join("w1-cas"),
            CPU,
            ExtCheckingRenderer(state),
        )
        .await?
        .with_hostname("node-a".into())
        .with_ext_caps(advertised.clone()),
    );
    let ticket = home
        .host(worker.id(), GENERATION, server.address()?)?
        .context("ticket")?;
    let session = worker.connect(Some(&ticket.encode())).await?;
    let w = worker.clone();
    let task = tokio::spawn(async move { w.serve(session).await });

    wait(|| home.ready(GENERATION, Device::Cpu)).await?;

    assert_eq!(home.peer_ext_caps(worker.id()), Some(advertised.clone()));
    let roster = home.roster(GENERATION);
    assert_eq!(roster.workers.len(), 1);
    assert_eq!(roster.workers[0].target, "linux-x86_64");
    assert!(roster.workers[0].has_blood);
    assert_eq!(roster.workers[0].extensions, advertised.installed);

    task.abort();
    let _ = task.await;
    worker.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn home_ships_real_native_ext_via_store_and_p2p_and_workers_load_and_execute_it() -> Result<()>
{
    let dir = tempfile::tempdir()?;
    let home_exts = dir.path().join("home-exts");
    // Include a 5 MiB asset so the bundle spans multiple 4 MiB chunks for P2P swarm striping.
    let ext_dir = compile_real_test_ext(&home_exts, 5 * 1024 * 1024);
    let host_target = host_target_triple();

    // Verify discover_host_caps finds the compiled extension and packing is deterministic.
    let host_caps = discover_host_caps(std::slice::from_ref(&home_exts));
    assert_eq!(host_caps.target, host_target);
    assert!(host_caps.has_extension("baku.test_ext"));
    let packed_a = pack_binary_dir(&ext_dir, &host_target, true)?;
    let packed_b = pack_binary_dir(&ext_dir, &host_target, true)?;
    assert_eq!(packed_a.blake3, packed_b.blake3, "BAEXTB01 must be deterministic");
    assert_eq!(packed_a.kind, ExtBundleKind::Binary);

    let opts = ResolveOptions {
        extra_search_dirs: vec![home_exts],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: false,
    };
    let home = Home::new(
        Trust::open(&dir.path().join("home"), Role::Home)?,
        dir.path().join("jobs"),
        vec![CPU],
    )?
    .with_ext_resolve_options(opts);
    let server = home.listen(LAN).await?;

    let scene1 = make_scene(0x33);
    let mut workers = Vec::new();
    let mut states = Vec::new();
    let mut tasks = Vec::new();
    let mut routers = Vec::new();
    for i in 0..2 {
        let state = Arc::new(ExtCheckingState {
            require_test_ext: true,
            expected_scene: Mutex::new(scene1.clone()),
            ..Default::default()
        });
        let cas = dir.path().join(format!("w{i}-cas"));
        let worker = Arc::new(
            Worker::bind(
                Trust::open(&dir.path().join(format!("w{i}")), Role::Worker)?,
                LAN,
                cas,
                CPU,
                ExtCheckingRenderer(state.clone()),
            )
            .await?
            // Worker does NOT have baku.test_ext installed!
            .with_ext_caps(ExtCaps {
                target: host_target.clone(),
                has_blood: false,
                installed: Vec::new(),
            }),
        );
        routers.push(worker.seed_router().spawn());
        let ticket = home
            .host(worker.id(), GENERATION, server.address()?)?
            .context("ticket")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let w = worker.clone();
        tasks.push(tokio::spawn(async move { w.serve(session).await }));
        workers.push(worker);
        states.push(state);
    }

    wait(|| {
        let r = home.roster(GENERATION);
        r.workers.len() == 2 && r.workers.iter().all(|w| w.state == "idle")
    })
    .await?;

    let frames: Vec<i32> = (1..=10).collect();
    let spec = make_spec(
        frames.clone(),
        ExtRunSpec {
            required: vec![ExtRequirement {
                id: "baku.test_ext".into(),
                eval_ids: vec!["baku.test_ext.eval".into()],
                provenance: None,
            }],
            sources: Vec::new(),
            bake_actors: false,
        },
    );
    let mut run = home
        .start(spec, GENERATION, scene1.clone())?
        .context("run started")?;
    let mut done = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match run.next().await? {
                Event::Render { attempt, unit } => {
                    // Wait slightly so remote workers stage and render frames.
                    sleep(Duration::from_millis(80)).await;
                    run.rendered(attempt, unit, pixels(unit.ordinal), 10).await?;
                }
                Event::Verified { unit, .. } => {
                    done.insert(unit.frame);
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    assert_eq!(done.len(), frames.len());

    let total_remote: usize = states.iter().map(|s| s.calls.load(SeqCst)).sum();
    assert!(total_remote > 0, "expected remote workers to render frames");
    for (i, s) in states.iter().enumerate() {
        let errs = s.errors.lock().unwrap().clone();
        assert!(errs.is_empty(), "worker {i} errors: {errs:?}");
        if s.calls.load(SeqCst) > 0 {
            assert_eq!(s.eval_verts.load(SeqCst), 8, "worker {i} executed real ext");
            let expected_dir =
                cached_ext_dir(workers[i].ext_cache_root(), "baku.test_ext", &packed_a.blake3);
            assert!(expected_dir.join(".ready").is_file());
            assert_eq!(*s.seen_ext_dirs.lock().unwrap(), vec![expected_dir]);
        }
    }

    // Verify P2P swarm transferred bytes when both workers staged the multi-chunk bundle.
    let both_staged = states.iter().all(|s| !s.seen_ext_dirs.lock().unwrap().is_empty());
    if both_staged {
        let snap = home.snapshot();
        let peer_bytes: u64 = snap["workers"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|w| w["peer_bytes_transferred"].as_u64())
            .sum();
        assert!(
            peer_bytes > 0,
            "expected P2P swarm transfer of extension/scene chunks, snapshot={snap}"
        );
    }

    for t in tasks {
        t.abort();
        let _ = t.await;
    }
    for r in routers {
        let _ = r.shutdown().await;
    }
    for w in workers {
        w.shutdown().await?;
    }
    server.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn cross_platform_missing_extension_fails_fast_with_remediation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let home_exts = dir.path().join("home-exts");
    let ext_dir = home_exts.join("private_ext");
    std::fs::create_dir_all(&ext_dir)?;
    std::fs::write(
        ext_dir.join("extension.toml"),
        r#"[extension]
id = "studio.private_rig"
version = "0.9.0"

[native]
abi_version = 3
library = "private_rig"
"#,
    )?;
    // Only a host-platform binary exists (no foreign-platform binary, no Blood source).
    let host_lib = ext_dir.join(format!(
        "{}private_rig.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    std::fs::write(&host_lib, b"host-only-binary")?;

    let foreign_target = if cfg!(target_os = "macos") {
        "linux-x86_64"
    } else {
        "macos-aarch64"
    };

    let opts = ResolveOptions {
        extra_search_dirs: vec![home_exts],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: false,
    };
    let home = Home::new(
        Trust::open(&dir.path().join("home"), Role::Home)?,
        dir.path().join("jobs"),
        vec![CPU],
    )?
    .with_ext_resolve_options(opts.clone());
    let server = home.listen(LAN).await?;

    let state = Arc::new(ExtCheckingState::default());
    let worker = Arc::new(
        Worker::bind(
            Trust::open(&dir.path().join("w1"), Role::Worker)?,
            LAN,
            dir.path().join("w1-cas"),
            CPU,
            ExtCheckingRenderer(state.clone()),
        )
        .await?
        .with_ext_caps(ExtCaps {
            target: foreign_target.into(),
            has_blood: false,
            installed: Vec::new(),
        }),
    );
    let ticket = home
        .host(worker.id(), GENERATION, server.address()?)?
        .context("ticket")?;
    let session = worker.connect(Some(&ticket.encode())).await?;
    let w = worker.clone();
    let task = tokio::spawn(async move { w.serve(session).await });
    wait(|| home.ready(GENERATION, Device::Cpu)).await?;

    let spec = make_spec(
        vec![1, 2, 3],
        ExtRunSpec {
            required: vec![ExtRequirement {
                id: "studio.private_rig".into(),
                eval_ids: vec!["studio.private_rig.eval".into()],
                provenance: None,
            }],
            sources: Vec::new(),
            bake_actors: false,
        },
    );
    let err = match home.start(spec, GENERATION, make_scene(0x11)) {
        Ok(_) => panic!("expected missing cross-platform extension to fail fast"),
        Err(e) => e,
    };
    assert!(err.is::<MissingExtensionsError>(), "unexpected error: {err:?}");
    let msg = err.to_string();
    assert!(msg.contains("studio.private_rig"), "{msg}");
    assert!(msg.contains(foreign_target), "{msg}");
    assert!(msg.contains("ba farm ext add studio.private_rig --source"), "{msg}");
    assert!(msg.contains("--ext-source studio.private_rig="), "{msg}");
    assert_eq!(state.calls.load(SeqCst), 0, "zero frames leased to worker");

    // Supplying a prebuilt cross-platform directory via --ext-source resolves cleanly!
    let prebuilt = dir.path().join("prebuilt-foreign");
    std::fs::create_dir_all(&prebuilt)?;
    std::fs::copy(ext_dir.join("extension.toml"), prebuilt.join("extension.toml"))?;
    let foreign_lib = if foreign_target == "macos-aarch64" {
        "libprivate_rig.dylib"
    } else {
        "libprivate_rig.so"
    };
    std::fs::write(prebuilt.join(foreign_lib), b"foreign-binary")?;
    let mut with_src = opts;
    with_src.extra_sources.push(ExtSource {
        id: "studio.private_rig".into(),
        source: prebuilt.display().to_string(),
        target: Some(foreign_target.into()),
    });
    let resolved = resolve_for_targets(
        &[ExtRequirement {
            id: "studio.private_rig".into(),
            eval_ids: vec![],
            provenance: None,
        }],
        &[ExtCaps {
            target: foreign_target.into(),
            has_blood: false,
            installed: vec![],
        }],
        &with_src,
    )
    .expect("prebuilt --ext-source resolves");
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].len(), 1);
    assert_eq!(resolved[0][0].target, foreign_target);

    task.abort();
    let _ = task.await;
    worker.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

#[test]
fn public_http_release_from_provenance_and_toml_config_resolves_automatically() -> Result<()> {
    const CHILD_ENV: &str = "BA_TEST_EXT_PUBLIC_HTTP_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .arg("--exact")
            .arg("public_http_release_from_provenance_and_toml_config_resolves_automatically")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .env("BAKU_EXT_ALLOW_LOOPBACK", "1")
            .status()?;
        assert!(status.success(), "child test process failed: {status}");
        return Ok(());
    }

    let dir = tempfile::tempdir()?;
    let src_dir = dir.path().join("pub_ext");
    std::fs::create_dir_all(src_dir.join("assets"))?;
    std::fs::write(
        src_dir.join("extension.toml"),
        r#"[extension]
id = "baku.public_demo"
version = "2.1.0"

[native]
abi_version = 3
library = "public_demo"
"#,
    )?;
    let demo_c = dir.path().join("public_demo.c");
    std::fs::write(&demo_c, "int public_demo_ping(void) { return 7; }\n")?;
    let cc_status = Command::new("cc")
        .args(["-shared", "-fPIC"])
        .arg(&demo_c)
        .arg("-o")
        .arg(src_dir.join("libpublic_demo.so"))
        .status()
        .expect("invoke cc for public_demo");
    assert!(cc_status.success(), "failed to compile public_demo.c");
    std::fs::write(src_dir.join("assets/lut.bin"), b"lut-data")?;
    let bundle = pack_binary_dir(&src_dir, "linux-x86_64", true)?;
    let payload = (*bundle.bytes).clone();

    // Serve the .baext bundle over a local HTTP/1.1 listener.
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let server_thread = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf);
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(&payload);
        }
    });

    let mut releases = BTreeMap::new();
    releases.insert(
        "linux-x86_64".to_owned(),
        format!("http://{addr}/baku.public_demo-linux-x86_64.baext"),
    );
    let req = ExtRequirement {
        id: "baku.public_demo".into(),
        eval_ids: vec!["baku.public_demo.eval".into()],
        provenance: Some(ExtProvenance {
            id: "baku.public_demo".into(),
            version: "2.1.0".into(),
            eval_ids: vec!["baku.public_demo.eval".into()],
            releases,
            ..Default::default()
        }),
    };
    let opts = ResolveOptions {
        extra_search_dirs: Vec::new(),
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: true,
    };
    let resolved = resolve_for_targets(
        &[req],
        &[ExtCaps {
            target: "linux-x86_64".into(),
            has_blood: false,
            installed: vec![],
        }],
        &opts,
    )
    .expect("auto-fetch from .blend provenance release URL");
    let _ = server_thread.join();
    assert_eq!(resolved[0][0].blake3, bundle.blake3);

    // Unpack & cache by BLAKE3.
    let cache = dir.path().join("worker-cache");
    let unpacked = unpack_and_cache(&cache, "baku.public_demo", bundle.blake3, &resolved[0][0].bytes)?;
    assert_eq!(std::fs::read(unpacked.join("assets/lut.bin"))?, b"lut-data");
    // Second call is an instant cache hit (even with empty bytes!).
    let hit = unpack_and_cache(&cache, "baku.public_demo", bundle.blake3, &[])?;
    assert_eq!(hit, unpacked);

    // Also verify TOML config source resolution when no provenance is set.
    let cfg_path = dir.path().join("farm-extensions.toml");
    let mut cfg = ExtSourcesConfig::default();
    cfg.upsert(ExtSource {
        id: "baku.public_demo".into(),
        source: src_dir.display().to_string(),
        target: Some("linux-x86_64".into()),
    });
    cfg.save_to(&cfg_path).map_err(anyhow::Error::msg)?;
    let opts_cfg = ResolveOptions {
        extra_search_dirs: Vec::new(),
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: Some(cfg_path),
        fetch_cache: dir.path().join("fetch2"),
        allow_network: false,
    };
    let from_cfg = resolve_for_targets(
        &[ExtRequirement {
            id: "baku.public_demo".into(),
            eval_ids: vec![],
            provenance: None,
        }],
        &[ExtCaps {
            target: "linux-x86_64".into(),
            has_blood: false,
            installed: vec![],
        }],
        &opts_cfg,
    )
    .expect("resolve from farm-extensions.toml");
    assert_eq!(from_cfg[0][0].blake3, bundle.blake3);
    Ok(())
}

#[test]
fn blood_source_bundle_respects_worker_has_blood() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let src_dir = dir.path().join("blood_ext");
    std::fs::create_dir_all(&src_dir)?;
    std::fs::write(
        src_dir.join("extension.toml"),
        r#"[extension]
id = "baku.blood_demo"
version = "0.1.0"

[native]
abi_version = 3
library = "blood_demo"
"#,
    )?;
    std::fs::write(src_dir.join("lib.blood"), "pub fn ping() -> i32 { 42 }\n")?;

    let opts = ResolveOptions {
        extra_search_dirs: vec![dir.path().to_path_buf()],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: false,
    };
    let req = [ExtRequirement {
        id: "baku.blood_demo".into(),
        eval_ids: vec![],
        provenance: None,
    }];

    // Without blood on the worker, fails loudly explaining `blood` is missing.
    let err = resolve_for_targets(
        &req,
        &[ExtCaps {
            target: "macos-aarch64".into(),
            has_blood: false,
            installed: vec![],
        }],
        &opts,
    )
    .unwrap_err();
    assert!(err.to_string().contains("blood"), "{err}");

    // With blood on the worker, packs as a Source bundle for cross-platform build!
    let ok = resolve_for_targets(
        &req,
        &[ExtCaps {
            target: "macos-aarch64".into(),
            has_blood: true,
            installed: vec![],
        }],
        &opts,
    )
    .expect("source bundle resolves when worker has blood");
    assert_eq!(ok[0][0].kind, ExtBundleKind::Source);
    assert_eq!(ok[0][0].target, "source");
    Ok(())
}

fn write_minimal_blood_ext(dir: &Path, id: &str, lib_name: &str, pkg_name: &str, body: &str) {
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(
        dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{id}\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"{lib_name}\"\n"
        ),
    )
    .unwrap();
    // Intentionally omit `entry:` to match real Blood extensions (e.g. package.blood
    // declaring only `name:` and `ffi:`).
    std::fs::write(
        dir.join("package.blood"),
        format!(
            "Package {{\n    name: \"{pkg_name}\"\n    version: \"1.0.0\"\n    ffi: .Some {{ value: Ffi {{\n        symbols: [\"{pkg_name}_ping\"]\n    }} }}\n}}\n"
        ),
    )
    .unwrap();
    std::fs::write(dir.join("lib.blood"), body).unwrap();
    std::fs::write(dir.join("assets/marker.bin"), b"PORTABLE_ASSET_OK").unwrap();
}

#[test]
fn source_only_blood_bundle_compiles_natively_and_caches_by_content_hash() -> Result<()> {
    if !is_blood_available() {
        eprintln!("skipping: blood compiler not installed on PATH");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let src_dir = dir.path().join("src_ext");
    write_minimal_blood_ext(
        &src_dir,
        "baku.portable_src",
        "portable_src",
        "portable_src",
        "@export(\"portable_src_ping\")\npub fn portable_src_ping() -> i32 { 42 }\n",
    );
    // Build caches and VCS directories must be excluded from the bundle.
    std::fs::create_dir_all(src_dir.join("target/debug"))?;
    std::fs::write(src_dir.join("target/debug/junk.bin"), b"skip-me")?;
    std::fs::create_dir_all(src_dir.join(".git/objects"))?;
    std::fs::write(src_dir.join(".git/objects/junk"), b"skip-me")?;
    std::fs::create_dir_all(src_dir.join(".blood/cache"))?;
    std::fs::write(src_dir.join(".blood/cache/junk"), b"skip-me")?;

    let bundle = pack_source_dir(&src_dir)?;
    assert_eq!(bundle.kind, ExtBundleKind::Source);
    assert!(bundle.has_blood_source());

    let cache = dir.path().join("worker-cache");
    let installed = unpack_and_cache(&cache, "baku.portable_src", bundle.blake3, &bundle.bytes)?;
    let expected = cached_ext_build_dir(&cache, &bundle.blake3);
    assert_eq!(installed, expected);
    assert!(
        installed
            .file_name()
            .unwrap()
            .to_string_lossy()
            .ends_with(&host_target_abi())
    );
    assert!(!installed.join("target").exists());
    assert!(!installed.join(".git").exists());
    assert_eq!(
        std::fs::read(installed.join("assets/marker.bin"))?,
        b"PORTABLE_ASSET_OK"
    );

    let host_target = host_target_triple();
    let built_lib = ba_ext::native_v2::resolve_library_path_for_target(
        &installed,
        "portable_src",
        &host_target,
        true,
    )?
    .context("expected compiled native library")?;
    probe_shared_library(&built_lib).expect("compiled library must load cleanly");

    // Second call hits the content-addressed ext-builds cache with zero bytes and no rebuild.
    assert_eq!(
        find_cached_ext_dir(&cache, "baku.portable_src", &bundle.blake3),
        Some(expected.clone())
    );
    let mtime_before = std::fs::metadata(&built_lib)?.modified()?;
    let hit = unpack_and_cache(&cache, "baku.portable_src", bundle.blake3, &[])?;
    assert_eq!(hit, expected);
    assert_eq!(std::fs::metadata(&built_lib)?.modified()?, mtime_before);
    Ok(())
}

#[test]
fn incompatible_prebuilt_and_cross_os_binary_with_source_rebuild_natively_and_cache() -> Result<()> {
    if !is_blood_available() {
        eprintln!("skipping: blood compiler not installed on PATH");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let host_target = host_target_triple();

    // Case 1: same-OS/arch bundle whose root-level prebuilt .so fails dlopen
    // (simulating a GLIBC_2.42+ or wrong-arch/corrupt binary), with Blood source bundled.
    let ext_dir = dir.path().join("abi_mismatch_ext");
    write_minimal_blood_ext(
        &ext_dir,
        "baku.abi_fallback",
        "abi_fallback",
        "abi_fallback",
        "@export(\"abi_fallback_ping\")\npub fn abi_fallback_ping() -> i32 { 99 }\n",
    );
    let root_lib_name = format!(
        "{}abi_fallback.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    std::fs::write(ext_dir.join(&root_lib_name), b"NOT_A_VALID_ELF_GLIBC_2_99")?;

    let bundle = pack_binary_dir(&ext_dir, &host_target, true)?;
    assert_eq!(bundle.kind, ExtBundleKind::Binary);
    assert_eq!(bundle.target, host_target);
    assert!(bundle.has_blood_source());

    let cache = dir.path().join("worker-cache");
    let installed = unpack_and_cache(&cache, "baku.abi_fallback", bundle.blake3, &bundle.bytes)?;
    assert_eq!(installed, cached_ext_build_dir(&cache, &bundle.blake3));
    // Incompatible root-level prebuilt must be removed so it cannot shadow the new build.
    assert!(!installed.join(&root_lib_name).exists());
    // Prebuilt fast-path dir must NOT be populated.
    assert!(!cached_ext_dir(&cache, "baku.abi_fallback", &bundle.blake3).exists());

    let built_lib = ba_ext::native_v2::resolve_library_path_for_target(
        &installed,
        "abi_fallback",
        &host_target,
        true,
    )?
    .context("expected natively rebuilt library")?;
    probe_shared_library(&built_lib).expect("rebuilt library must load cleanly");
    assert_eq!(
        unpack_and_cache(&cache, "baku.abi_fallback", bundle.blake3, &[])?,
        installed
    );

    // Case 2: cross-OS prebuilt bundle (e.g. macos-aarch64 .dylib -> linux-x86_64)
    // carrying Blood source resolves for a worker with `blood` and compiles natively.
    let foreign_target = if host_target == "macos-aarch64" {
        "linux-x86_64"
    } else {
        "macos-aarch64"
    };
    let foreign_lib = if foreign_target == "macos-aarch64" {
        "libcross_os.dylib"
    } else {
        "libcross_os.so"
    };
    let cross_dir = dir.path().join("cross_os_ext");
    write_minimal_blood_ext(
        &cross_dir,
        "baku.cross_os",
        "cross_os",
        "cross_os",
        "@export(\"cross_os_ping\")\npub fn cross_os_ping() -> i32 { 123 }\n",
    );
    std::fs::write(cross_dir.join(foreign_lib), b"FOREIGN_OS_DYLIB_BYTES")?;
    let cross_bundle = pack_binary_dir(&cross_dir, foreign_target, true)?;
    let cross_file = dir.path().join("cross_os.baext");
    std::fs::write(&cross_file, cross_bundle.bytes.as_slice())?;

    let opts = ResolveOptions {
        extra_search_dirs: Vec::new(),
        use_default_search_dirs: false,
        extra_sources: vec![ExtSource {
            id: "baku.cross_os".into(),
            source: cross_file.display().to_string(),
            target: None,
        }],
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: false,
    };
    let resolved = resolve_for_targets(
        &[ExtRequirement {
            id: "baku.cross_os".into(),
            eval_ids: vec![],
            provenance: None,
        }],
        &[ExtCaps {
            target: host_target.clone(),
            has_blood: true,
            installed: vec![],
        }],
        &opts,
    )
    .expect("cross-OS bundle with Blood source resolves when worker has blood");
    assert_eq!(resolved[0][0].blake3, cross_bundle.blake3);

    let cross_installed = unpack_and_cache(
        &cache,
        "baku.cross_os",
        cross_bundle.blake3,
        &resolved[0][0].bytes,
    )?;
    assert_eq!(
        cross_installed,
        cached_ext_build_dir(&cache, &cross_bundle.blake3)
    );
    let cross_lib = ba_ext::native_v2::resolve_library_path_for_target(
        &cross_installed,
        "cross_os",
        &host_target,
        true,
    )?
    .context("expected cross-OS natively compiled library")?;
    probe_shared_library(&cross_lib).expect("cross-OS compiled library must load cleanly");
    Ok(())
}

#[test]
fn corrupt_binary_without_source_fails_loudly_with_raw_dlopen_error() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let host_target = host_target_triple();
    let ext_dir = dir.path().join("corrupt_only");
    std::fs::create_dir_all(&ext_dir)?;
    std::fs::write(
        ext_dir.join("extension.toml"),
        "[extension]\nid = \"baku.corrupt_only\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"corrupt_only\"\n",
    )?;
    let lib_name = format!(
        "{}corrupt_only.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    std::fs::write(ext_dir.join(&lib_name), b"corrupt-not-an-elf")?;

    let bundle = pack_binary_dir(&ext_dir, &host_target, true)?;
    assert!(!bundle.has_blood_source());

    let cache = dir.path().join("worker-cache");
    let err = unpack_and_cache(&cache, "baku.corrupt_only", bundle.blake3, &bundle.bytes)
        .expect_err("corrupt binary without source must fail loudly");
    let msg = format!("{err:#}");
    assert!(msg.contains("baku.corrupt_only"), "missing ext id: {msg}");
    assert!(msg.contains("no Blood source"), "missing reason: {msg}");
    assert!(msg.contains("dlopen probe"), "missing probe label: {msg}");
    assert!(msg.contains(&lib_name), "missing raw library path/error: {msg}");
    assert!(find_cached_ext_dir(&cache, "baku.corrupt_only", &bundle.blake3).is_none());
    Ok(())
}

#[test]
fn incompatible_binary_with_broken_blood_source_reports_both_dlopen_and_compiler_output()
-> Result<()> {
    if !is_blood_available() {
        eprintln!("skipping: blood compiler not installed on PATH");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let host_target = host_target_triple();
    let ext_dir = dir.path().join("broken_src");
    write_minimal_blood_ext(
        &ext_dir,
        "baku.broken_src",
        "broken_src",
        "broken_src",
        "pub fn broken_src_ping( -> i32 { NOT_VALID_BLOOD_SYNTAX }\n",
    );
    let lib_name = format!(
        "{}broken_src.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    std::fs::write(ext_dir.join(&lib_name), b"corrupt-elf")?;

    let bundle = pack_binary_dir(&ext_dir, &host_target, true)?;
    let cache = dir.path().join("worker-cache");
    let err = unpack_and_cache(&cache, "baku.broken_src", bundle.blake3, &bundle.bytes)
        .expect_err("broken source fallback must fail loudly");
    let msg = format!("{err:#}");
    assert!(msg.contains("dlopen probe"), "missing dlopen error: {msg}");
    assert!(msg.contains("blood build failed"), "missing compiler failure: {msg}");
    assert!(msg.contains("stderr:"), "missing raw stderr section: {msg}");
    assert!(find_cached_ext_dir(&cache, "baku.broken_src", &bundle.blake3).is_none());
    Ok(())
}

#[cfg(unix)]
#[test]
fn ba_extensions_dir_auto_discovered_in_preflight_and_shipped_without_ext_source() -> Result<()> {
    const CHILD_ENV: &str = "BA_TEST_EXT_ENV_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let dir = tempfile::tempdir()?;
        let ext_root = dir.path().join("env-only-exts");
        let _ = compile_real_test_ext(&ext_root, 1024);
        let empty_home = dir.path().join("empty-home");
        let empty_data = dir.path().join("empty-data");
        let empty_cwd = dir.path().join("empty-cwd");
        std::fs::create_dir_all(&empty_home)?;
        std::fs::create_dir_all(&empty_data)?;
        std::fs::create_dir_all(&empty_cwd)?;
        let status = std::process::Command::new(std::env::current_exe()?)
            .arg("--exact")
            .arg("ba_extensions_dir_auto_discovered_in_preflight_and_shipped_without_ext_source")
            .arg("--nocapture")
            .current_dir(&empty_cwd)
            .env(CHILD_ENV, dir.path())
            .env("BA_EXTENSIONS_DIR", &ext_root)
            .env("HOME", &empty_home)
            .env("XDG_DATA_HOME", &empty_data)
            .env("BAKU_FARM_EXT_CONFIG", dir.path().join("nonexistent-farm-ext.toml"))
            .env("BAKU_OFFLINE", "1")
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_SESSION_EXTENSIONS")
            .status()?;
        assert!(status.success(), "child test process failed: {status}");
        return Ok(());
    }

    let root = PathBuf::from(std::env::var_os(CHILD_ENV).unwrap());
    let host_target = host_target_triple();
    let required = vec![ExtRequirement {
        id: "baku.test_ext".into(),
        eval_ids: vec!["baku.test_ext.eval".into()],
        provenance: None,
    }];
    let worker_caps = ExtCaps {
        target: host_target,
        has_blood: false,
        installed: Vec::new(),
    };

    // 1. Default preflight (zero --ext-source, zero farm-extensions.toml) succeeds via BA_EXTENSIONS_DIR.
    ba_farm::ext::preflight_targets(&required, &[], std::slice::from_ref(&worker_caps))?;

    // 2. Default Home (no with_ext_resolve_options override, empty spec.extensions.sources)
    //    packs and ships the extension to a paired worker, which loads and executes it.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    rt.block_on(async {
        let home = Home::new(
            Trust::open(&root.join("home"), Role::Home)?,
            root.join("jobs"),
            vec![CPU],
        )?;
        let server = home.listen(LAN).await?;
        let scene = make_scene(0x55);
        let state = Arc::new(ExtCheckingState {
            require_test_ext: true,
            expected_scene: Mutex::new(scene.clone()),
            ..Default::default()
        });
        let worker = Arc::new(
            Worker::bind(
                Trust::open(&root.join("w0"), Role::Worker)?,
                LAN,
                root.join("w0-cas"),
                CPU,
                ExtCheckingRenderer(state.clone()),
            )
            .await?
            .with_ext_caps(worker_caps),
        );
        let ticket = home
            .host(worker.id(), GENERATION, server.address()?)?
            .context("ticket")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(session).await });
        wait(|| home.ready(GENERATION, Device::Cpu)).await?;

        let mut spec = make_spec(
            vec![1],
            ExtRunSpec {
                required,
                sources: Vec::new(),
                bake_actors: false,
            },
        );
        spec.worker = Some(worker.id().to_string());
        let mut run = home
            .start(spec, GENERATION, scene)?
            .context("pinned run started")?;
        let mut done = false;
        timeout(WAIT, async {
            loop {
                match run.next().await? {
                    Event::Render { .. } => anyhow::bail!("unexpected local render"),
                    Event::Verified { unit, .. } => {
                        assert_eq!(unit.frame, 1);
                        done = true;
                    }
                    Event::Complete => break,
                }
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;
        assert!(done);
        assert_eq!(state.calls.load(SeqCst), 1);
        assert!(state.errors.lock().unwrap().is_empty(), "{:?}", state.errors.lock().unwrap());
        assert_eq!(state.eval_verts.load(SeqCst), 8);

        task.abort();
        let _ = task.await;
        worker.shutdown().await?;
        server.shutdown().await?;
        Ok::<_, anyhow::Error>(())
    })
}

#[cfg(unix)]
fn compile_offset_ext(ext_dir: &Path, offset_cm: i32, marker: &[u8]) {
    std::fs::create_dir_all(ext_dir.join("assets")).unwrap();
    std::fs::write(
        ext_dir.join("extension.toml"),
        concat!(
            "[extension]\n",
            "schema = \"baku.extension/2\"\n",
            "id = \"baku.offset_test\"\n",
            "version = \"4.0.0\"\n",
            "name = \"Offset Regression Extension\"\n",
            "\n",
            "[native]\n",
            "abi_version = 3\n",
            "library = \"baku_offset_test\"\n",
        ),
    )
    .unwrap();
    std::fs::write(ext_dir.join("assets/marker.bin"), marker).unwrap();
    let src_dir = tempfile::tempdir().unwrap();
    let c_path = src_dir.path().join("offset.c");
    std::fs::write(
        &c_path,
        format!("int ba_test_offset_cm(void) {{ return {offset_cm}; }}\n"),
    )
    .unwrap();
    let out_lib = ext_dir.join(format!(
        "{}baku_offset_test.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    let status = Command::new("cc")
        .args(["-shared", "-fPIC", "-O2"])
        .arg(&c_path)
        .arg("-o")
        .arg(&out_lib)
        .status()
        .expect("invoke cc");
    assert!(status.success(), "failed to compile offset.c");
}

#[cfg(unix)]
fn call_offset_cm(lib_path: &Path) -> i32 {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(lib_path.as_os_str().as_bytes()).unwrap();
    // SAFETY: loading a tiny C shared library compiled by this test from a
    // distinct content-addressed path with RTLD_LOCAL so symbols never collide.
    unsafe {
        let handle = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        assert!(!handle.is_null(), "dlopen failed for {}", lib_path.display());
        let sym = libc::dlsym(handle, c"ba_test_offset_cm".as_ptr());
        assert!(!sym.is_null(), "missing ba_test_offset_cm");
        let f: extern "C" fn() -> i32 = std::mem::transmute(sym);
        let val = f();
        libc::dlclose(handle);
        val
    }
}

#[cfg(unix)]
type ObservedJob = (Vec<PathBuf>, PathBuf, i32, Vec<u8>);

#[cfg(unix)]
#[derive(Default)]
struct OffsetRecorder {
    offer_dirs: Mutex<Vec<PathBuf>>,
    /// Recorded `(offer_dirs, resolved_root, offset_cm, marker)` per rendered job.
    observed: Mutex<Vec<ObservedJob>>,
}

#[cfg(unix)]
struct OffsetRenderer {
    local_ext_root: PathBuf,
    rec: Arc<OffsetRecorder>,
}

#[cfg(unix)]
impl Renderer for OffsetRenderer {
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        *self.rec.offer_dirs.lock().unwrap() = dirs;
    }

    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        _scene: Arc<tempfile::TempPath>,
        _recipe: Recipe,
        unit: Unit,
        _stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        let offer_dirs = self.rec.offer_dirs.lock().unwrap().clone();
        // Mirror `sandbox::command_with_tree` + `sandbox::prepend_ext_dirs`:
        // worker's preinstalled extension dir is present, and offer ext_dirs
        // are prepended ahead of it in `BA_EXTENSIONS_DIR`.
        let mut cmd = Command::new("true");
        cmd.env("BA_EXTENSIONS_DIR", &self.local_ext_root);
        sandbox::prepend_ext_dirs(&mut cmd, &offer_dirs);
        let search_dirs: Vec<PathBuf> = cmd
            .get_envs()
            .find(|(k, _)| *k == "BA_EXTENSIONS_DIR")
            .and_then(|(_, v)| v)
            .map(|v| std::env::split_paths(v).collect())
            .unwrap_or_default();
        let (manifests, _) = ba_ext::native_v2::discover_manifests(&search_dirs, None);
        let m = manifests
            .into_iter()
            .find(|m| m.id == "baku.offset_test")
            .ok_or(Reason::Failed)?;
        let lib_path = m.library_path.ok_or(Reason::Failed)?;
        let offset = call_offset_cm(&lib_path);
        let marker = std::fs::read(m.root_dir.join("assets/marker.bin")).map_err(|_| Reason::Failed)?;
        self.rec
            .observed
            .lock()
            .unwrap()
            .push((offer_dirs, m.root_dir, offset, marker));
        Ok(pixels(unit.ordinal))
    }
}

#[cfg(unix)]
#[tokio::test]
async fn rebuilt_same_version_extension_ships_new_content_to_persistent_worker() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let host_target = host_target_triple();

    // Worker has Build 1 (version = "4.0.0", offset = 0) preinstalled locally.
    let worker_exts = dir.path().join("worker-exts");
    let worker_ext_v1 = worker_exts.join("baku.offset_test");
    compile_offset_ext(&worker_ext_v1, 0, b"marker-v1");

    // Home starts with an identical copy of Build 1 (same bytes, version = "4.0.0").
    let home_exts = dir.path().join("home-exts");
    let home_ext = home_exts.join("baku.offset_test");
    std::fs::create_dir_all(home_ext.join("assets"))?;
    for rel in [
        "extension.toml".to_owned(),
        "assets/marker.bin".to_owned(),
        format!(
            "{}baku_offset_test.{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_EXTENSION
        ),
    ] {
        std::fs::copy(worker_ext_v1.join(&rel), home_ext.join(&rel))?;
    }

    let v1_packed = pack_binary_dir(&home_ext, &host_target, true)?;
    let v1_hashed = hash_binary_dir(&home_ext, &host_target, true)?;
    assert_eq!(v1_hashed, v1_packed.blake3, "streaming hash must equal packed BAEXTB01 hash");

    let discovered = discover_host_caps(std::slice::from_ref(&worker_exts));
    let advertised_v1 = discovered
        .installed
        .iter()
        .find(|e| e.id == "baku.offset_test")
        .context("worker discovers preinstalled extension")?
        .clone();
    assert_eq!(advertised_v1.version, "4.0.0");
    assert_eq!(
        advertised_v1.blake3, v1_packed.blake3,
        "advertised InstalledExt.blake3 must match full BAEXTB01 bundle digest"
    );

    let worker_caps = ExtCaps {
        target: host_target.clone(),
        has_blood: false,
        installed: vec![advertised_v1],
    };

    let opts = ResolveOptions {
        extra_search_dirs: vec![home_exts.clone()],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: false,
    };
    let home = Home::new(
        Trust::open(&dir.path().join("home"), Role::Home)?,
        dir.path().join("jobs"),
        vec![CPU],
    )?
    .with_ext_resolve_options(opts.clone());
    let server = home.listen(LAN).await?;

    let worker_cas = dir.path().join("w0-cas");
    let rec = Arc::new(OffsetRecorder::default());
    let worker = Arc::new(
        Worker::bind(
            Trust::open(&dir.path().join("w0"), Role::Worker)?,
            LAN,
            worker_cas.clone(),
            CPU,
            OffsetRenderer {
                local_ext_root: worker_exts.clone(),
                rec: rec.clone(),
            },
        )
        .await?
        .with_ext_caps(worker_caps.clone()),
    );
    let ticket = home
        .host(worker.id(), GENERATION, server.address()?)?
        .context("ticket")?;
    let session = worker.connect(Some(&ticket.encode())).await?;
    let w = worker.clone();
    let task = tokio::spawn(async move { w.serve(session).await });
    wait(|| home.ready(GENERATION, Device::Cpu)).await?;

    let required = vec![ExtRequirement {
        id: "baku.offset_test".into(),
        eval_ids: vec!["baku.offset_test.eval".into()],
        provenance: None,
    }];
    let run_one = |scene_tag: u8| {
        let home = home.clone();
        let worker_id = worker.id().to_string();
        let required = required.clone();
        async move {
            let mut spec = make_spec(
                vec![1],
                ExtRunSpec {
                    required,
                    sources: Vec::new(),
                    bake_actors: false,
                },
            );
            spec.worker = Some(worker_id);
            let mut run = timeout(WAIT, async {
                loop {
                    if let Some(run) = home.start(spec.clone(), GENERATION, make_scene(scene_tag))? {
                        return Ok::<_, anyhow::Error>(run);
                    }
                    sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .context("timed out waiting for persistent worker to return idle")??;
            timeout(WAIT, async {
                loop {
                    match run.next().await? {
                        Event::Render { .. } => anyhow::bail!("unexpected local render"),
                        Event::Verified { .. } => {}
                        Event::Complete => break,
                    }
                }
                Ok::<_, anyhow::Error>(())
            })
            .await??;
            Ok::<_, anyhow::Error>(())
        }
    };

    // Job 1: exact (id, blake3) match -> nothing shipped, uses worker's local Build 1 (offset 0).
    run_one(0x77).await?;
    {
        let obs = rec.observed.lock().unwrap();
        assert_eq!(obs.len(), 1);
        assert!(obs[0].0.is_empty(), "exact digest match must skip shipping: {:?}", obs[0].0);
        assert_eq!(obs[0].2, 0);
        assert_eq!(obs[0].3, b"marker-v1");
    }

    // Rebuild in place on Home: EXACT SAME id and version = "4.0.0", new .so (offset = 10) + asset.
    compile_offset_ext(&home_ext, 10, b"marker-v2");
    let v2_packed = pack_binary_dir(&home_ext, &host_target, true)?;
    assert_eq!(v2_packed.version, "4.0.0");
    assert_ne!(v2_packed.blake3, v1_packed.blake3);

    // Job 2 on the SAME persistent worker (and identical scene bytes): MUST ship & execute Build 2!
    run_one(0x77).await?;
    let expected_v2_dir = cached_ext_dir(&worker_cas, "baku.offset_test", &v2_packed.blake3);
    {
        let obs = rec.observed.lock().unwrap();
        assert_eq!(obs.len(), 2);
        assert_eq!(obs[1].0, vec![expected_v2_dir.clone()]);
        assert_eq!(obs[1].1, std::fs::canonicalize(&expected_v2_dir)?);
        assert_eq!(obs[1].2, 10, "worker must execute rebuilt .so (10 cm), not stale v1 (0 cm)");
        assert_eq!(obs[1].3, b"marker-v2");
    }

    // Asset-only change on Home: EXACT SAME id, version = "4.0.0", and .so bytes!
    std::fs::write(home_ext.join("assets/marker.bin"), b"marker-v3")?;
    let v3_hash = hash_binary_dir(&home_ext, &host_target, true)?;
    assert_ne!(v3_hash, v2_packed.blake3, "asset change must change bundle BLAKE3");
    assert_ne!(v3_hash, v1_packed.blake3);

    // Job 3 on the SAME persistent worker: MUST unpack into a distinct path and never overwrite v2.
    run_one(0x77).await?;
    let expected_v3_dir = cached_ext_dir(&worker_cas, "baku.offset_test", &v3_hash);
    assert_ne!(expected_v3_dir, expected_v2_dir);
    {
        let obs = rec.observed.lock().unwrap();
        assert_eq!(obs.len(), 3);
        assert_eq!(obs[2].0, vec![expected_v3_dir.clone()]);
        assert_eq!(obs[2].2, 10);
        assert_eq!(obs[2].3, b"marker-v3");
    }
    assert_eq!(
        std::fs::read(expected_v2_dir.join("assets/marker.bin"))?,
        b"marker-v2",
        "v2 cached bundle must not be overwritten by v3"
    );

    // Zero silent fallback: a broken explicit --ext-source (with no local copy)
    // must fail loudly even though the worker has `baku.offset_test` installed.
    let broken_opts = ResolveOptions {
        extra_search_dirs: Vec::new(),
        use_default_search_dirs: false,
        extra_sources: vec![ExtSource {
            id: "baku.offset_test".into(),
            source: dir.path().join("does-not-exist").to_string_lossy().into_owned(),
            target: None,
        }],
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: false,
    };
    let err = resolve_for_targets(&required, &[worker_caps], &broken_opts)
        .expect_err("broken --ext-source must not silently fall back to worker's stale copy");
    assert_eq!(err.missing.len(), 1);
    assert_eq!(err.missing[0].id, "baku.offset_test");

    task.abort();
    let _ = task.await;
    worker.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}
