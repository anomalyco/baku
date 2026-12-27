//! Tear PBT/MBT coverage for:
//! 1. Cross-OS / ABI-incompatible prebuilt extension bundles carrying Blood
//!    source (automatic worker-native compile, content-addressed `ext-builds/`
//!    cache hit on the 2nd render, and real symbol execution on a loopback
//!    `ba-farm` worker).
//! 2. Corrupt / wrong-target prebuilt extension bundles without Blood source
//!    (fail fast & loud with full unredacted `dlopen` / target error, zero
//!    silent fallback, zero `.ready` cache residue).
//! 3. Wedged cloud ledger reservations (`id: null`, `observed_live: false`,
//!    `retiring: true`, dead session / missing invite, `0` live pods on
//!    provider) reconciled cleanly to `instances: []` with orphaned `.use`
//!    cleanup and exact error surfacing on genuine failures.

use anyhow::{Context, Result};
use ba_cli::cloud::testing::{BrokerOps, Health, Presence, ProviderOps, reconcile_with};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{Cohort, Event, Home},
    endpoint::Network,
    ext::{
        ExtBundleKind, ExtCaps, ExtRequirement, ExtRunSpec, ResolveOptions, cached_ext_build_dir,
        cached_ext_dir, find_cached_ext_dir, host_target_abi, host_target_triple,
        is_blood_available, pack_binary_dir, pack_source_dir, probe_shared_library,
        unpack_and_cache,
    },
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::RunSpec;
use ba_supervisor::farm::cloud::{Instance, Store};
use std::{
    cell::RefCell,
    collections::BTreeSet,
    fs::{self, OpenOptions},
    io::Cursor,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicI32, AtomicUsize, Ordering::SeqCst},
    },
    time::{Duration, Instant},
};
use tear_pbt::prelude::*;
use tokio::time::{sleep, timeout};

const LAN: Network = Network {
    relay: false,
    mdns: false,
    loopback: true,
};
const CPU: Cohort = Cohort {
    abi: [31; 32],
    profile: [42; 32],
    device: Device::Cpu,
};
const GENERATION: Id = [9; 16];
const WAIT: Duration = Duration::from_secs(60);

fn png_frame(r: u8, g: u8, b: u8) -> Vec<u8> {
    let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([r, g, b, 255]));
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
        .expect("encode png");
    buf
}

fn make_scene(tag: u8) -> Vec<u8> {
    let mut data = vec![tag; 16_384];
    data[..7].copy_from_slice(b"BLENDER");
    data
}

fn write_blood_ext(dir: &Path, id: &str, lib_name: &str, pkg_name: &str, ret: i32) {
    fs::create_dir_all(dir.join("assets")).unwrap();
    fs::write(
        dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{id}\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 2\nlibrary = \"{lib_name}\"\n"
        ),
    )
    .unwrap();
    fs::write(
        dir.join("package.blood"),
        format!(
            "Package {{\n    name: \"{pkg_name}\"\n    version: \"1.0.0\"\n    ffi: .Some {{ value: Ffi {{\n        symbols: [\"{pkg_name}_ping\"]\n    }} }}\n}}\n"
        ),
    )
    .unwrap();
    fs::write(
        dir.join("lib.blood"),
        format!("@export(\"{pkg_name}_ping\")\npub fn {pkg_name}_ping() -> i32 {{ {ret} }}\n"),
    )
    .unwrap();
    fs::write(dir.join("assets/marker.bin"), b"TEAR_EXT_OK").unwrap();
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_ext_corrupt_without_source_fails_loudly() {
    let cases = r#gen::tuple((
        r#gen::constant_from(vec![
            b"".to_vec(),
            b"bad".to_vec(),
            b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x03\x00\xb7\x00".to_vec(),
            b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01\x00\x00\x00\x00\x06\x00\x00\x00".to_vec(),
            b"MZ\x90\x00\x03\x00\x00\x00".to_vec(),
            vec![0xaa; 256],
        ]),
        r#gen::bool(),
    ));
    let host_target = host_target_triple();
    let foreign_target = if host_target == "macos-aarch64" {
        "linux-x86_64"
    } else {
        "macos-aarch64"
    };
    property(cases, |cx, (payload, use_foreign)| {
        cx.collect(if use_foreign { "foreign-os" } else { "host-corrupt" });
        let dir = tempfile::tempdir().unwrap();
        let ext_dir = dir.path().join("no_src");
        fs::create_dir_all(&ext_dir).unwrap();
        fs::write(
            ext_dir.join("extension.toml"),
            "[extension]\nid = \"baku.tear_nosrc\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 2\nlibrary = \"tear_nosrc\"\n",
        )
        .unwrap();
        let target = if use_foreign {
            foreign_target
        } else {
            host_target.as_str()
        };
        let lib_name = if target == "macos-aarch64" {
            "libtear_nosrc.dylib".to_owned()
        } else if target.starts_with("windows") {
            "tear_nosrc.dll".to_owned()
        } else {
            "libtear_nosrc.so".to_owned()
        };
        fs::write(ext_dir.join(&lib_name), &payload).unwrap();
        let bundle = pack_binary_dir(&ext_dir, target, true).unwrap();
        assert!(!bundle.has_blood_source());

        let cache = dir.path().join("cache");
        let err = unpack_and_cache(&cache, "baku.tear_nosrc", bundle.blake3, &bundle.bytes)
            .expect_err("incompatible binary without Blood source must fail loudly");
        let msg = format!("{err:#}");
        assert!(msg.contains("baku.tear_nosrc"), "missing ext id: {msg}");
        assert!(msg.contains("no Blood source"), "missing reason: {msg}");
        if use_foreign {
            assert!(
                msg.contains("does not match worker target"),
                "missing target mismatch detail: {msg}"
            );
        } else {
            assert!(msg.contains("dlopen probe"), "missing dlopen label: {msg}");
            assert!(msg.contains(&lib_name), "missing raw dlopen path: {msg}");
        }
        assert!(
            find_cached_ext_dir(&cache, "baku.tear_nosrc", &bundle.blake3).is_none(),
            "failed unpack must never leave a .ready cache directory"
        );
    })
    .seed(0x4641_524d_0630)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-EXT-01")
    .title("corrupt or foreign prebuilt extension without Blood source fails loudly")
    .check();
}

#[cfg(unix)]
#[derive(Default)]
struct BloodExtWorkerState {
    ext_dirs: Mutex<Vec<PathBuf>>,
    seen_dirs: Mutex<Vec<PathBuf>>,
    calls: AtomicUsize,
    last_ping: AtomicI32,
    errors: Mutex<Vec<String>>,
}

#[cfg(unix)]
struct BloodExtRenderer(Arc<BloodExtWorkerState>);

#[cfg(unix)]
impl Renderer for BloodExtRenderer {
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        if !dirs.is_empty() {
            self.0.seen_dirs.lock().unwrap().extend(dirs.iter().cloned());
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
    ) -> std::result::Result<Vec<u8>, Reason> {
        let bytes = fs::read(&*scene).map_err(|_| Reason::Failed)?;
        if bytes.len() != 16_384 || &bytes[..7] != b"BLENDER" {
            self.0
                .errors
                .lock()
                .unwrap()
                .push(format!("envelope was not stripped cleanly: len={}", bytes.len()));
            return Err(Reason::Failed);
        }
        let dirs = self.0.ext_dirs.lock().unwrap().clone();
        let Some(ext_dir) = dirs.first() else {
            self.0
                .errors
                .lock()
                .unwrap()
                .push("missing materialized extension dir".into());
            return Err(Reason::Failed);
        };
        let target = host_target_triple();
        let lib_name = format!(
            "{}tear_portable.{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_EXTENSION
        );
        let lib_path = ext_dir.join("lib").join(&target).join(&lib_name);
        let c_path = std::ffi::CString::new(lib_path.to_string_lossy().as_bytes())
            .map_err(|_| Reason::Failed)?;
        // SAFETY: loads the freshly compiled Blood cdylib with RTLD_NODELETE so
        // TLS destructors stay mapped, and invokes its exported 0-arg i32 fn.
        let val = unsafe {
            let handle = libc::dlopen(
                c_path.as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
            );
            if handle.is_null() {
                let err = libc::dlerror();
                let detail = if err.is_null() {
                    "unknown dlopen error".to_owned()
                } else {
                    std::ffi::CStr::from_ptr(err).to_string_lossy().into_owned()
                };
                self.0.errors.lock().unwrap().push(detail);
                return Err(Reason::Failed);
            }
            let sym = libc::dlsym(handle, c"tear_portable_ping".as_ptr());
            if sym.is_null() {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push("missing tear_portable_ping symbol".into());
                return Err(Reason::Failed);
            }
            let f: extern "C" fn() -> i32 = std::mem::transmute(sym);
            f()
        };
        self.0.last_ping.store(val, SeqCst);
        self.0.calls.fetch_add(1, SeqCst);
        Ok(png_frame(val as u8, (unit.frame * 17) as u8, 200))
    }
}

#[cfg(unix)]
#[tokio::test]
async fn p_farm_ext_cross_abi_and_source_bundle_rebuilds_caches_and_renders() -> Result<()> {
    if !is_blood_available() {
        eprintln!("skipping: blood compiler not installed on PATH");
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let host_target = host_target_triple();
    let home_exts = dir.path().join("home-exts");
    let ext_dir = home_exts.join("tear_portable");
    write_blood_ext(&ext_dir, "baku.tear_portable", "tear_portable", "tear_portable", 77);
    // Corrupt/incompatible root-level prebuilt shared library (simulates GLIBC mismatch).
    let root_lib = format!(
        "{}tear_portable.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    fs::write(ext_dir.join(&root_lib), b"INCOMPATIBLE_GLIBC_2_99_BINARY")?;
    fs::create_dir_all(ext_dir.join("target/release"))?;
    fs::write(ext_dir.join("target/release/skip.bin"), b"skip")?;
    fs::create_dir_all(ext_dir.join(".git"))?;
    fs::write(ext_dir.join(".git/HEAD"), b"ref: refs/heads/dev\n")?;

    let packed = pack_binary_dir(&ext_dir, &host_target, true)?;
    assert_eq!(packed.kind, ExtBundleKind::Binary);
    assert!(packed.has_blood_source());

    let opts = ResolveOptions {
        extra_search_dirs: vec![home_exts],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: false,
    };
    let home = Home::new(
        Trust::fixture(&dir.path().join("home"), Role::Home, ba_farm::random())?,
        dir.path().join("jobs"),
        vec![CPU],
    )?
    .with_ext_resolve_options(opts);
    let server = home.listen(LAN).await?;

    let state = Arc::new(BloodExtWorkerState::default());
    let worker = Arc::new(
        Worker::bind(
            Trust::fixture(&dir.path().join("w1"), Role::Worker, ba_farm::random())?,
            LAN,
            dir.path().join("w1-cas"),
            CPU,
            BloodExtRenderer(state.clone()),
        )
        .await?
        .with_ext_caps(ExtCaps {
            target: host_target.clone(),
            has_blood: true,
            installed: Vec::new(),
        }),
    );
    let ticket = home
        .host(worker.id(), GENERATION, server.address()?)?
        .context("ticket")?;
    let session = worker.connect(Some(&ticket.encode())).await?;
    let w = worker.clone();
    let task = tokio::spawn(async move { w.serve(session).await });

    timeout(WAIT, async {
        while !home.ready(GENERATION, Device::Cpu) {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("worker ready")?;

    let run_job = |job_id: &str, scene_tag: u8, worker_id: String| {
        let spec = RunSpec {
            worker: Some(worker_id),
            calibration: Default::default(),
            session: "shot".into(),
            job: Some(job_id.into()),
            recipe: Recipe {
                device: Device::Cpu,
                product: Product::Sequence,
                width: 16,
                height: 16,
                percentage: 100,
                samples: 2,
            },
            frames: vec![1, 2],
            chunk_size: 1,
            extensions: ExtRunSpec {
                required: vec![ExtRequirement {
                    id: "baku.tear_portable".into(),
                    eval_ids: vec![],
                    provenance: None,
                }],
                sources: Vec::new(),
                bake_actors: false,
            },
        };
        (spec, make_scene(scene_tag))
    };

    // 1st render: worker detects corrupt prebuilt .so, compiles Blood source natively, renders.
    let (spec1, scene1) = run_job("job-1", 0x11, worker.id().to_string());
    let mut r1 = home.start(spec1, GENERATION, scene1)?.context("start job-1")?;
    let mut done1 = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match r1.next().await? {
                Event::Verified { unit, .. } => {
                    done1.insert(unit.frame);
                }
                Event::Complete => break,
                Event::Render { attempt, unit } => {
                    r1.rendered(attempt, unit, png_frame(1, 2, 3), 1).await?;
                }
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    assert_eq!(done1, BTreeSet::from([1, 2]));
    assert!(
        state.errors.lock().unwrap().is_empty(),
        "worker errors: {:?}",
        state.errors.lock().unwrap()
    );
    assert_eq!(state.last_ping.load(SeqCst), 77);
    assert!(state.calls.load(SeqCst) >= 2);

    let expected_build = cached_ext_build_dir(worker.ext_cache_root(), &packed.blake3);
    assert!(expected_build.join(".ready").is_file());
    assert!(
        expected_build
            .file_name()
            .unwrap()
            .to_string_lossy()
            .ends_with(&host_target_abi())
    );
    assert!(!expected_build.join(&root_lib).exists());
    assert!(!expected_build.join("target").exists());
    assert!(!expected_build.join(".git").exists());
    assert!(
        !cached_ext_dir(worker.ext_cache_root(), "baku.tear_portable", &packed.blake3).exists()
    );
    let built_lib = expected_build.join("lib").join(&host_target).join(&root_lib);
    let mtime_first = fs::metadata(&built_lib)?.modified()?;

    // Direct cache lookup is instant (even with empty bytes).
    let t0 = Instant::now();
    let hit = unpack_and_cache(worker.ext_cache_root(), "baku.tear_portable", packed.blake3, &[])?;
    assert_eq!(hit, expected_build);
    assert!(t0.elapsed() < Duration::from_millis(50));

    // Release job-1 and wait for the worker to finish returning to idle.
    drop(r1);
    timeout(WAIT, async {
        while !home.ready(GENERATION, Device::Cpu) {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("worker ready for job-2")?;

    // 2nd render: hits the exact same cached build directory without recompiling.
    let (spec2, scene2) = run_job("job-2", 0x22, worker.id().to_string());
    let mut r2 = home.start(spec2, GENERATION, scene2)?.context("start job-2")?;
    let mut done2 = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match r2.next().await? {
                Event::Verified { unit, .. } => {
                    done2.insert(unit.frame);
                }
                Event::Complete => break,
                Event::Render { attempt, unit } => {
                    r2.rendered(attempt, unit, png_frame(1, 2, 3), 1).await?;
                }
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    assert_eq!(done2, BTreeSet::from([1, 2]));
    assert_eq!(fs::metadata(&built_lib)?.modified()?, mtime_first);

    // Also verify a pure source-only bundle compiles & passes probe_shared_library.
    let src_only_dir = dir.path().join("src_only");
    write_blood_ext(&src_only_dir, "baku.tear_src", "tear_src", "tear_src", 55);
    let src_bundle = pack_source_dir(&src_only_dir)?;
    let src_installed = unpack_and_cache(
        worker.ext_cache_root(),
        "baku.tear_src",
        src_bundle.blake3,
        &src_bundle.bytes,
    )?;
    let src_lib = src_installed.join("lib").join(&host_target).join(format!(
        "{}tear_src.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    ));
    probe_shared_library(&src_lib).expect("source-only build loads");

    task.abort();
    let _ = task.await;
    worker.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

struct TestBroker {
    inspect_seq: RefCell<Vec<std::result::Result<String, String>>>,
    revoke_res: std::result::Result<(), String>,
}

impl BrokerOps for TestBroker {
    fn inspect(&self, _invite: &str) -> Result<String> {
        let mut q = self.inspect_seq.borrow_mut();
        let next = if q.len() > 1 {
            q.remove(0)
        } else {
            q.first().cloned().unwrap_or_else(|| Ok("gone".into()))
        };
        next.map_err(anyhow::Error::msg)
    }
    fn revoke(&self, _invite: &str) -> Result<()> {
        self.revoke_res.clone().map_err(anyhow::Error::msg)
    }
    fn report_health(&self, _invite: &str, _verdict: &str) {}
}

struct TestProvider {
    list_res: std::result::Result<Vec<String>, String>,
}

impl ProviderOps for TestProvider {
    fn list(&self, _ns: &str, _tag: &str) -> Result<Vec<String>> {
        self.list_res.clone().map_err(anyhow::Error::msg)
    }
    fn status(&self, _ns: &str, _id: &str, _tag: &str) -> Result<Presence> {
        Ok(Presence::Missing)
    }
    fn terminate(&self, _ns: &str, _id: &str) -> Result<()> {
        Ok(())
    }
    fn health(&self, _ns: &str, _id: &str, _tag: &str) -> Option<Health> {
        None
    }
    fn validate_recovered_id(&self, _id: &str) -> Result<()> {
        Ok(())
    }
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_reconcile_unwedges_null_id_reservations() {
    // broker_mode:
    //   0 = inspect gone
    //   1 = inspect pending, revoke "unknown worker or invite"
    //   2 = inspect pending, revoke "already revoked"
    //   3 = inspect pending, revoke "session no longer exists"
    //   4 = inspect pending -> revoke Rejected -> re-inspect gone
    //   5 = inspect & revoke genuine error ("permission denied on admin.cap")
    // provider_mode:
    //   0 = list Ok([])
    //   1 = list Err("HTTP 502: provider network unreachable")
    let cases = r#gen::tuple((
        r#gen::bool(),
        r#gen::constant_from(vec![0u64, 25, 299, 300, 1200, 4000]),
        r#gen::bool(),
        r#gen::bool(),
        r#gen::u8_range(0..=5),
        r#gen::u8_range(0..=1),
    ));
    property(
        cases,
        |cx, (explicit, age_s, use_held, has_orphan_use, broker_mode, provider_mode)| {
            let dir = tempfile::tempdir().unwrap();
            let mut store = Store::open(dir.path(), "studio").unwrap();
            let pid = store.ledger.provider_id.clone();
            let started = 1_798_332_798u64;
            let now = started + age_s;
            let tag = format!("ba-{pid}-86e75275a3b5f2ef");
            store.ledger.spent_micro = 11_900_008;
            store.ledger.updated_at = started;
            store.ledger.instances.push(Instance {
                tag: tag.clone(),
                invite: "ddce95b96b15ffbcd294c67af185f500".into(),
                id: None,
                observed_live: false,
                recovered: false,
                preset: "rtx5090".into(),
                session: "p2b-cloud-half".into(),
                rate_micro: 2_500_000,
                started_at: started,
                last_active: started,
                keep_warm_s: 0,
                keep_warm_until: started,
                expires_at: started + 3600,
                retiring: true,
                reserved_micro: 2_583_334,
            });
            store.save().unwrap();

            let use_path = store.directory().join(format!("{tag}.use"));
            let _held_guard = if use_held {
                let f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(&use_path)
                    .unwrap();
                f.try_lock().unwrap();
                Some(f)
            } else {
                if has_orphan_use {
                    fs::write(&use_path, b"").unwrap();
                }
                None
            };
            let extra_orphan = store
                .directory()
                .join(format!("ba-{pid}-deadbeef00000001.use"));
            if has_orphan_use {
                fs::write(&extra_orphan, b"").unwrap();
            }
            let other_provider_use = store
                .directory()
                .join("ba-ffffffffffff-deadbeef00000002.use");
            fs::write(&other_provider_use, b"").unwrap();

            let (inspect_seq, revoke_res, broker_clean) = match broker_mode {
                0 => (vec![Ok("gone".into())], Err("unused".into()), true),
                1 => (
                    vec![Ok("pending".into())],
                    Err("unknown worker or invite".into()),
                    true,
                ),
                2 => (
                    vec![Ok("pending".into())],
                    Err("invite already revoked".into()),
                    true,
                ),
                3 => (
                    vec![Ok("pending".into())],
                    Err("session no longer exists".into()),
                    true,
                ),
                4 => (
                    vec![Ok("pending".into()), Ok("gone".into())],
                    Err("worker request refused".into()),
                    true,
                ),
                _ => (
                    vec![Err("permission denied on admin.cap".into())],
                    Err("permission denied on admin.cap".into()),
                    false,
                ),
            };
            let (list_res, provider_clean) = match provider_mode {
                0 => (Ok(Vec::new()), true),
                _ => (
                    Err("HTTP 502: provider network unreachable".into()),
                    false,
                ),
            };

            let broker = TestBroker {
                inspect_seq: RefCell::new(inspect_seq),
                revoke_res,
            };
            let provider = TestProvider { list_res };

            let should_clear =
                provider_clean && broker_clean && !use_held && (explicit || age_s >= 300);
            cx.collect(if should_clear { "cleared" } else { "retained" });

            let res = reconcile_with(
                &broker,
                &provider,
                "studio",
                &mut store,
                false,
                true,
                explicit,
                &|| now,
            );
            if should_clear {
                res.expect("reconcile must clear confirmed-dead id=null reservation");
                assert!(store.ledger.instances.is_empty());
                assert!(!use_path.exists(), "cleared reservation .use must be removed");
            } else {
                let err = res.expect_err("reconcile must retain unconfirmed reservation");
                let msg = format!("{err:#}");
                assert!(msg.contains(&tag), "error must name exact pod tag: {msg}");
                if !provider_clean {
                    assert!(
                        msg.contains("HTTP 502: provider network unreachable"),
                        "error must name exact provider error: {msg}"
                    );
                }
                if !broker_clean {
                    assert!(
                        msg.contains("permission denied on admin.cap"),
                        "error must name exact broker error: {msg}"
                    );
                }
                if provider_clean && use_held {
                    assert!(msg.contains(".use lock"), "error must mention .use lock: {msg}");
                }
                assert_eq!(store.ledger.instances.len(), 1);
            }
            assert!(
                !extra_orphan.exists(),
                "unheld orphaned .use for same provider must be pruned"
            );
            assert!(
                other_provider_use.exists(),
                "other provider .use must never be touched"
            );
        },
    )
    .seed(0x4641_524d_0631)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-REC-01")
    .title("reconcile unwedges dead id=null reservations and preserves exact error causes")
    .check();
}
