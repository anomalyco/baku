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
        ExtBundleKind, ExtCaps, ExtRequirement, ExtRunSpec, ExtSource, InstalledExt,
        MissingExtensionsError, PackedBundle, ResolveOptions, cached_ext_build_dir, cached_ext_dir,
        discover_host_caps, find_cached_ext_dir, hash_binary_dir, host_target_abi,
        host_target_triple, is_blood_available, pack_binary_dir, pack_source_dir,
        probe_shared_library, resolve_for_targets, strip_and_install_envelope, unpack_and_cache,
    },
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::{RunSpec, ext::parse_ext_source_flag};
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
            "[extension]\nid = \"{id}\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"{lib_name}\"\n"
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
            "[extension]\nid = \"baku.tear_nosrc\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"tear_nosrc\"\n",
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
            self.0
                .seen_dirs
                .lock()
                .unwrap()
                .extend(dirs.iter().cloned());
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
            self.0.errors.lock().unwrap().push(format!(
                "envelope was not stripped cleanly: len={}",
                bytes.len()
            ));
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
    write_blood_ext(
        &ext_dir,
        "baku.tear_portable",
        "tear_portable",
        "tear_portable",
        77,
    );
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
    let mut r1 = home
        .start(spec1, GENERATION, scene1)?
        .context("start job-1")?;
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
        !cached_ext_dir(
            worker.ext_cache_root(),
            "baku.tear_portable",
            &packed.blake3
        )
        .exists()
    );
    let built_lib = expected_build
        .join("lib")
        .join(&host_target)
        .join(&root_lib);
    let mtime_first = fs::metadata(&built_lib)?.modified()?;

    // Direct cache lookup is instant (even with empty bytes).
    let t0 = Instant::now();
    let hit = unpack_and_cache(
        worker.ext_cache_root(),
        "baku.tear_portable",
        packed.blake3,
        &[],
    )?;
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
    let mut r2 = home
        .start(spec2, GENERATION, scene2)?
        .context("start job-2")?;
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
                _ => (Err("HTTP 502: provider network unreachable".into()), false),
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
                assert!(
                    !use_path.exists(),
                    "cleared reservation .use must be removed"
                );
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
                    assert!(
                        msg.contains(".use lock"),
                        "error must mention .use lock: {msg}"
                    );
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

fn native_lib_filename(lib_base: &str) -> String {
    format!(
        "{}{}.{}",
        std::env::consts::DLL_PREFIX,
        lib_base,
        std::env::consts::DLL_EXTENSION
    )
}

fn write_prebuilt_ext_dir(
    dir: &Path,
    id: &str,
    version: &str,
    lib_base: &str,
    lib_bytes: &[u8],
    marker: &[u8],
    nested: &[u8],
) -> PathBuf {
    fs::create_dir_all(dir.join("assets/sub")).unwrap();
    fs::write(
        dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{id}\"\nversion = \"{version}\"\n\n[native]\nabi_version = 3\nlibrary = \"{lib_base}\"\n"
        ),
    )
    .unwrap();
    let lib_path = dir.join(native_lib_filename(lib_base));
    fs::write(&lib_path, lib_bytes).unwrap();
    fs::write(dir.join("assets/marker.bin"), marker).unwrap();
    fs::write(dir.join("assets/sub/file.bin"), nested).unwrap();
    lib_path
}

fn write_source_ext_dir(
    dir: &Path,
    id: &str,
    version: &str,
    lib_base: &str,
    blood: &str,
    marker: &[u8],
    nested: &[u8],
) {
    fs::create_dir_all(dir.join("assets/sub")).unwrap();
    fs::write(
        dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{id}\"\nversion = \"{version}\"\n\n[native]\nabi_version = 3\nlibrary = \"{lib_base}\"\n"
        ),
    )
    .unwrap();
    fs::write(dir.join("lib.blood"), blood).unwrap();
    fs::write(dir.join("assets/marker.bin"), marker).unwrap();
    fs::write(dir.join("assets/sub/file.bin"), nested).unwrap();
}

fn set_mtime(path: &Path, secs: u64) {
    let time = std::time::UNIX_EPOCH + Duration::from_secs(secs);
    OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(time)
        .unwrap();
}

fn push_len_prefixed(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn raw_baext_bundle(
    id: &str,
    version: &str,
    target: &str,
    kind: ExtBundleKind,
    entries: &[(&str, u32, &[u8])],
) -> (Vec<u8>, [u8; 32]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"BAEXTB01");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.push(kind as u8);
    push_len_prefixed(&mut out, id);
    push_len_prefixed(&mut out, version);
    push_len_prefixed(&mut out, target);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (rel, mode, data) in entries {
        push_len_prefixed(&mut out, rel);
        out.extend_from_slice(&mode.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(data);
    }
    let hash = *blake3::hash(&out).as_bytes();
    (out, hash)
}

fn build_ext_envelope(scene: &[u8], bundle: &PackedBundle) -> Vec<u8> {
    let mut index = Vec::new();
    index.extend_from_slice(&1u32.to_le_bytes());
    index.extend_from_slice(&(scene.len() as u64).to_le_bytes());
    index.extend_from_slice(&1u32.to_le_bytes());
    push_len_prefixed(&mut index, &bundle.id);
    push_len_prefixed(&mut index, &bundle.target);
    index.push(bundle.kind as u8);
    index.extend_from_slice(&bundle.blake3);
    index.extend_from_slice(&(scene.len() as u64).to_le_bytes());
    index.extend_from_slice(&(bundle.bytes.len() as u64).to_le_bytes());
    let index_len = index.len() as u32;
    let mut out = Vec::with_capacity(scene.len() + bundle.bytes.len() + index.len() + 12);
    out.extend_from_slice(scene);
    out.extend_from_slice(bundle.bytes.as_slice());
    out.extend_from_slice(&index);
    out.extend_from_slice(&index_len.to_le_bytes());
    out.extend_from_slice(b"BAEXTE01");
    out
}

fn resolve_source_for_worker(
    required: &[ExtRequirement],
    caps: &ExtCaps,
    extra_source: ExtSource,
    fetch_cache: &Path,
) -> std::result::Result<(), MissingExtensionsError> {
    let opts = ResolveOptions {
        extra_search_dirs: Vec::new(),
        use_default_search_dirs: false,
        extra_sources: vec![extra_source],
        config_path: None,
        fetch_cache: fetch_cache.to_path_buf(),
        allow_network: false,
    };
    resolve_for_targets(required, std::slice::from_ref(caps), &opts).map(|_| ())
}

#[tear_pbt::test(profile = "pr")]
fn p_farm_ext_same_version_rebuild_hash_and_reconcile() {
    const EXT_ID: &str = "baku.telemetry_probe";
    const EXT_VERSION: &str = "1.4.2";
    let cases = r#gen::tuple((
        r#gen::u8_range(0..=6),
        r#gen::usize_range(0..=4095),
        r#gen::u8_range(1..=255),
    ));
    let host_target = host_target_triple();
    let lib_bytes: Vec<u8> = (0..512u32).map(|i| (i * 37 + 11) as u8).collect();
    let marker = b"MARKER_BASE_ASSET".to_vec();
    let nested = b"NESTED_BASE_ASSET_BYTES_FOR_HASHING".to_vec();
    let lib_name = native_lib_filename("telemetry_probe");
    property(cases, |cx, (kind, index, seed)| {
        let label = match kind {
            0 => "library-byte",
            1 => "nested-asset-byte",
            2 => "asset-add",
            3 => "asset-remove",
            4 => "asset-rename",
            5 => "manifest-comment-byte",
            _ => "identical-reordered-mtime",
        };
        cx.collect(label);
        let dir = tempfile::tempdir().unwrap();
        let baseline_dir = dir.path().join("baseline");
        write_prebuilt_ext_dir(
            &baseline_dir,
            EXT_ID,
            EXT_VERSION,
            "telemetry_probe",
            &lib_bytes,
            &marker,
            &nested,
        );
        for (rel, secs) in [
            ("extension.toml", 100u64),
            (lib_name.as_str(), 101),
            ("assets/marker.bin", 102),
            ("assets/sub/file.bin", 103),
        ] {
            set_mtime(&baseline_dir.join(rel), secs);
        }
        let manifest_bytes = fs::read(baseline_dir.join("extension.toml")).unwrap();
        let baseline_pack = pack_binary_dir(&baseline_dir, &host_target, true).unwrap();
        let baseline_hash = hash_binary_dir(&baseline_dir, &host_target, true).unwrap();
        assert_eq!(baseline_hash, baseline_pack.blake3);
        assert_eq!(baseline_pack.id, EXT_ID);
        assert_eq!(baseline_pack.version, EXT_VERSION);

        let candidate_dir = dir.path().join("candidate");
        if kind == 6 {
            fs::create_dir_all(candidate_dir.join("assets/sub")).unwrap();
            fs::write(candidate_dir.join("assets/sub/file.bin"), &nested).unwrap();
            set_mtime(&candidate_dir.join("assets/sub/file.bin"), 700);
            fs::write(candidate_dir.join("assets/marker.bin"), &marker).unwrap();
            set_mtime(&candidate_dir.join("assets/marker.bin"), 701);
            fs::write(candidate_dir.join(&lib_name), &lib_bytes).unwrap();
            set_mtime(&candidate_dir.join(&lib_name), 702);
            fs::write(candidate_dir.join("extension.toml"), &manifest_bytes).unwrap();
            set_mtime(&candidate_dir.join("extension.toml"), 703);
        } else {
            write_prebuilt_ext_dir(
                &candidate_dir,
                EXT_ID,
                EXT_VERSION,
                "telemetry_probe",
                &lib_bytes,
                &marker,
                &nested,
            );
            match kind {
                0 => {
                    let p = candidate_dir.join(&lib_name);
                    let mut bytes = fs::read(&p).unwrap();
                    let pos = index % bytes.len();
                    bytes[pos] ^= 1u8 << (seed % 8);
                    fs::write(&p, bytes).unwrap();
                }
                1 => {
                    let p = candidate_dir.join("assets/sub/file.bin");
                    let mut bytes = fs::read(&p).unwrap();
                    let pos = index % bytes.len();
                    bytes[pos] ^= 1u8 << (seed % 8);
                    fs::write(&p, bytes).unwrap();
                }
                2 => {
                    fs::write(
                        candidate_dir.join(format!("assets/extra_{seed}.bin")),
                        b"added asset payload",
                    )
                    .unwrap();
                }
                3 => {
                    fs::remove_file(candidate_dir.join("assets/sub/file.bin")).unwrap();
                }
                4 => {
                    fs::rename(
                        candidate_dir.join("assets/sub/file.bin"),
                        candidate_dir.join(format!("assets/sub/renamed_{seed}.bin")),
                    )
                    .unwrap();
                }
                5 => {
                    let p = candidate_dir.join("extension.toml");
                    let mut text = fs::read_to_string(&p).unwrap();
                    text.push_str(&format!("# rebuilt {seed}\n"));
                    fs::write(&p, text).unwrap();
                }
                _ => unreachable!(),
            }
        }

        let candidate_pack = pack_binary_dir(&candidate_dir, &host_target, true).unwrap();
        let candidate_hash = hash_binary_dir(&candidate_dir, &host_target, true).unwrap();
        assert_eq!(candidate_hash, candidate_pack.blake3);
        assert_eq!(candidate_pack.id, EXT_ID);
        assert_eq!(candidate_pack.version, EXT_VERSION);
        let expected_identical = kind == 6;
        assert_eq!(
            candidate_pack.blake3 == baseline_pack.blake3,
            expected_identical,
            "case {label}: same id/version bundle hash sensitivity failed"
        );

        let stale_caps = ExtCaps {
            target: host_target.clone(),
            has_blood: false,
            installed: vec![InstalledExt {
                id: EXT_ID.to_owned(),
                version: EXT_VERSION.to_owned(),
                blake3: baseline_pack.blake3,
            }],
        };
        let required = vec![ExtRequirement {
            id: EXT_ID.to_owned(),
            eval_ids: Vec::new(),
            provenance: None,
        }];
        let opts = ResolveOptions {
            extra_search_dirs: Vec::new(),
            use_default_search_dirs: false,
            extra_sources: vec![ExtSource {
                id: EXT_ID.to_owned(),
                source: candidate_dir.display().to_string(),
                target: None,
            }],
            config_path: None,
            fetch_cache: dir.path().join("fetch"),
            allow_network: false,
        };
        let resolved = resolve_for_targets(&required, std::slice::from_ref(&stale_caps), &opts)
            .expect("rebuilt same-version extension resolves");
        if expected_identical {
            assert!(
                resolved[0].is_empty(),
                "identical bytes must reconcile as an exact (id, blake3) match"
            );
        } else {
            assert_eq!(
                resolved[0].len(),
                1,
                "rebuilt same-version extension must be shipped, never treated as stale match"
            );
            assert_eq!(resolved[0][0].blake3, candidate_pack.blake3);
            assert_ne!(resolved[0][0].blake3, baseline_pack.blake3);
            assert!(stale_caps.has_extension_digest(EXT_ID, &baseline_pack.blake3));
            assert!(!stale_caps.has_extension_digest(EXT_ID, &resolved[0][0].blake3));
        }
    })
    .seed(0x4641_524d_0632)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-FARM-EXT-02")
    .title("same-version rebuilds change full-bundle blake3 and force transfer")
    .check();
}

#[test]
fn p_farm_ext_source_bundle_hash_covers_assets_and_ignores_mtime() {
    let dir = tempfile::tempdir().unwrap();
    let id = "baku.source_hash_probe";
    let version = "0.8.1";
    let blood =
        "@export(\"source_hash_probe_ping\")\npub fn source_hash_probe_ping() -> i32 { 41 }\n";
    let marker = b"SOURCE_MARKER_V1";
    let nested = b"SOURCE_NESTED_ASSET_BYTES";
    let base_dir = dir.path().join("src-base");
    write_source_ext_dir(
        &base_dir,
        id,
        version,
        "source_hash_probe",
        blood,
        marker,
        nested,
    );
    let baseline = pack_source_dir(&base_dir).unwrap();
    assert_eq!(baseline.kind, ExtBundleKind::Source);
    assert_eq!(baseline.version, version);

    let copy_dir = dir.path().join("src-copy");
    fs::create_dir_all(copy_dir.join("assets/sub")).unwrap();
    fs::write(copy_dir.join("assets/sub/file.bin"), nested).unwrap();
    set_mtime(&copy_dir.join("assets/sub/file.bin"), 11);
    fs::write(copy_dir.join("assets/marker.bin"), marker).unwrap();
    set_mtime(&copy_dir.join("assets/marker.bin"), 12);
    fs::write(copy_dir.join("lib.blood"), blood).unwrap();
    set_mtime(&copy_dir.join("lib.blood"), 13);
    fs::write(
        copy_dir.join("extension.toml"),
        fs::read(base_dir.join("extension.toml")).unwrap(),
    )
    .unwrap();
    set_mtime(&copy_dir.join("extension.toml"), 14);
    let copied = pack_source_dir(&copy_dir).unwrap();
    assert_eq!(
        copied.blake3, baseline.blake3,
        "identical source bundle bytes with different creation order/mtimes must hash equally"
    );

    let asset_mut_dir = dir.path().join("src-asset-mut");
    write_source_ext_dir(
        &asset_mut_dir,
        id,
        version,
        "source_hash_probe",
        blood,
        marker,
        nested,
    );
    let p = asset_mut_dir.join("assets/sub/file.bin");
    let mut bytes = fs::read(&p).unwrap();
    bytes[0] ^= 0x01;
    fs::write(&p, bytes).unwrap();
    let asset_mut = pack_source_dir(&asset_mut_dir).unwrap();
    assert_eq!(asset_mut.id, id);
    assert_eq!(asset_mut.version, version);
    assert_ne!(asset_mut.blake3, baseline.blake3);

    let blood_mut_dir = dir.path().join("src-blood-mut");
    write_source_ext_dir(
        &blood_mut_dir,
        id,
        version,
        "source_hash_probe",
        blood,
        marker,
        nested,
    );
    let p = blood_mut_dir.join("lib.blood");
    let mut bytes = fs::read(&p).unwrap();
    bytes[0] ^= 0x01;
    fs::write(&p, bytes).unwrap();
    let blood_mut = pack_source_dir(&blood_mut_dir).unwrap();
    assert_eq!(blood_mut.id, id);
    assert_eq!(blood_mut.version, version);
    assert_ne!(blood_mut.blake3, baseline.blake3);
}

#[cfg(unix)]
#[derive(Clone, Debug)]
struct WarmObservation {
    offers: Vec<PathBuf>,
    root: PathBuf,
    value: i32,
    marker: Vec<u8>,
    nested: Vec<u8>,
}

#[cfg(unix)]
#[derive(Default)]
struct WarmExtState {
    offer_dirs: Mutex<Vec<PathBuf>>,
    loaded: Mutex<Option<(PathBuf, i32)>>,
    observations: Mutex<Vec<WarmObservation>>,
    dlopen_calls: AtomicUsize,
    errors: Mutex<Vec<String>>,
}

#[cfg(unix)]
struct WarmExtRenderer {
    state: Arc<WarmExtState>,
    local_ext_root: PathBuf,
}

#[cfg(unix)]
fn find_native_lib(root: &Path, lib_base: &str) -> Option<PathBuf> {
    let fname = native_lib_filename(lib_base);
    let target = host_target_triple();
    [
        root.join(&fname),
        root.join("lib").join(&fname),
        root.join("lib").join(&target).join(&fname),
        root.join("bin").join(&target).join(&fname),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

#[cfg(unix)]
impl WarmExtRenderer {
    fn load_value(&self, root: &Path) -> std::result::Result<i32, Reason> {
        let Some(lib_path) = find_native_lib(root, "warm_probe") else {
            self.state.errors.lock().unwrap().push(format!(
                "missing warm_probe library under {}",
                root.display()
            ));
            return Err(Reason::Failed);
        };
        let c_path = std::ffi::CString::new(lib_path.to_string_lossy().as_bytes())
            .map_err(|_| Reason::Failed)?;
        // SAFETY: loads the freshly compiled C fixture shared library from its
        // content-addressed cache directory and calls its 0-arg i32 symbol.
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
                self.state.errors.lock().unwrap().push(detail);
                return Err(Reason::Failed);
            }
            let sym = libc::dlsym(handle, c"warm_probe_value".as_ptr());
            if sym.is_null() {
                self.state
                    .errors
                    .lock()
                    .unwrap()
                    .push("missing warm_probe_value symbol".into());
                return Err(Reason::Failed);
            }
            let f: extern "C" fn() -> i32 = std::mem::transmute(sym);
            f()
        };
        self.state.dlopen_calls.fetch_add(1, SeqCst);
        Ok(val)
    }
}

#[cfg(unix)]
impl Renderer for WarmExtRenderer {
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        *self.state.offer_dirs.lock().unwrap() = dirs;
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
            self.state.errors.lock().unwrap().push(format!(
                "envelope was not stripped cleanly: len={}",
                bytes.len()
            ));
            return Err(Reason::Failed);
        }
        let offers = self.state.offer_dirs.lock().unwrap().clone();
        let chosen = offers
            .first()
            .cloned()
            .unwrap_or_else(|| self.local_ext_root.clone());
        let root = fs::canonicalize(&chosen).unwrap_or(chosen);
        let marker = match fs::read(root.join("assets/marker.bin")) {
            Ok(v) => v,
            Err(e) => {
                self.state
                    .errors
                    .lock()
                    .unwrap()
                    .push(format!("marker read failed under {}: {e}", root.display()));
                return Err(Reason::Failed);
            }
        };
        let nested = match fs::read(root.join("assets/sub/file.bin")) {
            Ok(v) => v,
            Err(e) => {
                self.state.errors.lock().unwrap().push(format!(
                    "nested asset read failed under {}: {e}",
                    root.display()
                ));
                return Err(Reason::Failed);
            }
        };
        let cached = {
            let loaded = self.state.loaded.lock().unwrap();
            loaded
                .as_ref()
                .filter(|(loaded_root, _)| *loaded_root == root)
                .map(|(_, value)| *value)
        };
        let value = match cached {
            Some(value) => value,
            None => {
                let value = self.load_value(&root)?;
                *self.state.loaded.lock().unwrap() = Some((root.clone(), value));
                value
            }
        };
        self.state
            .observations
            .lock()
            .unwrap()
            .push(WarmObservation {
                offers,
                root,
                value,
                marker,
                nested,
            });
        Ok(png_frame(value as u8, (unit.frame * 17) as u8, 200))
    }
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn compile_c_ext(
    dir: &Path,
    id: &str,
    version: &str,
    lib_base: &str,
    symbol: &str,
    value: i32,
    marker: &[u8],
    nested: &[u8],
) {
    fs::create_dir_all(dir.join("assets/sub")).unwrap();
    fs::write(
        dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{id}\"\nversion = \"{version}\"\n\n[native]\nabi_version = 3\nlibrary = \"{lib_base}\"\n"
        ),
    )
    .unwrap();
    fs::write(dir.join("assets/marker.bin"), marker).unwrap();
    fs::write(dir.join("assets/sub/file.bin"), nested).unwrap();
    let src = tempfile::tempdir().unwrap();
    let c_path = src.path().join(format!("{lib_base}.c"));
    fs::write(
        &c_path,
        format!("int {symbol}(void) {{ return {value}; }}\n"),
    )
    .unwrap();
    let out_lib = dir.join(native_lib_filename(lib_base));
    let mut command = std::process::Command::new("cc");
    if cfg!(target_os = "macos") {
        command.args(["-dynamiclib", "-fPIC", "-O2"]);
    } else {
        command.args(["-shared", "-fPIC", "-O2"]);
    }
    let status = command
        .arg(&c_path)
        .arg("-o")
        .arg(&out_lib)
        .status()
        .expect("invoke cc");
    assert!(status.success(), "failed to compile {lib_base}.c");
}

#[cfg(unix)]
async fn wait_worker_ready(home: &Home) -> Result<()> {
    timeout(WAIT, async {
        while !home.ready(GENERATION, Device::Cpu) {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("worker ready")?;
    Ok(())
}

#[cfg(unix)]
async fn wait_observations(state: &WarmExtState, count: usize) -> Result<()> {
    timeout(WAIT, async {
        loop {
            let seen = state.observations.lock().unwrap().len();
            if seen >= count {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("timed out waiting for warm renderer observations")?;
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn p_farm_ext_warm_worker_rekeys_on_ext_dirs_change() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let host_target = host_target_triple();
    let id = "baku.warm_probe";
    let version = "2.0.0";
    let lib_base = "warm_probe";
    let lib_name = native_lib_filename(lib_base);

    let worker_exts = dir.path().join("worker-exts");
    let worker_ext_v1 = worker_exts.join(id);
    compile_c_ext(
        &worker_ext_v1,
        id,
        version,
        lib_base,
        "warm_probe_value",
        111,
        b"marker-v1",
        b"nested-v1",
    );

    let home_exts = dir.path().join("home-exts");
    let home_ext = home_exts.join(id);
    fs::create_dir_all(home_ext.join("assets/sub"))?;
    for rel in [
        "extension.toml",
        "assets/marker.bin",
        "assets/sub/file.bin",
        lib_name.as_str(),
    ] {
        fs::copy(worker_ext_v1.join(rel), home_ext.join(rel))?;
    }
    let v1_packed = pack_binary_dir(&home_ext, &host_target, true)?;
    let v1_hash = hash_binary_dir(&home_ext, &host_target, true)?;
    assert_eq!(v1_hash, v1_packed.blake3);
    assert_eq!(v1_packed.id, id);
    assert_eq!(v1_packed.version, version);

    let discovered = discover_host_caps(std::slice::from_ref(&worker_exts));
    let advertised = discovered
        .installed
        .iter()
        .find(|e| e.id == id)
        .context("worker discovers preinstalled native extension")?
        .clone();
    assert_eq!(advertised.version, version);
    assert_eq!(
        advertised.blake3, v1_packed.blake3,
        "worker advertises full-bundle blake3, not manifest/library-only hash"
    );
    let worker_caps = ExtCaps {
        target: host_target.clone(),
        has_blood: false,
        installed: vec![advertised],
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
        Trust::fixture(&dir.path().join("home"), Role::Home, ba_farm::random())?,
        dir.path().join("jobs"),
        vec![CPU],
    )?
    .with_ext_resolve_options(opts);
    let server = home.listen(LAN).await?;

    let state = Arc::new(WarmExtState::default());
    let worker = Arc::new(
        Worker::bind(
            Trust::fixture(
                &dir.path().join("w-worker"),
                Role::Worker,
                ba_farm::random(),
            )?,
            LAN,
            dir.path().join("w-cas"),
            CPU,
            WarmExtRenderer {
                state: state.clone(),
                local_ext_root: worker_ext_v1.clone(),
            },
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
    wait_worker_ready(&home).await?;

    let required = vec![ExtRequirement {
        id: id.to_owned(),
        eval_ids: vec!["baku.warm_probe.eval".into()],
        provenance: None,
    }];
    let run_job = || {
        let home = home.clone();
        let worker_id = worker.id().to_string();
        let required = required.clone();
        async move {
            let spec = RunSpec {
                worker: Some(worker_id),
                calibration: Default::default(),
                session: "shot".into(),
                job: Some("warm-probe-job".into()),
                recipe: Recipe {
                    device: Device::Cpu,
                    product: Product::Sequence,
                    width: 16,
                    height: 16,
                    percentage: 100,
                    samples: 2,
                },
                frames: vec![1],
                chunk_size: 1,
                extensions: ExtRunSpec {
                    required,
                    sources: Vec::new(),
                    bake_actors: false,
                },
            };
            let mut run = timeout(WAIT, async {
                loop {
                    if let Some(run) = home.start(spec.clone(), GENERATION, make_scene(0x77))? {
                        return Ok::<_, anyhow::Error>(run);
                    }
                    sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .context("timed out waiting for warm worker idle")??;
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

    let canonical_worker_v1 = fs::canonicalize(&worker_ext_v1)?;

    // Job 1: exact (id, blake3) match against the worker's preinstalled build.
    run_job().await?;
    wait_observations(&state, 1).await?;
    {
        let obs = state.observations.lock().unwrap().clone();
        assert_eq!(obs.len(), 1);
        assert!(
            obs[0].offers.is_empty(),
            "exact digest match must ship no extension bundle: {:?}",
            obs[0].offers
        );
        assert_eq!(obs[0].root, canonical_worker_v1);
        assert_eq!(obs[0].value, 111);
        assert_eq!(obs[0].marker, b"marker-v1");
        assert_eq!(obs[0].nested, b"nested-v1");
        assert_eq!(state.dlopen_calls.load(SeqCst), 1);
    }

    // Job 2: unchanged bytes must reuse the warm loaded handle and offer dirs.
    run_job().await?;
    wait_observations(&state, 2).await?;
    {
        let obs = state.observations.lock().unwrap().clone();
        assert!(obs[1].offers.is_empty());
        assert_eq!(obs[1].root, canonical_worker_v1);
        assert_eq!(obs[1].value, 111);
        assert_eq!(
            state.dlopen_calls.load(SeqCst),
            1,
            "unchanged extension must reuse the warm dlopened library"
        );
    }

    // Rebuild in place: same id and version, new .so + nested asset bytes.
    compile_c_ext(
        &home_ext,
        id,
        version,
        lib_base,
        "warm_probe_value",
        222,
        b"marker-v2",
        b"nested-v2",
    );
    let v2_packed = pack_binary_dir(&home_ext, &host_target, true)?;
    let v2_hash = hash_binary_dir(&home_ext, &host_target, true)?;
    assert_eq!(v2_hash, v2_packed.blake3);
    assert_eq!(v2_packed.id, id);
    assert_eq!(v2_packed.version, version);
    assert_ne!(v2_packed.blake3, v1_packed.blake3);
    let cache_root = worker.ext_cache_root().to_path_buf();
    let expected_v2 = cached_ext_dir(&cache_root, id, &v2_packed.blake3);

    // Job 3: warm worker must be re-keyed to the new content-addressed ext dir.
    run_job().await?;
    wait_observations(&state, 3).await?;
    {
        let obs = state.observations.lock().unwrap().clone();
        assert_eq!(obs[2].offers, vec![expected_v2.clone()]);
        assert_eq!(obs[2].root, fs::canonicalize(&expected_v2)?);
        assert_ne!(obs[2].root, canonical_worker_v1);
        assert_eq!(obs[2].value, 222);
        assert_eq!(obs[2].marker, b"marker-v2");
        assert_eq!(obs[2].nested, b"nested-v2");
        assert_eq!(state.dlopen_calls.load(SeqCst), 2);
    }
    assert!(expected_v2.join(".ready").is_file());

    // Job 4: same rebuilt bundle hash re-shipped to the same cache dir reuses it.
    run_job().await?;
    wait_observations(&state, 4).await?;
    {
        let obs = state.observations.lock().unwrap().clone();
        assert_eq!(obs[3].offers, vec![expected_v2.clone()]);
        assert_eq!(obs[3].root, fs::canonicalize(&expected_v2)?);
        assert_eq!(obs[3].value, 222);
        assert_eq!(
            state.dlopen_calls.load(SeqCst),
            2,
            "same content-addressed ext dir must reuse the warm dlopened library"
        );
    }

    // Asset-only change (identical .so bytes) must also re-key the warm worker.
    fs::write(home_ext.join("assets/marker.bin"), b"marker-v3")?;
    fs::write(home_ext.join("assets/sub/file.bin"), b"nested-v3")?;
    let v3_packed = pack_binary_dir(&home_ext, &host_target, true)?;
    let v3_hash = hash_binary_dir(&home_ext, &host_target, true)?;
    assert_eq!(v3_hash, v3_packed.blake3);
    assert_eq!(v3_packed.id, id);
    assert_eq!(v3_packed.version, version);
    assert_ne!(v3_packed.blake3, v2_packed.blake3);
    let expected_v3 = cached_ext_dir(&cache_root, id, &v3_packed.blake3);
    assert_ne!(expected_v3, expected_v2);

    // Job 5: warm worker re-keys to the asset-only content dir and reloads it.
    run_job().await?;
    wait_observations(&state, 5).await?;
    {
        let obs = state.observations.lock().unwrap().clone();
        assert_eq!(obs[4].offers, vec![expected_v3.clone()]);
        assert_eq!(obs[4].root, fs::canonicalize(&expected_v3)?);
        assert_eq!(obs[4].value, 222);
        assert_eq!(obs[4].marker, b"marker-v3");
        assert_eq!(obs[4].nested, b"nested-v3");
        assert_eq!(state.dlopen_calls.load(SeqCst), 3);
    }
    assert_eq!(
        fs::read(expected_v2.join("assets/marker.bin"))?,
        b"marker-v2"
    );
    assert_eq!(
        fs::read(expected_v3.join("assets/marker.bin"))?,
        b"marker-v3"
    );
    assert_eq!(
        find_cached_ext_dir(&cache_root, id, &v2_packed.blake3),
        Some(expected_v2)
    );
    assert_eq!(
        find_cached_ext_dir(&cache_root, id, &v3_packed.blake3),
        Some(expected_v3)
    );
    assert!(
        state.errors.lock().unwrap().is_empty(),
        "renderer errors: {:?}",
        state.errors.lock().unwrap()
    );

    task.abort();
    let _ = task.await;
    worker.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

fn assert_broken_ext_source(
    required: &[ExtRequirement],
    caps: &ExtCaps,
    id: &str,
    source_path: &Path,
    fetch: &Path,
    expected_details: &[&str],
) {
    let spec = format!("{id}={}", source_path.display());
    let source = parse_ext_source_flag(&spec).expect("valid --ext-source syntax");
    let err = resolve_source_for_worker(required, caps, source, fetch).expect_err(&format!(
        "broken --ext-source {spec} must fail loudly, never silently fall back to stale worker copy"
    ));
    let msg = format!("{err}");
    let path_text = source_path.display().to_string();
    assert!(
        msg.contains("Farm extension preflight failed"),
        "missing loud preflight header for {spec}: {msg}"
    );
    assert!(
        msg.contains(id),
        "error must name extension id for {spec}: {msg}"
    );
    assert!(
        msg.contains(&path_text),
        "error must name source path {path_text} for {spec}: {msg}"
    );
    for detail in expected_details.iter().copied() {
        assert!(
            msg.contains(detail),
            "missing explicit detail {detail:?} for {spec}: {msg}"
        );
    }
}

#[test]
fn p_farm_ext_broken_ext_source_fails_loudly_without_stale_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let id = "baku.broken_probe";
    let version = "3.1.4";
    let host_target = host_target_triple();
    let stale_dir = dir.path().join("stale-worker-copy");
    write_prebuilt_ext_dir(
        &stale_dir,
        id,
        version,
        "broken_probe",
        b"stale-library-bytes",
        b"stale-marker",
        b"stale-nested",
    );
    let stale_bundle = pack_binary_dir(&stale_dir, &host_target, true).unwrap();
    let stale_caps = ExtCaps {
        target: host_target.clone(),
        has_blood: false,
        installed: vec![InstalledExt {
            id: id.to_owned(),
            version: version.to_owned(),
            blake3: stale_bundle.blake3,
        }],
    };
    let required = vec![ExtRequirement {
        id: id.to_owned(),
        eval_ids: Vec::new(),
        provenance: None,
    }];
    let fetch = dir.path().join("fetch");

    for (bad, needle) in [
        ("baku.broken_probe", "<ID>=<PATH|URL>"),
        ("baku.broken_probe=", "must not be empty"),
        ("=/tmp/foo", "extension ID must not be empty"),
        ("baku.broken_probe@=/tmp/foo", "target after '@'"),
    ] {
        let err = parse_ext_source_flag(bad).expect_err("malformed --ext-source must fail loudly");
        assert!(
            err.contains("invalid --ext-source"),
            "missing flag prefix for {bad:?}: {err}"
        );
        assert!(
            err.contains(needle),
            "missing detail {needle:?} for {bad:?}: {err}"
        );
    }

    let nonexistent = dir.path().join("does-not-exist");
    assert_broken_ext_source(
        &required,
        &stale_caps,
        id,
        &nonexistent,
        &fetch,
        &["path does not exist"],
    );

    let plain_file = dir.path().join("plain-file.bin");
    fs::write(&plain_file, b"not a BAEXTB01 bundle and not a tar archive").unwrap();
    assert_broken_ext_source(
        &required,
        &stale_caps,
        id,
        &plain_file,
        &fetch,
        &["archive"],
    );

    let corrupt_dir = dir.path().join("corrupt-manifest");
    fs::create_dir_all(&corrupt_dir).unwrap();
    fs::write(
        corrupt_dir.join("extension.toml"),
        b"[extension\nid = \"unterminated\n",
    )
    .unwrap();
    fs::write(corrupt_dir.join(native_lib_filename("broken_probe")), b"x").unwrap();
    assert_broken_ext_source(
        &required,
        &stale_caps,
        id,
        &corrupt_dir,
        &fetch,
        &["TOML manifest parse error"],
    );

    let missing_dir = dir.path().join("missing-manifest");
    fs::create_dir_all(&missing_dir).unwrap();
    fs::write(missing_dir.join(native_lib_filename("broken_probe")), b"x").unwrap();
    assert_broken_ext_source(
        &required,
        &stale_caps,
        id,
        &missing_dir,
        &fetch,
        &["no extension.toml found"],
    );

    let wrong_id_dir = dir.path().join("wrong-id-manifest");
    write_prebuilt_ext_dir(
        &wrong_id_dir,
        "baku.other_extension",
        version,
        "broken_probe",
        b"other-library",
        b"other-marker",
        b"other-nested",
    );
    assert_broken_ext_source(
        &required,
        &stale_caps,
        id,
        &wrong_id_dir,
        &fetch,
        &[
            "declares 'baku.other_extension'",
            "expected 'baku.broken_probe'",
        ],
    );

    let wrong_abi_dir = dir.path().join("wrong-abi-manifest");
    fs::create_dir_all(&wrong_abi_dir).unwrap();
    fs::write(
        wrong_abi_dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{id}\"\nversion = \"{version}\"\n\n[native]\nabi_version = 1\nlibrary = \"broken_probe\"\n"
        ),
    )
    .unwrap();
    fs::write(
        wrong_abi_dir.join(native_lib_filename("broken_probe")),
        b"abi1",
    )
    .unwrap();
    assert_broken_ext_source(
        &required,
        &stale_caps,
        id,
        &wrong_abi_dir,
        &fetch,
        &["ABI mismatch"],
    );

    let wrong_id_bundle = pack_binary_dir(&wrong_id_dir, &host_target, true).unwrap();
    let wrong_id_bundle_file = dir.path().join("wrong-id.baext");
    fs::write(&wrong_id_bundle_file, wrong_id_bundle.bytes.as_slice()).unwrap();
    assert_broken_ext_source(
        &required,
        &stale_caps,
        id,
        &wrong_id_bundle_file,
        &fetch,
        &[
            "contains 'baku.other_extension'",
            "expected 'baku.broken_probe'",
        ],
    );

    let (traversal_bytes, traversal_hash) = raw_baext_bundle(
        id,
        version,
        &host_target,
        ExtBundleKind::Binary,
        &[
            ("../escape.txt", 0o644, b"escaped payload"),
            ("extension.toml", 0o644, b"manifest"),
        ],
    );
    let traversal_file = dir.path().join("traversal.baext");
    fs::write(&traversal_file, &traversal_bytes).unwrap();
    assert_broken_ext_source(
        &required,
        &stale_caps,
        id,
        &traversal_file,
        &fetch,
        &["escapes extension root", "../escape.txt"],
    );
    let traversal_cache = dir.path().join("traversal-cache");
    let err = unpack_and_cache(&traversal_cache, id, traversal_hash, &traversal_bytes)
        .expect_err("path-traversal bundle must fail loudly");
    assert!(
        format!("{err:#}").contains("escapes extension root"),
        "missing traversal reason: {err:#}"
    );
    assert!(find_cached_ext_dir(&traversal_cache, id, &traversal_hash).is_none());
    assert!(!dir.path().join("escape.txt").exists());

    let mut tampered = stale_bundle.bytes.as_slice().to_vec();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    let mismatch_cache = dir.path().join("mismatch-cache");
    let err = unpack_and_cache(&mismatch_cache, id, stale_bundle.blake3, &tampered)
        .expect_err("arriving bundle bytes with wrong BLAKE3 must fail loudly");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("BLAKE3 mismatch"),
        "missing hash mismatch: {msg}"
    );
    assert!(msg.contains(id), "missing extension id: {msg}");
    assert!(
        msg.contains("expected") && msg.contains("got"),
        "missing expected/got hashes: {msg}"
    );
    assert!(find_cached_ext_dir(&mismatch_cache, id, &stale_bundle.blake3).is_none());
    assert!(
        !mismatch_cache.join("ext").exists(),
        "failed arrival must not leave any cached extension tree"
    );
}

#[cfg(unix)]
const OUTSIDE_SECRET: &[u8] = b"OUTSIDE_SECRET_BYTES_MUST_NEVER_ENTER_BUNDLE";

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn check_symlink_escape_case(
    root: &Path,
    label: &str,
    id: &str,
    host_target: &str,
    required: &[ExtRequirement],
    caps: &ExtCaps,
    fetch: &Path,
    secret: &[u8],
    issues: &mut Vec<String>,
) {
    let explicit = |msg: &str| {
        let lower = msg.to_ascii_lowercase();
        lower.contains("symlink")
            && (lower.contains("escape") || lower.contains("outside") || lower.contains("root"))
    };
    let has_secret = |bytes: &[u8]| {
        !secret.is_empty()
            && secret.len() <= bytes.len()
            && bytes.windows(secret.len()).any(|w| w == secret)
    };

    match pack_binary_dir(root, host_target, true) {
        Ok(bundle) => {
            let leak = if has_secret(&bundle.bytes) {
                " and leaked outside bytes into the bundle"
            } else {
                ""
            };
            issues.push(format!(
                "{label}: pack_binary_dir succeeded instead of failing loudly{leak}"
            ));
        }
        Err(err) => {
            let msg = format!("{err:#}");
            if !explicit(&msg) {
                issues.push(format!(
                    "{label}: pack_binary_dir error was not explicit about symlink escape: {msg}"
                ));
            }
        }
    }
    match hash_binary_dir(root, host_target, true) {
        Ok(_) => {
            issues.push(format!(
                "{label}: hash_binary_dir succeeded instead of failing loudly"
            ));
        }
        Err(err) => {
            let msg = format!("{err:#}");
            if !explicit(&msg) {
                issues.push(format!(
                    "{label}: hash_binary_dir error was not explicit about symlink escape: {msg}"
                ));
            }
        }
    }
    let spec = format!("{id}={}", root.display());
    let source = parse_ext_source_flag(&spec).expect("valid --ext-source syntax");
    match resolve_source_for_worker(required, caps, source, fetch) {
        Ok(()) => issues.push(format!(
            "{label}: resolve_for_targets succeeded instead of failing loudly"
        )),
        Err(err) => {
            let msg = format!("{err}");
            if !explicit(&msg) {
                issues.push(format!(
                    "{label}: resolver error was not explicit about symlink escape: {msg}"
                ));
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn p_farm_ext_symlink_escape_sources_fail_loudly_without_stale_fallback() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let id = "baku.symlink_probe";
    let version = "5.0.0";
    let host_target = host_target_triple();

    let outside_dir = dir.path().join("outside");
    fs::create_dir_all(&outside_dir).unwrap();
    let secret_file = outside_dir.join("secret.bin");
    fs::write(&secret_file, OUTSIDE_SECRET).unwrap();
    let outside_ext = dir.path().join("outside-ext");
    write_prebuilt_ext_dir(
        &outside_ext,
        id,
        version,
        "symlink_probe",
        b"OUTSIDE_SHARED_LIBRARY_BYTES",
        b"outside-marker",
        b"outside-nested",
    );

    let stale_dir = dir.path().join("stale-worker-copy");
    write_prebuilt_ext_dir(
        &stale_dir,
        id,
        version,
        "symlink_probe",
        b"stale-lib",
        b"stale-marker",
        b"stale-nested",
    );
    let stale_bundle = pack_binary_dir(&stale_dir, &host_target, true).unwrap();
    let caps = ExtCaps {
        target: host_target.clone(),
        has_blood: false,
        installed: vec![InstalledExt {
            id: id.to_owned(),
            version: version.to_owned(),
            blake3: stale_bundle.blake3,
        }],
    };
    let required = vec![ExtRequirement {
        id: id.to_owned(),
        eval_ids: Vec::new(),
        provenance: None,
    }];
    let fetch = dir.path().join("fetch");
    let mut issues = Vec::new();

    let asset_file_case = dir.path().join("asset-file-symlink");
    write_prebuilt_ext_dir(
        &asset_file_case,
        id,
        version,
        "symlink_probe",
        b"base-lib",
        b"marker",
        b"nested",
    );
    symlink(&secret_file, asset_file_case.join("assets/escape.bin")).unwrap();
    check_symlink_escape_case(
        &asset_file_case,
        "asset file symlink",
        id,
        &host_target,
        &required,
        &caps,
        &fetch,
        OUTSIDE_SECRET,
        &mut issues,
    );

    let asset_dir_case = dir.path().join("asset-dir-symlink");
    write_prebuilt_ext_dir(
        &asset_dir_case,
        id,
        version,
        "symlink_probe",
        b"base-lib",
        b"marker",
        b"nested",
    );
    symlink(&outside_dir, asset_dir_case.join("assets/outside-dir")).unwrap();
    check_symlink_escape_case(
        &asset_dir_case,
        "asset dir symlink",
        id,
        &host_target,
        &required,
        &caps,
        &fetch,
        OUTSIDE_SECRET,
        &mut issues,
    );

    let lib_case = dir.path().join("library-symlink");
    write_prebuilt_ext_dir(
        &lib_case,
        id,
        version,
        "symlink_probe",
        b"placeholder-lib",
        b"marker",
        b"nested",
    );
    let lib_path = lib_case.join(native_lib_filename("symlink_probe"));
    fs::remove_file(&lib_path).unwrap();
    symlink(&secret_file, &lib_path).unwrap();
    check_symlink_escape_case(
        &lib_case,
        "library symlink",
        id,
        &host_target,
        &required,
        &caps,
        &fetch,
        OUTSIDE_SECRET,
        &mut issues,
    );

    let manifest_case = dir.path().join("manifest-symlink");
    fs::create_dir_all(&manifest_case).unwrap();
    symlink(
        outside_ext.join("extension.toml"),
        manifest_case.join("extension.toml"),
    )
    .unwrap();
    check_symlink_escape_case(
        &manifest_case,
        "manifest symlink",
        id,
        &host_target,
        &required,
        &caps,
        &fetch,
        b"OUTSIDE_SHARED_LIBRARY_BYTES",
        &mut issues,
    );

    assert!(
        issues.is_empty(),
        "escaping symlinks must fail loudly with explicit error, never be silently skipped or packed:\n{}",
        issues.join("\n")
    );
}

#[cfg(unix)]
#[test]
fn p_farm_ext_tampered_envelope_hash_mismatch_fails_loudly() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let host_target = host_target_triple();
    let id = "baku.envelope_probe";
    let version = "6.2.0";
    let ext_dir = dir.path().join("envelope-probe");
    compile_c_ext(
        &ext_dir,
        id,
        version,
        "envelope_probe",
        "envelope_probe_value",
        7,
        b"envelope-marker",
        b"envelope-nested",
    );
    let bundle = pack_binary_dir(&ext_dir, &host_target, true)?;
    assert!(!bundle.has_blood_source());
    let scene = make_scene(0x44);
    let valid_envelope = build_ext_envelope(&scene, &bundle);
    let mut tampered = valid_envelope.clone();
    let payload_pos = scene.len() + bundle.bytes.len() / 2;
    tampered[payload_pos] ^= 0x01;
    let staged_bad = dir.path().join("tampered-scene.blend");
    fs::write(&staged_bad, &tampered)?;
    let cache_bad = dir.path().join("cache-bad");
    let err = strip_and_install_envelope(&staged_bad, &cache_bad)
        .expect_err("tampered envelope payload must fail hash mismatch loudly");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("BLAKE3 mismatch"),
        "missing explicit hash mismatch: {msg}"
    );
    assert!(msg.contains(id), "missing extension id: {msg}");
    assert!(find_cached_ext_dir(&cache_bad, id, &bundle.blake3).is_none());
    assert!(
        !cache_bad.join("ext").exists(),
        "failed arrival must not leave an installed cache dir"
    );

    let staged_ok = dir.path().join("valid-scene.blend");
    fs::write(&staged_ok, &valid_envelope)?;
    let cache_ok = dir.path().join("cache-ok");
    let dirs = strip_and_install_envelope(&staged_ok, &cache_ok)?;
    let expected = cached_ext_dir(&cache_ok, id, &bundle.blake3);
    assert_eq!(dirs, vec![expected.clone()]);
    assert_eq!(
        fs::read(&staged_ok)?,
        scene,
        "envelope strip must restore the exact scene bytes"
    );
    assert_eq!(
        fs::read(expected.join("assets/marker.bin"))?,
        b"envelope-marker"
    );
    assert_eq!(
        fs::read(expected.join("assets/sub/file.bin"))?,
        b"envelope-nested"
    );
    assert!(expected.join(".ready").is_file());
    Ok(())
}
