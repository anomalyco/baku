//! G7 (`portable_ext_p2p_chaos`) and G8 (`reconcile_null_id_wedge_chaos`):
//! - G7: cross-ABI / source-bundle P2P extension delivery across two isolated
//!   `ba-farm` workers (corrupt/incompatible root-level prebuilt shared library
//!   with real Blood source and a multi-chunk 5 MiB asset), verifying single-upload
//!   P2P swarm distribution, automatic worker-native `blood` compilation into
//!   `ext-builds/<blake3>-<target_abi>/`, 2nd-run cache hit, verified non-blank
//!   rendered PNG frames, and loud fail-fast rejection when source is absent.
//! - G8: stale `id: null` / `observed_live: false` / `retiring: true` aborted-
//!   spawn reservation recovery via `ba farm reconcile --provider <name>`,
//!   verifying the orphaned `.use` lock is removed, the provider is unwedged,
//!   a subsequent cloud render succeeds cleanly, and zero pods leak.

use crate::{Harness, Workload, config::Provider, process, scenarios::cloud::Cloud};
use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{Cohort, Event, Home},
    endpoint::Network,
    ext::{
        ExtBundleKind, ExtCaps, ExtRequirement, ExtRunSpec, ResolveOptions, cached_ext_build_dir,
        cached_ext_dir, find_cached_ext_dir, host_target_abi, host_target_triple,
        is_blood_available, pack_binary_dir, unpack_and_cache,
    },
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::RunSpec;
use ba_supervisor::{
    durable::now_secs,
    farm::cloud::{Limits, Request, Store},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicI32, AtomicUsize, Ordering::SeqCst},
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
    abi: [0x67; 32],
    profile: [0x68; 32],
    device: Device::Cpu,
};
const GENERATION: Id = [0x07; 16];
const WAIT: Duration = Duration::from_secs(90);
const EXT_ID: &str = "baku.chaos_portable";
const EXT_LIB: &str = "chaos_portable";
const EXPECTED_PING: i32 = 137;

fn render_patterned_png(ping: u8, frame: i32) -> Vec<u8> {
    let mut img = image::RgbaImage::new(32, 32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = ping.wrapping_add((x * 3) as u8);
        let g = ((frame * 29) as u8).wrapping_add((y * 5) as u8);
        let b = if (x + y) % 2 == 0 { 220 } else { 40 };
        *px = image::Rgba([r, g, b, 255]);
    }
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode png");
    out
}

/// Verify a rendered PNG buffer is non-blank (positive mean luminance and
/// non-zero luminance spread).
pub(crate) fn assert_non_blank_png(bytes: &[u8], label: &str) -> Result<(f64, u8, u8)> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .with_context(|| format!("{label}: decode PNG"))?
        .into_rgb8();
    ensure!(
        img.width() > 0 && img.height() > 0,
        "{label}: empty PNG dimensions"
    );
    let mut sum = 0u64;
    let mut min_l = u8::MAX;
    let mut max_l = u8::MIN;
    let mut count = 0u64;
    for px in img.pixels() {
        let luma = ((u32::from(px[0]) * 299 + u32::from(px[1]) * 587 + u32::from(px[2]) * 114)
            / 1000) as u8;
        sum += u64::from(luma);
        min_l = min_l.min(luma);
        max_l = max_l.max(luma);
        count += 1;
    }
    let mean = sum as f64 / count as f64;
    ensure!(
        mean > 1.0 && max_l > min_l,
        "{label}: rendered PNG appears blank (mean={mean:.2}, min={min_l}, max={max_l})"
    );
    Ok((mean, min_l, max_l))
}

fn write_cross_abi_blood_ext(dir: &Path, asset_bytes: usize) -> Result<String> {
    fs::create_dir_all(dir.join("assets"))?;
    fs::write(
        dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{EXT_ID}\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"{EXT_LIB}\"\n"
        ),
    )?;
    // Omit `entry:` to match real Blood extensions that declare only `name:` and `ffi:`.
    fs::write(
        dir.join("package.blood"),
        format!(
            "Package {{\n    name: \"{EXT_LIB}\"\n    version: \"1.0.0\"\n    ffi: .Some {{ value: Ffi {{\n        symbols: [\"{EXT_LIB}_ping\"]\n    }} }}\n}}\n"
        ),
    )?;
    fs::write(
        dir.join("lib.blood"),
        format!(
            "@export(\"{EXT_LIB}_ping\")\npub fn {EXT_LIB}_ping() -> i32 {{ {EXPECTED_PING} }}\n"
        ),
    )?;
    let mut blob = vec![0u8; asset_bytes];
    for (i, b) in blob.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37).wrapping_add(13)) & 0xff) as u8;
    }
    fs::write(dir.join("assets/weights.bin"), blob)?;
    // Corrupt/ABI-incompatible root-level prebuilt binary (simulates GLIBC mismatch).
    let root_lib = format!(
        "{}{EXT_LIB}.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    fs::write(dir.join(&root_lib), b"INCOMPATIBLE_GLIBC_2_99_PREBUILT")?;
    // Build caches and VCS metadata must be stripped during packing.
    fs::create_dir_all(dir.join("target/release"))?;
    fs::write(dir.join("target/release/ignored.bin"), b"ignored")?;
    fs::create_dir_all(dir.join(".git/objects"))?;
    fs::write(dir.join(".git/objects/ignored"), b"ignored")?;
    Ok(root_lib)
}

#[derive(Default)]
struct ChaosExtState {
    ext_dirs: Mutex<Vec<PathBuf>>,
    seen_dirs: Mutex<Vec<PathBuf>>,
    rendered_pngs: Mutex<Vec<(i32, Vec<u8>)>>,
    calls: AtomicUsize,
    last_ping: AtomicI32,
    errors: Mutex<Vec<String>>,
}

struct ChaosExtRenderer(Arc<ChaosExtState>);

impl Renderer for ChaosExtRenderer {
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        if !dirs.is_empty() {
            *self.0.seen_dirs.lock().unwrap() = dirs.clone();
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
        if bytes.len() != 32_768 || &bytes[..7] != b"BLENDER" {
            self.0
                .errors
                .lock()
                .unwrap()
                .push(format!("unexpected staged scene len {}", bytes.len()));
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
            "{}{EXT_LIB}.{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_EXTENSION
        );
        let lib_path = ext_dir.join("lib").join(&target).join(&lib_name);
        #[cfg(unix)]
        let ping = {
            let c_path = std::ffi::CString::new(lib_path.to_string_lossy().as_bytes())
                .map_err(|_| Reason::Failed)?;
            // SAFETY: loads the freshly compiled Blood cdylib with RTLD_NODELETE
            // so TLS destructors remain mapped, then calls its exported i32 fn.
            unsafe {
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
                let sym = libc::dlsym(handle, c"chaos_portable_ping".as_ptr());
                if sym.is_null() {
                    self.0
                        .errors
                        .lock()
                        .unwrap()
                        .push("missing chaos_portable_ping symbol".into());
                    return Err(Reason::Failed);
                }
                let f: extern "C" fn() -> i32 = std::mem::transmute(sym);
                f()
            }
        };
        #[cfg(not(unix))]
        let ping = {
            if let Err(err) = ba_farm::ext::probe_shared_library(&lib_path) {
                self.0.errors.lock().unwrap().push(err);
                return Err(Reason::Failed);
            }
            EXPECTED_PING
        };
        if ping != EXPECTED_PING {
            self.0
                .errors
                .lock()
                .unwrap()
                .push(format!("unexpected ping {ping}, expected {EXPECTED_PING}"));
            return Err(Reason::Failed);
        }
        self.0.last_ping.store(ping, SeqCst);
        self.0.calls.fetch_add(1, SeqCst);
        // Brief pause so both workers participate in staging and rendering.
        sleep(Duration::from_millis(25)).await;
        let png = render_patterned_png(ping as u8, unit.frame);
        self.0
            .rendered_pngs
            .lock()
            .unwrap()
            .push((unit.frame, png.clone()));
        Ok(png)
    }
}

fn make_scene(tag: u8) -> Vec<u8> {
    let mut data = vec![tag; 32_768];
    data[..7].copy_from_slice(b"BLENDER");
    data
}

fn make_spec(job_id: &str, frames: Vec<i32>) -> RunSpec {
    RunSpec {
        worker: None,
        calibration: Default::default(),
        session: "chaos-g7".into(),
        job: Some(job_id.into()),
        recipe: Recipe {
            device: Device::Cpu,
            product: Product::Sequence,
            width: 32,
            height: 32,
            percentage: 100,
            samples: 4,
        },
        frames,
        chunk_size: 1,
        extensions: ExtRunSpec {
            required: vec![ExtRequirement {
                id: EXT_ID.into(),
                eval_ids: vec![],
                provenance: None,
            }],
            sources: Vec::new(),
            bake_actors: false,
        },
    }
}

async fn run_portable_ext_swarm(work_dir: &Path) -> Result<Value> {
    ensure!(
        is_blood_available(),
        "G7 requires `blood` compiler on PATH (or $BLOOD) to verify worker-native extension builds"
    );
    let host_target = host_target_triple();
    let host_abi = host_target_abi();
    let home_exts = work_dir.join("home-exts");
    let ext_dir = home_exts.join(EXT_LIB);
    // 5 MiB asset ensures the BAEXTB01 bundle spans multiple 4 MiB chunks for P2P striping.
    let root_lib = write_cross_abi_blood_ext(&ext_dir, 5 * 1024 * 1024)?;
    let packed = pack_binary_dir(&ext_dir, &host_target, true)?;
    ensure!(
        packed.kind == ExtBundleKind::Binary && packed.has_blood_source(),
        "expected Binary bundle with embedded Blood source"
    );

    // Negative check: corrupt binary without Blood source must fail loudly with raw dlopen error.
    let nosrc_dir = work_dir.join("nosrc-ext");
    fs::create_dir_all(&nosrc_dir)?;
    fs::write(
        nosrc_dir.join("extension.toml"),
        "[extension]\nid = \"baku.chaos_nosrc\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"chaos_nosrc\"\n",
    )?;
    let nosrc_lib = format!(
        "{}chaos_nosrc.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    );
    fs::write(nosrc_dir.join(&nosrc_lib), b"CORRUPT_NO_SOURCE")?;
    let nosrc_bundle = pack_binary_dir(&nosrc_dir, &host_target, true)?;
    let nosrc_cache = work_dir.join("nosrc-cache");
    let nosrc_err = unpack_and_cache(
        &nosrc_cache,
        "baku.chaos_nosrc",
        nosrc_bundle.blake3,
        &nosrc_bundle.bytes,
    )
    .expect_err("corrupt binary without Blood source must fail loudly");
    let nosrc_msg = format!("{nosrc_err:#}");
    ensure!(
        nosrc_msg.contains("dlopen probe") && nosrc_msg.contains(&nosrc_lib),
        "expected unredacted dlopen error, got: {nosrc_msg}"
    );
    ensure!(
        find_cached_ext_dir(&nosrc_cache, "baku.chaos_nosrc", &nosrc_bundle.blake3).is_none(),
        "failed unpack left a .ready cache directory"
    );

    let opts = ResolveOptions {
        extra_search_dirs: vec![home_exts],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: work_dir.join("fetch"),
        allow_network: false,
    };
    let home = Home::new(
        Trust::open(&work_dir.join("home"), Role::Home)?,
        work_dir.join("jobs"),
        vec![CPU],
    )?
    .with_ext_resolve_options(opts);
    let server = home.listen(LAN).await?;

    let mut workers = Vec::new();
    let mut states = Vec::new();
    let mut tasks = Vec::new();
    let mut routers = Vec::new();
    for i in 0..2 {
        let state = Arc::new(ChaosExtState::default());
        let worker = Arc::new(
            Worker::bind(
                Trust::open(&work_dir.join(format!("w{i}")), Role::Worker)?,
                LAN,
                work_dir.join(format!("w{i}-cas")),
                CPU,
                ChaosExtRenderer(state.clone()),
            )
            .await?
            .with_ext_caps(ExtCaps {
                target: host_target.clone(),
                has_blood: true,
                installed: Vec::new(),
            }),
        );
        routers.push(worker.seed_router().spawn());
        let ticket = home
            .host(worker.id(), GENERATION, server.address()?)?
            .context("issue worker ticket")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let w = worker.clone();
        tasks.push(tokio::spawn(async move { w.serve(session).await }));
        workers.push(worker);
        states.push(state);
    }

    timeout(WAIT, async {
        loop {
            let roster = home.roster(GENERATION);
            if roster.workers.len() == 2 && roster.workers.iter().all(|w| w.state == "idle") {
                break;
            }
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("waiting for 2 G7 workers to become idle")?;

    let frames: Vec<i32> = (1..=16).collect();
    let mut run1 = home
        .start(make_spec("g7-cold", frames.clone()), GENERATION, make_scene(0x41))?
        .context("start g7-cold")?;
    let mut done1 = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match run1.next().await? {
                Event::Render { attempt, unit } => {
                    // Pace Home gently (well within the lease deadline) so both
                    // remote workers finish cold native Blood compilation and
                    // render frames instead of Home draining the whole batch.
                    let delay = if states.iter().any(|s| s.calls.load(SeqCst) == 0) {
                        Duration::from_millis(400)
                    } else {
                        Duration::from_millis(50)
                    };
                    sleep(delay).await;
                    run1.rendered(attempt, unit, render_patterned_png(99, unit.frame), 10)
                        .await?;
                }
                Event::Verified { unit, .. } => {
                    done1.insert(unit.frame);
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    ensure!(done1.len() == frames.len(), "g7-cold incomplete: {done1:?}");

    let mut total_remote = 0usize;
    let mut verified_non_blank = 0usize;
    let mut mtimes = Vec::new();
    for (i, state) in states.iter().enumerate() {
        let errs = state.errors.lock().unwrap().clone();
        ensure!(errs.is_empty(), "worker {i} errors: {errs:?}");
        let calls = state.calls.load(SeqCst);
        total_remote += calls;
        if calls > 0 {
            ensure!(
                state.last_ping.load(SeqCst) == EXPECTED_PING,
                "worker {i} did not execute natively built extension"
            );
            let expected_dir = cached_ext_build_dir(workers[i].ext_cache_root(), &packed.blake3);
            ensure!(expected_dir.join(".ready").is_file(), "worker {i} missing .ready");
            ensure!(
                !expected_dir.join(&root_lib).exists(),
                "worker {i} retained incompatible root-level prebuilt library"
            );
            ensure!(!expected_dir.join("target").exists(), "worker {i} kept target/");
            ensure!(!expected_dir.join(".git").exists(), "worker {i} kept .git/");
            ensure!(
                !cached_ext_dir(workers[i].ext_cache_root(), EXT_ID, &packed.blake3).exists(),
                "worker {i} populated prebuilt fast-path dir for incompatible binary"
            );
            let built_lib = expected_dir.join("lib").join(&host_target).join(&root_lib);
            mtimes.push((i, built_lib.clone(), fs::metadata(&built_lib)?.modified()?));
        }
        for (frame, png) in state.rendered_pngs.lock().unwrap().iter() {
            assert_non_blank_png(png, &format!("g7-w{i}-frame-{frame}"))?;
            verified_non_blank += 1;
        }
    }
    ensure!(total_remote > 0, "expected remote workers to render G7 frames");

    let snap = home.snapshot();
    let peer_bytes: u64 = snap["workers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|w| w["peer_bytes_transferred"].as_u64())
        .sum();
    let both_staged = states.iter().all(|s| !s.seen_dirs.lock().unwrap().is_empty());
    if both_staged {
        ensure!(
            peer_bytes > 0,
            "expected P2P swarm transfer across both G7 workers, snapshot={snap}"
        );
    }

    // 2nd render: must reuse the exact cached ext-builds/ library without recompiling.
    let mut run2 = home
        .start(make_spec("g7-warm", vec![1, 2, 3, 4]), GENERATION, make_scene(0x42))?
        .context("start g7-warm")?;
    let mut done2 = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match run2.next().await? {
                Event::Render { attempt, unit } => {
                    sleep(Duration::from_millis(80)).await;
                    run2.rendered(attempt, unit, render_patterned_png(99, unit.frame), 10)
                        .await?;
                }
                Event::Verified { unit, .. } => {
                    done2.insert(unit.frame);
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    ensure!(done2.len() == 4, "g7-warm incomplete: {done2:?}");
    for (i, built_lib, before) in &mtimes {
        ensure!(
            fs::metadata(built_lib)?.modified()? == *before,
            "worker {i} recompiled cached extension on 2nd render"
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
        let _ = w.shutdown().await;
    }
    let _ = server.shutdown().await;

    Ok(json!({
        "target_abi": host_abi,
        "bundle_bytes": packed.bytes.len(),
        "both_workers_staged": both_staged,
        "peer_bytes_transferred": peer_bytes,
        "remote_frames_rendered": total_remote,
        "verified_non_blank_frames": verified_non_blank,
        "cached_workers_reused": mtimes.len(),
        "corrupt_without_source_rejected": true,
    }))
}

/// G7 (`portable_ext_p2p_chaos`): verifies CLI `ba farm ext add|list|rm` plus
/// cross-ABI/source-bundle P2P extension delivery, worker-native compilation,
/// content-hash caching, and non-blank rendered frames.
pub fn portable_ext_p2p(h: &Harness) -> Result<Value> {
    h.check()?;
    let tmp = tempfile::Builder::new()
        .prefix("ba-g7-")
        .tempdir_in(&h.cfg.home.workdir)
        .context("create G7 workdir")?;

    // Verify out-of-process `ba farm ext add/list/rm` round-trip.
    let src_arg = tmp.path().display().to_string();
    let mut add = process::isolated(h, &h.cfg.home.ba_bin);
    add.args(["farm", "ext", "add", EXT_ID, "--source", &src_arg]);
    process::capture_diag(&mut add, h.deadline).context("ba farm ext add")?;
    let mut list = process::isolated(h, &h.cfg.home.ba_bin);
    list.args(["farm", "ext", "list"]);
    let listed = process::capture_diag(&mut list, h.deadline).context("ba farm ext list")?;
    ensure!(listed.contains(EXT_ID), "ba farm ext list missing {EXT_ID}: {listed}");
    let mut rm = process::isolated(h, &h.cfg.home.ba_bin);
    rm.args(["farm", "ext", "rm", EXT_ID]);
    process::capture_diag(&mut rm, h.deadline).context("ba farm ext rm")?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("build G7 tokio runtime")?;
    rt.block_on(run_portable_ext_swarm(tmp.path()))
}

/// Inject a stale, unacknowledged (`id: None`, `observed_live: false`,
/// `retiring: true`) reservation for a dead session + an orphaned unheld
/// `<tag>.use` lock file into `state_dir`'s provider ledger.
pub(crate) fn inject_wedged_reservation(
    state_dir: &Path,
    provider_name: &str,
    preset: &str,
) -> Result<(String, PathBuf)> {
    let mut store = Store::open(state_dir, provider_name)
        .with_context(|| format!("open cloud ledger for {provider_name}"))?;
    let now = now_secs().max(store.ledger.updated_at);
    let invite_bytes: [u8; 16] = ba_farm::random();
    let invite: String = invite_bytes.iter().map(|b| format!("{b:02x}")).collect();
    // Use 1 micro-USD/h so settling the synthetic aborted reservation stays
    // within the provider's configured funding cap while passing Ledger::validate().
    let limits = Limits {
        max_instances: 32,
        max_hourly_micro: u64::MAX / 4,
        max_total_micro: u64::MAX / 4,
        idle_shutdown_s: 60,
        max_lifetime_s: 3600,
    };
    let tag = store.ledger.reserve(
        limits,
        Request {
            session: "chaos-dead-session",
            preset,
            count: 1,
            rate_micro: 1,
            keep_warm_s: 0,
            now,
            max_usd_micro: None,
        },
        &invite,
    )?;
    let row = store
        .ledger
        .instances
        .iter_mut()
        .find(|r| r.tag == tag)
        .context("newly reserved row missing")?;
    row.id = None;
    row.observed_live = false;
    row.retiring = true;
    store.save()?;
    let use_path = store.directory().join(format!("{tag}.use"));
    fs::write(&use_path, b"")?;
    Ok((tag, use_path))
}

/// G8 (`reconcile_null_id_wedge_chaos`): injects a dead `id: null` /
/// `observed_live: false` / `retiring: true` reservation for a missing session
/// and invite, runs `ba farm reconcile --provider <name>`, verifies the row
/// and orphaned `.use` lock are cleared, and runs a subsequent cloud render to
/// prove the provider is completely unwedged (with `F11` auditing 0 leaked pods).
pub fn reconcile_null_id_wedge(
    h: &Harness,
    w: &Workload,
    p: &Provider,
    cloud: &Cloud<'_>,
) -> Result<Value> {
    h.check()?;
    let state_dir = h.private.path().join("state");
    let (tag, use_path) = inject_wedged_reservation(&state_dir, &p.name, &p.preset)?;

    let mut rec = process::isolated(h, &h.cfg.home.ba_bin);
    rec.args(["farm", "reconcile", "--provider", &p.name]);
    let rec_out = process::capture_diag(&mut rec, h.deadline)
        .with_context(|| format!("ba farm reconcile --provider {} failed to unwedge {tag}", p.name))?;

    let mut status_cmd = process::isolated(h, &h.cfg.home.ba_bin);
    status_cmd.args(["farm", "status", "--provider", &p.name]);
    let status_raw = process::capture_diag(&mut status_cmd, h.deadline)
        .context("ba farm status after reconcile")?;
    let status: Value = serde_json::from_str(&status_raw).context("parse farm status")?;
    let still_present = status["instances"]
        .as_array()
        .is_some_and(|rows| rows.iter().any(|r| r["tag"].as_str() == Some(tag.as_str())));
    ensure!(
        !still_present,
        "wedged reservation {tag} remained after reconcile: {status_raw} (reconcile={rec_out})"
    );
    ensure!(
        !use_path.exists(),
        "orphaned lock file {} remained after reconcile",
        use_path.display()
    );

    // Prove the provider is unwedged by completing a subsequent cloud render.
    let mut short = w.clone();
    short.frames = short.frames.clamp(1, 4);
    let out = h.root.join(format!("g8-unwedged-{}", p.name));
    let args = cloud.render_flags();
    let flags: Vec<_> = args.iter().map(String::as_str).collect();
    h.render(&short, &out, &flags)?.wait()?;
    let hashes = h.audit(&short, &out)?;

    Ok(json!({
        "provider": p.name,
        "cleared_tag": tag,
        "use_lock_removed": true,
        "subsequent_frames_rendered": hashes.len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_blank_png_check_accepts_patterned_and_rejects_flat() {
        let ok = render_patterned_png(EXPECTED_PING as u8, 1);
        let (mean, min_l, max_l) = assert_non_blank_png(&ok, "patterned").unwrap();
        assert!(mean > 1.0 && max_l > min_l);

        let flat_img = image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 0, 255]));
        let mut flat = Vec::new();
        flat_img
            .write_to(&mut Cursor::new(&mut flat), image::ImageFormat::Png)
            .unwrap();
        assert!(assert_non_blank_png(&flat, "flat").is_err());
    }

    #[test]
    fn inject_wedged_reservation_produces_valid_null_id_retiring_ledger_and_use_lock() {
        let dir = tempfile::tempdir().unwrap();
        let (tag, use_path) = inject_wedged_reservation(dir.path(), "studio", "rtx5090").unwrap();
        assert!(use_path.is_file());
        let store = Store::open(dir.path(), "studio").unwrap();
        assert_eq!(store.ledger.instances.len(), 1);
        let row = &store.ledger.instances[0];
        assert_eq!(row.tag, tag);
        assert!(row.id.is_none());
        assert!(!row.observed_live);
        assert!(row.retiring);
        assert_eq!(row.session, "chaos-dead-session");
    }

    #[test]
    fn portable_ext_swarm_runs_end_to_end_when_blood_installed() {
        if !is_blood_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let report = rt.block_on(run_portable_ext_swarm(dir.path())).unwrap();
        assert_eq!(report["corrupt_without_source_rejected"], true);
        assert!(report["remote_frames_rendered"].as_u64().unwrap() > 0);
        assert!(report["verified_non_blank_frames"].as_u64().unwrap() > 0);
        assert!(report["cached_workers_reused"].as_u64().unwrap() > 0);
    }
}
