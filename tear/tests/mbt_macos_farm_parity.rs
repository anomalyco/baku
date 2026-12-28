//! Track 20: LAN farm worker lifecycle + (id, blake3) extension sharing +
//! deterministic Workbench GPU pixel fingerprint for cross-host GPU parity.
//!
//! Portable across macOS (Metal / APFS) and Linux (wgpu Vulkan / case-sensitive
//! filesystems). Zero JSON: uses the packed binary farm wire, typed roster and
//! raw status accessors, and typed extension/bundle APIs throughout.

use anyhow::{Context, Result, ensure};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{Cohort, Event, Home, RawPeer, RunHandle},
    endpoint::Network,
    ext::{ExtCaps, InstalledExt},
    trust::{Role, Trust},
    wire::Reason,
    worker::{Renderer, Worker},
};
use ba_protocol::farm::RunSpec;
use std::{
    collections::BTreeSet,
    fs,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    },
    time::{Duration, Instant},
};
use tokio::time::{sleep, timeout};

#[cfg(unix)]
use ba_farm::ext::{
    ExtRequirement, ExtRunSpec, ResolveOptions, cached_ext_dir, discover_host_caps,
    find_cached_ext_dir, hash_binary_dir, host_target_triple, pack_binary_dir, parse_bundle,
    probe_shared_library, resolve_for_targets, unpack_and_cache,
};
#[cfg(unix)]
use std::{
    path::{Path, PathBuf},
    process::Command,
};

const LAN: Network = Network {
    relay: false,
    mdns: false,
    loopback: true,
};
const GENERATION: Id = [0x20; 16];
const WAIT: Duration = Duration::from_secs(45);

fn host_device() -> Device {
    if cfg!(target_os = "macos") {
        Device::Metal
    } else {
        Device::Cpu
    }
}

fn cohort(device: Device, abi: u8, profile: u8) -> Cohort {
    Cohort {
        abi: [abi; 32],
        profile: [profile; 32],
        device,
    }
}

fn scene_bytes(tag: u8) -> Vec<u8> {
    let mut data = vec![tag; 64 * 1024 + 7];
    data[..7].copy_from_slice(b"BLENDER");
    for (i, b) in data.iter_mut().enumerate().skip(7) {
        *b = b.wrapping_add((i % 251) as u8);
    }
    data
}

fn expected_pixels(recipe: Recipe, unit: Unit) -> Vec<u8> {
    let w = recipe.width as usize;
    let h = recipe.height as usize;
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let index = (y * w + x) as u32;
            let r = (x as u8)
                .wrapping_mul(13)
                .wrapping_add((unit.frame as u8).wrapping_mul(3))
                .wrapping_add(unit.ordinal as u8);
            let g = (y as u8)
                .wrapping_mul(7)
                .wrapping_add(41)
                .wrapping_add(unit.ordinal as u8);
            let b = ((index ^ unit.ordinal.wrapping_mul(97)) as u8)
                ^ ((unit.frame as u8).wrapping_mul(11));
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

fn render_png(recipe: Recipe, unit: Unit) -> Vec<u8> {
    ba_imaging::encode_png_rgba8(
        recipe.width,
        recipe.height,
        &expected_pixels(recipe, unit),
        ba_imaging::PngChannels::Rgba,
    )
    .expect("encode deterministic png")
}

async fn wait_until(label: &str, mut check: impl FnMut() -> bool) -> Result<()> {
    timeout(WAIT, async {
        while !check() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .with_context(|| format!("timed out waiting for {label}"))?;
    Ok(())
}

fn find_peer(home: &Home, id: &ba_farm::iroh::EndpointId) -> Option<RawPeer> {
    home.raw_peers()
        .into_iter()
        .find(|peer| peer.id == *id.as_bytes())
}

// ---------------------------------------------------------------------------
// LAN farm worker lifecycle, capability/GPU reporting, dispatch and retry.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct LanState {
    calls: AtomicUsize,
    active: AtomicUsize,
    hold: AtomicBool,
    corrupt_next: AtomicBool,
    retired: AtomicUsize,
    errors: Mutex<Vec<String>>,
}

struct LanRenderer {
    state: Arc<LanState>,
    expected_scene: Vec<u8>,
    expected_recipe: Recipe,
}

impl Renderer for LanRenderer {
    async fn retire(&self) {
        self.state.retired.fetch_add(1, SeqCst);
    }

    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        let bytes = fs::read(&*scene).map_err(|_| Reason::Failed)?;
        if bytes != self.expected_scene {
            self.state.errors.lock().unwrap().push(format!(
                "staged scene mismatch: got {} bytes, expected {}",
                bytes.len(),
                self.expected_scene.len()
            ));
            return Err(Reason::Failed);
        }
        if recipe != self.expected_recipe {
            self.state
                .errors
                .lock()
                .unwrap()
                .push(format!("recipe mismatch: {recipe:?}"));
            return Err(Reason::Failed);
        }
        self.state.calls.fetch_add(1, SeqCst);
        self.state.active.fetch_add(1, SeqCst);
        let result = loop {
            if stop.is_cancelled() {
                break Err(Reason::Cancelled);
            }
            if self.state.hold.load(SeqCst) {
                sleep(Duration::from_millis(5)).await;
                continue;
            }
            sleep(Duration::from_millis(2)).await;
            let mut png = render_png(recipe, unit);
            if self.state.corrupt_next.swap(false, SeqCst) {
                png.truncate(19);
            }
            break Ok(png);
        };
        self.state.active.fetch_sub(1, SeqCst);
        result
    }
}

async fn drive_run(run: &mut RunHandle, recipe: Recipe, frames: &[i32]) -> Result<usize> {
    let mut seen = BTreeSet::new();
    let mut local_frames = 0usize;
    loop {
        match run.next().await? {
            Event::Render { attempt, unit } => {
                local_frames += 1;
                run.rendered(attempt, unit, render_png(recipe, unit), 1)
                    .await?;
            }
            Event::Verified {
                unit, png, done, ..
            } => {
                assert!(
                    seen.insert(unit.frame),
                    "duplicate verified frame {}",
                    unit.frame
                );
                assert_eq!(done as usize, seen.len(), "progress count diverged");
                let image = image::load_from_memory(&png)
                    .context("decode verified png")?
                    .to_rgba8();
                assert_eq!(
                    (image.width(), image.height()),
                    (recipe.width, recipe.height)
                );
                assert_eq!(
                    image.as_raw(),
                    &expected_pixels(recipe, unit),
                    "verified frame {} pixels did not match the deterministic unit",
                    unit.frame
                );
            }
            Event::Complete => break,
        }
    }
    let expected: BTreeSet<i32> = frames.iter().copied().collect();
    assert_eq!(
        seen, expected,
        "verified frames must cover the submitted unit"
    );
    Ok(local_frames)
}

fn lane_spec(frames: Vec<i32>, recipe: Recipe, label: &str, worker: Option<&str>) -> RunSpec {
    RunSpec {
        worker: worker.map(str::to_owned),
        calibration: Default::default(),
        session: "track20-lan".into(),
        job: Some(label.into()),
        recipe,
        frames,
        chunk_size: 1,
        extensions: Default::default(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lan_farm_worker_lifecycle_dispatch_disconnect_and_retry() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let device = host_device();
    let worker_cohort = cohort(device, 0x41, 0x42);
    let expected_scene = scene_bytes(0x33);
    let recipe = Recipe {
        device,
        product: Product::Sequence,
        width: 24,
        height: 16,
        percentage: 100,
        samples: 2,
    };

    let home = Home::new(
        Trust::fixture(&dir.path().join("home"), Role::Home, [0x51; 32])?,
        dir.path().join("jobs"),
        vec![worker_cohort],
    )?
    .with_test_disconnect_grace(Duration::from_secs(10));
    let server = home.listen(LAN).await?;

    let caps = ExtCaps {
        target: ba_farm::ext::host_target_triple(),
        has_blood: ba_farm::ext::is_blood_available(),
        installed: vec![InstalledExt {
            id: "baku.track20_lan_caps".into(),
            version: "2.3.4".into(),
            blake3: [0xab; 32],
        }],
    };
    let state = Arc::new(LanState::default());
    let trust_dir = dir.path().join("w0");
    let cas = dir.path().join("w0-cas");
    let worker = Arc::new(
        Worker::bind(
            Trust::fixture(&trust_dir, Role::Worker, [0x61; 32])?,
            LAN,
            cas.clone(),
            worker_cohort,
            LanRenderer {
                state: state.clone(),
                expected_scene: expected_scene.clone(),
                expected_recipe: recipe,
            },
        )
        .await?
        .with_hostname("track20-lan-node".into())
        .with_ext_caps(caps.clone()),
    );
    let worker_id = worker.id();
    let worker_text = worker_id.to_string();
    let ticket = home
        .host(worker_id, GENERATION, server.address()?)?
        .context("fresh LAN invitation")?;
    let session = worker.connect(Some(&ticket.encode())).await?;
    let serve_worker = worker.clone();
    let mut serve_task = tokio::spawn(async move { serve_worker.serve(session).await });
    wait_until("LAN worker idle", || home.ready(GENERATION, device)).await?;

    // Capability and GPU/device reporting across the real authenticated link.
    assert_eq!(home.peer_ext_caps(worker_id), Some(caps.clone()));
    let roster = home.roster(GENERATION);
    assert_eq!(roster.workers.len(), 1);
    let row = &roster.workers[0];
    assert_eq!(row.id, worker_text);
    assert_eq!(row.hostname, "track20-lan-node");
    assert_eq!(row.device, device);
    assert_eq!(row.state, "idle");
    assert_eq!(row.target, caps.target);
    assert_eq!(row.has_blood, caps.has_blood);
    assert_eq!(row.extensions, caps.installed);

    let peer = find_peer(&home, &worker_id).context("connected raw peer")?;
    assert_eq!(peer.device, device);
    assert_eq!(peer.state, "idle");
    assert_eq!(peer.hostname, "track20-lan-node");
    assert!(!peer.is_cloud);
    assert_eq!(peer.abi, worker_cohort.abi);
    let local = worker.raw_state();
    assert_eq!(local.device, device);
    assert_eq!(local.hostname, "track20-lan-node");
    assert_eq!(local.state, "idle");
    assert_eq!(local.abi, worker_cohort.abi);

    let other_device = if device == Device::Cpu {
        Device::Metal
    } else {
        Device::Cpu
    };
    assert!(
        !home.ready(GENERATION, other_device),
        "worker must only satisfy its reported device cohort"
    );

    // Job 1: dispatch every frame to the pinned LAN worker and verify pixels.
    let frames1 = vec![101, 102, 103, 104, 105];
    let mut run1 = home
        .start(
            lane_spec(frames1.clone(), recipe, "lane-job-1", Some(&worker_text)),
            GENERATION,
            expected_scene.clone(),
        )?
        .context("pinned LAN run 1")?;
    let run1_id = run1.id();
    let local1 = drive_run(&mut run1, recipe, &frames1).await?;
    assert_eq!(local1, 0, "pinned LAN worker must own every frame");
    let status1 = home
        .raw_run_status(run1_id)
        .context("raw status for run 1")?;
    assert_eq!(status1.stage, "complete");
    assert_eq!(status1.verified_frames, frames1.len() as u64);
    assert_eq!(status1.in_flight_frames, 0);
    assert_eq!(status1.retries, 0);
    assert_eq!(status1.home_frames, 0);
    assert_eq!(state.calls.load(SeqCst), frames1.len());
    assert!(state.errors.lock().unwrap().is_empty());
    drop(run1);

    // Unclean disconnect: the LAN link drops, the peer becomes offline, and a
    // fresh process with the same identity resumes from the persisted store.
    assert!(worker.drop_link_unclean(), "worker had no live link");
    let serve_result = timeout(WAIT, async { (&mut serve_task).await })
        .await
        .context("worker serve did not end after link drop")??;
    assert!(serve_result.is_err(), "dropped LAN link must end serve");
    worker.shutdown().await?;
    drop(worker);
    wait_until("LAN worker offline", || !home.ready(GENERATION, device)).await?;
    let offline = home.roster(GENERATION);
    assert!(
        offline.offline.iter().any(|entry| entry.id == worker_text),
        "paired worker must remain known while offline"
    );

    let state2 = Arc::new(LanState::default());
    let worker2 = Arc::new(
        Worker::bind(
            Trust::fixture(&trust_dir, Role::Worker, [0x61; 32])?,
            LAN,
            cas,
            worker_cohort,
            LanRenderer {
                state: state2.clone(),
                expected_scene: expected_scene.clone(),
                expected_recipe: recipe,
            },
        )
        .await?
        .with_hostname("track20-lan-node".into())
        .with_ext_caps(caps.clone()),
    );
    assert_eq!(worker2.id(), worker_id, "worker identity must persist");
    let session2 = worker2.connect(None).await?;
    let serve_worker2 = worker2.clone();
    let serve_task2 = tokio::spawn(async move { serve_worker2.serve(session2).await });
    wait_until("LAN worker resumed", || home.ready(GENERATION, device)).await?;
    assert_eq!(home.peer_ext_caps(worker_id), Some(caps));

    // Job 2: same scene after reconnect reuses the persisted CAS and completes
    // on the same worker identity with deterministic pixels.
    let frames2 = vec![201, 202, 203, 204];
    let mut run2 = home
        .start(
            lane_spec(frames2.clone(), recipe, "lane-job-2", Some(&worker_text)),
            GENERATION,
            expected_scene.clone(),
        )?
        .context("pinned LAN run 2")?;
    let run2_id = run2.id();
    let local2 = drive_run(&mut run2, recipe, &frames2).await?;
    assert_eq!(local2, 0, "resumed pinned worker must own every frame");
    let status2 = home
        .raw_run_status(run2_id)
        .context("raw status for run 2")?;
    assert_eq!(status2.stage, "complete");
    assert_eq!(status2.verified_frames, frames2.len() as u64);
    assert_eq!(status2.in_flight_frames, 0);
    assert_eq!(status2.retries, 0);
    assert_eq!(status2.home_frames, 0);
    assert_eq!(state2.calls.load(SeqCst), frames2.len());
    assert!(state2.errors.lock().unwrap().is_empty());
    wait_until("resumed worker idle", || {
        find_peer(&home, &worker_id).is_some_and(|peer| peer.state == "idle")
    })
    .await?;
    let resumed_peer = find_peer(&home, &worker_id).context("resumed raw peer")?;
    assert_eq!(resumed_peer.state, "idle");
    assert!(resumed_peer.cache_hit_bytes > 0, "resumed CAS must hit");
    drop(run2);

    // Job 3: inject one corrupt frame; the broker must count a retry and still
    // complete the whole sequence with verified deterministic pixels.
    state2.corrupt_next.store(true, SeqCst);
    let frames3 = vec![301, 302, 303];
    let mut run3 = home
        .start(
            lane_spec(frames3.clone(), recipe, "lane-job-3", None),
            GENERATION,
            expected_scene.clone(),
        )?
        .context("retry LAN run 3")?;
    let run3_id = run3.id();
    // Let the LAN worker claim and emit the corrupt frame before Home's local
    // lane drains the queue and handles the broker's retry.
    wait_until("worker emits corrupt frame", || {
        !state2.corrupt_next.load(SeqCst)
    })
    .await?;
    let _local3 = drive_run(&mut run3, recipe, &frames3).await?;
    let status3 = home
        .raw_run_status(run3_id)
        .context("raw status for run 3")?;
    assert_eq!(status3.stage, "complete");
    assert_eq!(status3.verified_frames, frames3.len() as u64);
    assert_eq!(status3.in_flight_frames, 0);
    assert!(
        status3.retries >= 1,
        "one corrupt frame must trigger a broker retry"
    );
    assert!(state2.calls.load(SeqCst) > frames2.len());
    assert!(state2.errors.lock().unwrap().is_empty());
    drop(run3);

    // Clean shutdown.
    serve_task2.abort();
    let _ = serve_task2.await;
    worker2.shutdown().await?;
    drop(worker2);
    wait_until("worker cleanly gone", || !home.ready(GENERATION, device)).await?;
    server.shutdown().await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// (id, blake3) extension sharing on macOS / Unix.
// ---------------------------------------------------------------------------

#[cfg(unix)]
const EXT_ID: &str = "baku.track20_parity_ext";
#[cfg(unix)]
const EXT_VERSION: &str = "1.4.0";

#[cfg(unix)]
fn host_lib_name() -> String {
    format!(
        "{}track20_parity_probe.{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_EXTENSION
    )
}

#[cfg(unix)]
fn compile_probe_library(ext_dir: &Path, value: i32) -> Result<PathBuf> {
    fs::create_dir_all(ext_dir)?;
    let src_dir = tempfile::tempdir()?;
    let src = src_dir.path().join("probe.c");
    fs::write(
        &src,
        format!("int track20_parity_probe_value(void) {{ return {value}; }}\n"),
    )?;
    let out = ext_dir.join(host_lib_name());
    let mut cmd = Command::new("cc");
    if cfg!(target_os = "macos") {
        cmd.arg("-dynamiclib");
    } else {
        cmd.arg("-shared");
    }
    cmd.args(["-fPIC", "-O2"]).arg(&src).arg("-o").arg(&out);
    let status = cmd.status().context("invoke cc for probe extension")?;
    ensure!(
        status.success(),
        "cc failed compiling platform probe shared library"
    );
    Ok(out)
}

#[cfg(unix)]
fn write_probe_extension(
    ext_dir: &Path,
    value: i32,
    weights: &[u8],
    ds_store: &[u8],
) -> Result<()> {
    fs::create_dir_all(ext_dir.join("assets/nested/deep"))?;
    fs::create_dir_all(ext_dir.join("assets/CaseDir"))?;
    fs::write(
        ext_dir.join("extension.toml"),
        format!(
            "[extension]\nid = \"{EXT_ID}\"\nversion = \"{EXT_VERSION}\"\n\n[native]\nabi_version = 3\nlibrary = \"track20_parity_probe\"\n"
        ),
    )?;
    fs::write(ext_dir.join("assets/nested/deep/weights.bin"), weights)?;
    fs::write(ext_dir.join("assets/CaseDir/Value.BIN"), b"case-payload")?;
    fs::write(ext_dir.join("assets/.DS_Store"), ds_store)?;
    fs::write(ext_dir.join(".DS_Store"), ds_store)?;
    compile_probe_library(ext_dir, value)?;
    Ok(())
}

#[cfg(unix)]
fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else if kind.is_file() {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn strip_ds_store(root: &Path) -> Result<()> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                stack.push(entry.path());
            } else if kind.is_file() && entry.file_name().to_str() == Some(".DS_Store") {
                fs::remove_file(entry.path())?;
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
struct BundleEntry {
    rel: String,
    mode: u32,
    data: Vec<u8>,
}

#[cfg(unix)]
struct DecodedBundle {
    id: String,
    version: String,
    target: String,
    kind: u8,
    entries: Vec<BundleEntry>,
}

#[cfg(unix)]
struct BundleReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

#[cfg(unix)]
impl<'a> BundleReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("bundle reader overflow")?;
        ensure!(end <= self.bytes.len(), "truncated extension bundle");
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        Ok(String::from_utf8(self.take(len)?.to_vec())?)
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }
}

#[cfg(unix)]
fn decode_bundle(bytes: &[u8]) -> Result<DecodedBundle> {
    let mut reader = BundleReader::new(bytes);
    ensure!(reader.take(8)? == b"BAEXTB01", "bad bundle magic");
    ensure!(reader.u32()? == 1, "bad bundle version");
    let kind = reader.u8()?;
    let id = reader.string()?;
    let version = reader.string()?;
    let target = reader.string()?;
    let count = reader.u32()? as usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let rel = reader.string()?;
        let mode = reader.u32()?;
        let len = usize::try_from(reader.u64()?).context("bundle entry too large")?;
        let data = reader.take(len)?.to_vec();
        entries.push(BundleEntry { rel, mode, data });
    }
    ensure!(reader.remaining() == 0, "trailing bytes in bundle");
    Ok(DecodedBundle {
        id,
        version,
        target,
        kind,
        entries,
    })
}

#[cfg(unix)]
fn push_bundle_str(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

#[cfg(unix)]
fn raw_binary_bundle(entries: &[(&str, u32, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"BAEXTB01");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.push(1);
    push_bundle_str(&mut out, EXT_ID);
    push_bundle_str(&mut out, EXT_VERSION);
    push_bundle_str(&mut out, &host_target_triple());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (rel, mode, data) in entries {
        push_bundle_str(&mut out, rel);
        out.extend_from_slice(&mode.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

#[cfg(unix)]
fn call_probe_symbol(lib_path: &Path) -> Result<i32> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(lib_path.as_os_str().as_bytes())?;
    // SAFETY: loads the tiny probe library compiled by this test and invokes
    // its exported 0-arg i32 symbol; the handle is closed before returning.
    unsafe {
        let handle = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        ensure!(
            !handle.is_null(),
            "dlopen failed for {}",
            lib_path.display()
        );
        let sym = libc::dlsym(handle, c"track20_parity_probe_value".as_ptr());
        ensure!(
            !sym.is_null(),
            "missing track20_parity_probe_value in {}",
            lib_path.display()
        );
        let func: extern "C" fn() -> i32 = std::mem::transmute(sym);
        let value = func();
        let _ = libc::dlclose(handle);
        Ok(value)
    }
}

#[cfg(unix)]
fn fs_case_sensitive(dir: &Path) -> Result<bool> {
    let probe = dir.join("case-probe");
    fs::create_dir_all(&probe)?;
    fs::write(probe.join("CaseProbe.tmp"), b"upper")?;
    let lower = probe.join("caseprobe.tmp");
    let distinct = !lower.exists();
    if distinct {
        fs::write(&lower, b"lower")?;
    }
    for entry in fs::read_dir(&probe)? {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.eq_ignore_ascii_case("caseprobe.tmp"))
        {
            fs::remove_file(entry.path())?;
        }
    }
    fs::remove_dir(&probe)?;
    Ok(distinct)
}

#[cfg(unix)]
fn installed_ext_for(parent: &Path, expected_digest: [u8; 32]) -> Result<InstalledExt> {
    let parent = parent.to_path_buf();
    let caps = discover_host_caps(std::slice::from_ref(&parent));
    let installed = caps
        .installed
        .into_iter()
        .find(|entry| entry.id == EXT_ID)
        .context("extension was not discovered in parent directory")?;
    assert_eq!(installed.version, EXT_VERSION);
    assert_eq!(installed.blake3, expected_digest);
    Ok(installed)
}

#[cfg(unix)]
#[test]
fn extension_bundle_identity_rebuild_metadata_and_boundaries() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let target = host_target_triple();
    let ext_dir = dir.path().join("home-exts").join(EXT_ID);
    write_probe_extension(&ext_dir, 101, b"weights-payload-01", b"ds-store-v1")?;

    let v1 = pack_binary_dir(&ext_dir, &target, true)?;
    assert_eq!(v1.id, EXT_ID);
    assert_eq!(v1.version, EXT_VERSION);
    assert_eq!(v1.target, target);
    assert_eq!(
        hash_binary_dir(&ext_dir, &target, true)?,
        v1.blake3,
        "streaming digest must equal packed BAEXTB01 digest"
    );
    let decoded = decode_bundle(&v1.bytes)?;
    assert_eq!(decoded.id, EXT_ID);
    assert_eq!(decoded.version, EXT_VERSION);
    assert_eq!(decoded.target, target);
    assert_eq!(decoded.kind, 1);
    let lib_name = host_lib_name();
    ensure!(
        lib_name.ends_with(std::env::consts::DLL_EXTENSION),
        "platform shared library suffix"
    );
    let names: Vec<&str> = decoded
        .entries
        .iter()
        .map(|entry| entry.rel.as_str())
        .collect();
    for required in [
        "extension.toml",
        lib_name.as_str(),
        "assets/nested/deep/weights.bin",
        "assets/CaseDir/Value.BIN",
        ".DS_Store",
        "assets/.DS_Store",
    ] {
        assert!(
            names.contains(&required),
            "bundle missing expected entry {required}: {names:?}"
        );
    }
    let weights = decoded
        .entries
        .iter()
        .find(|entry| entry.rel == "assets/nested/deep/weights.bin")
        .context("nested asset entry")?;
    assert_eq!(weights.data, b"weights-payload-01");
    assert_eq!(weights.mode, 0o644);
    let lib = decoded
        .entries
        .iter()
        .find(|entry| entry.rel == lib_name)
        .context("shared library entry")?;
    assert_eq!(lib.mode, 0o755);

    // Same id + same version: a single changed byte in nested assets must
    // change the content digest and keep streaming hash in lockstep.
    fs::write(
        ext_dir.join("assets/nested/deep/weights.bin"),
        b"weights-payload-02",
    )?;
    let asset_changed = pack_binary_dir(&ext_dir, &target, true)?;
    assert_eq!(asset_changed.version, EXT_VERSION);
    assert_ne!(asset_changed.blake3, v1.blake3);
    assert_eq!(
        hash_binary_dir(&ext_dir, &target, true)?,
        asset_changed.blake3
    );

    // macOS Finder metadata (.DS_Store) is a bundled regular file and is
    // content-covered: changing one byte of it must change the digest, so
    // differing metadata on Home and worker can never silently match stale.
    fs::write(ext_dir.join("assets/.DS_Store"), b"ds-store-v9")?;
    let ds_changed = pack_binary_dir(&ext_dir, &target, true)?;
    assert_eq!(ds_changed.version, EXT_VERSION);
    assert_ne!(ds_changed.blake3, asset_changed.blake3);
    assert_eq!(hash_binary_dir(&ext_dir, &target, true)?, ds_changed.blake3);
    let ds_entry = decode_bundle(&ds_changed.bytes)?
        .entries
        .into_iter()
        .find(|entry| entry.rel == "assets/.DS_Store")
        .context("nested .DS_Store entry")?;
    assert_eq!(ds_entry.data, b"ds-store-v9");

    // Case handling: exact path case round-trips on every filesystem; on a
    // case-sensitive filesystem both casings must coexist as distinct entries.
    let case_sensitive = fs_case_sensitive(dir.path())?;
    let cache = dir.path().join("cache-case");
    if case_sensitive {
        fs::write(ext_dir.join("assets/CaseDir/value.bin"), b"case-lower")?;
        let both_cases = pack_binary_dir(&ext_dir, &target, true)?;
        let decoded_both = decode_bundle(&both_cases.bytes)?;
        assert!(
            decoded_both
                .entries
                .iter()
                .any(|entry| entry.rel == "assets/CaseDir/Value.BIN")
        );
        assert!(
            decoded_both
                .entries
                .iter()
                .any(|entry| entry.rel == "assets/CaseDir/value.bin")
        );
        let unpacked = unpack_and_cache(&cache, EXT_ID, both_cases.blake3, &both_cases.bytes)?;
        assert_eq!(
            fs::read(unpacked.join("assets/CaseDir/Value.BIN"))?,
            b"case-payload"
        );
        assert_eq!(
            fs::read(unpacked.join("assets/CaseDir/value.bin"))?,
            b"case-lower"
        );
    } else {
        let before = hash_binary_dir(&ext_dir, &target, true)?;
        let current = ext_dir.join("assets/CaseDir/Value.BIN");
        let renamed = ext_dir.join("assets/CaseDir/value.bin");
        fs::rename(&current, &renamed)?;
        let after_pack = pack_binary_dir(&ext_dir, &target, true)?;
        assert_ne!(
            before, after_pack.blake3,
            "case-only path rename must change the bundle digest"
        );
        let decoded_case = decode_bundle(&after_pack.bytes)?;
        assert!(
            decoded_case
                .entries
                .iter()
                .any(|entry| entry.rel == "assets/CaseDir/value.bin")
        );
        let unpacked = unpack_and_cache(&cache, EXT_ID, after_pack.blake3, &after_pack.bytes)?;
        assert_eq!(
            fs::read(unpacked.join("assets/CaseDir/value.bin"))?,
            b"case-payload"
        );
        fs::rename(&renamed, &current)?;
    }

    // Escaping symlinks inside an extension directory fail loudly and are never
    // followed or bundled.
    let sym_ext = dir.path().join("sym-exts").join(EXT_ID);
    write_probe_extension(&sym_ext, 7, b"sym-weights", b"sym-ds")?;
    let sym_baseline = pack_binary_dir(&sym_ext, &target, true)?;
    let outside = dir.path().join("outside_secret.bin");
    fs::write(&outside, b"OUTSIDE_SECRET_MUST_NOT_LEAK")?;
    std::os::unix::fs::symlink(&outside, sym_ext.join("assets/nested/deep/leak.bin"))?;
    std::os::unix::fs::symlink(dir.path(), sym_ext.join("assets/linked-dir"))?;
    let sym_err = pack_binary_dir(&sym_ext, &target, true)
        .expect_err("escaping symlinks must be rejected loudly instead of silently omitted");
    let sym_msg = format!("{sym_err:#}");
    let sym_lower = sym_msg.to_ascii_lowercase();
    assert!(
        sym_lower.contains("symlink")
            && (sym_lower.contains("escape")
                || sym_lower.contains("outside")
                || sym_lower.contains("root")),
        "symlink rejection error must be explicit: {sym_msg}"
    );
    assert!(
        !sym_msg.contains("OUTSIDE_SECRET"),
        "symlink rejection must not read outside bytes into the error: {sym_msg}"
    );
    assert!(
        !sym_baseline
            .bytes
            .windows(b"OUTSIDE_SECRET".len())
            .any(|window| window == b"OUTSIDE_SECRET"),
        "symlink target content must never enter the bundle"
    );

    // Manifest path traversal is rejected before any bundle is produced.
    let traversal_ext = dir.path().join("trav-exts").join(EXT_ID);
    write_probe_extension(&traversal_ext, 9, b"trav", b"ds")?;
    fs::write(
        traversal_ext.join("extension.toml"),
        format!(
            "[extension]\nid = \"{EXT_ID}\"\nversion = \"{EXT_VERSION}\"\n\n[native]\nabi_version = 3\nlibrary = \"../outside_probe\"\n"
        ),
    )?;
    let err = pack_binary_dir(&traversal_ext, &target, true)
        .expect_err("manifest library path traversal must be rejected");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("escapes extension root"),
        "unexpected manifest traversal error: {msg}"
    );

    // Forged BAEXTB01 bundles with traversal or absolute entries are rejected
    // by both parse_bundle and unpack_and_cache without leaving residue.
    let bad_cache = dir.path().join("bad-cache");
    for bad_rel in [
        "../escape.bin",
        "assets/../../escape.bin",
        "/abs/escape.bin",
        "assets\\..\\escape.bin",
    ] {
        let bytes = raw_binary_bundle(&[(bad_rel, 0o644, b"escape")]);
        let parse_err = parse_bundle(bytes.clone())
            .err()
            .with_context(|| format!("parse_bundle accepted hostile path {bad_rel}"))?;
        assert!(
            !format!("{parse_err:#}").is_empty(),
            "parse error must explain {bad_rel}"
        );
        let hash = *blake3::hash(&bytes).as_bytes();
        let unpack_err = unpack_and_cache(&bad_cache, EXT_ID, hash, &bytes)
            .err()
            .with_context(|| format!("unpack_and_cache accepted hostile path {bad_rel}"))?;
        let unpack_msg = format!("{unpack_err:#}");
        assert!(
            unpack_msg.contains("escape")
                || unpack_msg.contains("invalid bundle entry path")
                || unpack_msg.contains("absolute"),
            "unexamined hostile path error for {bad_rel}: {unpack_msg}"
        );
    }
    assert!(!dir.path().join("escape.bin").exists());
    if bad_cache.exists() {
        for entry in fs::read_dir(&bad_cache)? {
            let name = entry?.file_name();
            assert!(
                !name.to_string_lossy().starts_with(".tmp-ext"),
                "failed unpack left temp directory {}",
                name.to_string_lossy()
            );
        }
    }
    Ok(())
}

#[cfg(unix)]
struct ExtObservation {
    dirs: Vec<PathBuf>,
    asset: Vec<u8>,
    value: i32,
}

#[cfg(unix)]
struct ExtInspectState {
    local_root: PathBuf,
    expected_scene: Vec<u8>,
    expected_asset: Vec<u8>,
    expected_value: i32,
    offer_dirs: Mutex<Vec<PathBuf>>,
    observations: Mutex<Vec<ExtObservation>>,
    errors: Mutex<Vec<String>>,
    calls: AtomicUsize,
}

#[cfg(unix)]
struct ExtInspectRenderer(Arc<ExtInspectState>);

#[cfg(unix)]
impl Renderer for ExtInspectRenderer {
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        *self.0.offer_dirs.lock().unwrap() = dirs;
    }

    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        recipe: Recipe,
        unit: Unit,
        _stop: CancellationToken,
    ) -> std::result::Result<Vec<u8>, Reason> {
        self.0.calls.fetch_add(1, SeqCst);
        let actual_scene = match fs::read(&*scene) {
            Ok(bytes) => bytes,
            Err(err) => {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push(format!("scene read: {err}"));
                return Err(Reason::Failed);
            }
        };
        if actual_scene != self.0.expected_scene {
            self.0.errors.lock().unwrap().push(format!(
                "scene mismatch after envelope strip: got {} expected {}",
                actual_scene.len(),
                self.0.expected_scene.len()
            ));
            return Err(Reason::Failed);
        }
        let dirs = self.0.offer_dirs.lock().unwrap().clone();
        let root = dirs
            .first()
            .cloned()
            .unwrap_or_else(|| self.0.local_root.clone());
        let lib_path = root.join(host_lib_name());
        let value = match call_probe_symbol(&lib_path) {
            Ok(value) => value,
            Err(err) => {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push(format!("probe symbol: {err:#}"));
                return Err(Reason::Failed);
            }
        };
        let asset = match fs::read(root.join("assets/nested/deep/weights.bin")) {
            Ok(asset) => asset,
            Err(err) => {
                self.0
                    .errors
                    .lock()
                    .unwrap()
                    .push(format!("nested asset read: {err}"));
                return Err(Reason::Failed);
            }
        };
        if value != self.0.expected_value || asset != self.0.expected_asset {
            self.0.errors.lock().unwrap().push(format!(
                "extension content mismatch: value={value} asset={asset:?}"
            ));
            return Err(Reason::Failed);
        }
        self.0
            .observations
            .lock()
            .unwrap()
            .push(ExtObservation { dirs, asset, value });
        Ok(render_png(recipe, unit))
    }
}

#[cfg(unix)]
#[test]
fn extension_cross_worker_id_blake3_sync_and_metadata() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let target = host_target_triple();

    // Home builds v1; two workers receive exact byte copies of v1 while a third
    // copy has had its macOS metadata (.DS_Store) stripped.
    let home_parent = dir.path().join("home-exts");
    let home_ext = home_parent.join(EXT_ID);
    write_probe_extension(&home_ext, 101, b"weights-payload-01", b"ds-store-v1")?;
    let v1 = pack_binary_dir(&home_ext, &target, true)?;
    let worker_a_parent = dir.path().join("worker-a-exts");
    let worker_a_ext = worker_a_parent.join(EXT_ID);
    copy_tree(&home_ext, &worker_a_ext)?;
    let worker_meta_parent = dir.path().join("worker-meta-exts");
    let worker_meta_ext = worker_meta_parent.join(EXT_ID);
    copy_tree(&home_ext, &worker_meta_ext)?;
    strip_ds_store(&worker_meta_ext)?;
    let meta_digest = hash_binary_dir(&worker_meta_ext, &target, true)?;
    assert_ne!(
        meta_digest, v1.blake3,
        "metadata difference must change the full-bundle digest"
    );

    // Rebuild in place on Home with the same id/version: single-byte asset
    // change then a new native library value. Worker current gets an exact copy.
    fs::write(
        home_ext.join("assets/nested/deep/weights.bin"),
        b"weights-payload-02",
    )?;
    let asset_rebuild = pack_binary_dir(&home_ext, &target, true)?;
    assert_eq!(asset_rebuild.version, EXT_VERSION);
    assert_ne!(asset_rebuild.blake3, v1.blake3);
    compile_probe_library(&home_ext, 202)?;
    let v2 = pack_binary_dir(&home_ext, &target, true)?;
    assert_eq!(v2.version, EXT_VERSION);
    assert_ne!(v2.blake3, v1.blake3);
    assert_ne!(v2.blake3, asset_rebuild.blake3);
    let worker_current_parent = dir.path().join("worker-current-exts");
    let worker_current_ext = worker_current_parent.join(EXT_ID);
    copy_tree(&home_ext, &worker_current_ext)?;

    let installed_v1 = installed_ext_for(&worker_a_parent, v1.blake3)?;
    let installed_current = installed_ext_for(&worker_current_parent, v2.blake3)?;
    let installed_meta = installed_ext_for(&worker_meta_parent, meta_digest)?;
    let caps_v1 = ExtCaps {
        target: target.clone(),
        has_blood: false,
        installed: vec![installed_v1],
    };
    let caps_current = ExtCaps {
        target: target.clone(),
        has_blood: false,
        installed: vec![installed_current],
    };
    let caps_meta = ExtCaps {
        target: target.clone(),
        has_blood: false,
        installed: vec![installed_meta],
    };
    let required = vec![ExtRequirement {
        id: EXT_ID.into(),
        eval_ids: Vec::new(),
        provenance: None,
    }];

    // Home has authoritative v2: stale v1 worker and metadata-mismatched worker
    // both receive the v2 bundle; exact (id, blake3) v2 worker skips shipping.
    let opts_v2 = ResolveOptions {
        extra_search_dirs: vec![home_parent.clone()],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch-v2"),
        allow_network: false,
    };
    let resolved = resolve_for_targets(
        &required,
        &[caps_v1.clone(), caps_current.clone(), caps_meta.clone()],
        &opts_v2,
    )
    .map_err(anyhow::Error::msg)?;
    assert_eq!(resolved.len(), 3);
    assert_eq!(resolved[0].len(), 1, "stale v1 worker must receive v2");
    assert_eq!(resolved[0][0].blake3, v2.blake3);
    assert_eq!(resolved[0][0].version, EXT_VERSION);
    assert!(
        resolved[1].is_empty(),
        "exact (id, blake3) v2 worker must skip shipping"
    );
    assert_eq!(
        resolved[2].len(),
        1,
        "metadata-mismatched worker must receive authoritative v2"
    );
    assert_eq!(resolved[2][0].blake3, v2.blake3);

    // Reverse: authoritative Home v1 ships to the v2 worker, skips the v1 one.
    let opts_v1 = ResolveOptions {
        extra_search_dirs: vec![worker_a_parent.clone()],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch-v1"),
        allow_network: false,
    };
    let reverse = resolve_for_targets(
        &required,
        &[caps_v1.clone(), caps_current.clone()],
        &opts_v1,
    )
    .map_err(anyhow::Error::msg)?;
    assert!(reverse[0].is_empty());
    assert_eq!(reverse[1].len(), 1);
    assert_eq!(reverse[1][0].blake3, v1.blake3);

    // Broken authoritative source must fail loudly, never fall back to stale v1.
    let broken = ResolveOptions {
        extra_search_dirs: Vec::new(),
        use_default_search_dirs: false,
        extra_sources: vec![ba_farm::ext::ExtSource {
            id: EXT_ID.into(),
            source: dir.path().join("missing-ext-source").display().to_string(),
            target: None,
        }],
        config_path: None,
        fetch_cache: dir.path().join("fetch-broken"),
        allow_network: false,
    };
    let err = resolve_for_targets(&required, std::slice::from_ref(&caps_v1), &broken)
        .err()
        .context("broken authoritative source must not silently use worker's stale copy")?;
    assert_eq!(err.missing.len(), 1);
    assert_eq!(err.missing[0].id, EXT_ID);

    // Materialize the shipped v2 bundle into worker A's cache and execute the
    // real native library plus nested asset while worker A's v1 stays intact.
    let cache_a = dir.path().join("worker-a-cache");
    let installed_v2_dir = unpack_and_cache(&cache_a, EXT_ID, v2.blake3, &resolved[0][0].bytes)?;
    assert_eq!(
        installed_v2_dir,
        cached_ext_dir(&cache_a, EXT_ID, &v2.blake3)
    );
    assert!(
        find_cached_ext_dir(&cache_a, EXT_ID, &v1.blake3).is_none(),
        "v1 must not masquerade as a v2 cache hit"
    );
    let lib_v2 = installed_v2_dir.join(host_lib_name());
    probe_shared_library(&lib_v2).map_err(anyhow::Error::msg)?;
    assert_eq!(call_probe_symbol(&lib_v2)?, 202);
    assert_eq!(
        fs::read(installed_v2_dir.join("assets/nested/deep/weights.bin"))?,
        b"weights-payload-02"
    );
    assert_eq!(
        fs::read(installed_v2_dir.join("assets/.DS_Store"))?,
        b"ds-store-v1"
    );
    assert_eq!(
        call_probe_symbol(&worker_a_ext.join(host_lib_name()))?,
        101,
        "worker A's original v1 installation must remain untouched"
    );
    Ok(())
}

#[cfg(unix)]
const EXT_CPU: Cohort = Cohort {
    abi: [0x31; 32],
    profile: [0x32; 32],
    device: Device::Cpu,
};

#[cfg(unix)]
async fn bind_ext_worker(
    root: &Path,
    scene: &[u8],
    name: &str,
    seed: u8,
    local_root: PathBuf,
    caps: ExtCaps,
    expected_value: i32,
) -> Result<(
    Arc<Worker<ExtInspectRenderer>>,
    Arc<ExtInspectState>,
    PathBuf,
)> {
    let state = Arc::new(ExtInspectState {
        local_root,
        expected_scene: scene.to_vec(),
        expected_asset: b"weights-payload-02".to_vec(),
        expected_value,
        offer_dirs: Mutex::new(Vec::new()),
        observations: Mutex::new(Vec::new()),
        errors: Mutex::new(Vec::new()),
        calls: AtomicUsize::new(0),
    });
    let cas = root.join(format!("{name}-cas"));
    let worker = Arc::new(
        Worker::bind(
            Trust::fixture(&root.join(name), Role::Worker, [seed; 32])?,
            LAN,
            cas.clone(),
            EXT_CPU,
            ExtInspectRenderer(state.clone()),
        )
        .await?
        .with_hostname(name.into())
        .with_ext_caps(caps),
    );
    Ok((worker, state, cas))
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extension_persistent_workers_reject_same_version_stale_build() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let target = host_target_triple();
    let cpu = EXT_CPU;
    let recipe = Recipe {
        device: Device::Cpu,
        product: Product::Sequence,
        width: 16,
        height: 12,
        percentage: 100,
        samples: 1,
    };

    // Home starts with v1, and worker A preinstalls v1. Then Home rebuilds the
    // same-version extension to v2 (one-byte asset change + new native value),
    // while worker B preinstalls v2.
    let home_parent = dir.path().join("home-exts");
    let home_ext = home_parent.join(EXT_ID);
    write_probe_extension(&home_ext, 101, b"weights-payload-01", b"ds-store-v1")?;
    let v1 = pack_binary_dir(&home_ext, &target, true)?;
    let parent_a = dir.path().join("w-a-exts");
    let root_a = parent_a.join(EXT_ID);
    copy_tree(&home_ext, &root_a)?;
    let caps_a = ExtCaps {
        target: target.clone(),
        has_blood: false,
        installed: vec![installed_ext_for(&parent_a, v1.blake3)?],
    };

    fs::write(
        home_ext.join("assets/nested/deep/weights.bin"),
        b"weights-payload-02",
    )?;
    compile_probe_library(&home_ext, 202)?;
    let v2 = pack_binary_dir(&home_ext, &target, true)?;
    assert_eq!(v2.version, EXT_VERSION);
    assert_ne!(v2.blake3, v1.blake3);
    let parent_b = dir.path().join("w-b-exts");
    let root_b = parent_b.join(EXT_ID);
    copy_tree(&home_ext, &root_b)?;
    let caps_b = ExtCaps {
        target: target.clone(),
        has_blood: false,
        installed: vec![installed_ext_for(&parent_b, v2.blake3)?],
    };

    let opts = ResolveOptions {
        extra_search_dirs: vec![home_parent],
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache: dir.path().join("fetch"),
        allow_network: false,
    };
    let home = Home::new(
        Trust::fixture(&dir.path().join("home"), Role::Home, [0x71; 32])?,
        dir.path().join("jobs"),
        vec![cpu],
    )?
    .with_ext_resolve_options(opts);
    let server = home.listen(LAN).await?;
    let scene = scene_bytes(0x44);
    let required = vec![ExtRequirement {
        id: EXT_ID.into(),
        eval_ids: Vec::new(),
        provenance: None,
    }];

    let (worker_a, state_a, cas_a) =
        bind_ext_worker(dir.path(), &scene, "w-a", 0x81, root_a.clone(), caps_a, 202).await?;
    let (worker_b, state_b, _cas_b) =
        bind_ext_worker(dir.path(), &scene, "w-b", 0x82, root_b, caps_b, 202).await?;
    let mut tasks = Vec::new();
    for worker in [&worker_a, &worker_b] {
        let ticket = home
            .host(worker.id(), GENERATION, server.address()?)?
            .context("extension worker invitation")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let served = worker.clone();
        tasks.push(tokio::spawn(async move { served.serve(session).await }));
    }
    wait_until("both extension workers idle", || {
        let roster = home.roster(GENERATION);
        roster.workers.len() == 2 && roster.workers.iter().all(|w| w.state == "idle")
    })
    .await?;

    let run_pinned = |worker: &Arc<Worker<ExtInspectRenderer>>, frames: Vec<i32>, label: &str| {
        let home = home.clone();
        let worker_id = worker.id().to_string();
        let required = required.clone();
        let scene = scene.clone();
        let label = label.to_owned();
        async move {
            let spec = RunSpec {
                worker: Some(worker_id),
                calibration: Default::default(),
                session: "track20-ext".into(),
                job: Some(label),
                recipe,
                frames: frames.clone(),
                chunk_size: 1,
                extensions: ExtRunSpec {
                    required,
                    sources: Vec::new(),
                    bake_actors: false,
                },
            };
            let mut run = home
                .start(spec, GENERATION, scene)?
                .context("pinned extension run")?;
            let local = drive_run(&mut run, recipe, &frames).await?;
            assert_eq!(local, 0, "pinned extension run must be remote");
            Ok::<_, anyhow::Error>(())
        }
    };

    // Worker A advertises stale v1 (same id + same version) but Home has v2:
    // the worker must receive the v2 bundle and execute the rebuilt library.
    run_pinned(&worker_a, vec![1, 2], "ext-job-a").await?;
    let expected_a_dir = cached_ext_dir(&cas_a, EXT_ID, &v2.blake3);
    {
        let observations = state_a.observations.lock().unwrap();
        assert_eq!(observations.len(), 2);
        for observation in observations.iter() {
            assert_eq!(
                observation.dirs,
                vec![expected_a_dir.clone()],
                "stale worker must stage the v2 bundle"
            );
            assert_eq!(observation.asset, b"weights-payload-02");
            assert_eq!(observation.value, 202);
        }
        assert!(
            state_a.errors.lock().unwrap().is_empty(),
            "worker A errors: {:?}",
            state_a.errors.lock().unwrap()
        );
        assert!(expected_a_dir.join(".ready").is_file());
        assert!(
            !cached_ext_dir(&cas_a, EXT_ID, &v1.blake3).exists(),
            "v1 cache must not exist on worker A"
        );
    }
    assert_eq!(state_a.calls.load(SeqCst), 2);
    assert_eq!(call_probe_symbol(&root_a.join(host_lib_name()))?, 101);

    // Worker B advertises exact (id, blake3) v2: no bundle is shipped and the
    // renderer uses its preinstalled v2 directory directly.
    run_pinned(&worker_b, vec![3], "ext-job-b").await?;
    {
        let observations = state_b.observations.lock().unwrap();
        assert_eq!(observations.len(), 1);
        assert!(
            observations[0].dirs.is_empty(),
            "exact (id, blake3) match must skip bundle shipping: {:?}",
            observations[0].dirs
        );
        assert_eq!(observations[0].asset, b"weights-payload-02");
        assert_eq!(observations[0].value, 202);
        assert!(
            state_b.errors.lock().unwrap().is_empty(),
            "worker B errors: {:?}",
            state_b.errors.lock().unwrap()
        );
    }
    assert_eq!(state_b.calls.load(SeqCst), 1);

    for task in tasks {
        task.abort();
        let _ = task.await;
    }
    worker_a.shutdown().await?;
    worker_b.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic Workbench GPU render / pixel fingerprint for M4 <-> M5 parity.
// ---------------------------------------------------------------------------

use ba_core::{
    bmesh::{Face, Mesh},
    preview_raster::{
        self, Backend, Camera, Frame, Instance, PreparedMesh, PreparedScene, Preset, Projection,
        Settings, Shading,
    },
};
use glam::{Mat4, Vec3};

fn add_quad(mesh: &mut Mesh, corners: [Vec3; 4], smooth: bool) {
    let base = mesh.positions.len();
    mesh.positions.extend_from_slice(&corners);
    let mut face = Face::new([base, base + 1, base + 2, base + 3]);
    face.smooth = smooth;
    mesh.faces.push(face);
}

fn add_box(mesh: &mut Mesh, half: Vec3, smooth: bool) {
    let h = half;
    let base = mesh.positions.len();
    let corners = [
        Vec3::new(-h.x, -h.y, -h.z),
        Vec3::new(h.x, -h.y, -h.z),
        Vec3::new(h.x, h.y, -h.z),
        Vec3::new(-h.x, h.y, -h.z),
        Vec3::new(-h.x, -h.y, h.z),
        Vec3::new(h.x, -h.y, h.z),
        Vec3::new(h.x, h.y, h.z),
        Vec3::new(-h.x, h.y, h.z),
    ];
    mesh.positions.extend_from_slice(&corners);
    for face_idx in [
        [4, 5, 6, 7],
        [1, 0, 3, 2],
        [5, 1, 2, 6],
        [0, 4, 7, 3],
        [7, 6, 2, 3],
        [0, 1, 5, 4],
    ] {
        let mut face = Face::new(face_idx.map(|i| base + i));
        face.smooth = smooth;
        mesh.faces.push(face);
    }
}

fn add_uv_sphere(mesh: &mut Mesh, center: Vec3, radius: f32, rings: usize, sectors: usize) {
    let base = mesh.positions.len();
    let top = base;
    mesh.positions.push(center + Vec3::new(0.0, radius, 0.0));
    let ring_start = mesh.positions.len();
    for r in 1..rings {
        let theta = std::f32::consts::PI * (r as f32) / (rings as f32);
        let (sin_t, cos_t) = theta.sin_cos();
        for s in 0..sectors {
            let phi = std::f32::consts::TAU * (s as f32) / (sectors as f32);
            let (sin_p, cos_p) = phi.sin_cos();
            mesh.positions.push(
                center
                    + Vec3::new(
                        radius * sin_t * cos_p,
                        radius * cos_t,
                        radius * sin_t * sin_p,
                    ),
            );
        }
    }
    let bottom = mesh.positions.len();
    mesh.positions.push(center + Vec3::new(0.0, -radius, 0.0));
    let ring_index = |r: usize, s: usize| ring_start + r * sectors + (s % sectors);
    let push = |mesh: &mut Mesh, verts: &[usize]| {
        let mut face = Face::new(verts.iter().copied());
        face.smooth = true;
        mesh.faces.push(face);
    };
    for s in 0..sectors {
        push(mesh, &[top, ring_index(0, s + 1), ring_index(0, s)]);
    }
    for r in 0..(rings - 2) {
        for s in 0..sectors {
            push(
                mesh,
                &[
                    ring_index(r, s),
                    ring_index(r, s + 1),
                    ring_index(r + 1, s + 1),
                    ring_index(r + 1, s),
                ],
            );
        }
    }
    let last = rings - 2;
    for s in 0..sectors {
        push(
            mesh,
            &[bottom, ring_index(last, s), ring_index(last, s + 1)],
        );
    }
}

fn add_prism(mesh: &mut Mesh, sides: usize, radius: f32, y_min: f32, y_max: f32, smooth: bool) {
    let base = mesh.positions.len();
    for s in 0..sides {
        let phi = std::f32::consts::TAU * (s as f32) / (sides as f32);
        let (sin_p, cos_p) = phi.sin_cos();
        mesh.positions
            .push(Vec3::new(radius * cos_p, y_min, radius * sin_p));
        mesh.positions
            .push(Vec3::new(radius * cos_p, y_max, radius * sin_p));
    }
    for s in 0..sides {
        let next = (s + 1) % sides;
        let mut face = Face::new([
            base + 2 * s,
            base + 2 * s + 1,
            base + 2 * next + 1,
            base + 2 * next,
        ]);
        face.smooth = smooth;
        mesh.faces.push(face);
    }
    let mut top = Face::new((0..sides).map(|s| base + 2 * s + 1));
    top.smooth = smooth;
    mesh.faces.push(top);
    let mut bottom = Face::new((0..sides).rev().map(|s| base + 2 * s));
    bottom.smooth = smooth;
    mesh.faces.push(bottom);
}

fn placed(scene: &mut PreparedScene, mesh: Arc<PreparedMesh>, transform: Mat4) {
    scene.instances.push(Instance {
        mesh,
        transform,
        flipped: false,
    });
}

fn compose(translation: Vec3, rotation: Vec3, scale: f32) -> Mat4 {
    Mat4::from_translation(translation)
        * Mat4::from_rotation_y(rotation.y)
        * Mat4::from_rotation_x(rotation.x)
        * Mat4::from_rotation_z(rotation.z)
        * Mat4::from_scale(Vec3::splat(scale))
}

fn canonical_gpu_scene() -> Result<(PreparedScene, Camera, Settings)> {
    let mut cube = Mesh::default();
    add_box(&mut cube, Vec3::ONE, false);
    let cube_mesh = Arc::new(PreparedMesh::from_bmesh(&cube)?);

    let mut sphere = Mesh::default();
    add_uv_sphere(&mut sphere, Vec3::ZERO, 1.0, 24, 32);
    let sphere_mesh = Arc::new(PreparedMesh::from_bmesh(&sphere)?);

    let mut prism = Mesh::default();
    add_prism(&mut prism, 20, 0.72, -0.85, 0.85, false);
    let prism_mesh = Arc::new(PreparedMesh::from_bmesh(&prism)?);

    let mut floor = Mesh::default();
    add_quad(
        &mut floor,
        [
            Vec3::new(-2.8, -0.85, 1.2),
            Vec3::new(2.8, -0.85, 1.2),
            Vec3::new(2.8, -0.85, -1.6),
            Vec3::new(-2.8, -0.85, -1.6),
        ],
        false,
    );
    let floor_mesh = Arc::new(PreparedMesh::from_bmesh(&floor)?);

    let mut scene = PreparedScene::default();
    placed(
        &mut scene,
        cube_mesh,
        compose(Vec3::new(-1.55, 0.0, 0.1), Vec3::new(0.22, 0.55, 0.0), 0.62),
    );
    placed(
        &mut scene,
        sphere_mesh,
        compose(Vec3::new(0.0, 0.35, -0.25), Vec3::new(0.0, 0.0, 0.0), 0.78),
    );
    placed(
        &mut scene,
        prism_mesh,
        compose(Vec3::new(1.55, 0.0, 0.15), Vec3::new(0.0, 0.3, 0.0), 0.8),
    );
    placed(&mut scene, floor_mesh, Mat4::IDENTITY);
    assert_eq!(
        scene.triangle_count(),
        1562,
        "canonical scene must keep its fixed geometry"
    );

    let camera = Camera {
        eye: Vec3::new(0.0, 1.25, 5.8),
        target: Vec3::new(0.0, -0.05, 0.0),
        up: Vec3::Y,
        projection: Projection::Perspective {
            vertical_fov: 40f32.to_radians(),
        },
        near: 0.05,
        far: 100.0,
        ..Default::default()
    };
    let settings = Settings {
        width: 640,
        height: 360,
        preset: Preset::Workbench,
        shading: Shading::Clay,
        background: [24, 26, 30, 255],
        clay: [215, 210, 202],
        ink: [14, 15, 17],
        ssaa: false,
    };
    Ok((scene, camera, settings))
}

struct PixelFingerprint {
    width: usize,
    height: usize,
    mean_rgb: [f64; 3],
    blake3_rgba: String,
    blake3_channels: [String; 4],
    sums: [u64; 4],
    fg_pixels: usize,
    unique_colors: usize,
}

fn fingerprint(frame: &Frame, background: [u8; 4]) -> PixelFingerprint {
    let n = frame.width * frame.height;
    assert_eq!(frame.rgba.len(), n);
    let mut sums = [0u64; 4];
    let mut planes: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::with_capacity(n));
    let mut raw_rgba = Vec::with_capacity(n * 4);
    let mut colors = BTreeSet::new();
    let mut fg_pixels = 0usize;
    for pixel in &frame.rgba {
        if *pixel != background {
            fg_pixels += 1;
        }
        for c in 0..4 {
            sums[c] += u64::from(pixel[c]);
            planes[c].push(pixel[c]);
        }
        raw_rgba.extend_from_slice(pixel);
        colors.insert([pixel[0], pixel[1], pixel[2]]);
    }
    let channel_hashes = std::array::from_fn(|c| blake3::hash(&planes[c]).to_hex().to_string());
    PixelFingerprint {
        width: frame.width,
        height: frame.height,
        mean_rgb: [
            sums[0] as f64 / n as f64,
            sums[1] as f64 / n as f64,
            sums[2] as f64 / n as f64,
        ],
        blake3_rgba: blake3::hash(&raw_rgba).to_hex().to_string(),
        blake3_channels: channel_hashes,
        sums,
        fg_pixels,
        unique_colors: colors.len(),
    }
}

#[test]
fn workbench_gpu_pixel_fingerprint_parity() -> Result<()> {
    if !preview_raster::gpu_available() {
        if cfg!(target_os = "macos") {
            anyhow::bail!("no hardware GPU preview adapter on macOS");
        }
        eprintln!("skipping workbench_gpu_pixel_fingerprint_parity: no hardware GPU");
        return Ok(());
    }
    let (scene, camera, settings) = canonical_gpu_scene()?;
    let triangles = scene.triangle_count();
    let background = settings.background;

    let t0 = Instant::now();
    let (frame1, backend1) = preview_raster::render_scene_opts(
        &scene,
        camera,
        settings,
        preview_raster::Device::Gpu,
        true,
    )?;
    let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        backend1,
        Backend::Gpu,
        "fingerprint must use the GPU backend"
    );
    assert_eq!((frame1.width, frame1.height), (640, 360));
    assert_eq!(frame1.depth.len(), frame1.width * frame1.height);

    let t1 = Instant::now();
    let (frame2, backend2) = preview_raster::render_scene_opts(
        &scene,
        camera,
        settings,
        preview_raster::Device::Gpu,
        true,
    )?;
    let repeat_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(backend2, Backend::Gpu);
    assert_eq!(
        frame1.rgba, frame2.rgba,
        "warm repeat GPU Workbench pixels must be bit-identical"
    );
    assert_eq!(frame1.depth.len(), frame2.depth.len());
    for (index, (a, b)) in frame1.depth.iter().zip(&frame2.depth).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "warm repeat GPU depth differs at pixel {index}"
        );
    }

    preview_raster::release_idle();
    let t2 = Instant::now();
    let (frame3, backend3) = preview_raster::render_scene_opts(
        &scene,
        camera,
        settings,
        preview_raster::Device::Gpu,
        true,
    )?;
    let cold_ms = t2.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(backend3, Backend::Gpu);
    assert_eq!(
        frame1.rgba, frame3.rgba,
        "cold repeat after release_idle GPU pixels must be bit-identical"
    );

    let fp = fingerprint(&frame1, background);
    assert_eq!(fp.width, 640);
    assert_eq!(fp.height, 360);
    assert!(
        fp.fg_pixels > frame1.width * frame1.height / 10,
        "canonical multi-object scene rendered mostly background: {} fg pixels",
        fp.fg_pixels
    );
    assert!(
        fp.unique_colors > 100,
        "clay shading should produce varied shading, got {} colors",
        fp.unique_colors
    );
    let bg_mean = [
        f64::from(background[0]),
        f64::from(background[1]),
        f64::from(background[2]),
    ];
    assert!(
        fp.mean_rgb
            .iter()
            .zip(bg_mean)
            .any(|(mean, bg)| (mean - bg).abs() > 1.0),
        "mean RGB must include rendered geometry"
    );

    let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire()
        .map_err(|err| anyhow::anyhow!("gpu context: {err}"))?;
    let info = &gpu.adapter_info;
    eprintln!(
        "WORKBENCH_GPU_FINGERPRINT width={} height={} triangles={} backend={:?} device={:?} device_type={:?} wgpu_backend={:?} driver={:?} mean_rgb=({:.6},{:.6},{:.6}) blake3_rgba={} blake3_r={} blake3_g={} blake3_b={} blake3_a={} sum_r={} sum_g={} sum_b={} sum_a={} fg_pixels={} unique_colors={} first_ms={:.3} repeat_ms={:.3} cold_ms={:.3}",
        fp.width,
        fp.height,
        triangles,
        backend1,
        info.name,
        info.device_type,
        info.backend,
        info.driver,
        fp.mean_rgb[0],
        fp.mean_rgb[1],
        fp.mean_rgb[2],
        fp.blake3_rgba,
        fp.blake3_channels[0],
        fp.blake3_channels[1],
        fp.blake3_channels[2],
        fp.blake3_channels[3],
        fp.sums[0],
        fp.sums[1],
        fp.sums[2],
        fp.sums[3],
        fp.fg_pixels,
        fp.unique_colors,
        first_ms,
        repeat_ms,
        cold_ms,
    );

    if let Ok(expected) = std::env::var("BA_TEAR_EXPECT_RGBA_BLAKE3")
        && !expected.is_empty()
    {
        assert_eq!(
            fp.blake3_rgba,
            expected.trim(),
            "GPU Workbench fingerprint differs from expected cross-host fingerprint (device {:?})",
            info.name
        );
    }
    Ok(())
}
