//! End-to-end multi-cluster (LAN + two cloud providers) hierarchical P2P
//! fanout: at most one WAN upload from Home, intra-cluster-first chunks,
//! DC-to-DC via one gateway per cluster, and zero LAN <-> cloud peer traffic.

use anyhow::{Context, Result, bail, ensure};
use ba_ext::native_v2::{NativeExtRegistry, decode_eval_v2, target_lib_filenames};
use ba_farm::{
    CancellationToken, Device, Id, Locality, Product, Recipe, Unit,
    broker::{Cohort, Event, Home, RemoteRunEvent, RemoteRunHandle},
    endpoint::Network,
    ext::{
        ExtCaps, ExtRequirement, ExtRunSpec, ExtSource,
        ResolveOptions, blood_compile_count, ext_http_fetch_counts, host_target_triple,
    },
    home::Server,
    sha256,
    trust::{Role, Trust},
    wire::Reason,
    worker::{RemoteRunChildOutput, Renderer, Worker},
};
use ba_protocol::farm::{
    Calibration, RunSpec,
    remote_run::{
        EntryMode, RemoteRunResult, RemoteRunSpec, RemoteSceneMeta, RemoteScenePin,
        unpack_input_bundle, write_input_bundle,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{Read, Write},
    net::{SocketAddr, TcpListener},
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    },
    time::Duration,
};
use tokio::{
    sync::mpsc,
    task::JoinHandle,
    time::{sleep, timeout},
};

const LAN: Network = Network {
    relay: false,
    mdns: false,
    loopback: true,
};
const CPU: Cohort = Cohort {
    abi: [0x11; 32],
    profile: [0x22; 32],
    device: Device::Cpu,
};
const GENERATION: Id = [0x55; 16];
const WAIT: Duration = Duration::from_secs(120);
static TELEMETRY_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static SCENE_COUNTER: AtomicUsize = AtomicUsize::new(0);

enum HttpRoute {
    Body(Vec<u8>),
}

struct TestHttpServer {
    addr: SocketAddr,
    gets: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl TestHttpServer {
    fn start(routes: BTreeMap<String, HttpRoute>) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let gets = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let routes = Arc::new(routes);
        let gets_thread = gets.clone();
        let stop_thread = stop.clone();
        let thread = std::thread::spawn(move || {
            while !stop_thread.load(SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let mut request = Vec::new();
                        let mut buf = [0u8; 1024];
                        loop {
                            match stream.read(&mut buf) {
                                Ok(0) => break,
                                Ok(n) => {
                                    request.extend_from_slice(&buf[..n]);
                                    if request.windows(4).any(|w| w == b"\r\n\r\n") {
                                        break;
                                    }
                                    if request.len() > 64 * 1024 {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                        let head = String::from_utf8_lossy(&request);
                        let path = head
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1))
                            .unwrap_or("/")
                            .split('?')
                            .next()
                            .unwrap_or("/")
                            .to_owned();
                        gets_thread.fetch_add(1, SeqCst);
                        match routes.get(&path) {
                            Some(HttpRoute::Body(body)) => {
                                let header = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n",
                                    body.len()
                                );
                                let _ = stream.write_all(header.as_bytes());
                                let _ = stream.write_all(body);
                            }
                            None => {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                            }
                        }
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(Self {
            addr,
            gets,
            stop,
            thread: Some(thread),
        })
    }

    fn url(&self, path: &str) -> String {
        let addr = self.addr;
        format!("http://{addr}{path}")
    }

    fn gets(&self) -> usize {
        self.gets.load(SeqCst)
    }
}

impl Drop for TestHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn fill_incompressible(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut state = seed | 1;
    let (chunks, rem) = out.as_chunks_mut::<8>();
    for slot in chunks {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        *slot = z.to_le_bytes();
    }
    for (i, b) in rem.iter_mut().enumerate() {
        *b = (state >> (i * 8)) as u8;
    }
    out
}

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
        .expect("missing blood version token");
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

fn find_blood() -> Option<PathBuf> {
    let version_ok = |path: &Path| path.is_file() && blood_version(path) >= (0, 0, 26);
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
    if let Some(explicit) = std::env::var_os("BLOOD").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(explicit);
        if version_ok(&path) {
            return Some(path);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(if cfg!(windows) { "blood.exe" } else { "blood" });
            if version_ok(&candidate) {
                return Some(candidate);
            }
        }
    }
    let fallback = PathBuf::from("/opt/blood/blood");
    if version_ok(&fallback) {
        return Some(fallback);
    }
    None
}

fn write_pure_blood_source_ext(dir: &Path, weights: &[u8]) -> Result<()> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src_dir = manifest_dir
        .parent()
        .context("ba-farm parent directory")?
        .join("ba-ext")
        .join("testdata")
        .join("test_ext");
    std::fs::create_dir_all(dir.join("src"))?;
    std::fs::create_dir_all(dir.join("assets"))?;
    std::fs::copy(src_dir.join("extension.toml"), dir.join("extension.toml"))?;
    std::fs::copy(src_dir.join("package.blood"), dir.join("package.blood"))?;
    std::fs::copy(
        src_dir.join("src/test_ext.blood"),
        dir.join("src/test_ext.blood"),
    )?;
    std::fs::write(dir.join("assets/marker.bin"), b"BAKU_EXT_ASSET_OK")?;
    std::fs::write(dir.join("assets/weights.bin"), weights)?;
    assert_no_prebuilt_or_c(dir)?;
    Ok(())
}

fn assert_no_prebuilt_or_c(root: &Path) -> Result<()> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                stack.push(path);
                continue;
            }
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let ext = ext.to_ascii_lowercase();
                ensure!(
                    !matches!(
                        ext.as_str(),
                        "so" | "dylib" | "dll" | "c" | "h" | "cc" | "cpp" | "hpp"
                    ),
                    "unexpected prebuilt/C artifact in pure-Blood source extension: {}",
                    path.display()
                );
            }
        }
    }
    Ok(())
}

fn compile_local_blood_ext(dir: &Path) -> Result<()> {
    let blood = find_blood().context("blood >= 0.0.26 is required to compile test_ext")?;
    let target = host_target_triple();
    let filename = target_lib_filenames("baku_test_ext", &target)
        .into_iter()
        .next()
        .context("host target library filename")?;
    let out_lib = dir.join("lib").join(&target).join(filename);
    std::fs::create_dir_all(out_lib.parent().context("library parent directory")?)?;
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
        .current_dir(dir)
        .env("BLOOD_TOOLCHAIN", "local")
        .output()
        .context("spawn blood build")?;
    ensure!(
        output.status.success(),
        "failed to compile pure-Blood test_ext:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    ensure!(
        out_lib.is_file(),
        "blood build did not produce {}",
        out_lib.display()
    );
    Ok(())
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, PathBuf)>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            collect_files(root, &path, out)?;
        } else if ft.is_file() {
            out.push((path.strip_prefix(root)?.to_path_buf(), path));
        }
    }
    Ok(())
}

fn zstd_bytes(input: &Path) -> Result<Vec<u8>> {
    let output = Command::new("zstd")
        .args(["-q", "-c"])
        .arg(input)
        .output()
        .context("invoking zstd CLI to build a genuine .tar.zst archive")?;
    ensure!(
        output.status.success(),
        "zstd failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    ensure!(
        output.stdout.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]),
        "zstd output does not start with zstd frame magic 28 b5 2f fd"
    );
    Ok(output.stdout)
}

fn archive_dir_zst(dir: &Path, out_path: &Path) -> Result<Vec<u8>> {
    let mut files = Vec::new();
    collect_files(dir, dir, &mut files)?;
    files.sort();
    let mut tar_bytes = Vec::new();
    {
        let mut builder = tar::Builder::new(&mut tar_bytes);
        for (rel, path) in &files {
            builder.append_path_with_name(path, rel)?;
        }
        builder.finish()?;
    }
    let tar_path = out_path.with_extension("tar");
    std::fs::write(&tar_path, &tar_bytes)?;
    let archive = zstd_bytes(&tar_path)?;
    std::fs::write(out_path, &archive)?;
    let _ = std::fs::remove_file(&tar_path);
    Ok(archive)
}

fn make_png(frame: i32, ordinal: u32) -> Vec<u8> {
    let r = ((frame.unsigned_abs() as u8)
        .wrapping_mul(37)
        .wrapping_add(21))
    .max(1);
    let g = ((ordinal as u8).wrapping_mul(53).wrapping_add(43)).max(1);
    let b = 137u8;
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 16, 16);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[r, g, b, 255].repeat(256))
            .unwrap();
    }
    bytes
}

fn extension_requirement() -> ExtRequirement {
    ExtRequirement {
        id: "baku.test_ext".into(),
        eval_ids: vec!["baku.test_ext.eval".into()],
        provenance: None,
    }
}

fn worker_caps() -> ExtCaps {
    ExtCaps {
        target: host_target_triple(),
        has_blood: true,
        installed: Vec::new(),
    }
}

fn render_spec(frames: Vec<i32>) -> RunSpec {
    RunSpec {
        worker: None,
        calibration: Calibration::Off,
        session: "render".into(),
        job: Some("job-multi-cluster-p2p".into()),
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
        extensions: ExtRunSpec {
            required: vec![extension_requirement()],
            sources: Vec::new(),
            bake_actors: false,
        },
    }
}

fn remote_run_spec(session: &str, entry: &str, source: Option<&str>) -> RemoteRunSpec {
    let sources = match source {
        Some(source) => vec![ExtSource {
            id: "baku.test_ext".into(),
            source: source.to_owned(),
            target: None,
        }],
        None => Vec::new(),
    };
    RemoteRunSpec {
        session_id: session.to_owned(),
        entry_mode: EntryMode::Path,
        entry: entry.to_owned(),
        frames: vec![1],
        width: Some(16),
        height: Some(16),
        samples: Some(4),
        provider: "mock".into(),
        preset: "cpu".into(),
        extensions: ExtRunSpec {
            required: vec![extension_requirement()],
            sources,
            bake_actors: false,
        },
        ..Default::default()
    }
}

fn write_blood_script(dir: &Path, name: &str, len: usize) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(name);
    let mut body = format!("// {name} remote entry\n").into_bytes();
    assert!(body.len() <= len, "script header exceeds target length");
    body.resize(len, b' ');
    if let Some(last) = body.last_mut() {
        *last = b'\n';
    }
    std::fs::write(&path, body)?;
    Ok(path)
}

fn write_bundle(path: &Path, spec: &RemoteRunSpec, files: &[(String, PathBuf)]) -> Result<PathBuf> {
    let len = write_input_bundle(path, spec, files)?;
    ensure!(
        std::fs::metadata(path)?.len() == len,
        "write_input_bundle returned {len}, file size differs"
    );
    Ok(path.to_path_buf())
}

async fn drive_remote_run(mut handle: RemoteRunHandle) -> Result<RemoteRunResult> {
    let result = timeout(WAIT, async {
        loop {
            match handle.next().await {
                Some(RemoteRunEvent::Progress { .. }) => continue,
                Some(RemoteRunEvent::Done(result)) => return Ok::<_, anyhow::Error>(result),
                Some(RemoteRunEvent::Failed(msg)) => bail!("remote run failed: {msg}"),
                None => bail!("remote run ended without result"),
            }
        }
    })
    .await
    .map_err(|_| anyhow::anyhow!("timed out waiting for remote run"))??;
    Ok(result)
}

fn ok_pin(result: RemoteRunResult) -> Result<RemoteScenePin> {
    match result {
        RemoteRunResult::Ok(ok) => Ok(ok.pin),
        RemoteRunResult::Err(err) => bail!("remote run failed: {err:?}"),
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

fn validate_ext_dir(
    state: &ExtPodState,
    dirs: &[PathBuf],
    frame: i32,
) -> std::result::Result<usize, String> {
    let Some(dir) = dirs.first() else {
        return Err("renderer received no offer extension dirs".into());
    };
    if !dir.join(".ready").is_file() {
        return Err(format!(
            "extension cache dir missing .ready: {}",
            dir.display()
        ));
    }
    if !dir.join("extension.toml").is_file() {
        return Err(format!(
            "extension dir missing extension.toml: {}",
            dir.display()
        ));
    }
    let marker = std::fs::read(dir.join("assets/marker.bin"))
        .map_err(|e| format!("reading assets/marker.bin: {e}"))?;
    if marker != b"BAKU_EXT_ASSET_OK" {
        return Err("missing or corrupt assets/marker.bin".into());
    }
    let expected_weights = *state.expected_weights.lock().unwrap();
    if let Some((expected_len, expected_sha)) = expected_weights {
        let weights = std::fs::read(dir.join("assets/weights.bin"))
            .map_err(|e| format!("reading assets/weights.bin: {e}"))?;
        if weights.len() != expected_len {
            return Err(format!(
                "assets/weights.bin length {} != expected {expected_len}",
                weights.len()
            ));
        }
        let actual = sha256(&weights);
        if actual != expected_sha {
            return Err(format!(
                "assets/weights.bin sha256 {} != expected {}",
                hex::encode(actual),
                hex::encode(expected_sha)
            ));
        }
    }
    let reg = NativeExtRegistry::new();
    // SAFETY: loading the pure-Blood test_ext fixture compiled by this test.
    let info = unsafe { reg.load_path(dir.as_path()) }
        .map_err(|e| format!("NativeExtRegistry load_path failed: {e}"))?;
    let ext_id = &info.ext_id;
    if ext_id != "baku.test_ext" {
        return Err(format!("unexpected extension id {ext_id}"));
    }
    let slot = reg
        .default_state("baku.test_ext.box.v1")
        .map_err(|e| format!("default_state failed: {e}"))?;
    let out = reg
        .eval("baku.test_ext.eval", &slot, frame as f32, &[])
        .map_err(|e| format!("eval failed: {e}"))?;
    let decoded = decode_eval_v2(&out).map_err(|e| format!("decode_eval_v2 failed: {e}"))?;
    let verts: usize = decoded.meshes.iter().map(|m| m.positions.len()).sum();
    if verts != 8 {
        return Err(format!("expected 8 box verts, got {verts}"));
    }
    Ok(verts)
}

struct ExtPodState {
    name: String,
    delay: Duration,
    calls: AtomicUsize,
    run_remote_calls: AtomicUsize,
    eval_verts: AtomicUsize,
    rendered_frames: Mutex<Vec<i32>>,
    offer_ext_dirs: Mutex<Vec<PathBuf>>,
    seen_offer_ext_dirs: Mutex<Vec<Vec<PathBuf>>>,
    run_remote_ext_dirs: Mutex<Vec<Vec<PathBuf>>>,
    validated_dirs: Mutex<BTreeSet<PathBuf>>,
    expected_weights: Mutex<Option<(usize, [u8; 32])>>,
    expected_files: Mutex<BTreeMap<String, (usize, [u8; 32])>>,
    require_ext: AtomicBool,
    errors: Mutex<Vec<String>>,
}

impl ExtPodState {
    fn new(name: &str, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_owned(),
            delay,
            calls: AtomicUsize::new(0),
            run_remote_calls: AtomicUsize::new(0),
            eval_verts: AtomicUsize::new(0),
            rendered_frames: Mutex::new(Vec::new()),
            offer_ext_dirs: Mutex::new(Vec::new()),
            seen_offer_ext_dirs: Mutex::new(Vec::new()),
            run_remote_ext_dirs: Mutex::new(Vec::new()),
            validated_dirs: Mutex::new(BTreeSet::new()),
            expected_weights: Mutex::new(None),
            expected_files: Mutex::new(BTreeMap::new()),
            require_ext: AtomicBool::new(true),
            errors: Mutex::new(Vec::new()),
        })
    }

    fn expect_weights(&self, weights: &[u8]) {
        *self.expected_weights.lock().unwrap() = Some((weights.len(), sha256(weights)));
    }

    fn expect_bundle_file(&self, rel: &str, bytes: &[u8]) {
        self.expected_files
            .lock()
            .unwrap()
            .insert(rel.to_owned(), (bytes.len(), sha256(bytes)));
    }

    fn error(&self, msg: String) {
        self.errors.lock().unwrap().push(msg);
    }

    fn take_errors(&self) -> Vec<String> {
        std::mem::take(&mut *self.errors.lock().unwrap())
    }
}

#[derive(Clone)]
struct TestRenderer {
    state: Arc<ExtPodState>,
}

impl Renderer for TestRenderer {
    fn set_offer_extensions(&self, dirs: Vec<PathBuf>) {
        if !dirs.is_empty() {
            self.state
                .seen_offer_ext_dirs
                .lock()
                .unwrap()
                .push(dirs.clone());
        }
        *self.state.offer_ext_dirs.lock().unwrap() = dirs;
    }

    fn busy(&self) -> bool {
        false
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        _recipe: Recipe,
        unit: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        self.state.calls.fetch_add(1, SeqCst);
        std::fs::metadata(&*scene).map_err(|_| Reason::Failed)?;
        if self.state.require_ext.load(SeqCst) {
            let dirs = self.state.offer_ext_dirs.lock().unwrap().clone();
            if dirs.is_empty() {
                self.state
                    .error("renderer received no offer ext_dirs".into());
                return Err(Reason::Failed);
            }
            let already = self.state.validated_dirs.lock().unwrap().contains(&dirs[0]);
            if !already {
                match validate_ext_dir(&self.state, &dirs, unit.frame) {
                    Ok(verts) => {
                        self.state.eval_verts.store(verts, SeqCst);
                        self.state
                            .validated_dirs
                            .lock()
                            .unwrap()
                            .insert(dirs[0].clone());
                    }
                    Err(e) => {
                        self.state
                            .error(format!("render ext validation failed: {e}"));
                        return Err(Reason::Failed);
                    }
                }
            }
        }
        tokio::select! {
            _ = stop.cancelled() => Err(Reason::Cancelled),
            _ = sleep(self.state.delay) => {
                self.state.rendered_frames.lock().unwrap().push(unit.frame);
                Ok(make_png(unit.frame, unit.ordinal))
            }
        }
    }

    async fn run_remote(
        &self,
        bundle_path: PathBuf,
        ext_dirs: Vec<PathBuf>,
        _progress: mpsc::UnboundedSender<(u8, u64)>,
        stop: CancellationToken,
    ) -> Result<RemoteRunChildOutput, ba_protocol::farm::remote_run::RemoteRunErr> {
        self.state.run_remote_calls.fetch_add(1, SeqCst);
        let fail = |msg: String| ba_protocol::farm::remote_run::RemoteRunErr {
            error_code: "TEST_REMOTE_FAILED".to_owned(),
            message: msg,
            hint: String::new(),
            stdout: String::new(),
        };
        if stop.is_cancelled() {
            return Err(fail("cancelled".into()));
        }
        let unpack_dir = tempfile::tempdir().map_err(|e| fail(format!("tempdir: {e}")))?;
        let spec = unpack_input_bundle(&bundle_path, unpack_dir.path())
            .map_err(|e| fail(format!("unpacking BRRB0001 bundle: {e}")))?;
        let expected = self.state.expected_files.lock().unwrap().clone();
        for (rel, (len, hash)) in &expected {
            let data = std::fs::read(unpack_dir.path().join(rel))
                .map_err(|e| fail(format!("reading unpacked bundle file {rel}: {e}")))?;
            let actual = sha256(&data);
            if data.len() != *len || actual != *hash {
                return Err(fail(format!(
                    "unpacked bundle file {rel} mismatch: got {} bytes sha256 {}, expected {len} bytes sha256 {}",
                    data.len(),
                    hex::encode(actual),
                    hex::encode(hash)
                )));
            }
        }
        if !ext_dirs.is_empty() {
            self.state
                .run_remote_ext_dirs
                .lock()
                .unwrap()
                .push(ext_dirs.clone());
        }
        if self.state.require_ext.load(SeqCst) {
            if ext_dirs.is_empty() {
                return Err(fail("run_remote received no extension dirs".into()));
            }
            let frame = spec.frames.first().copied().unwrap_or(1);
            match validate_ext_dir(&self.state, &ext_dirs, frame) {
                Ok(verts) => {
                    self.state.eval_verts.store(verts, SeqCst);
                }
                Err(e) => {
                    self.state
                        .error(format!("run_remote ext validation failed: {e}"));
                    return Err(fail(format!("run_remote ext validation failed: {e}")));
                }
            }
        }
        let mut scene = vec![0u8; 128 * 1024];
        for (i, b) in scene.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xff) as u8;
        }
        scene[..7].copy_from_slice(b"BLENDER");
        let parent = bundle_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let sealed = parent.join(format!(
            "sealed-{}-{}.blend",
            self.state.name,
            SCENE_COUNTER.fetch_add(1, SeqCst)
        ));
        std::fs::write(&sealed, &scene).map_err(|e| fail(format!("writing sealed scene: {e}")))?;
        let packed_frames = if spec.frames.is_empty() {
            vec![1]
        } else {
            spec.frames.clone()
        };
        let meta = RemoteSceneMeta {
            width: spec.width.unwrap_or(16),
            height: spec.height.unwrap_or(16),
            percentage: 100,
            samples: spec.samples.unwrap_or(4),
            device: Device::Cpu,
            frame_start: packed_frames.first().copied().unwrap_or(1),
            frame_end: packed_frames.last().copied().unwrap_or(1),
            fps: 24.0,
            engine: "CYCLES".to_owned(),
            file_format: "PNG".to_owned(),
            color_mode: "RGBA".to_owned(),
            color_depth: "8".to_owned(),
            film_transparent: false,
            packed_frames,
            has_sim_bundle: false,
            sim_bytes: 0,
            blend_bytes: 0,
            raw_scene_len: scene.len() as u64,
            raw_scene_sha256: sha256(&scene),
            has_ext_envelope: false,
            required_extensions: spec.extensions.required.clone(),
            warnings: Vec::new(),
        };
        let entry = &spec.entry;
        Ok(RemoteRunChildOutput {
            sealed_scene_path: sealed,
            meta,
            stdout: format!("ran {entry}"),
            artifact_hash: hex::encode(sha256(&scene)),
            cache_hit: false,
            compile_ms: 0,
            exec_ms: 0,
            pack_ms: 0,
            qa_summary: "ok".to_owned(),
        })
    }
}

struct LanPod {
    worker: Arc<Worker<TestRenderer>>,
    state: Arc<ExtPodState>,
    task: JoinHandle<Result<()>>,
    router: ba_farm::iroh::protocol::Router,
}

impl LanPod {
    async fn stop(self) -> Result<()> {
        self.task.abort();
        let _ = self.task.await;
        let _ = self.worker.shutdown().await;
        let _ = self.router.shutdown().await;
        Ok(())
    }
}

struct Rig {
    home: Home,
    server: Server,
    dir: tempfile::TempDir,
}

impl Rig {
    async fn new(opts: ResolveOptions) -> Result<Self> {
        let dir = tempfile::tempdir()?;
        std::fs::create_dir_all(dir.path().join("jobs"))?;
        let trust = Trust::open(&dir.path().join("home.trust"), Role::Home)?;
        let home =
            Home::new(trust, dir.path().join("jobs"), vec![CPU])?.with_ext_resolve_options(opts);
        let server = home.listen(LAN).await?;
        Ok(Self { home, server, dir })
    }

    async fn spawn_pod(
        &self,
        name: &str,
        state: Arc<ExtPodState>,
        locality: Locality,
    ) -> Result<LanPod> {
        let trust = Trust::open(&self.dir.path().join(format!("{name}.trust")), Role::Worker)?;
        let worker = Worker::bind(
            trust,
            LAN,
            self.dir.path().join(format!("{name}-cas")),
            CPU,
            TestRenderer {
                state: state.clone(),
            },
        )
        .await?
        .with_ext_caps(worker_caps())
        .with_allow_loopback_ext_fetch(true)
        .with_locality(locality);
        let worker = Arc::new(worker);
        let router = worker.seed_router().spawn();
        let ticket = self
            .home
            .host(worker.id(), GENERATION, self.server.address()?)?
            .context("hosting LAN worker ticket")?;
        let session = worker.connect(Some(&ticket.encode())).await?;
        let w = worker.clone();
        let task = tokio::spawn(async move { w.serve(session).await });
        Ok(LanPod {
            worker,
            state,
            task,
            router,
        })
    }

    async fn wait_ready(&self, pods: usize) -> Result<()> {
        wait(|| {
            let roster = self.home.roster(GENERATION);
            roster.workers.len() == pods && roster.workers.iter().all(|w| w.state == "idle")
        })
        .await
    }
}

fn offline_opts(fetch_cache: PathBuf, allow_network: bool) -> ResolveOptions {
    ResolveOptions {
        extra_search_dirs: Vec::new(),
        use_default_search_dirs: false,
        extra_sources: Vec::new(),
        config_path: None,
        fetch_cache,
        allow_network,
    }
}

fn route_body(bytes: Vec<u8>) -> HttpRoute {
    HttpRoute::Body(bytes)
}

fn assert_pod_rendered_ext(pod: &LanPod) -> Result<()> {
    let errors = pod.state.take_errors();
    ensure!(
        errors.is_empty(),
        "pod {} errors: {errors:?}",
        pod.state.name
    );
    ensure!(
        pod.state.calls.load(SeqCst) > 0,
        "pod {} never rendered",
        pod.state.name
    );
    ensure!(
        pod.state.eval_verts.load(SeqCst) == 8,
        "pod {} did not execute real Blood extension",
        pod.state.name
    );
    ensure!(
        !pod.state.rendered_frames.lock().unwrap().is_empty(),
        "pod {} contributed zero frames",
        pod.state.name
    );
    ensure!(
        !pod.state.seen_offer_ext_dirs.lock().unwrap().is_empty(),
        "pod {} received no offer extension dirs",
        pod.state.name
    );
    Ok(())
}

fn assert_pod_remote_ext(pod: &LanPod) -> Result<()> {
    let errors = pod.state.take_errors();
    ensure!(
        errors.is_empty(),
        "pod {} errors: {errors:?}",
        pod.state.name
    );
    ensure!(
        pod.state.run_remote_calls.load(SeqCst) == 1,
        "pod {} run_remote_calls != 1",
        pod.state.name
    );
    ensure!(
        pod.state.eval_verts.load(SeqCst) == 8,
        "pod {} did not execute real Blood extension",
        pod.state.name
    );
    ensure!(
        !pod.state.run_remote_ext_dirs.lock().unwrap().is_empty(),
        "pod {} received no remote extension dirs",
        pod.state.name
    );
    Ok(())
}

fn locality_for(spec: &str) -> Result<Locality> {
    if spec == "lan" {
        Ok(Locality::lan())
    } else {
        Locality::parse(spec)
    }
}

struct PreparedShot {
    label: &'static str,
    locality: &'static str,
    session: &'static str,
    entry: String,
    script: Vec<u8>,
    spec: RemoteRunSpec,
    bundle: PathBuf,
}

fn prepare_shots(root: &Path, tree_path: &Path, ext_source: &str) -> Result<Vec<PreparedShot>> {
    let defs: [(&str, &str, &str, usize); 5] = [
        ("a-0", "cloud:runpod:us-east", "shot_a0", 120),
        ("a-1", "cloud:runpod:us-east", "shot_a1", 240),
        ("b-0", "cloud:voyager:eu-west", "shot_b0", 360),
        ("b-1", "cloud:voyager:eu-west", "shot_b1", 480),
        ("lan-0", "lan", "shot_lan0", 600),
    ];
    let mut shots = Vec::new();
    for (label, locality, session, len) in defs {
        let entry = format!("{session}.blood");
        let script_path = write_blood_script(&root.join(format!("{session}_src")), &entry, len)?;
        let script = std::fs::read(&script_path)?;
        let spec = remote_run_spec(session, &entry, Some(ext_source));
        let bundle = write_bundle(
            &root.join(format!("{session}.brrb")),
            &spec,
            &[
                (entry.clone(), script_path),
                (
                    "assets/forest_mid/tree.bin".to_owned(),
                    tree_path.to_path_buf(),
                ),
            ],
        )?;
        shots.push(PreparedShot {
            label,
            locality,
            session,
            entry,
            script,
            spec,
            bundle,
        });
    }
    Ok(shots)
}

fn shot_state(name: &str, shot: &PreparedShot, weights: &[u8], tree: &[u8]) -> Arc<ExtPodState> {
    let state = ExtPodState::new(name, Duration::ZERO);
    state.expect_weights(weights);
    state.expect_bundle_file(&shot.entry, &shot.script);
    state.expect_bundle_file("assets/forest_mid/tree.bin", tree);
    state
}

fn edge_bytes(
    edges: &BTreeMap<(ba_farm::Hash, ba_farm::Hash), u64>,
    src: &LanPod,
    dst: &LanPod,
) -> u64 {
    edges
        .get(&(*src.worker.id().as_bytes(), *dst.worker.id().as_bytes()))
        .copied()
        .unwrap_or(0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_cluster_remote_run_input_and_ext_single_wan_upload_and_dc_to_dc() -> Result<()> {
    let _telemetry = TELEMETRY_LOCK.lock().await;
    let root = tempfile::tempdir()?;
    const SIX_MIB: usize = 6 * 1024 * 1024;
    let shared_min = 12 * 1024 * 1024u64;
    let weights = fill_incompressible(SIX_MIB, 0xAAAA_BBBB_CCCC_DDDD);
    let tree = fill_incompressible(SIX_MIB, 0x1234_5678_9ABC_DEF0);
    let ext_dir = root.path().join("local_ext");
    write_pure_blood_source_ext(&ext_dir, &weights)?;
    compile_local_blood_ext(&ext_dir)?;
    let tree_dir = root.path().join("project_assets/assets/forest_mid");
    std::fs::create_dir_all(&tree_dir)?;
    let tree_path = tree_dir.join("tree.bin");
    std::fs::write(&tree_path, &tree)?;
    let ext_source = ext_dir.display().to_string();
    let shots = prepare_shots(root.path(), &tree_path, &ext_source)?;

    // Part A: sequential runs across all 5 nodes in 3 clusters.
    let rig = Rig::new(offline_opts(root.path().join("seq-fetch"), false)).await?;
    let a0 = rig
        .spawn_pod(
            "a-0",
            shot_state("a-0", &shots[0], &weights, &tree),
            locality_for(shots[0].locality)?,
        )
        .await?;
    let a1 = rig
        .spawn_pod(
            "a-1",
            shot_state("a-1", &shots[1], &weights, &tree),
            locality_for(shots[1].locality)?,
        )
        .await?;
    let b0 = rig
        .spawn_pod(
            "b-0",
            shot_state("b-0", &shots[2], &weights, &tree),
            locality_for(shots[2].locality)?,
        )
        .await?;
    let b1 = rig
        .spawn_pod(
            "b-1",
            shot_state("b-1", &shots[3], &weights, &tree),
            locality_for(shots[3].locality)?,
        )
        .await?;
    let lan0 = rig
        .spawn_pod(
            "lan-0",
            shot_state("lan-0", &shots[4], &weights, &tree),
            locality_for(shots[4].locality)?,
        )
        .await?;
    rig.wait_ready(5).await?;

    let pods = [&a0, &a1, &b0, &b1, &lan0];
    let mut shot_a0_cloud_bytes = 0u64;
    for (shot, pod) in shots.iter().zip(pods.iter()) {
        let pod_id = pod.worker.id().to_string();
        let handle = rig.home.start_lan_remote_run(
            shot.session,
            GENERATION,
            Some(&pod_id),
            &shot.spec,
            &shot.bundle,
        )?;
        let _pin = ok_pin(drive_remote_run(handle).await?)?;
        assert_pod_remote_ext(pod)?;
        if shot.label == "a-0" {
            shot_a0_cloud_bytes = rig.home.bake_accounting().home_cloud_bytes_sent;
        }
    }

    let acct = rig.home.bake_accounting();
    let edges = rig.home.p2p_edges();
    let edge = |src: &LanPod, dst: &LanPod| edge_bytes(&edges, src, dst);
    ensure!(
        acct.home_cloud_bytes_sent <= shot_a0_cloud_bytes + 64 * 1024,
        "Home WAN egress must upload unique chunks once across 4 cloud pods in 2 providers: {acct:?} shot_a0_cloud={shot_a0_cloud_bytes}"
    );
    ensure!(
        edge(&a0, &a1) >= shared_min,
        "Pod A1 must pull intra-cluster from Pod A0: a0->a1={} {acct:?}",
        edge(&a0, &a1)
    );
    ensure!(
        edge(&a0, &b0) + edge(&a1, &b0) >= shared_min,
        "Cluster B gateway B0 must pull DC-to-DC from Cluster A: a0->b0={} a1->b0={} {acct:?}",
        edge(&a0, &b0),
        edge(&a1, &b0)
    );
    ensure!(
        edge(&b0, &b1) >= shared_min,
        "Pod B1 must pull intra-cluster from Pod B0: b0->b1={} {acct:?}",
        edge(&b0, &b1)
    );
    ensure!(
        edge(&a0, &b1) + edge(&a1, &b1) == 0,
        "Pod B1 must not cross DC-to-DC: a0->b1={} a1->b1={} {acct:?}",
        edge(&a0, &b1),
        edge(&a1, &b1)
    );
    ensure!(
        acct.cross_dc_p2p_bytes >= shared_min && acct.cross_dc_p2p_bytes < shared_min + 1024 * 1024,
        "expected exactly one DC-to-DC transfer: {acct:?} shared_min={shared_min}"
    );
    ensure!(
        acct.intra_cluster_p2p_bytes >= 2 * shared_min,
        "expected intra-cluster fanout in both clusters: {acct:?} shared_min={shared_min}"
    );
    ensure!(
        acct.home_lan_bytes_sent >= shared_min,
        "LAN peer must pull over LAN from Home: {acct:?} shared_min={shared_min}"
    );
    for cloud in [&a0, &a1, &b0, &b1] {
        ensure!(
            edge(cloud, &lan0) == 0 && edge(&lan0, cloud) == 0,
            "zero LAN <-> cloud peer traffic expected: cloud->lan={} lan->cloud={} {acct:?}",
            edge(cloud, &lan0),
            edge(&lan0, cloud)
        );
    }
    eprintln!(
        "RECEIPT multi_cluster_remote_run_seq: home_cloud={} home_lan={} intra_p2p={} cross_dc_p2p={} a0_to_a1={} a_to_b0={} b0_to_b1={}",
        acct.home_cloud_bytes_sent,
        acct.home_lan_bytes_sent,
        acct.intra_cluster_p2p_bytes,
        acct.cross_dc_p2p_bytes,
        edge(&a0, &a1),
        edge(&a0, &b0) + edge(&a1, &b0),
        edge(&b0, &b1)
    );

    for pod in [a0, a1, b0, b1, lan0] {
        pod.stop().await?;
    }
    rig.server.shutdown().await?;

    // Part B: parallel runs on a fresh Home and 5 fresh workers.
    let rig_par = Rig::new(offline_opts(root.path().join("par-fetch"), false)).await?;
    let par_a0 = rig_par
        .spawn_pod(
            "a-0",
            shot_state("a-0", &shots[0], &weights, &tree),
            locality_for(shots[0].locality)?,
        )
        .await?;
    let par_a1 = rig_par
        .spawn_pod(
            "a-1",
            shot_state("a-1", &shots[1], &weights, &tree),
            locality_for(shots[1].locality)?,
        )
        .await?;
    let par_b0 = rig_par
        .spawn_pod(
            "b-0",
            shot_state("b-0", &shots[2], &weights, &tree),
            locality_for(shots[2].locality)?,
        )
        .await?;
    let par_b1 = rig_par
        .spawn_pod(
            "b-1",
            shot_state("b-1", &shots[3], &weights, &tree),
            locality_for(shots[3].locality)?,
        )
        .await?;
    let par_lan0 = rig_par
        .spawn_pod(
            "lan-0",
            shot_state("lan-0", &shots[4], &weights, &tree),
            locality_for(shots[4].locality)?,
        )
        .await?;
    rig_par.wait_ready(5).await?;

    let par_pods = [&par_a0, &par_a1, &par_b0, &par_b1, &par_lan0];
    let mut handles = Vec::new();
    for (shot, pod) in shots.iter().zip(par_pods.iter()) {
        let pod_id = pod.worker.id().to_string();
        handles.push(rig_par.home.start_lan_remote_run(
            shot.session,
            GENERATION,
            Some(&pod_id),
            &shot.spec,
            &shot.bundle,
        )?);
    }
    let [h0, h1, h2, h3, h4]: [RemoteRunHandle; 5] = handles
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected five remote run handles"))?;
    let (r0, r1, r2, r3, r4) = tokio::join!(
        drive_remote_run(h0),
        drive_remote_run(h1),
        drive_remote_run(h2),
        drive_remote_run(h3),
        drive_remote_run(h4)
    );
    for result in [r0, r1, r2, r3, r4] {
        let _pin = ok_pin(result?)?;
    }
    for pod in par_pods {
        assert_pod_remote_ext(pod)?;
    }

    let acct_par = rig_par.home.bake_accounting();
    let edges_par = rig_par.home.p2p_edges();
    let edge_par = |src: &LanPod, dst: &LanPod| edge_bytes(&edges_par, src, dst);
    let bound = (shared_min * 11) / 10 + 512 * 1024;
    ensure!(
        acct_par.home_cloud_bytes_sent < bound,
        "parallel: Home WAN egress must upload shared chunks once across 4 cloud pods: {acct_par:?} bound={bound}"
    );
    ensure!(
        acct_par.cross_dc_p2p_bytes >= shared_min && acct_par.cross_dc_p2p_bytes < bound,
        "parallel: expected one DC-to-DC transfer: {acct_par:?} bound={bound}"
    );
    ensure!(
        acct_par.intra_cluster_p2p_bytes >= 2 * shared_min,
        "parallel: both clusters must fan out intra-cluster: {acct_par:?} shared_min={shared_min}"
    );
    ensure!(
        acct_par.home_lan_bytes_sent >= shared_min,
        "parallel: LAN peer must pull over LAN from Home: {acct_par:?} shared_min={shared_min}"
    );
    for cloud in [&par_a0, &par_a1, &par_b0, &par_b1] {
        ensure!(
            edge_par(cloud, &par_lan0) == 0 && edge_par(&par_lan0, cloud) == 0,
            "parallel: zero LAN <-> cloud peer traffic expected: cloud->lan={} lan->cloud={} {acct_par:?}",
            edge_par(cloud, &par_lan0),
            edge_par(&par_lan0, cloud)
        );
    }
    eprintln!(
        "RECEIPT multi_cluster_remote_run_par: home_cloud={} home_lan={} intra_p2p={} cross_dc_p2p={}",
        acct_par.home_cloud_bytes_sent,
        acct_par.home_lan_bytes_sent,
        acct_par.intra_cluster_p2p_bytes,
        acct_par.cross_dc_p2p_bytes
    );

    for pod in [par_a0, par_a1, par_b0, par_b1, par_lan0] {
        pod.stop().await?;
    }
    rig_par.server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_cluster_scene_render_and_url_ext_hierarchical_fanout() -> Result<()> {
    let _telemetry = TELEMETRY_LOCK.lock().await;
    let root = tempfile::tempdir()?;
    let scene_len_target = 8 * 1024 * 1024usize;
    let mut scene = fill_incompressible(scene_len_target, 0x0F0F_1E1E_2D2D_3C3C);
    scene[..7].copy_from_slice(b"BLENDER");
    let scene_len = scene.len() as u64;
    let weights = fill_incompressible(2 * 1024 * 1024, 0x5555_6666_7777_8888);
    let weights_len = weights.len() as u64;

    let source_dir = root.path().join("pure_ext");
    write_pure_blood_source_ext(&source_dir, &weights)?;
    let archive_path = root.path().join("ext.tar.zst");
    let archive = archive_dir_zst(&source_dir, &archive_path)?;
    let archive_sha = hex::encode(sha256(&archive));
    let mut routes = BTreeMap::new();
    routes.insert("/ext.tar.zst".into(), route_body(archive));
    let http = TestHttpServer::start(routes)?;
    let base_url = http.url("/ext.tar.zst");
    let source_url = format!("{base_url}#sha256={archive_sha}");

    let mut opts = offline_opts(root.path().join("home-fetch"), true);
    opts.extra_sources.push(ExtSource {
        id: "baku.test_ext".into(),
        source: source_url,
        target: None,
    });
    let rig = Rig::new(opts).await?;

    let pod_state = |name: &str| {
        let state = ExtPodState::new(name, Duration::from_millis(120));
        state.expect_weights(&weights);
        state
    };
    let a0 = rig
        .spawn_pod(
            "a-0",
            pod_state("a-0"),
            Locality::parse("cloud:runpod:us-east")?,
        )
        .await?;
    let a1 = rig
        .spawn_pod(
            "a-1",
            pod_state("a-1"),
            Locality::parse("cloud:runpod:us-east")?,
        )
        .await?;
    let b0 = rig
        .spawn_pod(
            "b-0",
            pod_state("b-0"),
            Locality::parse("cloud:voyager:eu-west")?,
        )
        .await?;
    let b1 = rig
        .spawn_pod(
            "b-1",
            pod_state("b-1"),
            Locality::parse("cloud:voyager:eu-west")?,
        )
        .await?;
    let lan0 = rig
        .spawn_pod("lan-0", pod_state("lan-0"), Locality::lan())
        .await?;
    rig.wait_ready(5).await?;

    let (a_gw, a_sib) = if a0.worker.id() < a1.worker.id() {
        (&a0, &a1)
    } else {
        (&a1, &a0)
    };
    let (b_gw, b_sib) = if b0.worker.id() < b1.worker.id() {
        (&b0, &b1)
    } else {
        (&b1, &b0)
    };

    let (home_http_before, _) = ext_http_fetch_counts();
    let compile_before = blood_compile_count();
    let frames: Vec<i32> = (1..=30).collect();
    let mut run = rig
        .home
        .start(render_spec(frames.clone()), GENERATION, scene)?
        .context("render run started")?;
    let mut done = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match run.next().await? {
                Event::Render { attempt, unit } => {
                    // Keep Home slow after ordinal 0 so all 5 pods finish
                    // extension compile/stage and scene stage, then render.
                    let delay = if unit.ordinal == 0 { 20 } else { 1000 };
                    sleep(Duration::from_millis(delay)).await;
                    run.rendered(attempt, unit, make_png(unit.frame, unit.ordinal), 10)
                        .await?;
                }
                Event::Verified { unit, png, .. } => {
                    ba_farm::png::validate(&png, [16, 16])?;
                    done.insert(unit.frame);
                }
                Event::Complete => break,
            }
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    ensure!(
        done.len() == frames.len(),
        "rendered {}/{} frames",
        done.len(),
        frames.len()
    );

    let acct = rig.home.bake_accounting();
    let edges = rig.home.p2p_edges();
    let edge = |src: &LanPod, dst: &LanPod| edge_bytes(&edges, src, dst);
    let pod_names: BTreeMap<[u8; 32], &str> = [
        (lan0.worker.id(), "lan-0"),
        (a0.worker.id(), "a-0"),
        (a1.worker.id(), "a-1"),
        (b0.worker.id(), "b-0"),
        (b1.worker.id(), "b-1"),
    ]
    .into_iter()
    .map(|(id, name)| (*id.as_bytes(), name))
    .collect();
    let edges_fmt = edges
        .iter()
        .map(|((src, dst), bytes)| {
            let s = pod_names.get(src).copied().unwrap_or("unknown");
            let d = pod_names.get(dst).copied().unwrap_or("unknown");
            format!("{s}->{d}:{bytes}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    let counts_fmt = [
        ("lan-0", &lan0),
        ("a-0", &a0),
        ("a-1", &a1),
        ("b-0", &b0),
        ("b-1", &b1),
    ]
    .iter()
    .map(|(name, pod)| format!("{name}:{}", pod.state.rendered_frames.lock().unwrap().len()))
    .collect::<Vec<_>>()
    .join(", ");
    let diag = format!("acct={acct:?} edges={{{edges_fmt}}} frames={{{counts_fmt}}}");
    for pod in [&lan0, &a0, &a1, &b0, &b1] {
        if let Err(err) = assert_pod_rendered_ext(pod) {
            bail!("{err} ({diag})");
        }
    }

    let (home_http_after, _) = ext_http_fetch_counts();
    let home_http_delta = home_http_after - home_http_before;
    let compile_delta = blood_compile_count() - compile_before;
    ensure!(
        home_http_delta == 0,
        "Home must make zero extension HTTP fetches: {home_http_delta} ({diag})"
    );
    ensure!(
        http.gets() == 1,
        "expected exactly one worker HTTP GET, got {} ({diag})",
        http.gets()
    );
    ensure!(
        compile_delta == 1,
        "expected exactly one Blood compile, got {compile_delta} ({diag})"
    );
    ensure!(
        acct.home_ext_bytes_sent == 0,
        "Home must send zero extension bytes ({diag})"
    );
    ensure!(
        acct.home_cloud_bytes_sent <= scene_len,
        "Home WAN egress must upload the 8 MiB scene at most once: home_cloud={} scene_len={scene_len} ({diag})",
        acct.home_cloud_bytes_sent
    );
    ensure!(
        acct.home_lan_bytes_sent == scene_len,
        "LAN peer must pull exactly one scene over LAN: home_lan={} scene_len={scene_len} ({diag})",
        acct.home_lan_bytes_sent
    );
    ensure!(
        edge(a_gw, a_sib) >= scene_len,
        "intra-cluster A fanout missing: a_gw->a_sib={} scene_len={scene_len} ({diag})",
        edge(a_gw, a_sib)
    );
    ensure!(
        edge(a_gw, b_gw) >= scene_len,
        "DC-to-DC gateway transfer missing: a_gw->b_gw={} scene_len={scene_len} ({diag})",
        edge(a_gw, b_gw)
    );
    ensure!(
        edge(b_gw, b_sib) >= scene_len,
        "intra-cluster B fanout missing: b_gw->b_sib={} scene_len={scene_len} ({diag})",
        edge(b_gw, b_sib)
    );
    ensure!(
        acct.cross_dc_p2p_bytes >= scene_len + weights_len,
        "scene and URL ext must cross DC-to-DC: cross_dc_p2p={} expected>={} ({diag})",
        acct.cross_dc_p2p_bytes,
        scene_len + weights_len
    );
    ensure!(
        acct.intra_cluster_p2p_bytes >= 2 * (scene_len + weights_len),
        "both clusters must fan out scene and URL ext intra-cluster: intra_p2p={} expected>={} ({diag})",
        acct.intra_cluster_p2p_bytes,
        2 * (scene_len + weights_len)
    );
    eprintln!(
        "RECEIPT multi_cluster_scene_render: http_fetch_count={} blood_compile_count={} home_ext_bytes_sent={} home_cloud={} home_lan={} intra_p2p={} cross_dc_p2p={} a_gw_to_a_sib={} a_gw_to_b_gw={} b_gw_to_b_sib={}",
        http.gets(),
        compile_delta,
        acct.home_ext_bytes_sent,
        acct.home_cloud_bytes_sent,
        acct.home_lan_bytes_sent,
        acct.intra_cluster_p2p_bytes,
        acct.cross_dc_p2p_bytes,
        edge(a_gw, a_sib),
        edge(a_gw, b_gw),
        edge(b_gw, b_sib)
    );

    for pod in [a0, a1, b0, b1, lan0] {
        pod.stop().await?;
    }
    rig.server.shutdown().await?;
    Ok(())
}
