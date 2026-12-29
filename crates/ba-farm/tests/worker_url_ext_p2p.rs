//! End-to-end worker URL extension fetch, single Blood compile, P2P fanout,
//! single-upload shared-asset distribution, and fail-closed integrity / SSRF /
//! archive traversal security tests.

use anyhow::{Context, Result, bail, ensure};
use ba_ext::native_v2::{NativeExtRegistry, decode_eval_v2, target_lib_filenames};
use ba_farm::{
    CancellationToken, Device, Id, Product, Recipe, Unit,
    broker::{BakeAccounting, Cohort, Event, Home, RemoteRunEvent, RemoteRunHandle},
    endpoint::Network,
    ext::{
        ExtCaps, ExtRequirement, ExtRunSpec, ExtSource, RemoteExtCandidate, RemoteExtSpec,
        ResolveOptions, blood_compile_count, ext_http_fetch_counts, fetch_and_build_remote_ext,
        find_cached_ext_dir, host_target_triple, pack_source_dir, resolve_plan_for_targets,
        validate_ext_fetch_url,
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
const WAIT: Duration = Duration::from_secs(60);
static TELEMETRY_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static SCENE_COUNTER: AtomicUsize = AtomicUsize::new(0);

enum HttpRoute {
    Body(Vec<u8>),
    Redirect(String),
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
                            Some(HttpRoute::Redirect(location)) => {
                                let reply = format!(
                                    "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                );
                                let _ = stream.write_all(reply.as_bytes());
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

fn zstd_compress_bytes(dir: &Path, name: &str, bytes: &[u8]) -> Result<Vec<u8>> {
    let path = dir.join(name);
    std::fs::write(&path, bytes)?;
    let compressed = zstd_bytes(&path)?;
    let _ = std::fs::remove_file(&path);
    Ok(compressed)
}

fn gzip_bytes(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes)?;
    Ok(encoder.finish()?)
}

fn write_octal(field: &mut [u8], value: u64) {
    let width = field.len() - 1;
    let text = format!("{value:0width$o}");
    assert!(text.len() <= width, "octal field overflow");
    field[..width].copy_from_slice(text.as_bytes());
    field[width] = 0;
}

fn raw_tar_header(name: &str, mode: u32, size: u64, typeflag: u8, linkname: &str) -> [u8; 512] {
    let mut header = [0u8; 512];
    let name_bytes = name.as_bytes();
    assert!(name_bytes.len() < 100, "tar entry name too long: {name}");
    header[..name_bytes.len()].copy_from_slice(name_bytes);
    write_octal(&mut header[100..108], u64::from(mode));
    write_octal(&mut header[108..116], 0);
    write_octal(&mut header[116..124], 0);
    write_octal(&mut header[124..136], size);
    write_octal(&mut header[136..148], 0);
    header[148..156].fill(b' ');
    header[156] = typeflag;
    let link_bytes = linkname.as_bytes();
    assert!(link_bytes.len() < 100, "tar linkname too long: {linkname}");
    header[157..157 + link_bytes.len()].copy_from_slice(link_bytes);
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
    let encoded = format!("{checksum:06o}\0 ");
    header[148..156].copy_from_slice(encoded.as_bytes());
    header
}

struct RawTarEntry<'a> {
    name: &'a str,
    mode: u32,
    typeflag: u8,
    linkname: &'a str,
    data: &'a [u8],
}

fn raw_tar(entries: &[RawTarEntry<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    for entry in entries {
        let header = raw_tar_header(
            entry.name,
            entry.mode,
            entry.data.len() as u64,
            entry.typeflag,
            entry.linkname,
        );
        out.extend_from_slice(&header);
        out.extend_from_slice(entry.data);
        let padding = (512 - (entry.data.len() % 512)) % 512;
        out.resize(out.len() + padding, 0);
    }
    out.extend_from_slice(&[0u8; 1024]);
    out
}

fn put_str(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u32).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn raw_bundle(id: &str, version: &str, target: &str, entries: &[(&str, u32, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"BAEXTB01");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.push(1u8);
    put_str(&mut out, id);
    put_str(&mut out, version);
    put_str(&mut out, target);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (rel, mode, data) in entries {
        put_str(&mut out, rel);
        out.extend_from_slice(&mode.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn find_files_named(root: &Path, name: &str, out: &mut Vec<PathBuf>) {
    if !root.exists() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            find_files_named(&path, name, out);
        } else if path.file_name().and_then(|n| n.to_str()) == Some(name) {
            out.push(path);
        }
    }
}

fn assert_no_ready(cache_root: &Path) {
    let mut hits = Vec::new();
    find_files_named(cache_root, ".ready", &mut hits);
    assert!(
        hits.is_empty(),
        "unexpected .ready extension cache directory under {}: {hits:?}",
        cache_root.display()
    );
}

fn assert_no_ext_cache(cache_root: &Path) {
    assert_no_ready(cache_root);
    for sub in ["ext", "ext-builds"] {
        let mut manifests = Vec::new();
        find_files_named(&cache_root.join(sub), "extension.toml", &mut manifests);
        assert!(
            manifests.is_empty(),
            "unexpected cached extension manifest under {}: {manifests:?}",
            cache_root.display()
        );
    }
}

fn assert_escape_absent(cache_root: &Path) {
    let mut hits = Vec::new();
    find_files_named(cache_root, "escape.txt", &mut hits);
    if let Some(parent) = cache_root.parent() {
        find_files_named(parent, "escape.txt", &mut hits);
    }
    assert!(
        hits.is_empty(),
        "path traversal wrote escape.txt outside archive root: {hits:?}"
    );
}

fn make_scene(tag: u8) -> Vec<u8> {
    let mut data = vec![tag; 40_000];
    data[..7].copy_from_slice(b"BLENDER");
    data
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
        job: Some("job-worker-url-ext".into()),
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

async fn drive_remote_run_error(mut handle: RemoteRunHandle) -> String {
    timeout(WAIT, async {
        loop {
            match handle.next().await {
                Some(RemoteRunEvent::Progress { .. }) => continue,
                Some(RemoteRunEvent::Done(RemoteRunResult::Err(err))) => {
                    return format!("{err:?}");
                }
                Some(RemoteRunEvent::Done(RemoteRunResult::Ok(_))) => {
                    panic!("expected remote run failure");
                }
                Some(RemoteRunEvent::Failed(msg)) => return msg,
                None => return "remote run ended without result".to_owned(),
            }
        }
    })
    .await
    .expect("timed out waiting for failing remote run")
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

    async fn spawn_pod(&self, name: &str, state: Arc<ExtPodState>) -> Result<LanPod> {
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
        .with_allow_loopback_ext_fetch(true);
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

fn fetch_spec(
    url: &str,
    expected_sha256: Option<[u8; 32]>,
    expected_blake3: Option<[u8; 32]>,
) -> RemoteExtSpec {
    RemoteExtSpec {
        id: "baku.test_ext".into(),
        target: host_target_triple(),
        candidates: vec![RemoteExtCandidate {
            url: url.to_owned(),
            is_git: false,
            target_hint: None,
            version: String::new(),
            commit: String::new(),
            expected_sha256,
            expected_blake3,
        }],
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

fn print_receipt(label: &str, acct: BakeAccounting, fields: &str) {
    eprintln!(
        "RECEIPT {label}: {fields} home_ext_bytes_sent={} pod_to_pod_bytes={}",
        acct.home_ext_bytes_sent, acct.pod_to_pod_bytes
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_direct_url_fetch_blood_compile_once_and_p2p_fanout_three_pods_render() -> Result<()>
{
    let _telemetry = TELEMETRY_LOCK.lock().await;
    let root = tempfile::tempdir()?;
    let weights = fill_incompressible(2 * 1024 * 1024, 0x1111_2222_3333_4444);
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
    let mut pods = Vec::new();
    for i in 0..3 {
        let state = ExtPodState::new(&format!("render-pod-{i}"), Duration::from_millis(120));
        state.expect_weights(&weights);
        pods.push(rig.spawn_pod(&format!("render-pod-{i}"), state).await?);
    }
    rig.wait_ready(3).await?;

    let (home_http_before, worker_http_before) = ext_http_fetch_counts();
    let compile_before = blood_compile_count();
    let frames: Vec<i32> = (1..=24).collect();
    let mut run = rig
        .home
        .start(render_spec(frames.clone()), GENERATION, make_scene(0x33))?
        .context("render run started")?;
    let mut done = BTreeSet::new();
    timeout(WAIT, async {
        loop {
            match run.next().await? {
                Event::Render { attempt, unit } => {
                    // Keep Home slow enough after ordinal 0 that Pod 0 completes
                    // the real Blood compile and all 3 pods lease frames.
                    let delay = if unit.ordinal == 0 { 20 } else { 800 };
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
    assert_eq!(done.len(), frames.len());

    for pod in &pods {
        if let Err(err) = assert_pod_rendered_ext(pod) {
            let counts: Vec<_> = pods
                .iter()
                .map(|p| (p.state.name.clone(), p.state.rendered_frames.lock().unwrap().len()))
                .collect();
            anyhow::bail!(
                "{err} (counts={counts:?} http_gets={} compiles={} acct={:?})",
                http.gets(),
                blood_compile_count() - compile_before,
                rig.home.bake_accounting()
            );
        }
    }
    let acct = rig.home.bake_accounting();
    let (home_http_after, worker_http_after) = ext_http_fetch_counts();
    let home_http_delta = home_http_after - home_http_before;
    let worker_http_delta = worker_http_after - worker_http_before;
    let compile_delta = blood_compile_count() - compile_before;
    ensure!(
        home_http_delta == 0,
        "Home must make zero extension HTTP fetches: {home_http_delta}"
    );
    ensure!(
        acct.home_ext_bytes_sent == 0,
        "Home must send zero extension bytes: {acct:?}"
    );
    ensure!(
        http.gets() == 1,
        "expected exactly one worker HTTP GET, got {}",
        http.gets()
    );
    ensure!(
        compile_delta == 1,
        "expected exactly one Blood compile, got {compile_delta}"
    );
    ensure!(
        acct.pod_to_pod_bytes >= 2 * weights_len,
        "both sibling pods must pull compiled BAEXTB01 P2P: {acct:?} weights={weights_len}"
    );
    print_receipt(
        "render_3pod",
        acct,
        &format!(
            "http_fetch_count={} home_http_fetches={} worker_http_fetches={} blood_compile_count={}",
            http.gets(),
            home_http_delta,
            worker_http_delta,
            compile_delta
        ),
    );

    for pod in pods {
        pod.stop().await?;
    }
    rig.server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_direct_url_fetch_remote_run_and_three_pod_p2p_render_and_second_shot() -> Result<()>
{
    let _telemetry = TELEMETRY_LOCK.lock().await;
    let root = tempfile::tempdir()?;
    let weights = fill_incompressible(2 * 1024 * 1024, 0x5555_6666_7777_8888);
    let weights_len = weights.len() as u64;
    let source_dir = root.path().join("pure_ext");
    write_pure_blood_source_ext(&source_dir, &weights)?;
    let archive_path = root.path().join("ext.tar.zst");
    let archive = archive_dir_zst(&source_dir, &archive_path)?;
    let archive_blake3 = hex::encode(*blake3::hash(&archive).as_bytes());
    let mut routes = BTreeMap::new();
    routes.insert("/ext.tar.zst".into(), route_body(archive));
    let http = TestHttpServer::start(routes)?;
    let base_url = http.url("/ext.tar.zst");
    let source_url = format!("{base_url}#blake3={archive_blake3}");

    let rig = Rig::new(offline_opts(root.path().join("home-fetch"), true)).await?;
    let mut pods = Vec::new();
    for i in 0..3 {
        let state = ExtPodState::new(&format!("run-pod-{i}"), Duration::ZERO);
        state.expect_weights(&weights);
        pods.push(rig.spawn_pod(&format!("run-pod-{i}"), state).await?);
    }
    rig.wait_ready(3).await?;

    let (home_http_before, worker_http_before) = ext_http_fetch_counts();
    let compile_before = blood_compile_count();

    let mut p2p_after_shot_a = 0u64;
    for (shot_idx, session) in ["s1", "s2", "s3"].iter().enumerate() {
        let script =
            write_blood_script(&root.path().join(session), "main.blood", 64 + shot_idx * 16)?;
        let spec = remote_run_spec(session, "main.blood", Some(&source_url));
        let bundle = write_bundle(
            &root.path().join(format!("{session}.brrb")),
            &spec,
            &[("main.blood".to_owned(), script)],
        )?;
        let pod_id = pods[shot_idx].worker.id().to_string();
        let handle =
            rig.home
                .start_lan_remote_run(session, GENERATION, Some(&pod_id), &spec, &bundle)?;
        let pin = ok_pin(drive_remote_run(handle).await?)?;
        ensure!(
            pin.meta.has_ext_envelope,
            "shot {session} pin must carry BAEXTE01 extension envelope"
        );
        for (idx, pod) in pods.iter().enumerate() {
            if idx == shot_idx {
                assert_pod_remote_ext(pod)?;
            } else if idx > shot_idx {
                ensure!(
                    pod.state.run_remote_calls.load(SeqCst) == 0,
                    "pod {idx} should not yet run shot {session}"
                );
            }
        }
        let acct = rig.home.bake_accounting();
        let (home_http_after, worker_http_after) = ext_http_fetch_counts();
        let home_http_delta = home_http_after - home_http_before;
        let worker_http_delta = worker_http_after - worker_http_before;
        let compile_delta = blood_compile_count() - compile_before;
        ensure!(
            home_http_delta == 0,
            "Home HTTP fetch delta: {home_http_delta}"
        );
        ensure!(acct.home_ext_bytes_sent == 0, "Home ext bytes: {acct:?}");
        ensure!(
            http.gets() == 1,
            "shot {session}: expected exactly one HTTP GET, got {}",
            http.gets()
        );
        ensure!(
            compile_delta == 1,
            "shot {session}: expected exactly one Blood compile, got {compile_delta}"
        );
        if shot_idx == 0 {
            p2p_after_shot_a = acct.pod_to_pod_bytes;
        } else {
            let p2p_delta = acct.pod_to_pod_bytes - p2p_after_shot_a;
            ensure!(
                p2p_delta >= weights_len,
                "shot {session}: Pod {shot_idx} must pull compiled BAEXTB01 P2P (delta={p2p_delta} weights={weights_len})"
            );
            p2p_after_shot_a = acct.pod_to_pod_bytes;
        }
        if shot_idx == 2 {
            ensure!(
                acct.pod_to_pod_bytes >= 2 * weights_len,
                "total P2P bytes {} < 2 * weights {}",
                acct.pod_to_pod_bytes,
                2 * weights_len
            );
            print_receipt(
                "remote_run_3pod",
                acct,
                &format!(
                    "http_fetch_count={} home_http_fetches={} worker_http_fetches={} blood_compile_count={}",
                    http.gets(),
                    home_http_delta,
                    worker_http_delta,
                    compile_delta
                ),
            );
        }
    }

    for pod in pods {
        pod.stop().await?;
    }
    rig.server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_upload_local_ext_and_shared_assets_p2p_across_sequential_and_parallel_runs()
-> Result<()> {
    let _telemetry = TELEMETRY_LOCK.lock().await;
    let root = tempfile::tempdir()?;
    const SIX_MIB: usize = 6 * 1024 * 1024;
    let weights = fill_incompressible(SIX_MIB, 0xAAAA_BBBB_CCCC_DDDD);
    let tree = fill_incompressible(SIX_MIB, 0x1234_5678_9ABC_DEF0);
    let ext_dir = root.path().join("local_ext");
    write_pure_blood_source_ext(&ext_dir, &weights)?;
    compile_local_blood_ext(&ext_dir)?;
    let tree_dir = root.path().join("project_assets/assets/forest_mid");
    std::fs::create_dir_all(&tree_dir)?;
    let tree_path = tree_dir.join("tree.bin");
    std::fs::write(&tree_path, &tree)?;

    let a_script = write_blood_script(&root.path().join("shot_a_src"), "a_shot.blood", 120)?;
    let b_script = write_blood_script(&root.path().join("shot_b_src"), "b_shot.blood", 1500)?;
    let ext_source = ext_dir.display().to_string();

    let spec_a = remote_run_spec("shot_a", "a_shot.blood", Some(&ext_source));
    let bundle_a = write_bundle(
        &root.path().join("shot_a.brrb"),
        &spec_a,
        &[
            ("a_shot.blood".to_owned(), a_script),
            ("assets/forest_mid/tree.bin".to_owned(), tree_path.clone()),
        ],
    )?;
    let spec_b = remote_run_spec("shot_b", "b_shot.blood", Some(&ext_source));
    let bundle_b = write_bundle(
        &root.path().join("shot_b.brrb"),
        &spec_b,
        &[
            ("b_shot.blood".to_owned(), b_script),
            ("assets/forest_mid/tree.bin".to_owned(), tree_path),
        ],
    )?;
    let script_a_bytes = std::fs::read(root.path().join("shot_a_src/a_shot.blood"))?;
    let script_b_bytes = std::fs::read(root.path().join("shot_b_src/b_shot.blood"))?;

    let compile_before_runs = blood_compile_count();
    let (home_http_before, _) = ext_http_fetch_counts();
    let rig = Rig::new(offline_opts(root.path().join("seq-fetch"), false)).await?;
    let state0 = ExtPodState::new("seq-pod-0", Duration::ZERO);
    state0.expect_weights(&weights);
    state0.expect_bundle_file("a_shot.blood", &script_a_bytes);
    state0.expect_bundle_file("assets/forest_mid/tree.bin", &tree);
    let pod0 = rig.spawn_pod("seq-pod-0", state0).await?;
    let state1 = ExtPodState::new("seq-pod-1", Duration::ZERO);
    state1.expect_weights(&weights);
    state1.expect_bundle_file("b_shot.blood", &script_b_bytes);
    state1.expect_bundle_file("assets/forest_mid/tree.bin", &tree);
    let pod1 = rig.spawn_pod("seq-pod-1", state1).await?;
    rig.wait_ready(2).await?;

    let pod0_id = pod0.worker.id().to_string();
    let handle_a =
        rig.home
            .start_lan_remote_run("shot_a", GENERATION, Some(&pod0_id), &spec_a, &bundle_a)?;
    let _pin_a = ok_pin(drive_remote_run(handle_a).await?)?;
    assert_pod_remote_ext(&pod0)?;
    ensure!(
        pod1.state.run_remote_calls.load(SeqCst) == 0,
        "sequential shot A did not target Pod 1"
    );
    let acct_a = rig.home.bake_accounting();
    ensure!(
        acct_a.remote_run_input_bytes_sent >= 12 * 1024 * 1024,
        "shot A must upload shared tree + extension once: {acct_a:?}"
    );
    ensure!(
        acct_a.home_ext_bytes_sent >= SIX_MIB as u64,
        "shot A must upload the 6 MiB extension once: {acct_a:?}"
    );

    let pod1_id = pod1.worker.id().to_string();
    let handle_b =
        rig.home
            .start_lan_remote_run("shot_b", GENERATION, Some(&pod1_id), &spec_b, &bundle_b)?;
    let _pin_b = ok_pin(drive_remote_run(handle_b).await?)?;
    assert_pod_remote_ext(&pod1)?;
    let acct_b = rig.home.bake_accounting();
    let shot2_home_input = acct_b.remote_run_input_bytes_sent - acct_a.remote_run_input_bytes_sent;
    let shot2_home_ext = acct_b.home_ext_bytes_sent - acct_a.home_ext_bytes_sent;
    let shot2_p2p = acct_b.pod_to_pod_bytes - acct_a.pod_to_pod_bytes;
    ensure!(
        shot2_home_ext == 0,
        "shot B must not re-upload extension bytes: {shot2_home_ext}"
    );
    ensure!(
        shot2_home_input < acct_a.remote_run_input_bytes_sent / 10,
        "shot B Home input {shot2_home_input} must be < 10% of shot A {}",
        acct_a.remote_run_input_bytes_sent
    );
    ensure!(
        shot2_home_input < 64 * 1024,
        "shot B Home input {shot2_home_input} must be header + b_shot.blood + envelope only"
    );
    ensure!(
        shot2_p2p >= 12 * 1024 * 1024,
        "shot B Pod 1 must pull both 6 MiB tree and 6 MiB extension P2P: {shot2_p2p}"
    );
    ensure!(
        blood_compile_count() == compile_before_runs,
        "workers must reuse the prebuilt local extension without compiling"
    );
    let (home_http_after_seq, _) = ext_http_fetch_counts();
    ensure!(
        home_http_after_seq == home_http_before,
        "local extension path must make zero HTTP fetches"
    );
    eprintln!(
        "RECEIPT single_upload_seq: shot1_home_input={} shot2_home_input={} shot2_home_ext={} shot2_p2p={}",
        acct_a.remote_run_input_bytes_sent, shot2_home_input, shot2_home_ext, shot2_p2p
    );

    pod0.stop().await?;
    pod1.stop().await?;
    rig.server.shutdown().await?;

    // Parallel: fresh Home + 2 fresh pods, concurrent shots targeting Pod 0 and Pod 1.
    let rig_par = Rig::new(offline_opts(root.path().join("par-fetch"), false)).await?;
    let par_state0 = ExtPodState::new("par-pod-0", Duration::ZERO);
    par_state0.expect_weights(&weights);
    par_state0.expect_bundle_file("a_shot.blood", &script_a_bytes);
    par_state0.expect_bundle_file("assets/forest_mid/tree.bin", &tree);
    let par_pod0 = rig_par.spawn_pod("par-pod-0", par_state0).await?;
    let par_state1 = ExtPodState::new("par-pod-1", Duration::ZERO);
    par_state1.expect_weights(&weights);
    par_state1.expect_bundle_file("b_shot.blood", &script_b_bytes);
    par_state1.expect_bundle_file("assets/forest_mid/tree.bin", &tree);
    let par_pod1 = rig_par.spawn_pod("par-pod-1", par_state1).await?;
    rig_par.wait_ready(2).await?;

    let par0_id = par_pod0.worker.id().to_string();
    let par1_id = par_pod1.worker.id().to_string();
    let par_handle_a = rig_par.home.start_lan_remote_run(
        "shot_a",
        GENERATION,
        Some(&par0_id),
        &spec_a,
        &bundle_a,
    )?;
    let par_handle_b = rig_par.home.start_lan_remote_run(
        "shot_b",
        GENERATION,
        Some(&par1_id),
        &spec_b,
        &bundle_b,
    )?;
    let (par_res_a, par_res_b) = tokio::join!(
        drive_remote_run(par_handle_a),
        drive_remote_run(par_handle_b)
    );
    let _par_pin_a = ok_pin(par_res_a?)?;
    let _par_pin_b = ok_pin(par_res_b?)?;
    assert_pod_remote_ext(&par_pod0)?;
    assert_pod_remote_ext(&par_pod1)?;
    let acct_par = rig_par.home.bake_accounting();
    let twelve_mib = 12 * 1024 * 1024u64;
    ensure!(
        acct_par.remote_run_input_bytes_sent < (twelve_mib * 11) / 10 + 256 * 1024,
        "parallel shots must upload shared tree + extension ONCE: {acct_par:?}"
    );
    ensure!(
        acct_par.home_ext_bytes_sent >= SIX_MIB as u64
            && acct_par.home_ext_bytes_sent < 7 * 1024 * 1024,
        "parallel shots must upload extension ONCE (>=6 MiB and <7 MiB): {acct_par:?}"
    );
    ensure!(
        acct_par.pod_to_pod_bytes >= twelve_mib,
        "parallel pods must share tree + extension P2P: {acct_par:?}"
    );
    ensure!(
        blood_compile_count() == compile_before_runs,
        "parallel workers must reuse the prebuilt local extension without compiling"
    );
    eprintln!(
        "RECEIPT single_upload_par: total_home_input={} total_home_ext={} total_p2p={}",
        acct_par.remote_run_input_bytes_sent,
        acct_par.home_ext_bytes_sent,
        acct_par.pod_to_pod_bytes
    );

    par_pod0.stop().await?;
    par_pod1.stop().await?;
    rig_par.server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn security_integrity_ssrf_and_archive_traversal_fail_closed() -> Result<()> {
    let _telemetry = TELEMETRY_LOCK.lock().await;
    let root = tempfile::tempdir()?;
    let host_target = host_target_triple();
    let weights = fill_incompressible(256 * 1024, 0x9999_8888_7777_6666);
    let source_dir = root.path().join("pure_ext");
    write_pure_blood_source_ext(&source_dir, &weights)?;
    let archive_path = root.path().join("ext.tar.zst");
    let archive = archive_dir_zst(&source_dir, &archive_path)?;
    let source_bundle = pack_source_dir(&source_dir)?;

    let traversal_tar = raw_tar(&[RawTarEntry {
        name: "../escape.txt",
        mode: 0o644,
        typeflag: b'0',
        linkname: "",
        data: &b"ESCAPED"[..],
    }]);
    let traversal_zst = zstd_compress_bytes(root.path(), "traversal.tar", &traversal_tar)?;
    let traversal_gz = gzip_bytes(&traversal_tar)?;
    let abs_tar = raw_tar(&[RawTarEntry {
        name: "/tmp/abs_escape.txt",
        mode: 0o644,
        typeflag: b'0',
        linkname: "",
        data: &b"ABS"[..],
    }]);
    let abs_zst = zstd_compress_bytes(root.path(), "abs.tar", &abs_tar)?;
    let symlink_tar = raw_tar(&[RawTarEntry {
        name: "evil_link",
        mode: 0o777,
        typeflag: b'2',
        linkname: "/etc/passwd",
        data: &[],
    }]);
    let symlink_zst = zstd_compress_bytes(root.path(), "symlink.tar", &symlink_tar)?;
    let hardlink_tar = raw_tar(&[RawTarEntry {
        name: "evil_hardlink",
        mode: 0o644,
        typeflag: b'1',
        linkname: "/etc/passwd",
        data: &[],
    }]);
    let hardlink_zst = zstd_compress_bytes(root.path(), "hardlink.tar", &hardlink_tar)?;
    let bundle_toml = b"[extension]\nschema = \"baku.extension/2\"\nid = \"baku.test_ext\"\nversion = \"1.0.0\"\n\n[native]\nabi_version = 3\nlibrary = \"baku_test_ext\"\n";
    let bad_bundle = raw_bundle(
        "baku.test_ext",
        "1.0.0",
        &host_target,
        &[
            ("extension.toml", 0o644, &bundle_toml[..]),
            ("../escape.txt", 0o644, &b"ESCAPED"[..]),
        ],
    );

    let mut routes = BTreeMap::new();
    routes.insert("/ext.tar.zst".into(), route_body(archive));
    routes.insert(
        "/redirect".into(),
        HttpRoute::Redirect("http://169.254.169.254/latest/meta-data/".into()),
    );
    routes.insert("/traversal.tar.zst".into(), route_body(traversal_zst));
    routes.insert("/traversal.tar.gz".into(), route_body(traversal_gz));
    routes.insert("/abs.tar.zst".into(), route_body(abs_zst));
    routes.insert("/symlink.tar.zst".into(), route_body(symlink_zst));
    routes.insert("/hardlink.tar.zst".into(), route_body(hardlink_zst));
    routes.insert("/bundle.baext".into(), route_body(bad_bundle));
    let http = TestHttpServer::start(routes)?;

    let compile_before = blood_compile_count();
    let (home_http_before, _) = ext_http_fetch_counts();

    // Wrong SHA-256 pin.
    let wrong_sha = [0xAAu8; 32];
    let cache_sha = root.path().join("cache-wrong-sha");
    let spec_sha = fetch_spec(&http.url("/ext.tar.zst"), Some(wrong_sha), None);
    let err = match fetch_and_build_remote_ext(&spec_sha, &cache_sha, true) {
        Ok(_) => panic!("wrong sha256 pin must fail closed"),
        Err(err) => err,
    };
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("sha256") && msg.contains("mismatch"),
        "wrong sha256 error must mention mismatch/sha256: {msg}"
    );
    ensure_eq_zero(
        blood_compile_count() - compile_before,
        "wrong sha256 compile delta",
    )?;
    ensure!(
        find_cached_ext_dir(&cache_sha, "baku.test_ext", &source_bundle.blake3).is_none(),
        "wrong sha256 must not install a cached extension directory"
    );
    assert_no_ext_cache(&cache_sha);

    // Wrong BLAKE3 pin.
    let wrong_blake3 = [0xBBu8; 32];
    let cache_blake3 = root.path().join("cache-wrong-blake3");
    let spec_blake3 = fetch_spec(&http.url("/ext.tar.zst"), None, Some(wrong_blake3));
    let err = match fetch_and_build_remote_ext(&spec_blake3, &cache_blake3, true) {
        Ok(_) => panic!("wrong blake3 pin must fail closed"),
        Err(err) => err,
    };
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("blake3") && msg.contains("mismatch"),
        "wrong blake3 error must mention mismatch/blake3: {msg}"
    );
    ensure_eq_zero(
        blood_compile_count() - compile_before,
        "wrong blake3 compile delta",
    )?;
    ensure!(
        find_cached_ext_dir(&cache_blake3, "baku.test_ext", &source_bundle.blake3).is_none(),
        "wrong blake3 must not install a cached extension directory"
    );
    assert_no_ext_cache(&cache_blake3);

    // Non-HTTP(S) schemes rejected even when loopback is allowed.
    let bad_schemes = [
        "ftp://example.com/e.tar.zst",
        "gopher://example.com/e",
        "file:///etc/passwd",
        "data:application/octet-stream,abc",
        "ssh://git@example.com/e.git",
        "git://example.com/e.git",
    ];
    for url in bad_schemes {
        let err = validate_ext_fetch_url(url, true)
            .err()
            .unwrap_or_else(|| panic!("scheme URL must be rejected: {url}"));
        let msg = err.to_string();
        ensure!(
            msg.contains("scheme"),
            "scheme rejection for {url} should mention scheme: {msg}"
        );
    }

    // resolve_plan_for_targets also rejects unsupported schemes fail-closed.
    for url in [
        "ftp://example.com/e.tar.zst",
        "gopher://example.com/e",
        "data:application/octet-stream,abc",
        "ssh://git@example.com/e.git",
        "git://example.com/e.git",
    ] {
        let mut opts = offline_opts(root.path().join("fetch-scheme"), true);
        opts.extra_sources.push(ExtSource {
            id: "baku.test_ext".into(),
            source: url.to_owned(),
            target: None,
        });
        let err = resolve_plan_for_targets(&[extension_requirement()], &[worker_caps()], &opts)
            .expect_err("unsupported scheme must fail resolve_plan_for_targets");
        ensure!(
            err.missing.len() == 1 && err.missing[0].id == "baku.test_ext",
            "unexpected missing error for {url}: {err}"
        );
    }

    // Malformed sha256 integrity pin fails closed in resolve_plan_for_targets.
    let mut malformed_opts = offline_opts(root.path().join("fetch-malformed"), true);
    let malformed_url = http.url("/ext.tar.zst");
    malformed_opts.extra_sources.push(ExtSource {
        id: "baku.test_ext".into(),
        source: format!("{malformed_url}#sha256=deadbeef"),
        target: None,
    });
    let err = resolve_plan_for_targets(
        &[extension_requirement()],
        &[worker_caps()],
        &malformed_opts,
    )
    .expect_err("malformed sha256 pin must fail resolve_plan_for_targets");
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("sha256") || msg.contains("integrity"),
        "malformed sha256 error should mention sha256/integrity: {msg}"
    );

    // SSRF blocked when loopback is disallowed.
    let ssrf_blocked = [
        "http://127.0.0.1:8080/e.tar.zst",
        "http://[::1]:8080/e.tar.zst",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/e",
        "http://10.0.0.1/e",
        "http://172.16.0.1/e",
        "http://192.168.1.1/e",
        "http://100.64.0.1/e",
        "http://0.0.0.0/e",
        "http://[fe80::1]/e",
        "http://[fc00::1]/e",
        "http://metadata.google.internal/e",
        "http://user:pass@example.com/e",
    ];
    for url in ssrf_blocked {
        validate_ext_fetch_url(url, false)
            .err()
            .unwrap_or_else(|| panic!("SSRF URL must be rejected without loopback: {url}"));
    }
    let still_blocked_with_loopback = [
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/e",
        "http://192.168.1.1/e",
        "http://[::ffff:169.254.169.254]/e",
        "http://metadata.google.internal/e",
    ];
    for url in still_blocked_with_loopback {
        validate_ext_fetch_url(url, true)
            .err()
            .unwrap_or_else(|| panic!("SSRF URL must stay blocked even with loopback: {url}"));
    }

    // 302 redirect to link-local metadata must be blocked on the redirect hop.
    let redirect_cache = root.path().join("cache-redirect");
    let gets_before_redirect = http.gets();
    let redirect_spec = fetch_spec(&http.url("/redirect"), None, None);
    let err = match fetch_and_build_remote_ext(&redirect_spec, &redirect_cache, true) {
        Ok(_) => panic!("302 redirect to metadata must be blocked"),
        Err(err) => err,
    };
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("SSRF") || msg.contains("169.254.169.254"),
        "redirect SSRF error must mention SSRF/metadata: {msg}"
    );
    ensure!(
        http.gets() == gets_before_redirect + 1,
        "only the initial redirect request may reach the server"
    );
    ensure_eq_zero(
        blood_compile_count() - compile_before,
        "redirect compile delta",
    )?;
    assert_no_ext_cache(&redirect_cache);

    // Raw tar traversal, absolute path, symlink, hardlink, and raw bundle traversal.
    let abs_escape = Path::new("/tmp/abs_escape.txt");
    let abs_existed_before = abs_escape.exists();
    let traversal_cases = [
        ("traversal_zst", "/traversal.tar.zst"),
        ("traversal_gz", "/traversal.tar.gz"),
        ("absolute", "/abs.tar.zst"),
        ("symlink", "/symlink.tar.zst"),
        ("hardlink", "/hardlink.tar.zst"),
        ("raw_bundle", "/bundle.baext"),
    ];
    for (label, route) in traversal_cases {
        let cache = root.path().join(format!("cache-{label}"));
        let spec = fetch_spec(&http.url(route), None, None);
        let err = match fetch_and_build_remote_ext(&spec, &cache, true) {
            Ok(_) => panic!("{label} archive must be rejected fail-closed"),
            Err(err) => err,
        };
        let msg = format!("{err:#}");
        ensure!(
            msg.contains("path")
                || msg.contains("escape")
                || msg.contains("absolute")
                || msg.contains("entry")
                || msg.contains("forbidden")
                || msg.contains("symlink"),
            "unexpected {label} error: {msg}"
        );
        assert_eq_file_unchanged(abs_escape, abs_existed_before, label)?;
        ensure_eq_zero(blood_compile_count() - compile_before, label)?;
        assert_no_ext_cache(&cache);
        assert_escape_absent(&cache);
    }
    ensure!(
        abs_escape.exists() == abs_existed_before,
        "absolute tar entry must not create {}",
        abs_escape.display()
    );

    // Real Home + Worker RemoteRun with a wrong sha256 URL fragment fails closed.
    let wrong_run_sha = hex::encode([0xCCu8; 32]);
    let base_url = http.url("/ext.tar.zst");
    let wrong_run_url = format!("{base_url}#sha256={wrong_run_sha}");
    let rig = Rig::new(offline_opts(root.path().join("fetch-wrong-run"), true)).await?;
    let state = ExtPodState::new("badsha-pod", Duration::ZERO);
    state.expect_weights(&weights);
    let pod = rig.spawn_pod("badsha-pod", state).await?;
    rig.wait_ready(1).await?;
    let script = write_blood_script(&root.path().join("badsha_src"), "main.blood", 64)?;
    let spec = remote_run_spec("badsha", "main.blood", Some(&wrong_run_url));
    let bundle = write_bundle(
        &root.path().join("badsha.brrb"),
        &spec,
        &[("main.blood".to_owned(), script)],
    )?;
    let pod_id = pod.worker.id().to_string();
    let compile_before_run = blood_compile_count();
    let gets_before_run = http.gets();
    let error_text =
        match rig
            .home
            .start_lan_remote_run("badsha", GENERATION, Some(&pod_id), &spec, &bundle)
        {
            Ok(handle) => drive_remote_run_error(handle).await,
            Err(err) => format!("{err:#}"),
        };
    ensure!(
        error_text.contains("sha256")
            || error_text.contains("blake3")
            || error_text.contains("mismatch"),
        "wrong sha256 remote run error must mention mismatch/sha256: {error_text}"
    );
    ensure_eq_zero(
        blood_compile_count() - compile_before_run,
        "wrong sha256 remote run compile delta",
    )?;
    let (home_http_after_run, _) = ext_http_fetch_counts();
    ensure!(
        home_http_after_run == home_http_before,
        "Home must not fetch extension HTTP for remote worker fetch"
    );
    ensure!(
        http.gets() > gets_before_run,
        "worker should have attempted the URL fetch"
    );
    ensure!(
        pod.state.run_remote_calls.load(SeqCst) == 0,
        "renderer run_remote must not execute when extension fetch fails"
    );
    let pod_errors = pod.state.take_errors();
    ensure!(
        pod_errors.is_empty(),
        "unexpected renderer errors on failed fetch: {pod_errors:?}"
    );
    ensure!(
        find_cached_ext_dir(
            pod.worker.ext_cache_root(),
            "baku.test_ext",
            &source_bundle.blake3
        )
        .is_none(),
        "failed remote URL fetch must not install a cached extension directory"
    );
    assert_no_ext_cache(pod.worker.ext_cache_root());
    assert_escape_absent(&root.path().join("fetch-wrong-run"));

    pod.stop().await?;
    rig.server.shutdown().await?;
    Ok(())
}

fn ensure_eq_zero(value: u64, label: &str) -> Result<()> {
    ensure!(value == 0, "{label} must be zero, got {value}");
    Ok(())
}

fn assert_eq_file_unchanged(path: &Path, existed_before: bool, label: &str) -> Result<()> {
    ensure!(
        path.exists() == existed_before,
        "{label}: absolute path entry must not create {}",
        path.display()
    );
    Ok(())
}
