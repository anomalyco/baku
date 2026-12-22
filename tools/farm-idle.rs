//! Paired idle benchmark for the farm-by-default change: two bin directories
//! (`ba` + `ba-daemon`, each finding `../lib` through its embedded rpath) are
//! measured interleaved, A/B then B/A, with everything (runtime, config,
//! scratch, admission, HOME/state) under one private folder inside the repo's
//! `target/`. No GPU: BAKU_GPU=0, CUDA/HIP/ROCR hidden, Cycles renders on CPU.
//!
//! Metrics, per side, with explicit sample counts:
//!   * warm `ba --version` (exec + version print), ms
//!   * fresh `ba-daemon` from exec to the `READY <socket>` line, ms
//!   * first tiny Cycles CPU frame through the raw local protocol, ms
//!     (32x18, 1 sample, fresh daemon, real render, PNG checked)
//!   * VmRSS at READY and after the first frame, KiB (/proc/<pid>/status)
//!   * MCP `tools/list` bytes and SHA-256, asserted byte-identical
//!
//! Build and run from the repository root with two matched release directories:
//!   mkdir -p target/bench-idle
//!   nice -n 19 rustc --edition 2024 -O tools/farm-idle.rs -o target/bench-idle/farm-idle
//!   nice -n 19 target/bench-idle/farm-idle target/baseline/target/release \
//!       <candidate>/release --pairs 20 --cli-runs 30
//!
//! `--pairs N` is the number of daemon samples per side (CLI runs pair too).
//! `--farm true|false` writes the candidate's idle-path config bool into both
//! private configs; omit it to measure the build's default. `--keep` preserves
//! the private scratch tree. Default cleanup removes it on success; failures
//! keep it and print the path.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PROTOCOL_VERSION: u32 = 5;
const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("farm-idle: {error}");
            std::process::exit(1);
        }
    }
}

struct Options {
    a: PathBuf,
    b: PathBuf,
    pairs: usize,
    cli_runs: usize,
    warmup: usize,
    timeout: Duration,
    keep: bool,
    raw: bool,
    farm: Option<bool>,
}

fn usage() -> ! {
    eprintln!(
        "usage: farm-idle <bin-dir-a> <bin-dir-b> [--pairs N] [--cli-runs N] \
         [--warmup N] [--timeout SECS] [--farm true|false] [--keep] [--raw]\n\
         bin dirs hold ba and ba-daemon; their parent must hold lib (the binaries' ../lib rpath)."
    );
    std::process::exit(2)
}

fn parse_args() -> Options {
    let mut args = std::env::args().skip(1);
    let mut positional = Vec::new();
    let mut pairs = 20usize;
    let mut cli_runs = 30usize;
    let mut warmup = 3usize;
    let mut timeout = 180u64;
    let mut keep = false;
    let mut raw = false;
    let mut farm = None;
    while let Some(arg) = args.next() {
        let mut value = |name: &str| -> String {
            args.next().unwrap_or_else(|| {
                eprintln!("farm-idle: {name} needs a value");
                std::process::exit(2)
            })
        };
        match arg.as_str() {
            "--pairs" => pairs = value("--pairs").parse().unwrap_or_else(|_| usage()),
            "--cli-runs" => cli_runs = value("--cli-runs").parse().unwrap_or_else(|_| usage()),
            "--warmup" => warmup = value("--warmup").parse().unwrap_or_else(|_| usage()),
            "--timeout" => timeout = value("--timeout").parse().unwrap_or_else(|_| usage()),
            "--farm" => {
                farm = Some(match value("--farm").as_str() {
                    "true" | "1" | "on" => true,
                    "false" | "0" | "off" => false,
                    _ => usage(),
                })
            }
            "--keep" => keep = true,
            "--raw" => raw = true,
            "-h" | "--help" => usage(),
            other if other.starts_with('-') => {
                eprintln!("farm-idle: unknown flag {other}");
                usage()
            }
            other => positional.push(PathBuf::from(other)),
        }
    }
    if positional.len() != 2 || pairs == 0 || cli_runs == 0 {
        usage()
    }
    Options {
        a: positional.remove(0),
        b: positional.remove(0),
        pairs,
        cli_runs,
        warmup,
        timeout: Duration::from_secs(timeout.max(1)),
        keep,
        raw,
        farm,
    }
}

fn run() -> Result<i32, String> {
    let opts = parse_args();
    let repo = repo_root()?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let work = repo
        .join("target")
        .join("bench-idle")
        .join(format!("run-{}-{stamp}", std::process::id()));
    mkdir_private(&work)?;
    if work.to_string_lossy().len() > 96 {
        return Err(format!(
            "scratch path is too long for a Unix socket: {}",
            work.display()
        ));
    }
    println!("farm-idle: scratch {}", work.display());
    println!(
        "pairs={} cli-runs={} warmup={} timeout={}s gpu=off cycles=CPU",
        opts.pairs,
        opts.cli_runs,
        opts.warmup,
        opts.timeout.as_secs()
    );

    let result = bench(&opts, &work);
    match &result {
        Ok(code) if *code == 0 && !opts.keep => {
            let _ = fs::remove_dir_all(&work);
            println!("farm-idle: scratch removed (pass --keep to preserve)");
        }
        Ok(_) => {
            println!("farm-idle: scratch kept at {}", work.display());
        }
        Err(_) => {
            println!("farm-idle: scratch kept at {}", work.display());
        }
    }
    result
}

fn repo_root() -> Result<PathBuf, String> {
    let root = std::env::var_os("FARM_ROOT")
        .map(PathBuf::from)
        .unwrap_or(std::env::current_dir().map_err(|e| format!("cwd: {e}"))?);
    if !root.join("Cargo.toml").is_file() || !root.join("target").is_dir() {
        return Err(format!(
            "{} is not the repository root (run there after building the binaries)",
            root.display()
        ));
    }
    fs::canonicalize(&root).map_err(|e| format!("{}: {e}", root.display()))
}

fn mkdir_private(path: &Path) -> Result<(), String> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    Ok(())
}

struct Side {
    label: &'static str,
    bin_dir: PathBuf,
    ba: PathBuf,
    daemon: PathBuf,
    root: PathBuf,
    config: PathBuf,
    home: PathBuf,
    xdg_config: PathBuf,
    xdg_cache: PathBuf,
    xdg_state: PathBuf,
    xdg_runtime: PathBuf,
    state: PathBuf,
    admit: PathBuf,
    tmp: PathBuf,
    lib_dir: PathBuf,
}

impl Side {
    fn new(
        label: &'static str,
        bin_dir: &Path,
        work: &Path,
        farm: Option<bool>,
    ) -> Result<Self, String> {
        let bin_dir = fs::canonicalize(bin_dir)
            .map_err(|e| format!("{label} bin dir {}: {e}", bin_dir.display()))?;
        let ba = bin_dir.join("ba");
        let daemon = bin_dir.join("ba-daemon");
        for path in [&ba, &daemon] {
            let meta = fs::metadata(path)
                .map_err(|e| format!("{label}: missing {}: {e}", path.display()))?;
            if !meta.is_file() {
                return Err(format!("{label}: {} is not a file", path.display()));
            }
        }
        let lib_dir = bin_dir
            .parent()
            .ok_or_else(|| format!("{label}: {} has no parent", bin_dir.display()))?
            .join("lib");
        if !lib_dir.is_dir() {
            return Err(format!(
                "{label}: {} needs a sibling lib directory (the binaries' ../lib rpath): {} is missing",
                bin_dir.display(),
                lib_dir.display()
            ));
        }
        let root = work.join(if label == "A" { "a" } else { "b" });
        let home = root.join("home");
        let xdg_config = root.join("xdg-config");
        let xdg_cache = root.join("xdg-cache");
        let xdg_state = root.join("xdg-state");
        let xdg_runtime = root.join("xdg-runtime");
        let state = root.join("state");
        let admit = root.join("admit");
        let tmp = root.join("tmp");
        for dir in [
            &root,
            &home,
            &xdg_config,
            &xdg_cache,
            &xdg_state,
            &xdg_runtime,
            &state,
            &admit,
            &tmp,
        ] {
            mkdir_private(dir)?;
        }
        let config = root.join("config.json");
        let farm_line = farm
            .map(|value| format!(",\n  \"farm\": {value}"))
            .unwrap_or_default();
        write_private(
            &config,
            &format!(
                "{{\n  \"gpu\": false,\n  \"cycles_device\": \"CPU\",\n  \"idle_shutdown_secs\": 3600{farm_line}\n}}\n"
            ),
        )?;
        Ok(Self {
            label,
            bin_dir,
            ba,
            daemon,
            root,
            config,
            home,
            xdg_config,
            xdg_cache,
            xdg_state,
            xdg_runtime,
            state,
            admit,
            tmp,
            lib_dir,
        })
    }

    fn apply(&self, cmd: &mut Command) {
        cmd.env("HOME", &self.home)
            .env("XDG_CONFIG_HOME", &self.xdg_config)
            .env("XDG_CACHE_HOME", &self.xdg_cache)
            .env("XDG_STATE_HOME", &self.xdg_state)
            .env("XDG_RUNTIME_DIR", &self.xdg_runtime)
            .env("BAKU_CONFIG", &self.config)
            .env("BAKU_STATE_DIR", &self.state)
            .env("BAKU_RUNTIME_DIR", self.root.join("rt"))
            .env("BAKU_GPU_SLOT_PREFIX", self.admit.join("gpu-slot"))
            .env("BAKU_GPU", "0")
            .env("BAKU_CYCLES_DEVICE", "CPU")
            .env("BAKU_GPU_SLOTS", "1")
            .env("BAKU_GPU_MIN_FREE_MIB", "0")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "")
            .env("ROCR_VISIBLE_DEVICES", "")
            .env("TMPDIR", &self.tmp)
            .env("TMP", &self.tmp)
            .env("TEMP", &self.tmp)
            .env("NO_COLOR", "1")
            .env("RUST_BACKTRACE", "0")
            .env_remove("BAKU_SOCKET")
            .env_remove("BAKU_TOKEN")
            .env_remove("BAKU_SESSION")
            .env_remove("BA_INIT_GPU");
        if std::env::var_os("BA_CYCLES_WORKER").is_none() {
            let worker = self.lib_dir.join("cycles").join("ba-cycles-worker");
            if worker.is_file() {
                cmd.env("BA_CYCLES_WORKER", worker);
            }
        }
    }
}

fn write_private(path: &Path, text: &str) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    file.write_all(text.as_bytes())
        .map_err(|e| format!("write {}: {e}", path.display()))
}

// --------------------------------------------------------------------------- //
// Process and metric helpers
// --------------------------------------------------------------------------- //

fn spawn_daemon(
    side: &Side,
    tag: &str,
    timeout: Duration,
    keep: bool,
) -> Result<(Daemon, f64, u64), String> {
    let dir = side.root.join(format!("s-{tag}"));
    mkdir_private(&dir)?;
    let rt = dir.join("rt");
    let tmp = dir.join("tmp");
    mkdir_private(&rt)?;
    mkdir_private(&tmp)?;
    let socket = dir.join("s");
    if socket.as_os_str().len() > 100 {
        return Err(format!(
            "socket path too long for AF_UNIX: {}",
            socket.display()
        ));
    }
    let log =
        File::create(dir.join("daemon.log")).map_err(|e| format!("create daemon log: {e}"))?;
    let mut cmd = Command::new(&side.daemon);
    cmd.arg("--socket")
        .arg(&socket)
        .arg("--session")
        .arg(format!("bench-{}", side.label.to_ascii_lowercase()))
        .arg("--config")
        .arg(&side.config)
        .arg("--no-gpu")
        .arg("--idle-shutdown")
        .arg("3600")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log));
    side.apply(&mut cmd);
    cmd.env("BAKU_RUNTIME_DIR", &rt)
        .env("TMPDIR", &tmp)
        .env("TMP", &tmp)
        .env("TEMP", &tmp)
        .process_group(0);
    let started = Instant::now();
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("{}: spawn ba-daemon: {e}", side.label))?;
    let pid = child.id();
    let stdout = child.stdout.take().expect("piped stdout");
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let read = reader.read_line(&mut line);
        let _ = tx.send((read.map(|_| ()), line));
    });
    let line = match rx.recv_timeout(timeout) {
        Ok((Ok(()), line)) => line,
        Ok((Err(e), line)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "{}: reading READY failed after {:?}: {e}; partial {line:?}",
                side.label,
                started.elapsed()
            ));
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "{}: no READY within {:?} (log {})",
                side.label,
                timeout,
                dir.join("daemon.log").display()
            ));
        }
    };
    let ready_ms = started.elapsed().as_secs_f64() * 1000.0;
    if !line.starts_with("READY ") {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!(
            "{}: expected READY, got {line:?} (log {})",
            side.label,
            dir.join("daemon.log").display()
        ));
    }
    let rss = read_rss(pid).map_err(|e| {
        let _ = child.kill();
        let _ = child.wait();
        format!("{}: {e}", side.label)
    })?;
    let daemon = Daemon {
        child,
        pid,
        socket,
        dir,
        keep,
        stopped: false,
    };
    Ok((daemon, ready_ms, rss.0))
}

struct Daemon {
    child: Child,
    pid: u32,
    socket: PathBuf,
    dir: PathBuf,
    keep: bool,
    stopped: bool,
}

impl Daemon {
    fn connect(&self) -> Result<UnixStream, String> {
        let stream = UnixStream::connect(&self.socket)
            .map_err(|e| format!("connect {}: {e}", self.socket.display()))?;
        stream
            .set_write_timeout(Some(Duration::from_secs(30)))
            .map_err(|e| format!("socket write timeout: {e}"))?;
        Ok(stream)
    }

    fn stop(&mut self) {
        if self.stopped {
            return;
        }
        if let Ok(mut stream) = UnixStream::connect(&self.socket) {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
            let _ = send_request(&mut stream, "stop", "session.shutdown", "{}");
            let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
            let mut sink = Vec::new();
            let _ = read_frame_bytes(
                &mut stream,
                Instant::now() + Duration::from_secs(2),
                &mut sink,
            );
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(20)),
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        self.stopped = true;
    }

    fn preserve(&mut self) {
        self.keep = true;
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        self.stop();
        if !self.keep {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

fn read_rss(pid: u32) -> Result<(u64, u64), String> {
    let text = fs::read_to_string(format!("/proc/{pid}/status"))
        .map_err(|e| format!("/proc/{pid}/status: {e}"))?;
    let mut rss = None;
    let mut hwm = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = first_u64(rest);
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = first_u64(rest);
        }
    }
    match (rss, hwm) {
        (Some(rss), Some(hwm)) => Ok((rss, hwm)),
        _ => Err(format!("no VmRSS/VmHWM in /proc/{pid}/status")),
    }
}

fn first_u64(text: &str) -> Option<u64> {
    text.split_whitespace().next()?.parse().ok()
}

fn time_cli(side: &Side) -> Result<f64, String> {
    let mut cmd = Command::new(&side.ba);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    side.apply(&mut cmd);
    let started = Instant::now();
    let out = cmd
        .output()
        .map_err(|e| format!("{}: spawn ba --version: {e}", side.label))?;
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    if !out.status.success() {
        return Err(format!(
            "{}: ba --version exited {}: {}",
            side.label,
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    if !stdout.starts_with("ba ") {
        return Err(format!(
            "{}: unexpected ba --version output {:?}",
            side.label,
            stdout.trim()
        ));
    }
    Ok(elapsed)
}

// --------------------------------------------------------------------------- //
// Raw local protocol
// --------------------------------------------------------------------------- //

fn send_request(
    stream: &mut UnixStream,
    id: &str,
    cmd: &str,
    params_json: &str,
) -> Result<(), String> {
    let payload = format!(
        "{{\"id\":{},\"cmd\":{},\"params\":{},\"protocol\":{PROTOCOL_VERSION}}}",
        json_quote(id),
        json_quote(cmd),
        params_json
    );
    let bytes = payload.as_bytes();
    stream
        .write_all(&(bytes.len() as u32).to_be_bytes())
        .and_then(|_| stream.write_all(bytes))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write {cmd}: {e}"))
}

fn read_frame_bytes(
    stream: &mut UnixStream,
    deadline: Instant,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let mut prefix = [0u8; 4];
    read_exact_deadline(stream, &mut prefix, deadline)?;
    let len = u32::from_be_bytes(prefix) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(format!("invalid frame length {len}"));
    }
    out.clear();
    out.resize(len, 0);
    read_exact_deadline(stream, out, deadline)
}

fn read_exact_deadline(
    stream: &mut UnixStream,
    buf: &mut [u8],
    deadline: Instant,
) -> Result<(), String> {
    let mut offset = 0;
    while offset < buf.len() {
        let now = Instant::now();
        if now >= deadline {
            return Err(format!(
                "timed out with {} of {} frame bytes",
                offset,
                buf.len()
            ));
        }
        let wait = (deadline - now).min(Duration::from_millis(500));
        stream
            .set_read_timeout(Some(wait))
            .map_err(|e| format!("socket read timeout: {e}"))?;
        match stream.read(&mut buf[offset..]) {
            Ok(0) => return Err("daemon closed the connection".to_string()),
            Ok(n) => offset += n,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) => {}
            Err(e) => return Err(format!("read frame: {e}")),
        }
    }
    Ok(())
}

fn read_response(
    stream: &mut UnixStream,
    deadline: Instant,
    sink: &mut Vec<u8>,
) -> Result<String, String> {
    loop {
        read_frame_bytes(stream, deadline, sink)?;
        let text = String::from_utf8_lossy(sink).into_owned();
        if !text.contains("\"ok\"") {
            continue; // keepalive or progress
        }
        if text.contains("\"ok\":true") {
            return Ok(text);
        }
        return Err(format!("request failed: {text}"));
    }
}

fn json_quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

const SCENE_SCRIPT: &str = r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.device = 'CPU';
sc.cycles.samples = 1;
sc.cycles.use_denoising = false;
sc.render.resolution_x = 32;
sc.render.resolution_y = 18;
sc.render.resolution_percentage = 100;
sc.render.film_transparent = false;
sc.render.dither_intensity = 0;
sc.view_settings.view_transform = 'Standard';
sc.view_settings.look = 'None';
sc.frame_start = 1;
sc.frame_end = 1;
if (!sc.world) sc.world = D.worlds.new('World');
sc.world.use_nodes = true;
const bg = sc.world.node_tree.nodes.get('Background');
bg.inputs.get('Color').default_value = [0.02, 0.02, 0.03, 1];
bg.inputs.get('Strength').default_value = 1;
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [4.5, -4.5, 3.0];
cam.rotation_euler = Vector([0, 0, 0]).sub(cam.location).to_track_quat('-Z', 'Y').to_euler();
sc.camera = cam;
await bpy.ops.mesh.primitive_cube_add({size: 1.4});
const cube = C.active_object;
cube.name = 'Cube';
const mat = D.materials.new('M');
mat.use_nodes = true;
const bsdf = mat.node_tree.nodes.get('Principled BSDF');
bsdf.inputs.get('Base Color').default_value = [0.8, 0.2, 0.2, 1];
bsdf.inputs.get('Roughness').default_value = 0.4;
cube.data.materials.append(mat);
const light = D.objects.new('Key', D.lights.new('Key', 'POINT'));
sc.collection.objects.link(light);
light.data.energy = 800;
light.data.color = [1, 0.95, 0.85];
light.location = [3, -2, 4];
return true;
"#;

struct Sample {
    ready_ms: f64,
    frame_ms: f64,
    rss_ready_kib: u64,
    rss_after_kib: u64,
    peak_after_kib: u64,
}

fn run_sample(side: &Side, pair: usize, timeout: Duration, keep: bool) -> Result<Sample, String> {
    let tag = format!("p{pair:03}");
    let (mut daemon, ready_ms, rss_ready_kib) = spawn_daemon(side, &tag, timeout, keep)?;
    let outcome = (|| -> Result<Sample, String> {
        let mut stream = daemon.connect()?;
        let mut sink = Vec::new();

        let deadline = Instant::now() + timeout;
        send_request(
            &mut stream,
            "1",
            "session.reset",
            "{\"width\":32,\"height\":18,\"samples\":1,\"fps\":24}",
        )?;
        read_response(&mut stream, deadline, &mut sink)?;

        let params = format!("{{\"code\":{}}}", json_quote(SCENE_SCRIPT));
        let deadline = Instant::now() + timeout;
        send_request(&mut stream, "2", "script.run", &params)?;
        read_response(&mut stream, deadline, &mut sink)?;

        let png = daemon.dir.join("first.png");
        let params = format!(
            "{{\"frame\":1,\"path\":{},\"engine\":\"CYCLES\",\"device\":\"CPU\",\"samples\":1,\"width\":32,\"height\":18,\"file_format\":\"PNG\",\"film_transparent\":false}}",
            json_quote(&png.to_string_lossy())
        );
        let deadline = Instant::now() + timeout;
        let started = Instant::now();
        send_request(&mut stream, "3", "render.frame", &params)?;
        let response = read_response(&mut stream, deadline, &mut sink)?;
        let frame_ms = started.elapsed().as_secs_f64() * 1000.0;

        if !response.contains("\"engine\":\"CYCLES\"") {
            return Err(format!("render did not report CYCLES: {response}"));
        }
        if !response.contains("\"device\":\"CPU\"") {
            return Err(format!("render did not report CPU: {response}"));
        }
        let bytes = fs::read(&png).map_err(|e| format!("first frame {}: {e}", png.display()))?;
        if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
            return Err(format!(
                "first frame {} is not a PNG ({} bytes)",
                png.display(),
                bytes.len()
            ));
        }
        let (rss_after_kib, peak_after_kib) = read_rss(daemon.pid)?;
        Ok(Sample {
            ready_ms,
            frame_ms,
            rss_ready_kib,
            rss_after_kib,
            peak_after_kib,
        })
    })();
    if outcome.is_err() {
        daemon.preserve();
    }
    daemon.stop();
    outcome
}

// --------------------------------------------------------------------------- //
// MCP tools/list
// --------------------------------------------------------------------------- //

struct McpDigest {
    len: usize,
    bytes: Vec<u8>,
    sha256: [u8; 32],
}

struct LinePump {
    rx: mpsc::Receiver<Result<String, String>>,
}

impl LinePump {
    fn spawn(stdout: std::process::ChildStdout) -> Self {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(Ok(line)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e.to_string()));
                        break;
                    }
                }
            }
        });
        Self { rx }
    }

    fn matching(
        &self,
        deadline: Instant,
        marker: &str,
        seen: &mut Vec<String>,
    ) -> Result<String, String> {
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(format!(
                    "no line containing {marker:?} before timeout; saw {} line(s): {}",
                    seen.len(),
                    seen.join(" | ")
                ));
            }
            match self.rx.recv_timeout(deadline - now) {
                Ok(Ok(line)) => {
                    let line = line.trim_end_matches(['\r', '\n']).to_string();
                    if line.is_empty() {
                        continue;
                    }
                    seen.push(line.clone());
                    if line.contains(marker) {
                        return Ok(line);
                    }
                }
                Ok(Err(e)) => return Err(format!("reading ba mcp stdout: {e}")),
                Err(_) => return Err(format!("no line containing {marker:?} before timeout")),
            }
        }
    }
}

fn measure_mcp(side: &Side, timeout: Duration, keep: bool) -> Result<McpDigest, String> {
    let (mut daemon, _, _) = spawn_daemon(side, "mcp", timeout, keep)?;
    let outcome = (|| -> Result<McpDigest, String> {
        let log =
            File::create(daemon.dir.join("mcp.log")).map_err(|e| format!("create mcp log: {e}"))?;
        let mut cmd = Command::new(&side.ba);
        cmd.args(["mcp", "--session", "bench-mcp"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(log));
        side.apply(&mut cmd);
        cmd.env("BAKU_SOCKET", &daemon.socket)
            .env("BAKU_MCP_AUTOSTART", "0")
            .process_group(0);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("{}: spawn ba mcp: {e}", side.label))?;
        let stdout = child.stdout.take().expect("piped stdout");
        let pump = LinePump::spawn(stdout);
        let mut stdin = child.stdin.take().expect("piped stdin");
        let deadline = Instant::now() + timeout;
        let init = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-11-25\",\"capabilities\":{},\"clientInfo\":{\"name\":\"farm-idle\",\"version\":\"1\"}}}\n";
        stdin
            .write_all(init.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("{}: write MCP initialize: {e}", side.label))?;
        let mut seen = Vec::new();
        pump.matching(deadline, "\"protocolVersion\"", &mut seen)?;
        let tools = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n";
        stdin
            .write_all(tools.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("{}: write MCP tools/list: {e}", side.label))?;
        let line = pump.matching(deadline, "\"tools\":", &mut seen)?;
        drop(stdin);
        let stop = Instant::now() + Duration::from_secs(5);
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < stop => thread::sleep(Duration::from_millis(20)),
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
            }
        }
        let bytes = line.into_bytes();
        let sha256 = sha256(&bytes);
        Ok(McpDigest {
            len: bytes.len(),
            bytes,
            sha256,
        })
    })();
    if outcome.is_err() {
        daemon.preserve();
    }
    daemon.stop();
    outcome
}

// --------------------------------------------------------------------------- //
// Stats and report
// --------------------------------------------------------------------------- //

struct Stats {
    n: usize,
    min: f64,
    p50: f64,
    p95: f64,
    max: f64,
}

fn stats(values: &[f64]) -> Stats {
    assert!(!values.is_empty());
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = sorted.len();
    let p50 = if n % 2 == 0 {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    };
    let rank = ((0.95 * n as f64).ceil() as usize).clamp(1, n);
    Stats {
        n,
        min: sorted[0],
        p50,
        p95: sorted[rank - 1],
        max: sorted[n - 1],
    }
}

fn paired_median(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let diffs: Vec<f64> = a.iter().zip(b).map(|(x, y)| y - x).collect();
    Some(stats(&diffs).p50)
}

fn delta_pct(a: f64, b: f64) -> Option<f64> {
    if a.abs() < f64::EPSILON {
        None
    } else {
        Some((b - a) / a * 100.0)
    }
}

fn fmt_num(value: f64, digits: usize) -> String {
    format!("{value:.prec$}", prec = digits)
}

fn print_metric(name: &str, digits: usize, a: &[f64], b: &[f64]) {
    let sa = stats(a);
    let sb = stats(b);
    println!();
    println!("{name}");
    println!(
        "  A n={:<3} min={} p50={} p95={} max={}",
        sa.n,
        fmt_num(sa.min, digits),
        fmt_num(sa.p50, digits),
        fmt_num(sa.p95, digits),
        fmt_num(sa.max, digits)
    );
    println!(
        "  B n={:<3} min={} p50={} p95={} max={}",
        sb.n,
        fmt_num(sb.min, digits),
        fmt_num(sb.p50, digits),
        fmt_num(sb.p95, digits),
        fmt_num(sb.max, digits)
    );
    let dp50 = delta_pct(sa.p50, sb.p50);
    let dp95 = delta_pct(sa.p95, sb.p95);
    let paired = paired_median(a, b);
    println!(
        "  Δ(B−A) p50={} p95={} paired-median={}",
        dp50.map(|d| format!("{d:+.2}%"))
            .unwrap_or_else(|| "n/a".into()),
        dp95.map(|d| format!("{d:+.2}%"))
            .unwrap_or_else(|| "n/a".into()),
        paired
            .map(|d| format!("{:+.prec$}", d, prec = digits))
            .unwrap_or_else(|| "n/a".into())
    );
}

fn print_raw(label: &str, values: &[f64], digits: usize) {
    let text: Vec<String> = values.iter().map(|v| fmt_num(*v, digits)).collect();
    println!("  {label} raw: {}", text.join(" "));
}

fn bench(opts: &Options, work: &Path) -> Result<i32, String> {
    let a = Side::new("A", &opts.a, work, opts.farm)?;
    let b = Side::new("B", &opts.b, work, opts.farm)?;
    println!("A: {} (ba/ba-daemon, ../lib)", a.bin_dir.display());
    println!("B: {} (ba/ba-daemon, ../lib)", b.bin_dir.display());
    if a.bin_dir == b.bin_dir {
        println!("note: A and B are the same directory (self-comparison smoke test)");
    }

    // Warm both binaries before any measured CLI run.
    for _ in 0..opts.warmup {
        time_cli(&a)?;
        time_cli(&b)?;
    }

    let mut cli_a = Vec::with_capacity(opts.cli_runs);
    let mut cli_b = Vec::with_capacity(opts.cli_runs);
    for i in 0..opts.cli_runs {
        let t1 = if i % 2 == 0 {
            time_cli(&a)?
        } else {
            time_cli(&b)?
        };
        let t2 = if i % 2 == 0 {
            time_cli(&b)?
        } else {
            time_cli(&a)?
        };
        if i % 2 == 0 {
            cli_a.push(t1);
            cli_b.push(t2);
        } else {
            cli_b.push(t1);
            cli_a.push(t2);
        }
    }

    // One untimed daemon+frame per side first: the binaries, the shared library and
    // the Cycles CPU code are in the page cache for both sides before pair 0.
    println!("  warmup: one untimed daemon + first frame per side");
    run_sample(&a, 999, opts.timeout, opts.keep)?;
    run_sample(&b, 999, opts.timeout, opts.keep)?;

    let mut ready_a = Vec::with_capacity(opts.pairs);
    let mut ready_b = Vec::with_capacity(opts.pairs);
    let mut frame_a = Vec::with_capacity(opts.pairs);
    let mut frame_b = Vec::with_capacity(opts.pairs);
    let mut rss_ready_a = Vec::with_capacity(opts.pairs);
    let mut rss_ready_b = Vec::with_capacity(opts.pairs);
    let mut rss_after_a = Vec::with_capacity(opts.pairs);
    let mut rss_after_b = Vec::with_capacity(opts.pairs);
    let mut peak_after_a = Vec::with_capacity(opts.pairs);
    let mut peak_after_b = Vec::with_capacity(opts.pairs);

    for pair in 0..opts.pairs {
        let a_first = pair % 2 == 0;
        let order: [(&Side, bool); 2] = if a_first {
            [(&a, true), (&b, false)]
        } else {
            [(&b, false), (&a, true)]
        };
        for (side, is_a) in order {
            let sample = run_sample(side, pair, opts.timeout, opts.keep)?;
            if is_a {
                ready_a.push(sample.ready_ms);
                frame_a.push(sample.frame_ms);
                rss_ready_a.push(sample.rss_ready_kib as f64);
                rss_after_a.push(sample.rss_after_kib as f64);
                peak_after_a.push(sample.peak_after_kib as f64);
            } else {
                ready_b.push(sample.ready_ms);
                frame_b.push(sample.frame_ms);
                rss_ready_b.push(sample.rss_ready_kib as f64);
                rss_after_b.push(sample.rss_after_kib as f64);
                peak_after_b.push(sample.peak_after_kib as f64);
            }
        }
        if (pair + 1) % 5 == 0 || pair + 1 == opts.pairs {
            println!("  samples: {}/{} pairs done", pair + 1, opts.pairs);
        }
    }

    let mcp_a = measure_mcp(&a, opts.timeout, opts.keep)?;
    let mcp_b = measure_mcp(&b, opts.timeout, opts.keep)?;

    println!();
    println!("============================================================");
    println!("farm-idle paired report (interleaved AB/BA, fresh daemon per sample)");
    println!("one untimed warmup sample per side ran first");
    println!("============================================================");
    println!("A: {}", a.bin_dir.display());
    println!("B: {}", b.bin_dir.display());
    println!(
        "pairs={} cli-runs={} warmup={} farm={} BAKU_GPU=0 CUDA/HIP/ROCR hidden device=CPU",
        opts.pairs,
        opts.cli_runs,
        opts.warmup,
        opts.farm
            .map(|value| value.to_string())
            .unwrap_or_else(|| "default".into())
    );
    print_metric("warm `ba --version` (ms)", 2, &cli_a, &cli_b);
    print_metric("daemon exec -> READY (ms)", 2, &ready_a, &ready_b);
    print_metric("first tiny Cycles CPU frame (ms)", 2, &frame_a, &frame_b);
    print_metric("VmRSS at READY (KiB)", 0, &rss_ready_a, &rss_ready_b);
    print_metric(
        "VmRSS after first frame (KiB)",
        0,
        &rss_after_a,
        &rss_after_b,
    );
    print_metric(
        "VmHWM after first frame (KiB)",
        0,
        &peak_after_a,
        &peak_after_b,
    );
    if opts.raw {
        println!();
        println!("raw samples");
        print_raw("A cli", &cli_a, 2);
        print_raw("B cli", &cli_b, 2);
        print_raw("A ready", &ready_a, 2);
        print_raw("B ready", &ready_b, 2);
        print_raw("A frame", &frame_a, 2);
        print_raw("B frame", &frame_b, 2);
        print_raw("A rss-ready", &rss_ready_a, 0);
        print_raw("B rss-ready", &rss_ready_b, 0);
        print_raw("A rss-after", &rss_after_a, 0);
        print_raw("B rss-after", &rss_after_b, 0);
    }
    println!();
    println!("MCP tools/list (legacy initialize, outputSchema on)");
    println!("  A bytes={} sha256={}", mcp_a.len, hex(&mcp_a.sha256));
    println!("  B bytes={} sha256={}", mcp_b.len, hex(&mcp_b.sha256));
    let identical = mcp_a.bytes == mcp_b.bytes;
    println!("  identical: {}", if identical { "yes" } else { "NO" });
    if !identical {
        return Err("MCP tools/list bytes differ between A and B".into());
    }
    println!();
    println!("done");
    Ok(0)
}

// --------------------------------------------------------------------------- //
// SHA-256 (std-only; MCP tools/list digest)
// --------------------------------------------------------------------------- //

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}
