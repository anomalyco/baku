//! GPU Cycles production coverage: warm live sessions with camera/object
//! motion, transparent-film and multi-layer AOV EXRs, and OIDN warm denoising.
//!
//! The worker binary is the only external dependency. On macOS the packaged
//! Metal build is selected; on Linux the first available GPU device reported
//! by the worker is used.

use std::{
    collections::BTreeMap,
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};

use exr::prelude::*;

#[path = "support/cycles_fixture.rs"]
mod fixture;

use fixture::{Extended, Link, Node, Value};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives directly under repo root")
        .to_path_buf()
}

fn find_cycles_worker() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("BA_CYCLES_WORKER").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(raw);
        assert!(
            p.is_file(),
            "BA_CYCLES_WORKER points to missing file: {}",
            p.display()
        );
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    let exe = format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX);
    let mut candidates = Vec::new();
    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        let home = PathBuf::from(home);
        candidates.push(home.join(".local/share/baku/current/lib/cycles").join(&exe));
        candidates.push(home.join(".local/bin").join(&exe));
    }
    candidates.push(
        repo_root()
            .join("build/ba-cycles-worker/package")
            .join(&exe),
    );
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .map(|p| fs::canonicalize(&p).unwrap_or(p))
}

fn gpu_device(worker: &Path) -> String {
    if let Ok(raw) = env::var("BA_CYCLES_DEVICE") {
        let device = raw.trim().to_uppercase();
        if !device.is_empty() {
            assert_ne!(device, "CPU", "BA_CYCLES_DEVICE must select a GPU device");
            return device;
        }
    }
    let out = Command::new(worker)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .arg("--list-devices")
        .output()
        .expect("run ba-cycles-worker --list-devices");
    assert!(
        out.status.success(),
        "ba-cycles-worker --list-devices failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let list = stdout
        .lines()
        .find_map(|line| line.strip_prefix("devices="))
        .unwrap_or_else(|| panic!("missing devices= line in worker output: {stdout}"));
    list.split(',')
        .map(str::trim)
        .find(|d| !d.is_empty() && *d != "CPU")
        .unwrap_or_else(|| {
            panic!(
                "no GPU Cycles device reported by {}: devices={list}",
                worker.display()
            )
        })
        .to_string()
}

fn mesh(fixture: &str) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    assert!(
        matches!(fixture, "cube" | "triangle"),
        "unexpected fixture {fixture}"
    );
    let mut xyz = Vec::with_capacity(24);
    for z in [-1., 1.] {
        for y in [-1., 1.] {
            for x in [-1., 1.] {
                xyz.extend([x, y, z]);
            }
        }
    }
    let mut triangles = Vec::with_capacity(36);
    for [a, b, c, d] in [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ] {
        triangles.extend([a, b, c, a, c, d]);
    }
    (xyz, triangles, Vec::new())
}

fn node(id: u32, ty: &'static str, params: Vec<(&'static str, Value)>) -> Node {
    Node { id, ty, params }
}

fn link(src: u32, output: &'static str, dst: u32, input: &'static str) -> Link {
    Link {
        src,
        output,
        dst,
        input,
    }
}

fn emit_scene(width: u32, height: u32, samples: u32) -> Extended {
    Extended {
        nodes: vec![node(
            1,
            "emission",
            vec![
                ("color", Value::Float3([1.0, 0.35, 0.1])),
                ("strength", Value::Float(4.0)),
            ],
        )],
        links: vec![link(1, "emission", 0, "surface")],
        dimensions: [width, height],
        asset: None,
        volume_padding: 0,
        revision: 1,
        samples,
    }
}

fn principled_scene(
    width: u32,
    height: u32,
    samples: u32,
    revision: u64,
    base_color: [f32; 3],
) -> Extended {
    Extended {
        nodes: vec![node(
            1,
            "principled_bsdf",
            vec![
                ("base_color", Value::Float3(base_color)),
                ("roughness", Value::Float(0.5)),
                ("metallic", Value::Float(0.0)),
                ("specular_ior_level", Value::Float(0.0)),
                ("emission_strength", Value::Float(0.0)),
            ],
        )],
        links: vec![link(1, "BSDF", 0, "surface")],
        dimensions: [width, height],
        asset: None,
        volume_padding: 0,
        revision,
        samples,
    }
}

fn clean_env(cmd: &mut Command) {
    cmd.env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH");
}

struct Frame {
    width: usize,
    height: usize,
    display: Vec<u8>,
    linear: Vec<f32>,
}

struct LiveWorker {
    child: Child,
    input: Option<ChildStdin>,
    frames: Receiver<String>,
    status: Option<std::process::ExitStatus>,
    seq: u64,
    request_id: u64,
    shm_paths: Vec<PathBuf>,
    expected_exit: Option<i32>,
}

impl LiveWorker {
    fn new(worker: &Path, device: &str, oidn: bool) -> Self {
        let mut cmd = Command::new(worker);
        clean_env(&mut cmd);
        cmd.args(["--serve", "stdio", "--device", device])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if oidn {
            cmd.arg("--oidn");
        }
        let mut child = cmd.spawn().expect("spawn cycles worker");
        let input = child.stdin.take().expect("worker stdin");
        let stdout = child.stdout.take().expect("worker stdout");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            input: Some(input),
            frames: rx,
            status: None,
            seq: 0,
            request_id: 0,
            shm_paths: Vec::new(),
            expected_exit: None,
        }
    }

    fn send(
        &mut self,
        dir: &Path,
        revision: u64,
        width: u32,
        height: u32,
        samples: &[u32],
        denoise: Option<bool>,
    ) {
        self.request_id += 1;
        let mut job = serde_json::json!({
            "request_id": self.request_id,
            "revision": revision,
            "width": width,
            "height": height,
            "bsg_path": dir.join("scene.bsg"),
            "arena_path": dir.join("scene.bin"),
            "denoise_start_sample": 1,
            "progressive_samples": samples,
            "cancel_previous": true,
        });
        if let Some(denoise) = denoise {
            job["denoise"] = serde_json::Value::Bool(denoise);
        }
        let input = self.input.as_mut().expect("worker stdin open");
        writeln!(input, "{job}").expect("write worker request");
        input.flush().expect("flush worker request");
    }

    fn next_message(&mut self) -> serde_json::Value {
        let line = self
            .frames
            .recv_timeout(Duration::from_secs(240))
            .expect("timed out waiting for cycles worker response");
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid worker line ({e}): {line}"))
    }

    fn accept_frame(&mut self, msg: serde_json::Value) -> serde_json::Value {
        if let Some(error) = msg.get("error").and_then(|v| v.as_str()) {
            panic!("cycles worker error: {error}");
        }
        if let Some(path) = msg["shm_path"].as_str() {
            self.shm_paths.push(PathBuf::from(path));
        }
        self.seq += 1;
        assert_eq!(
            msg["frame_seq"].as_u64(),
            Some(self.seq),
            "frame_seq mismatch: {msg}"
        );
        msg
    }

    fn next_frame(&mut self) -> serde_json::Value {
        let msg = self.next_message();
        self.accept_frame(msg)
    }

    fn read_frame(&self, frame: &serde_json::Value) -> Frame {
        let path = frame["shm_path"].as_str().expect("frame shm_path");
        let mut file = fs::File::open(path).expect("open frame shm");
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).expect("read frame shm");
        let u64_at = |i: usize| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        let seq = u64_at(0);
        assert_eq!(frame["frame_seq"], seq);
        assert_eq!(frame["revision"], u64_at(8));
        assert_eq!(frame["samples_done"], u32_at(16));
        let (width, height) = (u32_at(20), u32_at(24));
        assert_eq!(frame["width"], width);
        assert_eq!(frame["height"], height);
        assert_eq!(frame["denoised"], u32_at(28) != 0);
        assert!(f64::from_bits(u64_at(32)) > 0.0);
        assert_eq!(frame["request_id"], u64_at(40));
        let pixels = (width * height) as usize;
        assert_eq!(bytes.len(), 64 + pixels * 20);
        std::io::Seek::rewind(&mut file).expect("rewind shm");
        let mut observed = [0u8; 8];
        file.read_exact(&mut observed).expect("reread shm header");
        assert_eq!(u64::from_le_bytes(observed), seq, "slot overwritten");
        let display = bytes[64..64 + pixels * 4].to_vec();
        let linear = bytes[64 + pixels * 4..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect::<Vec<_>>();
        assert!(linear.iter().all(|v| v.is_finite()));
        Frame {
            width: width as usize,
            height: height as usize,
            display,
            linear,
        }
    }

    fn finish(&mut self) -> std::process::ExitStatus {
        self.input.take();
        if let Some(status) = self.status {
            return status;
        }
        let status = self.child.wait().expect("wait cycles worker");
        self.status = Some(status);
        status
    }
}

impl Drop for LiveWorker {
    fn drop(&mut self) {
        let panicking = std::thread::panicking();
        if panicking {
            let _ = self.child.kill();
        }
        let status = self.finish();
        if !panicking {
            if let Some(code) = self.expected_exit {
                assert_eq!(status.code(), Some(code), "worker exit status");
            } else {
                assert!(status.success(), "cycles worker exited with {status}");
            }
            for path in &self.shm_paths {
                assert!(
                    !path.exists(),
                    "worker leaked frame shm slot {}",
                    path.display()
                );
            }
        }
        for path in &self.shm_paths {
            let _ = fs::remove_file(path);
        }
    }
}

struct ExrData {
    width: usize,
    height: usize,
    channels: BTreeMap<String, Vec<f32>>,
}

impl ExrData {
    fn read(path: &Path) -> Self {
        assert!(path.is_file(), "expected EXR at {}", path.display());
        let img = read_first_flat_layer_from_file(path)
            .unwrap_or_else(|e| panic!("failed to read EXR {}: {e}", path.display()));
        let size = img.layer_data.size;
        let mut channels = BTreeMap::new();
        for ch in img.layer_data.channel_data.list {
            let vals: Vec<f32> = ch.sample_data.values_as_f32().collect();
            assert_eq!(
                vals.len(),
                size.x() * size.y(),
                "channel {} length mismatch in {}",
                ch.name,
                path.display()
            );
            channels.insert(ch.name.to_string(), vals);
        }
        Self {
            width: size.x(),
            height: size.y(),
            channels,
        }
    }

    fn keys(&self) -> Vec<&str> {
        self.channels.keys().map(String::as_str).collect()
    }

    fn ch(&self, name: &str) -> &[f32] {
        self.channels
            .get(name)
            .unwrap_or_else(|| panic!("missing channel '{name}'; have {:?}", self.keys()))
    }

    fn assert_finite(&self, label: &str) {
        for (name, vals) in &self.channels {
            for (i, &v) in vals.iter().enumerate() {
                assert!(v.is_finite(), "{label}: non-finite {name}[{i}] = {v}");
            }
        }
    }
}

fn mean_luma(linear: &[f32]) -> f64 {
    let n = linear.len() / 4;
    let sum: f64 = (0..n)
        .map(|i| {
            0.2126 * linear[i * 4] as f64
                + 0.7152 * linear[i * 4 + 1] as f64
                + 0.0722 * linear[i * 4 + 2] as f64
        })
        .sum();
    sum / n as f64
}

fn rgb_mae(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() / 4;
    let mut sum = 0.0;
    for i in 0..n {
        for c in 0..3 {
            sum += (a[i * 4 + c] as f64 - b[i * 4 + c] as f64).abs();
        }
    }
    sum / (n * 3) as f64
}

fn psnr_rgb(a: &[f32], exr: &ExrData) -> f64 {
    assert_eq!(a.len(), exr.width * exr.height * 4);
    let r = exr.ch("R");
    let g = exr.ch("G");
    let b = exr.ch("B");
    let mut error = 0.0;
    let mut count = 0usize;
    for i in 0..exr.width * exr.height {
        for (wall, reference) in [(a[i * 4], r[i]), (a[i * 4 + 1], g[i]), (a[i * 4 + 2], b[i])] {
            let d = f64::from(wall) - f64::from(reference);
            error += d * d;
            count += 1;
        }
    }
    let mse = error / count as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    }
}

fn luma(linear: &[f32], i: usize) -> f64 {
    0.2126 * linear[i * 4] as f64
        + 0.7152 * linear[i * 4 + 1] as f64
        + 0.0722 * linear[i * 4 + 2] as f64
}

fn foreground_mask(frame: &Frame) -> Vec<bool> {
    let (w, h) = (frame.width, frame.height);
    let background = luma(&frame.linear, 0);
    let threshold = background * 2.0 + 0.02;
    let lum: Vec<f64> = (0..w * h).map(|i| luma(&frame.linear, i)).collect();
    let mut mask = vec![false; w * h];
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            let bright = lum[i] > threshold
                && lum[i - 1] > threshold
                && lum[i + 1] > threshold
                && lum[i - w] > threshold
                && lum[i + w] > threshold
                && lum[i - w - 1] > threshold
                && lum[i - w + 1] > threshold
                && lum[i + w - 1] > threshold
                && lum[i + w + 1] > threshold;
            let inner = lum[i - 2] > threshold
                && lum[i + 2] > threshold
                && lum[i - 2 * w] > threshold
                && lum[i + 2 * w] > threshold;
            if bright && inner {
                mask[i] = true;
            }
        }
    }
    mask
}

fn laplacian_energy(frame: &Frame, mask: &[bool]) -> f64 {
    let (w, h) = (frame.width, frame.height);
    let lum: Vec<f64> = (0..w * h).map(|i| luma(&frame.linear, i)).collect();
    let mut sum = 0.0;
    let mut count = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if !mask[i] {
                continue;
            }
            let d = 4.0 * lum[i] - lum[i - 1] - lum[i + 1] - lum[i - w] - lum[i + w];
            sum += d * d;
            count += 1;
        }
    }
    assert!(count > 100, "mask too small: {count} pixels");
    sum / count as f64
}

#[test]
fn metal_gpu_warm_sequence_moving_scene_no_stale_frames() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!(
            "skipping metal_gpu_warm_sequence_moving_scene_no_stale_frames: ba-cycles-worker not found"
        );
        return;
    };
    let device = gpu_device(&worker);
    let dir = tempfile::tempdir().expect("tempdir");
    let dir = dir.path().canonicalize().expect("canonical tempdir");
    // fixture::live descriptors carry 64 spp; match them for the one-shot parity check.
    let (width, height, samples) = (512u32, 512u32, 64u32);
    let phases = [
        (0.0f32, 0.0f32),
        (0.28, 0.0),
        (0.28, 0.35),
        (0.62, 0.35),
        (0.62, -0.35),
    ];
    let mut server = LiveWorker::new(&worker, &device, false);
    let mut frames = Vec::new();
    let mut worker_ms = Vec::new();
    let mut wall_ms = Vec::new();
    for (i, (orbit, shift)) in phases.iter().enumerate() {
        let revision = i as u64 + 1;
        fixture::live(&dir, revision, *orbit, *shift, 0.0, 0.0, 4);
        let sent = Instant::now();
        server.send(&dir, revision, width, height, &[samples], Some(false));
        let msg = server.next_frame();
        let wall = sent.elapsed().as_secs_f64() * 1000.0;
        wall_ms.push(wall);
        worker_ms.push(msg["elapsed_ms"].as_f64().expect("elapsed_ms"));
        assert_eq!(msg["revision"], revision, "stale revision: {msg}");
        assert_eq!(msg["samples_done"], samples);
        assert_eq!(msg["denoised"], false);
        if i > 0 {
            assert_eq!(msg["camera"], u32::from(i == 1 || i == 3), "{msg}");
            assert_eq!(msg["objects"], u32::from(i == 2 || i == 4), "{msg}");
            assert_eq!(msg["meshes"], 0, "{msg}");
            assert_eq!(msg["shaders"], 0, "{msg}");
        }
        let frame = server.read_frame(&msg);
        assert_eq!(
            (frame.width, frame.height),
            (width as usize, height as usize)
        );
        assert_eq!(frame.display.len(), frame.width * frame.height * 4);
        assert!(
            frame.display.iter().any(|&v| v > 32),
            "frame {revision} is black"
        );
        frames.push(frame);
    }
    for i in 1..frames.len() {
        let diff = rgb_mae(&frames[i - 1].linear, &frames[i].linear);
        eprintln!("warm frame {i} -> {}: rgb_mae={diff:.6}", i + 1);
        assert!(
            diff > 0.002,
            "consecutive frames {i} and {} are stale/identical: mae={diff}",
            i + 1
        );
    }
    // Every frame must match a fresh one-shot render of its own snapshot.
    let mut fresh_exr = dir.join("fresh.exr");
    for (i, frame) in frames.iter().enumerate() {
        let revision = i as u64 + 1;
        let (orbit, shift) = phases[i];
        fixture::live(&dir, revision, orbit, shift, 0.0, 0.0, 4);
        fresh_exr.set_file_name(format!("fresh_{revision}.exr"));
        let out = Command::new(&worker)
            .current_dir(&dir)
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .args([
                "--scene",
                "scene.bsg",
                "--arena",
                "scene.bin",
                "--device",
                &device,
                "--out-exr",
            ])
            .arg(&fresh_exr)
            .output()
            .expect("run one-shot worker");
        assert!(
            out.status.success(),
            "one-shot failed for revision {revision}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let exr = ExrData::read(&fresh_exr);
        let psnr = psnr_rgb(&frame.linear, &exr);
        eprintln!("warm frame {revision}: PSNR vs fresh one-shot = {psnr:.3} dB");
        assert!(
            psnr >= 50.0,
            "warm frame {revision} diverged from fresh render: PSNR={psnr:.3} dB"
        );
    }
    let cold_worker = worker_ms[0];
    let warm_worker: Vec<f64> = worker_ms[1..].to_vec();
    let cold_wall = wall_ms[0];
    let warm_wall: Vec<f64> = wall_ms[1..].to_vec();
    eprintln!(
        "warm sequence device={device} cold_worker_ms={cold_worker:.3} cold_wall_ms={cold_wall:.3} \
         warm_worker_ms={warm_worker:?} warm_wall_ms={warm_wall:?}"
    );
    assert!(worker_ms.iter().all(|&ms| ms > 0.0));
}

#[test]
fn transparent_sky_exr_alpha_premultiplication_and_hdr() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!(
            "skipping transparent_sky_exr_alpha_premultiplication_and_hdr: ba-cycles-worker not found"
        );
        return;
    };
    let device = gpu_device(&worker);
    let dir = tempfile::tempdir().expect("tempdir");
    let (width, height) = (160u32, 120u32);
    fixture::extended(dir.path(), emit_scene(width, height, 16));
    let exr_path = dir.path().join("transparent.exr");
    let out = Command::new(&worker)
        .current_dir(dir.path())
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .args([
            "--scene",
            "scene.bsg",
            "--arena",
            "scene.bin",
            "--device",
            &device,
            "--aovs",
            "beauty,alpha,transmittance",
            "--transparent-film",
            "--out-exr",
        ])
        .arg(&exr_path)
        .output()
        .expect("run worker");
    assert!(
        out.status.success(),
        "transparent-film render failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let exr = ExrData::read(&exr_path);
    assert_eq!((exr.width, exr.height), (width as usize, height as usize));
    exr.assert_finite("transparent");
    assert_eq!(
        exr.keys(),
        vec![
            "alpha",
            "beauty.A",
            "beauty.B",
            "beauty.G",
            "beauty.R",
            "transmittance"
        ]
    );
    let alpha = exr.ch("alpha");
    let trans = exr.ch("transmittance");
    let beauty_a = exr.ch("beauty.A");
    let r = exr.ch("beauty.R");
    let g = exr.ch("beauty.G");
    let b = exr.ch("beauty.B");
    let n = alpha.len();
    let mut sky = 0usize;
    let mut opaque = 0usize;
    let mut edge = 0usize;
    let mut interior = [0.0f64; 3];
    let mut interior_n = 0usize;
    for i in 0..n {
        assert!(
            (0.0..=1.0).contains(&alpha[i]),
            "alpha[{i}]={} out of range",
            alpha[i]
        );
        assert!(
            (trans[i] - (1.0 - alpha[i])).abs() < 1e-5,
            "transmittance[{i}]={} != 1 - alpha={}",
            trans[i],
            alpha[i]
        );
        assert!(
            (beauty_a[i] - alpha[i]).abs() < 1e-5,
            "beauty.A[{i}]={} != alpha={}",
            beauty_a[i],
            alpha[i]
        );
        if alpha[i] <= 1e-6 {
            sky += 1;
            assert_eq!(trans[i], 1.0, "sky transmittance[{i}]={}", trans[i]);
            assert!(
                r[i].abs() < 1e-4 && g[i].abs() < 1e-4 && b[i].abs() < 1e-4,
                "transparent sky[{i}] has non-zero premultiplied color ({},{},{})",
                r[i],
                g[i],
                b[i]
            );
        } else if alpha[i] >= 0.999 {
            opaque += 1;
            interior[0] += f64::from(r[i]);
            interior[1] += f64::from(g[i]);
            interior[2] += f64::from(b[i]);
            interior_n += 1;
        } else if alpha[i] > 0.02 && alpha[i] < 0.98 {
            edge += 1;
        }
    }
    assert!(
        sky > n / 10,
        "expected transparent sky pixels, got {sky}/{n}"
    );
    assert!(
        opaque > n / 10,
        "expected opaque object pixels, got {opaque}/{n}"
    );
    assert!(
        edge > 20,
        "expected antialiased partial-alpha edge pixels, got {edge}"
    );
    let mean = [
        interior[0] / interior_n as f64,
        interior[1] / interior_n as f64,
        interior[2] / interior_n as f64,
    ];
    eprintln!("transparent: sky={sky} opaque={opaque} edge={edge} interior_mean={mean:?}");
    for (channel, expected) in [(0, 4.0), (1, 1.4), (2, 0.4)] {
        assert!(
            (mean[channel] - expected).abs() <= expected * 0.05,
            "opaque interior channel {channel} mean {} != {expected}",
            mean[channel]
        );
    }
    let max_r = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_r > 2.0,
        "HDR emissive > 1.0 was not preserved: max beauty.R={max_r}"
    );
    assert!(
        exr.ch("beauty.G")
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            > 0.7
    );
    assert!(
        exr.ch("beauty.B")
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            > 0.2
    );
    // Premultiplied edge sanity: partial coverage samples carry alpha * radiance.
    for i in 0..n {
        if alpha[i] > 0.02 && alpha[i] < 0.98 {
            let a = f64::from(alpha[i]);
            for (channel, channel_values) in [(0, r), (1, g), (2, b)] {
                let value = f64::from(channel_values[i]);
                assert!(
                    value >= -1e-5,
                    "negative premultiplied edge channel {channel}[{i}] = {value}"
                );
                let unpremultiplied = value / a;
                assert!(
                    (unpremultiplied - mean[channel]).abs() <= mean[channel] * 0.1,
                    "edge channel {channel}[{i}] premultiplied {value} / alpha {a} = {unpremultiplied}, expected {}",
                    mean[channel]
                );
            }
        }
    }
}

#[test]
fn multi_layer_aov_exr_channels_depth_normal_albedo() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!(
            "skipping multi_layer_aov_exr_channels_depth_normal_albedo: ba-cycles-worker not found"
        );
        return;
    };
    let device = gpu_device(&worker);
    let dir = tempfile::tempdir().expect("tempdir");
    let (width, height) = (160u32, 120u32);
    let base_color = [0.7, 0.25, 0.15];
    fixture::extended(
        dir.path(),
        principled_scene(width, height, 16, 1, base_color),
    );
    let exr_path = dir.path().join("aov.exr");
    let out = Command::new(&worker)
        .current_dir(dir.path())
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .args([
            "--scene",
            "scene.bsg",
            "--arena",
            "scene.bin",
            "--device",
            &device,
            "--aovs",
            "beauty,depth,normal,albedo",
            "--out-exr",
        ])
        .arg(&exr_path)
        .output()
        .expect("run worker");
    assert!(
        out.status.success(),
        "AOV render failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let exr = ExrData::read(&exr_path);
    assert_eq!((exr.width, exr.height), (width as usize, height as usize));
    exr.assert_finite("aov");
    let expected = [
        "albedo.B", "albedo.G", "albedo.R", "beauty.A", "beauty.B", "beauty.G", "beauty.R",
        "depth", "normal.B", "normal.G", "normal.R",
    ];
    assert_eq!(exr.keys(), expected);
    let depth = exr.ch("depth");
    let nr = exr.ch("normal.R");
    let ng = exr.ch("normal.G");
    let nb = exr.ch("normal.B");
    let ar = exr.ch("albedo.R");
    let ag = exr.ch("albedo.G");
    let ab = exr.ch("albedo.B");
    let (w, h) = (width as usize, height as usize);
    let near = depth.iter().copied().fold(f32::INFINITY, f32::min);
    let far = depth.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let near_count = depth.iter().filter(|&&d| d < 1000.0).count();
    eprintln!("AOV depth: near={near} far={far} near_pixels={near_count}/{w}x{h}");
    assert!(near > 0.5 && near < 10.0, "unexpected near depth {near}");
    assert!(far >= 1000.0, "expected background depth far, got {far}");
    assert!(near < far, "near depth {near} must be < far depth {far}");
    assert!(
        near_count > (w * h) / 10,
        "object covers too few pixels: {near_count}"
    );
    let mut interior = 0usize;
    let mut albedo = [0.0f64; 3];
    let mut albedo_n = 0usize;
    let mut normal_len_min = f64::INFINITY;
    let mut normal_len_max = 0.0f64;
    let mut nz_abs_min = f64::INFINITY;
    let mut covered = 0usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let object = |j: usize| depth[j] > 0.0 && depth[j] < 1000.0;
            if !object(i) || !object(i - 1) || !object(i + 1) || !object(i - w) || !object(i + w) {
                continue;
            }
            interior += 1;
            let len =
                (f64::from(nr[i]).powi(2) + f64::from(ng[i]).powi(2) + f64::from(nb[i]).powi(2))
                    .sqrt();
            normal_len_min = normal_len_min.min(len);
            normal_len_max = normal_len_max.max(len);
            nz_abs_min = nz_abs_min.min(f64::from(nb[i]).abs());
            if ar[i] > 0.0 || ag[i] > 0.0 || ab[i] > 0.0 {
                covered += 1;
                albedo[0] += f64::from(ar[i]);
                albedo[1] += f64::from(ag[i]);
                albedo[2] += f64::from(ab[i]);
                albedo_n += 1;
            }
        }
    }
    assert!(
        interior > (w * h) / 10,
        "interior pixels too few: {interior}"
    );
    assert!(
        (normal_len_min - 1.0).abs() < 0.02 && (normal_len_max - 1.0).abs() < 0.02,
        "non-unit normals on interior: len range [{normal_len_min}, {normal_len_max}]"
    );
    assert!(
        nz_abs_min > 0.9,
        "front cube face normal should be axial, min |nz|={nz_abs_min}"
    );
    assert_eq!(
        covered, interior,
        "albedo missing on covered surface pixels"
    );
    let albedo_mean = [
        albedo[0] / albedo_n as f64,
        albedo[1] / albedo_n as f64,
        albedo[2] / albedo_n as f64,
    ];
    eprintln!(
        "AOV interior={interior} albedo={albedo_mean:?} normal_len=[{normal_len_min:.6},{normal_len_max:.6}]"
    );
    for (channel, expected) in base_color.into_iter().enumerate() {
        let expected = f64::from(expected);
        assert!(
            (albedo_mean[channel] - expected).abs() < 0.02,
            "albedo channel {channel} mean {} != base color {expected}",
            albedo_mean[channel]
        );
    }
    assert!(
        mean_luma(&frames_to_linear(&exr)) > 0.01,
        "beauty AOV is black"
    );
}

fn frames_to_linear(exr: &ExrData) -> Vec<f32> {
    let n = exr.width * exr.height;
    let r = exr.ch("beauty.R");
    let g = exr.ch("beauty.G");
    let b = exr.ch("beauty.B");
    let a = exr.ch("beauty.A");
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        out.extend_from_slice(&[r[i], g[i], b[i], a[i]]);
    }
    out
}

fn oidn_unavailable(error: &str) -> bool {
    let lower = error.to_lowercase();
    (lower.contains("openimagedenoise")
        || lower.contains("oidn")
        || (lower.contains("denoiser") && lower.contains("unavailable")))
        && !lower.contains("overflow")
}

#[test]
fn oidn_metal_warm_sequence_and_clean_fallback() {
    let Some(worker) = find_cycles_worker() else {
        eprintln!(
            "skipping oidn_metal_warm_sequence_and_clean_fallback: ba-cycles-worker not found"
        );
        return;
    };
    let device = gpu_device(&worker);
    let dir = tempfile::tempdir().expect("tempdir");
    let dir = dir.path().canonicalize().expect("canonical tempdir");
    let (width, height, samples) = (512u32, 512u32, 2u32);
    let mut server = LiveWorker::new(&worker, &device, true);

    fixture::live(&dir, 1, 0.0, 0.0, 0.0, 0.0, 4);
    let cold = Instant::now();
    server.send(&dir, 1, width, height, &[samples], Some(false));
    let noisy1_msg = server.next_frame();
    let cold_ms = cold.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(noisy1_msg["revision"], 1);
    assert_eq!(noisy1_msg["denoised"], false);
    let noisy1 = server.read_frame(&noisy1_msg);

    let t = Instant::now();
    server.send(&dir, 1, width, height, &[samples], Some(true));
    let den_msg = server.next_message();
    if let Some(error) = den_msg.get("error").and_then(|v| v.as_str()) {
        if oidn_unavailable(error) {
            eprintln!("OIDN unavailable ({error}); checking noisy fallback");
            server.expected_exit = Some(1);
            let status = server.finish();
            assert_eq!(status.code(), Some(1));
            drop(server);
            let mut fallback = LiveWorker::new(&worker, &device, false);
            fallback.send(&dir, 1, width, height, &[samples], Some(false));
            let msg = fallback.next_frame();
            assert_eq!(msg["denoised"], false);
            let frame = fallback.read_frame(&msg);
            assert!(frame.linear.iter().all(|v| v.is_finite()));
            assert!(mean_luma(&frame.linear) > 0.01);
            eprintln!("OIDN unavailable: noisy fallback rendered cleanly");
            return;
        }
        panic!("unexpected denoise error: {error}");
    }
    let den_ms = t.elapsed().as_secs_f64() * 1000.0;
    let den_msg = server.accept_frame(den_msg);
    assert_eq!(den_msg["denoised"], true, "{den_msg}");
    let denoised1 = server.read_frame(&den_msg);

    fixture::live(&dir, 2, 0.35, 0.0, 0.0, 0.0, 4);
    server.send(&dir, 2, width, height, &[samples], Some(false));
    let noisy2_msg = server.next_frame();
    assert_eq!(noisy2_msg["revision"], 2, "stale revision: {noisy2_msg}");
    assert_eq!(noisy2_msg["denoised"], false);
    let noisy2 = server.read_frame(&noisy2_msg);
    server.send(&dir, 2, width, height, &[samples], Some(true));
    let den2_msg = server.next_frame();
    assert_eq!(den2_msg["revision"], 2, "stale revision: {den2_msg}");
    assert_eq!(den2_msg["denoised"], true, "{den2_msg}");
    let denoised2 = server.read_frame(&den2_msg);

    for (label, frame) in [
        ("noisy1", &noisy1),
        ("denoised1", &denoised1),
        ("noisy2", &noisy2),
        ("denoised2", &denoised2),
    ] {
        assert!(
            frame.linear.iter().all(|v| v.is_finite()),
            "{label} has non-finite pixels"
        );
        let luma = mean_luma(&frame.linear);
        eprintln!("{label}: mean_luma={luma:.4}");
        assert!(luma > 0.005, "{label} is black");
    }
    let mask = foreground_mask(&noisy1);
    let noisy_energy = laplacian_energy(&noisy1, &mask);
    let denoised_energy = laplacian_energy(&denoised1, &mask);
    eprintln!(
        "OIDN rev1 energy: noisy={noisy_energy:.6} denoised={denoised_energy:.6} ratio={:.4}",
        denoised_energy / noisy_energy
    );
    assert!(
        denoised_energy < noisy_energy * 0.75,
        "OIDN did not reduce high-frequency noise: noisy={noisy_energy}, denoised={denoised_energy}"
    );
    let mask2 = foreground_mask(&noisy2);
    let noisy2_energy = laplacian_energy(&noisy2, &mask2);
    let denoised2_energy = laplacian_energy(&denoised2, &mask2);
    eprintln!(
        "OIDN rev2 energy: noisy={noisy2_energy:.6} denoised={denoised2_energy:.6} ratio={:.4}",
        denoised2_energy / noisy2_energy
    );
    assert!(
        denoised2_energy < noisy2_energy * 0.75,
        "OIDN did not reduce high-frequency noise on warm rev2: noisy={noisy2_energy}, denoised={denoised2_energy}"
    );
    let mae_noisy_den = rgb_mae(&noisy1.linear, &denoised1.linear);
    let mae_rev = rgb_mae(&noisy1.linear, &noisy2.linear);
    assert!(
        mae_noisy_den > 0.0005,
        "denoised frame identical to noisy: {mae_noisy_den}"
    );
    assert!(
        mae_rev > 0.01,
        "warm revision 2 did not update pixels: {mae_rev}"
    );
    let ratio_luma = mean_luma(&denoised1.linear) / mean_luma(&noisy1.linear);
    assert!(
        (0.75..=1.25).contains(&ratio_luma),
        "denoised mean luma drifted: ratio={ratio_luma}"
    );
    eprintln!(
        "OIDN warm device={device} cold_ms={cold_ms:.3} denoise_ms={den_ms:.3} mae_noisy_denoised={mae_noisy_den} mae_rev={mae_rev}"
    );
    drop(server);

    // Clean failure path: denoiser buffer overflow must be a JSON error and
    // exit code 1, never a crash or leaked frame slot.
    let huge_dir = tempfile::tempdir().expect("huge tempdir");
    fixture::extended(
        huge_dir.path(),
        principled_scene(30_000, 24_000, 1, 1, [0.5, 0.5, 0.5]),
    );
    let mut failing = LiveWorker::new(&worker, &device, true);
    failing.send(huge_dir.path(), 1, 30_000, 24_000, &[1], Some(true));
    let error_msg = failing.next_message();
    let error = error_msg
        .get("error")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| panic!("expected clean JSON error, got {error_msg}"));
    assert!(
        error.contains("overflow") || error.contains("denoiser"),
        "unexpected clean error: {error}"
    );
    failing.expected_exit = Some(1);
    let status = failing.finish();
    assert_eq!(
        status.code(),
        Some(1),
        "expected clean exit code 1, got {status}"
    );
    eprintln!("clean denoiser failure: {error}");
}
