//! P-LIVE: exercise the packaged worker as a separate process, including
//! the shared-memory transport. BA_CCL_STRESS additionally runs the GPU gate.
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver},
    time::Duration,
};

#[path = "support/cycles_fixture.rs"]
mod fixture;
#[path = "support/cycles_oracle.rs"]
mod oracle;
#[cfg(target_os = "linux")]
#[path = "../../native/ba-cycles-worker/tests/stress.rs"]
mod stress;

fn mesh(name: &str) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    assert_eq!(name, "cube");
    let mut xyz = Vec::new();
    for z in [-1., 1.] {
        for y in [-1., 1.] {
            for x in [-1., 1.] {
                xyz.extend([x, y, z]);
            }
        }
    }
    let mut triangles = Vec::new();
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
    (xyz, triangles, vec![])
}

struct Live {
    child: Child,
    frames: Receiver<String>,
    seq: u64,
}

impl Live {
    fn new(device: &str) -> Self {
        let mut child = Command::new(env::var_os("BA_CYCLES_WORKER").unwrap())
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .args(["--serve", "stdio", "--device", device])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, frames) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            frames,
            seq: 0,
        }
    }

    #[cfg(target_os = "linux")]
    fn pid(&self) -> u32 {
        self.child.id()
    }

    fn send(&mut self, dir: &Path, revision: u64, width: u32, height: u32, samples: &[u32]) {
        let job = json!({"revision": revision, "width":width, "height":height,
           "bsg_path":dir.join("scene.bsg"), "arena_path":dir.join("scene.bin"),
           "denoise_start_sample":1, "progressive_samples":samples,"cancel_previous":true});
        writeln!(self.child.stdin.as_mut().unwrap(), "{job}").unwrap();
    }

    fn next(&mut self) -> Value {
        let line = self
            .frames
            .recv_timeout(Duration::from_secs(60))
            .expect("missing frame");
        let frame: Value = serde_json::from_str(&line).unwrap();
        assert!(frame.get("error").is_none(), "{line}");
        self.seq += 1;
        assert_eq!(frame["frame_seq"], self.seq);
        frame
    }

    fn read(&self, frame: &Value) -> (image::RgbaImage, Vec<f32>) {
        let mut file = fs::File::open(frame["shm_path"].as_str().unwrap()).unwrap();
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        let u64_at = |i| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let u32_at = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        assert_eq!(frame["frame_seq"], u64_at(0));
        assert_eq!(frame["revision"], u64_at(8));
        assert_eq!(frame["samples_done"], u32_at(16));
        let (w, h) = (u32_at(20), u32_at(24));
        assert_eq!(frame["width"], w);
        assert_eq!(frame["height"], h);
        assert_eq!(frame["denoised"], u32_at(28) != 0);
        assert!(f64::from_bits(u64_at(32)) > 0.);
        let len = (w * h) as usize;
        assert_eq!(bytes.len(), 64 + len * 20);
        let mut seq = [0; 8];
        std::io::Seek::rewind(&mut file).unwrap();
        file.read_exact(&mut seq).unwrap();
        assert_eq!(u64::from_le_bytes(seq), u64_at(0), "slot overwritten");
        let (display, raw) = bytes[64..].split_at(len * 4);
        let linear = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>();
        assert!(linear.iter().all(|v| v.is_finite()));
        (
            image::RgbaImage::from_raw(w, h, display.to_vec()).unwrap(),
            linear,
        )
    }

    fn save(&self, frame: &Value, path: &Path) {
        self.read(frame).0.save(path).unwrap();
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.child.stdin.take();
        if std::thread::panicking() {
            let _ = self.child.kill();
        }
        let status = self.child.wait().unwrap();
        if !std::thread::panicking() {
            assert!(status.success(), "{status}");
        }
    }
}

#[test]
fn legacy_child() {
    if let Some(dir) = env::var_os("BA_LIVE_ORACLE") {
        oracle::render_samples(
            Path::new(&dir),
            "cube",
            &env::var("BA_CCL_DEVICE").unwrap(),
            false,
            64,
        );
    }
}

fn psnr(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len());
    let mut error = 0.;
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        assert_eq!(a[3], b[3]);
        for i in 0..3 {
            error += (f64::from(a[i]) - f64::from(b[i])).powi(2);
        }
    }
    let db = 10. * ((a.len() / 4 * 3) as f64 / error).log10();
    eprintln!("{label}: {db:.6} dB");
    assert!(db >= 60.);
}

#[test]
fn converged() {
    let Some(worker) = env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let device = env::var("BA_CCL_DEVICE").unwrap_or_else(|_| "CPU".into());
    let temp = tempfile::tempdir().unwrap();
    let dir = env::var_os("BA_CCL_RESULTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| temp.path().into());
    fs::create_dir_all(&dir).unwrap();
    let dir = dir.canonicalize().unwrap();
    fixture::live(&dir, 1, 0., 0., 0., 0., 0);
    let mut server = Live::new(&device);
    let samples = [1, 4, 16, 64];
    server.send(&dir, 1, 512, 512, &samples);
    let mut paths = Vec::new();
    for spp in samples {
        let f = server.next();
        assert_eq!(f["samples_done"], spp);
        assert_eq!(f["revision"], 1);
        assert_eq!(f["denoised"], spp != 64);
        paths.push(f["shm_path"].clone());
        if spp == 1 {
            server.save(&f, &dir.join("1.png"));
        }
        if spp != 64 {
            continue;
        }
        let (display, linear) = server.read(&f);
        display.save(dir.join("64.png")).unwrap();
        assert_ne!(paths[0], paths[1]);
        assert_eq!(paths[..2], paths[2..]);
        assert!(
            Command::new(env::var_os("BA_CCL_ONESHOT").as_ref().unwrap_or(&worker))
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("DYLD_LIBRARY_PATH")
                .current_dir(&dir)
                .args([
                    "--scene",
                    "scene.bsg",
                    "--arena",
                    "scene.bin",
                    "--device",
                    &device,
                    "--out-exr",
                    "worker.exr",
                    "--out-png",
                    "worker.png"
                ])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new(env::current_exe().unwrap())
                .args(["--exact", "legacy_child"])
                .env("BA_LIVE_ORACLE", &dir)
                .env("BA_CCL_DEVICE", &device)
                .status()
                .unwrap()
                .success()
        );
        let rgba = image::DynamicImage::ImageRgba8(display).to_rgba32f();
        for base in ["worker", "oracle"] {
            let reference = |ext| {
                image::open(dir.join(format!("{base}.{ext}")))
                    .unwrap()
                    .to_rgba32f()
            };
            psnr(&linear, &reference("exr"), &format!("{base} linear"));
            psnr(&rgba, &reference("png"), &format!("{base} AgX"));
        }
    }
    drop(server);
    for p in paths {
        assert!(!Path::new(p.as_str().unwrap()).exists());
    }
}

#[test]
fn edit_history_matches_fresh_process() {
    let Some(bin) = env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let device = env::var("BA_CCL_DEVICE").unwrap_or_else(|_| "CPU".into());
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut server = Live::new(&device);
    // Only one input changes at a time. Verify pixels independently, not
    // merely the sync counters (which would miss stale acceleration data).
    for (i, (orbit, shift, deform, tint, count)) in [
        (0., 0., 0., 0., 1000),
        (0.21, 0., 0., 0., 1000),
        (0.21, 0.06, 0., 0., 1000),
        (0.21, 0.06, 0.1, 0., 1000),
        (0.21, 0.06, 0.1, 0.4, 1000),
        (0.21, 0.06, 0.1, 0.4, 999),
        (0.21, 0.06, 0.1, 0.4, 1000),
    ]
    .into_iter()
    .enumerate()
    {
        let revision = i as u64 + 1;
        fixture::live(dir, revision, orbit, shift, deform, tint, count);
        server.send(dir, revision, 512, 512, &[64]);
        let frame = server.next();
        assert_eq!(frame["revision"], revision);
        assert_eq!(frame["samples_done"], 64);
        if i > 0 {
            assert_eq!(frame["meshes"], u32::from(i == 3));
            assert_eq!(frame["shaders"], u32::from(i == 4));
            assert_eq!(frame["camera"], u32::from(i == 1));
        }
        if device == "OPTIX" && matches!(i, 1 | 2) {
            assert_eq!(frame["vertex_bytes"], 0);
            assert_eq!(frame["blas_builds"], 0);
            assert_eq!(frame["tlas_refits"], u32::from(i == 2));
        }
        assert!(
            Command::new(&bin)
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("DYLD_LIBRARY_PATH")
                .current_dir(dir)
                .args([
                    "--scene",
                    "scene.bsg",
                    "--arena",
                    "scene.bin",
                    "--device",
                    &device,
                    "--out-png",
                    "fresh.png"
                ])
                .status()
                .unwrap()
                .success()
        );
        let reference = image::open(dir.join("fresh.png")).unwrap().to_rgba32f();
        let actual = image::DynamicImage::ImageRgba8(server.read(&frame).0).to_rgba32f();
        psnr(&actual, &reference, &format!("edit {revision}"));
    }
}

#[test]
fn attribute_and_shader_transitions_match_fresh_process() {
    let Some(bin) = env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let device = env::var("BA_CCL_DEVICE").unwrap_or_else(|_| "CPU".into());
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut server = Live::new(&device);
    for (i, (count, corner_normals, world_strength, extra, use_extra)) in [
        (2, true, 0., true, false),
        (2, false, 0., true, false),
        (2, false, 1., true, false),
        (2, false, 1., true, true),
        (2, false, 1., false, false),
        // Drop the last user of a distinct mesh and then bring it back.
        (1, false, 1., false, false),
        (2, false, 1., false, false),
    ]
    .into_iter()
    .enumerate()
    {
        let revision = i as u64 + 1;
        fixture::transition(
            dir,
            revision,
            count,
            corner_normals,
            world_strength,
            extra,
            use_extra,
        );
        server.send(dir, revision, 512, 512, &[64]);
        let frame = server.next();
        assert_eq!(frame["revision"], revision);
        assert_eq!(frame["samples_done"], 64);
        assert!(
            Command::new(&bin)
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("DYLD_LIBRARY_PATH")
                .current_dir(dir)
                .args([
                    "--scene",
                    "scene.bsg",
                    "--arena",
                    "scene.bin",
                    "--device",
                    &device,
                    "--out-png",
                    "fresh.png",
                ])
                .status()
                .unwrap()
                .success()
        );
        let reference = image::open(dir.join("fresh.png")).unwrap().to_rgba32f();
        let actual = image::DynamicImage::ImageRgba8(server.read(&frame).0).to_rgba32f();
        psnr(&actual, &reference, &format!("transition {revision}"));
    }
}

#[test]
fn revision_mismatch_fails_closed() {
    let Some(bin) = env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    fixture::live(dir.path(), 1, 0., 0., 0., 0., 0);
    let mut child = Command::new(bin)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .current_dir(dir.path())
        .args(["--serve", "stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        "{}",
        json!({"revision":2,"bsg_path":"scene.bsg",
      "arena_path":"scene.bin","width":16,"height":16,"cancel_previous":true,
      "progressive_samples":[1,5],"denoise_start_sample":1})
    )
    .unwrap();
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let error: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(
        error["error"]
            .as_str()
            .unwrap()
            .contains("revision mismatch")
    );
}

#[test]
fn cached_slab_corruption_fails_closed() {
    let Some(bin) = env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let registry =
        *blake3::Hash::from_hex("29455b3502884d207ee8a7609a5d27de6e958842b93cef3b6ce1824f56573524")
            .unwrap()
            .as_bytes();
    fixture::write(dir.path(), "cube", registry, false);
    let mut child = Command::new(bin)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .current_dir(dir.path())
        .args(["--serve", "stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let send = |input: &mut std::process::ChildStdin, revision| {
        writeln!(
            input,
            "{}",
            json!({"revision":revision,"bsg_path":"scene.bsg","arena_path":"scene.bin",
            "width":32,"height":32,"cancel_previous":true,
            "progressive_samples":[1,3],"denoise_start_sample":0})
        )
        .unwrap();
    };
    send(&mut stdin, 1);
    for spp in [1, 3] {
        let f: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
        assert_eq!(f["samples_done"], spp);
        assert_eq!(f["denoised"], false);
    }
    fixture::live(dir.path(), 2, 0., 0., 0., 0., 0);
    let descriptor = fs::read(dir.path().join("scene.bsg")).unwrap();
    let arena = dir.path().join("scene.bin");
    let mut bytes = fs::read(&arena).unwrap();
    let mut offset = 0;
    for entry in descriptor[128..].as_chunks::<64>().0 {
        if entry[32] == 13 && entry[34] == 7 {
            break;
        }
        let size = u64::from_le_bytes(entry[48..56].try_into().unwrap()) as usize;
        offset += size.max(1).next_multiple_of(64);
    }
    bytes[offset] ^= 1;
    fs::write(arena, bytes).unwrap();
    send(&mut stdin, 2);
    drop(stdin);
    let error: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
    assert!(error["error"].as_str().unwrap().contains("slab digest"));
    assert_eq!(child.wait().unwrap().code(), Some(1));
}

// A zero reference must not hit an uninitialized graph cache entry.
// The descriptor, reachability set and slab hashes are otherwise valid.
#[test]
fn null_material_is_not_a_cache_hit() {
    let Some(bin) = env::var_os("BA_CYCLES_WORKER") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    fixture::null_material(dir.path());
    let result = Command::new(bin)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .current_dir(dir.path())
        .args(["--scene", "scene.bsg", "--arena", "scene.bin", "--validate"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("null directory target"));
}
