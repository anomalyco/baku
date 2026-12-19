//! P-CCL: run with BA_CYCLES_WORKER pointing to the packaged executable.
//! BA_CYCLES_DEVICES=CPU,OPTIX exercises the full NVIDIA matrix.
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[path = "../../native/ba-cycles-worker/tests/fixture.rs"]
mod fixture;
#[path = "../../native/ba-cycles-worker/tests/oracle.rs"]
mod oracle;

fn mesh(fixture: &str) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    let mut xyz = vec![];
    let mut triangles = vec![];
    let mut uv = vec![];
    match fixture {
        "cube" => {
            for z in [-1., 1.] {
                for y in [-1., 1.] {
                    for x in [-1., 1.] {
                        xyz.extend([x, y, z]);
                    }
                }
            }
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
        }
        "plane" => {
            xyz.extend([-1., -1., 0., 1., -1., 0., 1., 1., 0., -1., 1., 0.]);
            triangles.extend([0, 1, 2, 0, 2, 3]);
            uv.extend([0., 0., 1., 0., 1., 1., 0., 0., 1., 1., 0., 1.]);
        }
        "grid" => {
            const N: i32 = 1600;
            xyz.reserve(((N + 1).pow(2) * 3) as usize);
            triangles.reserve((N * N * 6) as usize);
            for y in 0..=N {
                for x in 0..=N {
                    let a = y * (N + 1) + x;
                    let b = a + N + 1;
                    if x < N && y < N {
                        triangles.extend([a, a + 1, b + 1, a, b + 1, b]);
                    }
                    let x = 2. * x as f32 / N as f32 - 1.;
                    let y = 2. * y as f32 / N as f32 - 1.;
                    xyz.extend([x, y, 0.05 * (14. * x).cos() * (10. * y).sin()]);
                }
            }
        }
        "moon" => {
            use std::f32::consts::{PI, TAU};
            const N: i32 = 128;
            xyz.extend([0., 0., 1.]);
            for j in 1..N {
                let (r, z) = (PI * j as f32 / N as f32).sin_cos();
                for i in 0..2 * N {
                    let (y, x) = (TAU * i as f32 / (2 * N) as f32).sin_cos();
                    xyz.extend([x * r, y * r, z]);
                    let a = 1 + (j - 1) * 2 * N + i;
                    let b = 1 + (j - 1) * 2 * N + (i + 1) % (2 * N);
                    if j == 1 {
                        triangles.extend([0, a, b]);
                    }
                    if j == N - 1 {
                        triangles.extend([a, 1 + (N - 1) * 2 * N, b]);
                    } else {
                        triangles.extend([a, a + 2 * N, b + 2 * N, a, b + 2 * N, b]);
                    }
                }
            }
            xyz.extend([0., 0., -1.]);
        }
        _ => panic!("unknown fixture"),
    }
    for f in &mut xyz {
        if *f == 0. {
            *f = 0.;
        }
    }
    (xyz, triangles, uv)
}

const BSG_REGISTRY: &str = "d51791ef8508e3a4a45f4014baea6a4d97f95c0067e5331d6b3ac9853d3ad5b8";
const REGISTRY: &str = "fcb5f99e5bf13b511bdc18bd4d8b662765642b52ea2ba5b3231f2759e7f367b3";

#[test]
fn golden_descriptor() {
    let dir = tempfile::tempdir().unwrap();
    let registry = *blake3::Hash::from_hex(BSG_REGISTRY).unwrap().as_bytes();
    fixture::write(dir.path(), "cube", registry, false);
    for (name, expected) in [
        (
            "scene.bsg",
            "28911841d88aea18739a6dc6a8078bbf7655dee63e5a0d9fabc0eb2c2a510732",
        ),
        (
            "scene.bin",
            "a168f778983f3464886f649d457a0bf015a4b179d9499d12d229d97b98d76cfd",
        ),
    ] {
        let bytes = fs::read(dir.path().join(name)).unwrap();
        assert_eq!(blake3::hash(&bytes).to_hex().as_str(), expected);
    }
}

fn worker() -> Option<PathBuf> {
    if let Some(p) = env::var_os("BA_CYCLES_WORKER") {
        return Some(fs::canonicalize(p).unwrap());
    }
    let built = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../build/ba-cycles-worker/package")
        .join(format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX));
    built.is_file().then_some(built)
}

fn run(cmd: &mut Command) -> String {
    let out = cmd
        .env(
            "BA_START_NS",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
                .to_string(),
        )
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{cmd:?}: {} {stdout}", out.status);
    stdout.into_owned()
}

fn registry(worker: &Path) -> [u8; 32] {
    let json = run(Command::new(worker).arg("--dump-node-registry"));
    let registry: serde_json::Value = serde_json::from_str(&json).unwrap();
    let hash = registry["registry"].as_str().unwrap();
    assert_eq!(hash, REGISTRY, "Cycles socket ABI drifted");
    let bsdf = registry["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["name"] == "principled_bsdf")
        .unwrap();
    assert!(
        bsdf["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["name"] == "roughness" && s["type"] == "float" && s["default"] == 0.5)
    );
    *blake3::Hash::from_hex(BSG_REGISTRY).unwrap().as_bytes()
}

fn candidate(worker: &Path, dir: &Path) -> Command {
    let mut cmd = Command::new(worker);
    cmd.env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .current_dir(dir)
        .args(["--scene", "scene.bsg", "--arena", "scene.bin"]);
    cmd
}

#[test]
fn descriptor_and_refusals() {
    let Some(bin) = worker() else { return };
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let registry = registry(&bin);
    let root = fixture::write(dir, "cube", registry, false);
    let data = fs::read(dir.join("scene.bsg")).unwrap();
    let n = u32::from_le_bytes(data[24..28].try_into().unwrap());
    assert_eq!(data.len(), 128 + 64 * n as usize);
    assert_eq!(&data[32..64], root);
    let result = run(candidate(&bin, dir).arg("--validate"));
    let result: serde_json::Value = serde_json::from_str(&result).unwrap();
    assert_eq!(
        result["root"],
        blake3::Hash::from_bytes(root).to_hex().as_str()
    );
    assert_eq!(result["slabs"], n);
    let refuse = |reason: &str| {
        let out = candidate(&bin, dir)
            .args(["--out-exr", "bad.exr", "--out-png", "bad.png"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(reason), "{stderr}");
        assert!(!dir.join("bad.png").exists() && !dir.join("bad.exr").exists());
    };
    let save = |bytes: &[u8]| fs::write(dir.join("scene.bsg"), bytes).unwrap();
    save(&data[..data.len() - 1]);
    refuse("descriptor length");
    let mut bad = data.clone();
    bad[96] ^= 1;
    save(&bad);
    refuse("table digest");
    bad[8] = 1;
    save(&bad);
    refuse("required feature");
    save(&data);
    let mut arena = fs::read(dir.join("scene.bin")).unwrap();
    arena[0] ^= 1;
    fs::write(dir.join("scene.bin"), arena).unwrap();
    refuse("slab digest");
    fixture::write(dir, "cube", registry, true);
    refuse("unsupported shader node");
}

#[test]
fn legacy_child() {
    // One BlenderEngine per fresh process. The normal test run never initializes Blender.
    if let Ok(dir) = env::var("BA_CCL_ORACLE_DIR") {
        oracle::render(
            Path::new(&dir),
            &env::var("BA_CCL_FIXTURE").unwrap(),
            &env::var("BA_CCL_DEVICE").unwrap(),
            env::var("BA_CCL_DENOISE").unwrap() == "1",
        );
    }
}

fn compare(dir: &Path, kind: &str) -> bool {
    let load = |name: &str| image::open(dir.join(format!("{name}.{kind}"))).unwrap();
    let (oracle, candidate) = (load("oracle"), load("worker"));
    assert_eq!((oracle.width(), oracle.height()), (512, 512));
    assert_eq!((candidate.width(), candidate.height()), (512, 512));
    let linear = kind == "exr";
    let format = if linear {
        image::ColorType::Rgba32F
    } else {
        image::ColorType::Rgba8
    };
    assert_eq!(candidate.color(), format);
    assert_eq!(oracle.color(), format);
    let (a, b) = (oracle.to_rgba32f(), candidate.to_rgba32f());
    let mut peak = 1.0_f64;
    let mut max = 0.0_f64;
    let mut error = 0.0;
    let mut heatmap = image::RgbImage::new(a.width(), a.height());
    let mut varied = false;
    let first = a.get_pixel(0, 0);
    for ((a, b), heat) in a.pixels().zip(b.pixels()).zip(heatmap.pixels_mut()) {
        assert_eq!(a[3], b[3], "alpha mismatch");
        for c in 0..3 {
            assert!(a[c].is_finite() && b[c].is_finite());
            varied |= (a[c] - first[c]).abs() > 0.01;
            if linear {
                peak = peak.max(f64::from(a[c]).abs());
            }
            let delta = if linear {
                (f64::from(a[c]) - f64::from(b[c])).abs()
            } else {
                // Count display codes, avoiding the approximation of n/255 in f32.
                f64::from(((a[c] * 255.).round() - (b[c] * 255.).round()).abs()) / 255.
            };
            max = max.max(delta);
            error += delta * delta;
            heat[c] = (delta * 255. * 32.).round() as u8;
        }
    }
    assert!(varied);
    heatmap.save(dir.join(format!("diff-{kind}.png"))).unwrap();
    let psnr = 10.0 * (peak * peak * f64::from(a.width() * a.height() * 3) / error).log10();
    eprintln!(
        "{kind} peak={peak:.9} PSNR={psnr:.8} max={max:.10} codes={:.4}",
        max * 255.
    );
    psnr >= 60. && max <= if linear { 0.005 * peak } else { 2.0 / 255. }
}

#[test]
fn parity() {
    let Some(bin) = worker() else { return };
    let registry = registry(&bin);
    let temp = tempfile::tempdir().unwrap();
    let base = env::var_os("BA_CCL_RESULTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| temp.path().to_owned());
    let mut failed = Vec::new();
    for device in env::var("BA_CYCLES_DEVICES")
        .unwrap_or_else(|_| "CPU".into())
        .split(',')
    {
        for denoise in [false, true] {
            for name in ["cube", "grid", "moon", "plane"] {
                let label = format!("{name}-{device}-{}", u8::from(denoise));
                eprintln!("{label}");
                let dir = base.join(&label);
                fs::create_dir_all(&dir).unwrap();
                let dir = dir.canonicalize().unwrap();
                if name == "plane" {
                    image::RgbImage::from_fn(64, 64, |x, y| {
                        image::Rgb([
                            (4 * x) as u8,
                            (4 * y) as u8,
                            if (x / 8 + y / 8) % 2 == 0 { 64 } else { 224 },
                        ])
                    })
                    .save(dir.join("texture.png"))
                    .unwrap();
                }
                fixture::write(&dir, name, registry, false);
                run(Command::new(env::current_exe().unwrap())
                    .args(["--exact", "legacy_child", "--nocapture"])
                    .env("BA_CCL_ORACLE_DIR", &dir)
                    .env("BA_CCL_DEVICE", device)
                    .env("BA_CCL_FIXTURE", name)
                    .env("BA_CCL_DENOISE", if denoise { "1" } else { "0" }));
                let mut cmd = candidate(&bin, &dir);
                if denoise {
                    cmd.arg("--oidn");
                }
                run(cmd.args([
                    "--device",
                    device,
                    "--out-exr",
                    "worker.exr",
                    "--out-png",
                    "worker.png",
                ]));
                if !(compare(&dir, "exr") & compare(&dir, "png")) {
                    failed.push(label);
                }
            }
        }
    }
    assert!(failed.is_empty(), "parity failures: {failed:?}");
}
