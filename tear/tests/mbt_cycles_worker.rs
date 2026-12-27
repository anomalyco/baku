//! P-CCL: run with BA_CYCLES_WORKER pointing to the packaged executable.
//! BA_CYCLES_DEVICES=CPU,OPTIX exercises the full NVIDIA matrix.
use exr::prelude::*;
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[path = "support/cycles_fixture.rs"]
mod fixture;
#[path = "support/cycles_oracle.rs"]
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
        "moon" | "triangle" => {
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

const BSG_REGISTRY: &str = "29455b3502884d207ee8a7609a5d27de6e958842b93cef3b6ce1824f56573524";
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
    // Run the oracle in a fresh child process.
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

fn locate_worker() -> Option<PathBuf> {
    if let Some(p) = worker() {
        return Some(p);
    }
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    let exe = format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX);
    let mut candidates = vec![
        PathBuf::from(&home)
            .join(".local/share/baku/current/lib/cycles")
            .join(&exe),
        PathBuf::from(&home).join(".local/bin").join(&exe),
    ];
    if let Some(td) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let td = PathBuf::from(td);
        candidates.push(td.join("release").join(&exe));
        candidates.push(td.join("debug").join(&exe));
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives under repo root");
    candidates.push(root.join("target/release").join(&exe));
    candidates.push(root.join("target/debug").join(&exe));
    candidates.push(root.join("build/ba-cycles-worker/package").join(&exe));
    candidates
        .into_iter()
        .find_map(|p| p.is_file().then(|| fs::canonicalize(&p).unwrap_or(p)))
}

fn skip_without_worker(test: &str) -> Option<PathBuf> {
    let found = locate_worker();
    if found.is_none() {
        eprintln!(
            "skipping {test}: ba-cycles-worker not found (checked BA_CYCLES_WORKER, build/ba-cycles-worker/package, ~/.local/share/baku/current/lib/cycles, ~/.local/bin, and target/)"
        );
    }
    found
}

struct Exr {
    width: usize,
    height: usize,
    channels: BTreeMap<String, Vec<f32>>,
}

impl Exr {
    fn read(path: &Path) -> Self {
        assert!(path.is_file(), "expected EXR at {}", path.display());
        let img = read_first_flat_layer_from_file(path)
            .unwrap_or_else(|e| panic!("failed to read EXR {}: {e}", path.display()));
        let size = img.layer_data.size;
        let mut channels = BTreeMap::new();
        for ch in img.layer_data.channel_data.list {
            let values: Vec<f32> = ch.sample_data.values_as_f32().collect();
            assert_eq!(
                values.len(),
                size.x() * size.y(),
                "channel {} length mismatch in {}",
                ch.name,
                path.display()
            );
            channels.insert(ch.name.to_string(), values);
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

    fn assert_all_finite(&self, label: &str) {
        for (name, values) in &self.channels {
            for (i, &v) in values.iter().enumerate() {
                assert!(v.is_finite(), "{label}: non-finite {name}[{i}] = {v}");
            }
        }
    }

    fn mean_luma(&self, prefix: &str) -> f64 {
        let r = self.ch(&format!("{prefix}R"));
        let g = self.ch(&format!("{prefix}G"));
        let b = self.ch(&format!("{prefix}B"));
        let sum: f64 = (0..r.len())
            .map(|i| 0.2126 * r[i] as f64 + 0.7152 * g[i] as f64 + 0.0722 * b[i] as f64)
            .sum();
        sum / r.len() as f64
    }
}

fn extended_scene(dir: &Path, dims: [u32; 2], samples: u32, base_color: [f32; 3]) {
    fixture::extended(
        dir,
        fixture::Extended {
            nodes: vec![fixture::Node {
                id: 1,
                ty: "principled_bsdf",
                params: vec![
                    ("base_color", fixture::Value::Float3(base_color)),
                    ("roughness", fixture::Value::Float(0.5)),
                    ("metallic", fixture::Value::Float(0.0)),
                    ("alpha", fixture::Value::Float(1.0)),
                    ("coat", fixture::Value::Float(0.0)),
                    ("transmission", fixture::Value::Float(0.0)),
                    ("ior", fixture::Value::Float(1.0)),
                    ("emission_strength", fixture::Value::Float(0.0)),
                    ("emission_color", fixture::Value::Float3([0.0, 0.0, 0.0])),
                ],
            }],
            links: vec![fixture::Link {
                src: 1,
                output: "BSDF",
                dst: 0,
                input: "surface",
            }],
            dimensions: dims,
            asset: None,
            volume_padding: 0,
            revision: 1,
            samples,
        },
    );
}

fn write_uniform_emitter_bsg1(dir: &Path, width: u32, height: u32, samples: u32) {
    use ba_ffi::{
        BaCamera, BaPbr, BaStatus, ba_scene_add_mesh, ba_scene_assign, ba_scene_clear_lights,
        ba_scene_export_bsg1, ba_scene_free, ba_scene_new, ba_scene_pbr, ba_scene_shot,
        ba_scene_sky,
    };
    use std::ffi::CString;

    let last_error = || {
        // SAFETY: ba_last_error returns a valid NUL-terminated thread-local string.
        unsafe { std::ffi::CStr::from_ptr(ba_ffi::ba_last_error()) }
            .to_string_lossy()
            .into_owned()
    };
    let mut scene = 0u64;
    assert_eq!(
        unsafe { ba_scene_new(&mut scene) },
        BaStatus::Ok,
        "{}",
        last_error()
    );
    // A large emissive quad filling the whole camera view: zero-variance radiance.
    let xyz: [f32; 12] = [
        -10.0, 0.0, -10.0, //
        10.0, 0.0, -10.0, //
        10.0, 0.0, 10.0, //
        -10.0, 0.0, 10.0, //
    ];
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut mesh_id = 0u32;
    assert_eq!(
        unsafe {
            ba_scene_add_mesh(
                scene,
                c"Emitter".as_ptr(),
                xyz.as_ptr(),
                4,
                indices.as_ptr(),
                2,
                &mut mesh_id,
            )
        },
        BaStatus::Ok,
        "{}",
        last_error()
    );
    let pbr = BaPbr {
        base_color: [0.0, 0.0, 0.0],
        metallic: 0.0,
        roughness: 0.5,
        ior: 1.5,
        specular: 0.5,
        coat: 0.0,
        coat_roughness: 0.03,
        transmission: 0.0,
        sss: 0.0,
        aniso: 0.0,
        emission: [1.0, 0.25, 0.1],
        emission_strength: 5.0,
        volume_absorption_color: [1.0, 1.0, 1.0],
        volume_absorption_density: 0.0,
        volume_scatter_color: [1.0, 1.0, 1.0],
        volume_scatter_density: 0.0,
        volume_anisotropy: 0.0,
        thin_wall: 0,
        bump: 0.0,
        noise_scale: 5.0,
    };
    let mut material_id = 0u32;
    assert_eq!(
        unsafe { ba_scene_pbr(scene, c"Emit".as_ptr(), &pbr, &mut material_id) },
        BaStatus::Ok,
        "{}",
        last_error()
    );
    assert_eq!(
        ba_scene_assign(scene, mesh_id, material_id),
        BaStatus::Ok,
        "{}",
        last_error()
    );
    assert_eq!(
        ba_scene_clear_lights(scene),
        BaStatus::Ok,
        "{}",
        last_error()
    );
    assert_eq!(
        ba_scene_sky(scene, 0.0, 0.0, 0.0),
        BaStatus::Ok,
        "{}",
        last_error()
    );
    let camera = BaCamera {
        eye: [0.0, -5.0, 0.0],
        target: [0.0, 0.0, 0.0],
        lens_mm: 35.0,
        focus_m: 0.0,
        fstop: 0.0,
        shutter: 0.0,
        shutter_open: 0.0,
        shutter_close: 0.0,
        continuous: 0,
    };
    assert_eq!(
        unsafe { ba_scene_shot(scene, 0, c"Shot".as_ptr(), &camera) },
        BaStatus::Ok,
        "{}",
        last_error()
    );
    let bsg = CString::new(dir.join("scene.bsg").to_str().unwrap()).unwrap();
    let arena = CString::new(dir.join("scene.bin").to_str().unwrap()).unwrap();
    assert_eq!(
        unsafe {
            ba_scene_export_bsg1(scene, bsg.as_ptr(), arena.as_ptr(), width, height, samples)
        },
        BaStatus::Ok,
        "{}",
        last_error()
    );
    assert_eq!(
        unsafe { ba_scene_free(scene) },
        BaStatus::Ok,
        "{}",
        last_error()
    );
}

fn verify_png_matches_exr(path: &Path, exr: &Exr, label: &str) {
    let png = image::open(path)
        .unwrap_or_else(|e| panic!("open PNG {}: {e}", path.display()))
        .into_rgba8();
    assert_eq!(
        png.dimensions(),
        (exr.width as u32, exr.height as u32),
        "{label}: PNG/EXR dimensions differ"
    );
    let view =
        ba_imaging::view::DisplayView::new("AgX", "None", 0.0, 1.0).expect("AgX display view");
    let (r, g, b, a) = (
        exr.ch("beauty.R"),
        exr.ch("beauty.G"),
        exr.ch("beauty.B"),
        exr.ch("beauty.A"),
    );
    let mut max_rgb_code = 0i32;
    let mut max_alpha_code = 0i32;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for y in 0..exr.height {
        for x in 0..exr.width {
            let i = y * exr.width + x;
            let pixel = png.get_pixel(x as u32, y as u32).0;
            let alpha = a[i];
            assert!((0.0..=1.0).contains(&alpha), "{label}: alpha[{i}]={alpha}");
            let mut linear = [r[i], g[i], b[i]];
            // The worker's Combined pass is associated; PNG output is straight alpha.
            if alpha != 0.0 && alpha != 1.0 {
                linear = linear.map(|v| v / alpha);
            }
            let display = view.apply(linear);
            for (c, expected) in display.into_iter().enumerate() {
                let expected_code = (expected.clamp(0.0, 1.0) * 255.0).round() as i32;
                let delta = (expected_code - i32::from(pixel[c])).abs();
                max_rgb_code = max_rgb_code.max(delta);
                sum += f64::from(delta);
                count += 1;
            }
            let expected_alpha = (alpha * 255.0).round() as i32;
            max_alpha_code = max_alpha_code.max((expected_alpha - i32::from(pixel[3])).abs());
        }
    }
    let mae = sum / count as f64;
    eprintln!(
        "{label}: PNG/EXR max_rgb_code={max_rgb_code} mae={mae:.4} max_alpha_code={max_alpha_code}"
    );
    assert!(
        max_alpha_code <= 1,
        "{label}: PNG alpha drifts from EXR alpha by {max_alpha_code}/255"
    );
    assert!(
        max_rgb_code <= 3,
        "{label}: PNG RGB drifts from EXR display by {max_rgb_code}/255"
    );
    assert!(mae < 0.5, "{label}: PNG RGB MAE too high: {mae}");
}

#[test]
fn multilayer_aov_exr_depth_normal_albedo_invariants() {
    let Some(bin) = skip_without_worker("multilayer_aov_exr") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let assigned = [0.2, 0.5, 0.8];
    extended_scene(dir.path(), [160, 120], 4, assigned);
    run(candidate(&bin, dir.path()).args([
        "--device",
        "CPU",
        "--aovs",
        "beauty,depth,normal,albedo",
        "--out-exr",
        "multi.exr",
    ]));
    let exr = Exr::read(&dir.path().join("multi.exr"));
    assert_eq!((exr.width, exr.height), (160, 120));
    assert_eq!(
        exr.keys(),
        vec![
            "albedo.B", "albedo.G", "albedo.R", "beauty.A", "beauty.B", "beauty.G", "beauty.R",
            "depth", "normal.B", "normal.G", "normal.R",
        ]
    );
    exr.assert_all_finite("multilayer");
    let (w, h) = (exr.width, exr.height);
    let (cx, cy) = (w / 2, h / 2);
    let center = cy * w + cx;
    assert!(
        exr.mean_luma("beauty.") > 0.005,
        "multilayer beauty is black: {}",
        exr.mean_luma("beauty.")
    );

    // Depth: monotonic from near center to far silhouette; sky stays depth_bg.
    let depth = exr.ch("depth");
    let center_depth = depth[center];
    assert!(
        (4.5..5.5).contains(&center_depth),
        "center depth should be near the sphere front (~5), got {center_depth}"
    );
    let mut hit_count = 0usize;
    let mut far_depth = 0.0f32;
    for (i, &d) in depth.iter().enumerate() {
        assert!(d >= 0.0 && d.is_finite(), "depth[{i}]={d}");
        if d < 1000.0 {
            hit_count += 1;
            assert!(d > 4.0 && d < 8.0, "hit depth[{i}]={d}");
            far_depth = far_depth.max(d);
        } else {
            assert_eq!(
                d, 65504.0,
                "background depth[{i}] must be depth_bg, got {d}"
            );
        }
    }
    assert!(
        hit_count > w * h / 5,
        "expected a large sphere hit region, got {hit_count}"
    );
    assert!(
        hit_count < w * h * 4 / 5,
        "expected sky around the sphere, got {hit_count}"
    );
    assert!(
        far_depth > center_depth + 0.3,
        "depth must increase from near center {center_depth} to far silhouette {far_depth}"
    );
    for (label, xs) in [
        ("right", ((cx + 1)..w).collect::<Vec<_>>()),
        ("left", (0..cx).rev().collect::<Vec<_>>()),
    ] {
        let mut prev = center_depth;
        let mut seen = 0usize;
        for x in xs {
            let d = depth[cy * w + x];
            if d < 1000.0 {
                assert!(
                    d + 0.01 >= prev,
                    "depth not monotonic {label} at x={x}: {d} < {prev}"
                );
                prev = d;
                seen += 1;
            }
        }
        assert!(seen > 10, "too few hit pixels scanned {label}: {seen}");
    }

    // Normals: unit length on hit surfaces, facing camera, varying over the sphere.
    let (nr, ng, nb) = (exr.ch("normal.R"), exr.ch("normal.G"), exr.ch("normal.B"));
    let mut unit_hits = 0usize;
    for i in 0..w * h {
        for (name, values) in [("normal.R", nr), ("normal.G", ng), ("normal.B", nb)] {
            assert!(
                values[i].abs() <= 1.0,
                "{name}[{i}]={} out of [-1, 1]",
                values[i]
            );
        }
        if depth[i] < 1000.0 {
            let len = (nr[i] * nr[i] + ng[i] * ng[i] + nb[i] * nb[i]).sqrt();
            if (len - 1.0).abs() < 0.02 {
                unit_hits += 1;
            }
        }
    }
    assert!(
        unit_hits * 100 >= hit_count * 95,
        "only {unit_hits}/{hit_count} hit pixels have unit-length normals"
    );
    for y in (cy - 12)..=(cy + 12) {
        for x in (cx - 12)..=(cx + 12) {
            let i = y * w + x;
            assert!(
                depth[i] < 1000.0,
                "central normal pixel ({x},{y}) not on sphere"
            );
            let len = (nr[i] * nr[i] + ng[i] * ng[i] + nb[i] * nb[i]).sqrt();
            assert!((len - 1.0).abs() < 0.02, "normal length {len} at ({x},{y})");
        }
    }
    assert!(
        nb[center] > 0.9,
        "center normal should point at camera: {}",
        nb[center]
    );
    assert!(
        nr[cy * w + cx + 10] > 0.1,
        "right normal should have +X component"
    );
    assert!(
        ng[(cy - 10) * w + cx] > 0.1,
        "top normal should have +Y component"
    );

    // Albedo: bounded and equal to the assigned material base color on hits.
    let (ar, ag, ab) = (exr.ch("albedo.R"), exr.ch("albedo.G"), exr.ch("albedo.B"));
    for i in 0..w * h {
        for (name, values) in [("albedo.R", ar), ("albedo.G", ag), ("albedo.B", ab)] {
            assert!(
                (0.0..=1.0).contains(&values[i]),
                "{name}[{i}]={} out of [0, 1]",
                values[i]
            );
        }
    }
    for y in (cy - 12)..=(cy + 12) {
        for x in (cx - 12)..=(cx + 12) {
            let i = y * w + x;
            assert!(
                (ar[i] - assigned[0]).abs() < 0.03
                    && (ag[i] - assigned[1]).abs() < 0.03
                    && (ab[i] - assigned[2]).abs() < 0.03,
                "albedo at ({x},{y}) = [{}, {}, {}], expected {assigned:?}",
                ar[i],
                ag[i],
                ab[i]
            );
        }
    }
}

#[test]
fn film_transparent_alpha_parity_and_png_exr_parity() {
    let Some(bin) = skip_without_worker("film_transparent_alpha_parity") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let (w, h) = (96usize, 64usize);
    extended_scene(dir.path(), [w as u32, h as u32], 8, [0.2, 0.5, 0.8]);
    run(candidate(&bin, dir.path()).args([
        "--device",
        "CPU",
        "--aovs",
        "beauty,alpha",
        "--transparent-film",
        "--out-exr",
        "tf.exr",
        "--out-png",
        "tf.png",
    ]));
    run(candidate(&bin, dir.path()).args([
        "--device",
        "CPU",
        "--aovs",
        "beauty,alpha",
        "--out-exr",
        "op.exr",
        "--out-png",
        "op.png",
    ]));
    let tf = Exr::read(&dir.path().join("tf.exr"));
    let op = Exr::read(&dir.path().join("op.exr"));
    for (label, exr) in [("tf", &tf), ("op", &op)] {
        assert_eq!((exr.width, exr.height), (w, h), "{label} dimensions");
        assert_eq!(
            exr.keys(),
            vec!["alpha", "beauty.A", "beauty.B", "beauty.G", "beauty.R"]
        );
        exr.assert_all_finite(label);
        let alpha = exr.ch("alpha");
        let beauty_a = exr.ch("beauty.A");
        for i in 0..w * h {
            assert!(
                (0.0..=1.0).contains(&alpha[i]),
                "{label}: alpha[{i}]={}",
                alpha[i]
            );
            assert!(
                (alpha[i] - beauty_a[i]).abs() < 1e-6,
                "{label}: alpha[{i}]={} != beauty.A={}",
                alpha[i],
                beauty_a[i]
            );
        }
    }

    let oa = op.ch("alpha");
    assert!(
        oa.iter().all(|&a| (a - 1.0).abs() < 1e-4),
        "opaque film must have alpha 1 everywhere"
    );
    let ta = tf.ch("alpha");
    let corners = [0, w - 1, (h - 1) * w, h * w - 1];
    for idx in corners {
        assert!(
            ta[idx] <= 1e-4,
            "transparent film sky corner idx {idx} alpha={}",
            ta[idx]
        );
        let luma = 0.2126 * tf.ch("beauty.R")[idx]
            + 0.7152 * tf.ch("beauty.G")[idx]
            + 0.0722 * tf.ch("beauty.B")[idx];
        assert!(
            luma <= 0.02,
            "transparent film sky corner idx {idx} luma={luma}"
        );
    }
    let bg = ta.iter().filter(|&&a| a <= 1e-4).count();
    let partial = ta.iter().filter(|&&a| a > 0.05 && a < 0.95).count();
    let center = (h / 2) * w + w / 2;
    assert!(
        bg > w * h / 3,
        "expected mostly transparent sky, got {bg}/{}",
        w * h
    );
    assert!(
        partial > 0,
        "expected antialiased partial-alpha pixels at the sphere rim"
    );
    assert!(
        ta[center] >= 0.999,
        "sphere center should be opaque, alpha={}",
        ta[center]
    );
    assert!(
        ta.iter().any(|&a| a >= 0.999),
        "expected opaque foreground pixels"
    );

    let (tf_r, tf_g, tf_b) = (tf.ch("beauty.R"), tf.ch("beauty.G"), tf.ch("beauty.B"));
    let (op_r, op_g, op_b) = (op.ch("beauty.R"), op.ch("beauty.G"), op.ch("beauty.B"));
    let mut sum = 0.0f64;
    let mut n = 0usize;
    let mut max_diff = 0.0f32;
    for i in 0..w * h {
        if ta[i] >= 0.999 && oa[i] >= 0.999 {
            for (a, b) in [(tf_r[i], op_r[i]), (tf_g[i], op_g[i]), (tf_b[i], op_b[i])] {
                let d = (a - b).abs();
                sum += f64::from(d);
                max_diff = max_diff.max(d);
                n += 1;
            }
        }
    }
    assert!(n > 0, "no opaque foreground pixels compared");
    let mae = sum / n as f64;
    eprintln!("film_transparent foreground parity: mae={mae:.6} max_diff={max_diff:.6}");
    assert!(
        mae < 0.02,
        "foreground RGB differs between transparent/opaque film: mae={mae}"
    );
    assert!(max_diff < 0.1, "foreground RGB max difference {max_diff}");
    assert!(
        tf.mean_luma("beauty.") > 0.01,
        "transparent film foreground is black"
    );
    assert!(
        op.ch("beauty.R")[0] > 0.02,
        "opaque film sky should show world color, got {}",
        op.ch("beauty.R")[0]
    );

    verify_png_matches_exr(&dir.path().join("tf.png"), &tf, "tf");
    verify_png_matches_exr(&dir.path().join("op.png"), &op, "op");
}

#[test]
fn oidn_toggle_tiny_resolution_and_device_errors_are_clean() {
    let Some(bin) = skip_without_worker("oidn_toggle_tiny_resolution") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    extended_scene(dir.path(), [16, 12], 4, [0.2, 0.5, 0.8]);
    run(candidate(&bin, dir.path()).args(["--device", "CPU", "--out-exr", "noisy.exr"]));
    run(candidate(&bin, dir.path()).args(["--device", "CPU", "--oidn", "--out-exr", "oidn.exr"]));
    let noisy = Exr::read(&dir.path().join("noisy.exr"));
    let oidn = Exr::read(&dir.path().join("oidn.exr"));
    for (label, exr) in [("noisy", &noisy), ("oidn", &oidn)] {
        assert_eq!((exr.width, exr.height), (16, 12), "{label} dimensions");
        assert_eq!(exr.keys(), vec!["A", "B", "G", "R"]);
        exr.assert_all_finite(label);
        assert!(exr.mean_luma("") > 0.005, "{label} rendered black");
        for &a in exr.ch("A") {
            assert!((0.0..=1.0).contains(&a), "{label} alpha={a}");
        }
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for ch in ["R", "G", "B"] {
        let (a, b) = (noisy.ch(ch), oidn.ch(ch));
        for i in 0..a.len() {
            sum += f64::from((a[i] - b[i]).abs());
            count += 1;
        }
    }
    let mae = sum / count as f64;
    let noisy_luma = noisy.mean_luma("");
    let oidn_luma = oidn.mean_luma("");
    eprintln!("oidn 16x12: mae={mae:.6} luma {noisy_luma:.5} -> {oidn_luma:.5}");
    assert!(
        mae > 1e-4,
        "--oidn left the noisy frame unchanged (mae={mae})"
    );
    assert!(
        (0.7..=1.3).contains(&(oidn_luma / noisy_luma)),
        "OIDN drifted mean luma too far: {noisy_luma} -> {oidn_luma}"
    );

    for dims in [[1u32, 1u32], [2, 2]] {
        let tiny = tempfile::tempdir().unwrap();
        extended_scene(tiny.path(), dims, 4, [0.2, 0.5, 0.8]);
        run(candidate(&bin, tiny.path()).args(["--device", "CPU", "--out-exr", "noisy.exr"]));
        run(candidate(&bin, tiny.path()).args([
            "--device",
            "CPU",
            "--oidn",
            "--out-exr",
            "oidn.exr",
        ]));
        for name in ["noisy.exr", "oidn.exr"] {
            let exr = Exr::read(&tiny.path().join(name));
            assert_eq!(
                (exr.width, exr.height),
                (dims[0] as usize, dims[1] as usize),
                "{name} dims {dims:?}"
            );
            exr.assert_all_finite(name);
            assert!(
                exr.mean_luma("") > 0.0,
                "{name} at {dims:?} returned a black frame"
            );
        }
    }

    // Invalid device name with --oidn fails cleanly and writes no partial outputs.
    let out = candidate(&bin, dir.path())
        .args([
            "--device",
            "BOGUS",
            "--oidn",
            "--out-exr",
            "bad.exr",
            "--out-png",
            "bad.png",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "worker accepted invalid device");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("unsupported device"),
        "unexpected invalid-device error: {stderr}"
    );
    assert!(
        !dir.path().join("bad.exr").exists() && !dir.path().join("bad.png").exists(),
        "failed worker left partial output files"
    );

    // A known device type that is not present on this machine must also fail cleanly.
    let listed = Command::new(&bin)
        .arg("--list-devices")
        .output()
        .expect("worker --list-devices");
    assert!(listed.status.success());
    let stdout = String::from_utf8_lossy(&listed.stdout);
    let available = stdout
        .lines()
        .find_map(|line| line.strip_prefix("devices="))
        .expect("worker --list-devices must report devices=");
    if let Some(device) = ["ONEAPI", "HIP", "METAL", "OPTIX", "CUDA"]
        .into_iter()
        .find(|device| !available.split(',').any(|seen| seen.trim() == *device))
    {
        let out = candidate(&bin, dir.path())
            .args(["--device", device, "--oidn", "--out-exr", "unavailable.exr"])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "worker accepted unavailable device {device}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("requested device unavailable"),
            "unexpected unavailable-device error for {device}: {stderr}"
        );
        assert!(
            !dir.path().join("unavailable.exr").exists(),
            "failed unavailable-device render left an output file"
        );
    }
}

#[test]
fn oidn_preserves_zero_noise_one_pixel_uniform_emitter() {
    let Some(bin) = skip_without_worker("oidn_one_pixel_uniform_emitter") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    write_uniform_emitter_bsg1(dir.path(), 1, 1, 4);
    run(candidate(&bin, dir.path()).args(["--device", "CPU", "--out-exr", "noisy.exr"]));
    run(candidate(&bin, dir.path()).args(["--device", "CPU", "--oidn", "--out-exr", "oidn.exr"]));
    let noisy = Exr::read(&dir.path().join("noisy.exr"));
    let oidn = Exr::read(&dir.path().join("oidn.exr"));
    assert_eq!((noisy.width, noisy.height), (1, 1));
    assert_eq!((oidn.width, oidn.height), (1, 1));
    noisy.assert_all_finite("noisy 1x1");
    oidn.assert_all_finite("oidn 1x1");
    assert_eq!(noisy.keys(), vec!["A", "B", "G", "R"]);
    assert_eq!(oidn.keys(), vec!["A", "B", "G", "R"]);
    for (ch, expected) in [("R", 5.0f32), ("G", 1.25), ("B", 0.5)] {
        let raw = noisy.ch(ch)[0];
        assert!(
            (raw - expected).abs() <= expected * 0.02,
            "uniform emitter noisy {ch}={raw}, expected {expected}"
        );
        let denoised = oidn.ch(ch)[0];
        let rel = (denoised - expected).abs() / expected;
        assert!(
            rel <= 0.1,
            "OIDN corrupted zero-noise 1x1 uniform emission {ch}: noisy={raw} oidn={denoised} expected={expected}"
        );
    }
    assert!((noisy.ch("A")[0] - 1.0).abs() < 1e-4);
    assert!((oidn.ch("A")[0] - 1.0).abs() < 1e-4);
}
