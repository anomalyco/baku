//! End-to-end Tear coverage for the fast CPU + GPU `preview_raster` pipeline
//! (`WORKBENCH` and `WIREFRAME`), `BKU1` binary render RPCs, `ba run --preset`,
//! Blood `Film.engine`, and multi-frame persistent buffer reuse.
//!
//! Zero JSON: this test uses only packed binary `BKU1` RPCs, CLI flags, and
//! direct Rust APIs.
//!
//! Environment knobs:
//! - `REQUIRE_PREVIEW_GPU=1`: panic instead of skipping GPU tests when no
//!   hardware GPU preview adapter is available.
//! - `REQUIRE_BLOOD_HOST=1`: panic instead of skipping pure-Blood host tests
//!   when `dist/blood-host/` binaries (or the `blood` compiler) are absent.
//! - `BAKU_DAEMON_BIN` / `RUST_DAEMON`, `BA_NATIVE_CLI` / `RUST_BA`: override
//!   Rust `ba-daemon` and `ba` binary paths.
//! - `BLOOD_BA`, `BLOOD_DAEMON`, `BLOOD_LIB`, `BLOOD_BIN`: override pure-Blood
//!   host artifact and compiler paths.
//! - `BA_CYCLES_WORKER`: optional Cycles worker for `engine = 0` cache-isolation
//!   checks in `BKU1` tests.

use std::{
    env,
    f32::consts::{PI, TAU},
    fs,
    io::{BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::{Arc, Mutex, PoisonError},
    time::Instant,
};

use ba_core::{
    bmesh::{Face, Mesh},
    dom::{Kind, NativeEngine, ResetSpec},
    preview_raster::{
        self, Backend, Camera, Device, Frame, PreparedMesh, PreparedScene, Preset, Projection,
        Settings, Shading,
    },
};
use ba_fluid_gpu::gpu_context::gpu_instance_probe_count;
use ba_imaging::{COLOR_INTEROP_ID_ATTR, LIN_REC709_SCENE};
use ba_supervisor::{DaemonLauncher, SessionManager};
use ba_ui_rpc::binary::{Call, Frame as BkuFrame, Response};
use exr::prelude::{AttributeValue, Text, read_first_flat_layer_from_file};
use glam::Vec3;

const LIB_EXT: &str = if cfg!(target_os = "macos") {
    "dylib"
} else {
    "so"
};

const NONEXISTENT_CYCLES_WORKER: &str = "/nonexistent/ba-cycles-worker";

/// Serializes in-process GPU preview calls and `gpu_instance_probe_count()` /
/// `gpu_stats()` / `release_idle()` observations within this test binary so
/// parallel tests cannot perturb each other's counters or release live state.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn env_flag(key: &str) -> bool {
    env::var_os(key).is_some_and(|v| !v.is_empty() && v != "0")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives directly under repo root")
        .to_path_buf()
}

/// Short `/tmp/mpr-XXXXXX` directory on Unix so `AF_UNIX` `sun_path` stays well
/// under platform length limits (104 bytes on macOS).
fn short_tempdir() -> tempfile::TempDir {
    let mut builder = tempfile::Builder::new();
    builder.prefix("mpr-");
    if cfg!(unix) {
        builder
            .tempdir_in("/tmp")
            .expect("create short /tmp/mpr-* tempdir")
    } else {
        builder.tempdir().expect("create mpr-* tempdir")
    }
}

fn env_path(key: &str, default: PathBuf) -> PathBuf {
    env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or(default)
}

fn find_rust_bin(env_keys: &[&str], name: &str) -> Option<PathBuf> {
    for &key in env_keys {
        if let Some(raw) = env::var_os(key).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(&raw);
            assert!(p.is_file(), "{key} points to missing file: {}", p.display());
            return Some(fs::canonicalize(&p).unwrap_or(p));
        }
    }
    let exe = format!("{name}{}", env::consts::EXE_SUFFIX);
    let root = repo_root();
    let mut dirs = Vec::new();
    if let Some(td) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let td = PathBuf::from(td);
        dirs.push(td.join("release"));
        dirs.push(td.join("debug"));
    }
    dirs.push(root.join("target/release"));
    dirs.push(root.join("target/debug"));
    for d in dirs {
        let cand = d.join(&exe);
        if cand.is_file() {
            return Some(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    None
}

fn find_cycles_worker() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("BA_CYCLES_WORKER").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&raw);
        assert!(
            p.is_file(),
            "BA_CYCLES_WORKER points to missing file: {}",
            p.display()
        );
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    if let Ok(p) = ba_core::cycles_live::discover_worker(&[])
        && p.is_file()
    {
        return Some(fs::canonicalize(&p).unwrap_or(p));
    }
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    let exe = format!("ba-cycles-worker{}", env::consts::EXE_SUFFIX);
    let cand = PathBuf::from(home)
        .join(".local/share/baku/current/lib/cycles")
        .join(exe);
    cand.is_file()
        .then(|| fs::canonicalize(&cand).unwrap_or(cand))
}

fn find_blood_bin() -> Option<PathBuf> {
    if let Some(p) = env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(pb) = ba_commands::blood_compile::discover_blood()
        && pb.is_file()
    {
        return Some(pb);
    }
    if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
        let cand = PathBuf::from(home).join(".local/share/blood-0.0.23/blood");
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join("blood");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

struct BloodHost {
    ba: PathBuf,
    daemon: PathBuf,
    lib_dir: PathBuf,
}

impl BloodHost {
    fn locate(test_id: &str) -> Option<Self> {
        let root = repo_root();
        let ba = env_path("BLOOD_BA", root.join("dist/blood-host/bin/ba"));
        let daemon = env_path("BLOOD_DAEMON", root.join("dist/blood-host/bin/ba-daemon"));
        let lib = env_path(
            "BLOOD_LIB",
            root.join(format!("dist/blood-host/lib/libba_ffi.{LIB_EXT}")),
        );
        let mut missing = Vec::new();
        if !ba.is_file() {
            missing.push(format!("BLOOD_BA={}", ba.display()));
        }
        if !daemon.is_file() {
            missing.push(format!("BLOOD_DAEMON={}", daemon.display()));
        }
        if !lib.is_file() {
            missing.push(format!("BLOOD_LIB={}", lib.display()));
        }
        if !missing.is_empty() {
            if env_flag("REQUIRE_BLOOD_HOST") {
                panic!(
                    "{test_id}: REQUIRE_BLOOD_HOST is set, missing artifacts: {}",
                    missing.join(", ")
                );
            }
            eprintln!("skipping {test_id}: missing {}", missing.join(", "));
            return None;
        }
        let lib_dir = lib
            .parent()
            .expect("BLOOD_LIB has parent directory")
            .to_path_buf();
        Some(Self {
            ba: fs::canonicalize(&ba).unwrap_or(ba),
            daemon: fs::canonicalize(&daemon).unwrap_or(daemon),
            lib_dir: fs::canonicalize(&lib_dir).unwrap_or(lib_dir),
        })
    }
}

fn prepend_env_path(key: &str, dir: &Path) -> String {
    match env::var(key) {
        Ok(existing) if !existing.is_empty() => format!("{}:{existing}", dir.display()),
        _ => dir.display().to_string(),
    }
}

fn require_gpu_or_skip(label: &str) -> bool {
    if preview_raster::gpu_available() {
        return true;
    }
    if env_flag("REQUIRE_PREVIEW_GPU") {
        panic!(
            "{label}: REQUIRE_PREVIEW_GPU=1 is set, but no hardware GPU preview adapter is available"
        );
    }
    eprintln!("skipping {label}: no hardware GPU");
    false
}

// ---------------------------------------------------------------------------
// Deterministic geometry builders
// ---------------------------------------------------------------------------

/// Append a UV sphere made of authored quads (plus triangle pole caps) with
/// outward CCW winding in right-handed Y-up coordinates.
/// Produces `2 * (rings - 1) * sectors` triangles after triangulation.
fn add_uv_sphere(
    mesh: &mut Mesh,
    center: Vec3,
    radius: f32,
    rings: usize,
    sectors: usize,
    smooth: bool,
) {
    assert!(rings >= 3 && sectors >= 3);
    let base = mesh.positions.len();
    let top = base;
    mesh.positions.push(center + Vec3::new(0.0, radius, 0.0));

    let ring_start = mesh.positions.len();
    for r in 1..rings {
        let theta = PI * (r as f32) / (rings as f32);
        let (sin_t, cos_t) = theta.sin_cos();
        for s in 0..sectors {
            let phi = TAU * (s as f32) / (sectors as f32);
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
    let bot = mesh.positions.len();
    mesh.positions.push(center + Vec3::new(0.0, -radius, 0.0));

    let ring_idx = |r: usize, s: usize| ring_start + r * sectors + (s % sectors);
    let push_face = |mesh: &mut Mesh, verts: &[usize]| {
        let mut f = Face::new(verts.iter().copied());
        f.smooth = smooth;
        mesh.faces.push(f);
    };

    // Top pole cap (triangles).
    for s in 0..sectors {
        push_face(mesh, &[top, ring_idx(0, s + 1), ring_idx(0, s)]);
    }
    // Middle bands (authored quads so wireframe hides internal diagonals).
    for r in 0..(rings - 2) {
        for s in 0..sectors {
            push_face(
                mesh,
                &[
                    ring_idx(r, s),
                    ring_idx(r, s + 1),
                    ring_idx(r + 1, s + 1),
                    ring_idx(r + 1, s),
                ],
            );
        }
    }
    // Bottom pole cap (triangles).
    let last = rings - 2;
    for s in 0..sectors {
        push_face(mesh, &[bot, ring_idx(last, s), ring_idx(last, s + 1)]);
    }
}

fn add_quad(mesh: &mut Mesh, corners: [Vec3; 4], smooth: bool) {
    let base = mesh.positions.len();
    mesh.positions.extend_from_slice(&corners);
    let mut f = Face::new([base, base + 1, base + 2, base + 3]);
    f.smooth = smooth;
    mesh.faces.push(f);
}

/// ~10k-triangle deterministic multi-sphere + single-sided authored quad scene.
fn build_parity_scene() -> PreparedScene {
    let mut mesh = Mesh::default();
    // 3 * 2 * (36 - 1) * 48 = 10,080 triangles from authored quads + pole caps.
    add_uv_sphere(&mut mesh, Vec3::new(-1.6, 0.0, 0.0), 0.85, 36, 48, true);
    add_uv_sphere(&mut mesh, Vec3::new(0.0, 0.3, -0.4), 1.0, 36, 48, true);
    add_uv_sphere(&mut mesh, Vec3::new(1.6, -0.1, 0.2), 0.75, 36, 48, true);
    // Single-sided flat authored floor quad (2 triangles).
    add_quad(
        &mut mesh,
        [
            Vec3::new(-2.2, -1.25, 1.2),
            Vec3::new(2.2, -1.25, 1.2),
            Vec3::new(2.2, -1.25, -1.2),
            Vec3::new(-2.2, -1.25, -1.2),
        ],
        false,
    );
    let prepared = Arc::new(PreparedMesh::from_bmesh(&mesh).expect("prepare parity mesh"));
    let scene = PreparedScene::from_mesh(prepared);
    assert_eq!(scene.triangle_count(), 10_082);
    scene
}

/// Single-sided authored quad in the XY plane (`[-1, 1]^2, z = 0`).
fn build_single_quad_scene() -> PreparedScene {
    let mut mesh = Mesh::default();
    add_quad(
        &mut mesh,
        [
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 1.0, 0.0),
        ],
        false,
    );
    let prepared = Arc::new(PreparedMesh::from_bmesh(&mesh).expect("prepare quad mesh"));
    PreparedScene::from_mesh(prepared)
}

/// ~102k-triangle deterministic scene in a single `PreparedMesh` for orbit
/// throughput and persistent GPU buffer reuse checks.
fn build_orbit_scene_100k() -> PreparedScene {
    let mut mesh = Mesh::default();
    // 3 * 2 * (101 - 1) * 170 = 102,000 triangles.
    add_uv_sphere(&mut mesh, Vec3::new(-1.8, 0.0, 0.0), 0.9, 101, 170, true);
    add_uv_sphere(&mut mesh, Vec3::new(0.0, 0.25, -0.2), 1.1, 101, 170, true);
    add_uv_sphere(&mut mesh, Vec3::new(1.8, -0.1, 0.1), 0.85, 101, 170, true);
    let prepared = Arc::new(PreparedMesh::from_bmesh(&mesh).expect("prepare 100k mesh"));
    let scene = PreparedScene::from_mesh(prepared);
    assert!(scene.triangle_count() >= 100_000);
    scene
}

// ---------------------------------------------------------------------------
// Parity & image/EXR assertion helpers
// ---------------------------------------------------------------------------

struct ParityMetrics {
    mae: f64,
    psnr: f64,
    within_2_lsb: f64,
    depth_median: f32,
    depth_p99: f32,
}

fn compare_frames(cpu: &Frame, gpu: &Frame) -> ParityMetrics {
    assert_eq!((cpu.width, cpu.height), (gpu.width, gpu.height));
    assert_eq!(cpu.rgba.len(), gpu.rgba.len());
    assert_eq!(cpu.depth.len(), gpu.depth.len());

    let n = cpu.rgba.len();
    let mut abs_sum = 0.0f64;
    let mut sq_sum = 0.0f64;
    let mut close_px = 0usize;

    for (a, b) in cpu.rgba.iter().zip(gpu.rgba.iter()) {
        let mut max_d = 0u8;
        for c in 0..4 {
            let d = a[c].abs_diff(b[c]);
            max_d = max_d.max(d);
            let df = f64::from(d);
            abs_sum += df;
            sq_sum += df * df;
        }
        if max_d <= 2 {
            close_px += 1;
        }
    }

    let chans = (n * 4) as f64;
    let mae = abs_sum / chans;
    let mse = sq_sum / chans;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    };
    let within_2_lsb = (close_px as f64) / (n as f64);

    // Interior axial depth error: pixels where both CPU and GPU (and all four
    // cardinal neighbors) are finite, excluding 1-px silhouette boundaries.
    let (w, h) = (cpu.width, cpu.height);
    let mut depth_errs = Vec::new();
    if w >= 3 && h >= 3 && cpu.depth.len() == n {
        let both_finite = |idx: usize| cpu.depth[idx].is_finite() && gpu.depth[idx].is_finite();
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = y * w + x;
                if both_finite(idx)
                    && both_finite(idx - 1)
                    && both_finite(idx + 1)
                    && both_finite(idx - w)
                    && both_finite(idx + w)
                {
                    depth_errs.push((cpu.depth[idx] - gpu.depth[idx]).abs());
                }
            }
        }
    }
    depth_errs.sort_by(f32::total_cmp);
    let (depth_median, depth_p99) = if depth_errs.is_empty() {
        (0.0, 0.0)
    } else {
        let med = depth_errs[depth_errs.len() / 2];
        let p99_idx = ((depth_errs.len() - 1) * 99) / 100;
        (med, depth_errs[p99_idx])
    };

    ParityMetrics {
        mae,
        psnr,
        within_2_lsb,
        depth_median,
        depth_p99,
    }
}

fn assert_parity(
    label: &str,
    cpu: &Frame,
    gpu: &Frame,
    max_mae: f64,
    min_psnr: f64,
    min_within_2: f64,
) {
    let m = compare_frames(cpu, gpu);
    eprintln!(
        "[parity] {label:<34} MAE={:.4} PSNR={:.2} dB <=2LSB={:.3}% depth_err(med={:.3e}, p99={:.3e})",
        m.mae,
        m.psnr,
        m.within_2_lsb * 100.0,
        m.depth_median,
        m.depth_p99
    );
    assert!(m.mae < max_mae, "{label}: MAE {:.4} >= {max_mae}", m.mae);
    assert!(
        m.psnr > min_psnr,
        "{label}: PSNR {:.2} dB <= {min_psnr} dB",
        m.psnr
    );
    assert!(
        m.within_2_lsb > min_within_2,
        "{label}: pixels within <=2 LSB {:.3}% <= {:.1}%",
        m.within_2_lsb * 100.0,
        min_within_2 * 100.0
    );
}

fn assert_transparent_alpha(label: &str, frame: &Frame) {
    assert_eq!(frame.rgba.len(), frame.depth.len(), "{label}: depth len");
    let mut bg = 0usize;
    let mut fg = 0usize;
    for (px, &z) in frame.rgba.iter().zip(frame.depth.iter()) {
        if z.is_finite() {
            assert_eq!(px[3], 255, "{label}: foreground pixel must have alpha 255");
            fg += 1;
        } else {
            assert_eq!(px[3], 0, "{label}: background pixel must have alpha 0");
            bg += 1;
        }
    }
    assert!(bg > 0, "{label}: expected at least one background pixel");
    assert!(fg > 0, "{label}: expected at least one foreground pixel");
}

fn assert_png(path: &Path, expected_size: [u32; 2]) -> image::RgbaImage {
    assert!(path.is_file(), "expected PNG at {}", path.display());
    let data = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        data.starts_with(b"\x89PNG\r\n\x1a\n"),
        "invalid PNG signature at {}",
        path.display()
    );
    let img = image::load_from_memory(&data)
        .unwrap_or_else(|e| panic!("decode PNG {}: {e}", path.display()))
        .to_rgba8();
    assert_eq!(
        [img.width(), img.height()],
        expected_size,
        "PNG dimensions mismatch for {}",
        path.display()
    );
    img
}

fn assert_beauty_exr(
    path: &Path,
    expected_size: [u32; 2],
    check_color_interop: bool,
    expect_transparent: Option<bool>,
) {
    assert!(path.is_file(), "expected EXR at {}", path.display());
    let img = read_first_flat_layer_from_file(path)
        .unwrap_or_else(|e| panic!("read EXR {}: {e}", path.display()));
    let size = img.layer_data.size;
    assert_eq!(
        [size.x() as u32, size.y() as u32],
        expected_size,
        "EXR dimensions mismatch for {}",
        path.display()
    );

    let names: Vec<String> = img
        .layer_data
        .channel_data
        .list
        .iter()
        .map(|ch| ch.name.to_string())
        .collect();
    assert_eq!(
        names,
        vec!["beauty.A", "beauty.B", "beauty.G", "beauty.R"],
        "unexpected EXR channels in {}",
        path.display()
    );

    if check_color_interop {
        let got = img
            .layer_data
            .attributes
            .other
            .get(&Text::from(COLOR_INTEROP_ID_ATTR));
        let want = AttributeValue::Text(Text::from(LIN_REC709_SCENE));
        assert_eq!(
            got,
            Some(&want),
            "expected {COLOR_INTEROP_ID_ATTR}={LIN_REC709_SCENE} in {}",
            path.display()
        );
    }

    let mut rgb_sum = 0.0f64;
    let mut saw_alpha_zero = false;
    let mut saw_alpha_one = false;
    let mut all_alpha_one = true;

    for ch in &img.layer_data.channel_data.list {
        let name = ch.name.to_string();
        let is_alpha = name == "beauty.A";
        for v in ch.sample_data.values_as_f32() {
            assert!(
                v.is_finite(),
                "non-finite {name} sample in {}",
                path.display()
            );
            assert!(
                v >= 0.0,
                "negative scene-linear {name} sample {v} in {}",
                path.display()
            );
            if is_alpha {
                if v == 0.0 {
                    saw_alpha_zero = true;
                }
                if (v - 1.0).abs() <= 1e-4 {
                    saw_alpha_one = true;
                } else {
                    all_alpha_one = false;
                }
            } else {
                rgb_sum += f64::from(v);
            }
        }
    }
    assert!(
        rgb_sum > 0.0,
        "expected non-black RGB in {}",
        path.display()
    );

    match expect_transparent {
        Some(true) => {
            assert!(
                saw_alpha_zero,
                "expected transparent background alpha 0.0 in {}",
                path.display()
            );
            assert!(
                saw_alpha_one,
                "expected opaque foreground alpha 1.0 in {}",
                path.display()
            );
        }
        Some(false) => {
            assert!(
                all_alpha_one,
                "expected opaque alpha 1.0 everywhere in {}",
                path.display()
            );
        }
        None => {}
    }
}

fn min_and_median_ms(samples: &[f64]) -> (f64, f64) {
    assert!(!samples.is_empty());
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let min = sorted[0];
    let mid = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    };
    (min, median)
}

// ---------------------------------------------------------------------------
// Area 1: CPU determinism / no-GPU-probe + CPU vs GPU visual parity
// ---------------------------------------------------------------------------

#[test]
fn preview_raster_cpu_determinism_and_no_gpu_probe() {
    let scene = build_parity_scene();
    let quad = build_single_quad_scene();
    let cam = Camera {
        eye: Vec3::new(0.0, 1.2, 6.5),
        target: Vec3::ZERO,
        up: Vec3::Y,
        projection: Projection::Perspective {
            vertical_fov: 45f32.to_radians(),
        },
        near: 0.05,
        far: 100.0,
        ..Default::default()
    };
    let wb_settings = Settings {
        width: 320,
        height: 180,
        preset: Preset::Workbench,
        shading: Shading::Clay,
        ..Default::default()
    };
    let wire_settings = Settings {
        preset: Preset::Wireframe,
        ..wb_settings
    };

    // Hold GPU_LOCK so concurrent GPU tests in this binary cannot increment
    // `gpu_instance_probe_count()` while we verify `Device::Cpu` never probes.
    let (wb1, wb2, wb_no_depth, wire) = {
        let _guard = lock_gpu();
        let probe_before = gpu_instance_probe_count();

        let (wb1, b1) =
            preview_raster::render_scene_opts(&scene, cam, wb_settings, Device::Cpu, true)
                .expect("cpu wb1");
        let (wb2, b2) =
            preview_raster::render_scene_opts(&scene, cam, wb_settings, Device::Cpu, true)
                .expect("cpu wb2");
        let (wb_no_depth, b3) =
            preview_raster::render_scene_opts(&scene, cam, wb_settings, Device::Cpu, false)
                .expect("cpu wb no depth");
        let (wire, b4) =
            preview_raster::render_scene_opts(&scene, cam, wire_settings, Device::Cpu, true)
                .expect("cpu wire");

        let probe_after = gpu_instance_probe_count();
        assert_eq!(
            probe_after, probe_before,
            "Device::Cpu must never probe or initialize a GPU instance"
        );
        assert_eq!(
            [b1, b2, b3, b4],
            [Backend::Cpu; 4],
            "Device::Cpu must report Backend::Cpu"
        );
        (wb1, wb2, wb_no_depth, wire)
    };

    // Bit-exact determinism.
    assert_eq!(
        wb1, wb2,
        "CPU preview rasterizer must be bit-exact deterministic"
    );
    // Wireframe shares exact depth with Workbench while altering RGBA ink.
    assert_eq!(
        wire.depth, wb1.depth,
        "wireframe depth must match workbench depth"
    );
    assert_ne!(
        wire.rgba, wb1.rgba,
        "wireframe RGBA must differ from workbench RGBA"
    );
    // need_depth = false skips depth allocation and keeps RGBA identical.
    assert!(
        wb_no_depth.depth.is_empty(),
        "need_depth=false must return empty depth"
    );
    assert_eq!(
        wb_no_depth.rgba, wb1.rgba,
        "need_depth=false must preserve RGBA"
    );

    // Transparent film: alpha 0 on background, alpha 255 on foreground.
    let transp_settings = Settings {
        background: [0, 0, 0, 0],
        ..wb_settings
    };
    let (transp, _) =
        preview_raster::render_scene_opts(&scene, cam, transp_settings, Device::Cpu, true)
            .expect("cpu transparent");
    assert_transparent_alpha("cpu_transparent", &transp);

    // Single-sided quad is visible from both front (+Z) and back (-Z).
    let q_settings = Settings {
        width: 128,
        height: 128,
        preset: Preset::Workbench,
        shading: Shading::Flat,
        background: [0, 0, 0, 0],
        ..Default::default()
    };
    for z in [5.0f32, -5.0f32] {
        let q_cam = Camera {
            eye: Vec3::new(0.0, 0.0, z),
            target: Vec3::ZERO,
            up: Vec3::Y,
            projection: Projection::Orthographic { height: 4.0 },
            near: 0.1,
            far: 50.0,
            ..Default::default()
        };
        let (qf, _) =
            preview_raster::render_scene_opts(&quad, q_cam, q_settings, Device::Cpu, true)
                .expect("cpu quad side");
        let center = 64 * 128 + 64;
        assert!(qf.depth[center].is_finite(), "quad unseen from z={z}");
        assert_eq!(qf.rgba[center][3], 255, "quad center alpha from z={z}");
        assert_eq!(qf.rgba[0][3], 0, "quad corner alpha from z={z}");
    }
}

#[test]
fn preview_raster_cpu_vs_gpu_parity() {
    let _guard = lock_gpu();
    if !require_gpu_or_skip("GPU parity") {
        return;
    }

    let scene = build_parity_scene();
    let persp = Camera {
        eye: Vec3::new(0.0, 1.2, 6.5),
        target: Vec3::ZERO,
        up: Vec3::Y,
        projection: Projection::Perspective {
            vertical_fov: 45f32.to_radians(),
        },
        near: 0.05,
        far: 100.0,
        ..Default::default()
    };
    let ortho = Camera {
        projection: Projection::Orthographic { height: 5.0 },
        ..persp
    };

    // Verify Device::Auto selects Backend::Gpu when a hardware GPU is available.
    let base = Settings {
        width: 640,
        height: 360,
        preset: Preset::Workbench,
        shading: Shading::Clay,
        ..Default::default()
    };
    let (auto_frame, auto_backend) =
        preview_raster::render_scene_opts(&scene, persp, base, Device::Auto, true)
            .expect("auto render");
    assert_eq!(auto_backend, Backend::Gpu, "Device::Auto should pick GPU");
    let (gpu_base, gpu_backend) =
        preview_raster::render_scene_opts(&scene, persp, base, Device::Gpu, true)
            .expect("gpu base render");
    assert_eq!(gpu_backend, Backend::Gpu);
    assert_eq!(
        auto_frame.rgba, gpu_base.rgba,
        "Auto and Gpu RGBA should match"
    );

    // Verify GPU need_depth = false matches need_depth = true RGBA and returns empty depth.
    let (gpu_no_depth, nd_backend) =
        preview_raster::render_scene_opts(&scene, persp, base, Device::Gpu, false)
            .expect("gpu no-depth render");
    assert_eq!(nd_backend, Backend::Gpu);
    assert!(
        gpu_no_depth.depth.is_empty(),
        "GPU need_depth=false must return empty depth"
    );
    assert_eq!(
        gpu_no_depth.rgba, gpu_base.rgba,
        "GPU need_depth=false RGBA must match need_depth=true"
    );

    // Workbench: Flat, Clay (smooth), Matcap (smooth) across perspective & orthographic.
    for (proj_name, cam) in [("persp", persp), ("ortho", ortho)] {
        for (shade_name, shading) in [
            ("flat", Shading::Flat),
            ("clay", Shading::Clay),
            ("matcap", Shading::Matcap),
        ] {
            let settings = Settings {
                preset: Preset::Workbench,
                shading,
                ..base
            };
            let (cpu, cb) =
                preview_raster::render_scene_opts(&scene, cam, settings, Device::Cpu, true)
                    .expect("cpu workbench");
            let (gpu, gb) =
                preview_raster::render_scene_opts(&scene, cam, settings, Device::Gpu, true)
                    .expect("gpu workbench");
            assert_eq!((cb, gb), (Backend::Cpu, Backend::Gpu));
            assert_parity(
                &format!("workbench/{shade_name}/{proj_name}"),
                &cpu,
                &gpu,
                2.0,
                28.0,
                0.98,
            );
        }
    }

    // Wireframe: Flat and Clay at 640x360.
    for (shade_name, shading) in [("flat", Shading::Flat), ("clay", Shading::Clay)] {
        let settings = Settings {
            preset: Preset::Wireframe,
            shading,
            ..base
        };
        let (cpu, _) =
            preview_raster::render_scene_opts(&scene, persp, settings, Device::Cpu, true)
                .expect("cpu wireframe");
        let (gpu, gb) =
            preview_raster::render_scene_opts(&scene, persp, settings, Device::Gpu, true)
                .expect("gpu wireframe");
        assert_eq!(gb, Backend::Gpu);
        assert_parity(
            &format!("wireframe/{shade_name}/persp"),
            &cpu,
            &gpu,
            4.0,
            22.0,
            0.95,
        );
    }

    // Workbench transparent film (background = [0, 0, 0, 0]).
    let transp_settings = Settings {
        background: [0, 0, 0, 0],
        ..base
    };
    let (cpu_t, _) =
        preview_raster::render_scene_opts(&scene, persp, transp_settings, Device::Cpu, true)
            .expect("cpu transparent");
    let (gpu_t, gb_t) =
        preview_raster::render_scene_opts(&scene, persp, transp_settings, Device::Gpu, true)
            .expect("gpu transparent");
    assert_eq!(gb_t, Backend::Gpu);
    assert_transparent_alpha("gpu_transparent", &gpu_t);
    assert_parity(
        "workbench/clay/transparent",
        &cpu_t,
        &gpu_t,
        2.0,
        28.0,
        0.98,
    );

    // Workbench 2x2 SSAA.
    let ssaa_settings = Settings { ssaa: true, ..base };
    let (cpu_s, _) =
        preview_raster::render_scene_opts(&scene, persp, ssaa_settings, Device::Cpu, true)
            .expect("cpu ssaa");
    let (gpu_s, gb_s) =
        preview_raster::render_scene_opts(&scene, persp, ssaa_settings, Device::Gpu, true)
            .expect("gpu ssaa");
    assert_eq!(gb_s, Backend::Gpu);
    assert_parity("workbench/clay/ssaa2x2", &cpu_s, &gpu_s, 1.5, 30.0, 0.98);

    // Single-sided quad viewed from both sides + zero internal diagonal ink on GPU wireframe.
    let quad = build_single_quad_scene();
    let qw = 128usize;
    let q_wb_settings = Settings {
        width: qw,
        height: qw,
        preset: Preset::Workbench,
        shading: Shading::Flat,
        ..Default::default()
    };
    let q_wire_settings = Settings {
        preset: Preset::Wireframe,
        ..q_wb_settings
    };
    for (side, z) in [("front", 5.0f32), ("back", -5.0f32)] {
        let q_cam = Camera {
            eye: Vec3::new(0.0, 0.0, z),
            target: Vec3::ZERO,
            up: Vec3::Y,
            projection: Projection::Orthographic { height: 4.0 },
            near: 0.1,
            far: 50.0,
            ..Default::default()
        };
        let (cpu_q, _) =
            preview_raster::render_scene_opts(&quad, q_cam, q_wb_settings, Device::Cpu, true)
                .expect("cpu quad");
        let (gpu_q_wb, _) =
            preview_raster::render_scene_opts(&quad, q_cam, q_wb_settings, Device::Gpu, true)
                .expect("gpu quad wb");
        assert_parity(
            &format!("quad/workbench/{side}"),
            &cpu_q,
            &gpu_q_wb,
            2.0,
            28.0,
            0.98,
        );

        let (gpu_q_wire, _) =
            preview_raster::render_scene_opts(&quad, q_cam, q_wire_settings, Device::Gpu, true)
                .expect("gpu quad wire");
        // Center 5x5 patch lies directly across the quad's triangulation diagonal.
        let mid = qw / 2;
        for y in (mid - 2)..=(mid + 2) {
            for x in (mid - 2)..=(mid + 2) {
                let idx = y * qw + x;
                assert_eq!(
                    gpu_q_wire.rgba[idx], gpu_q_wb.rgba[idx],
                    "GPU quad wireframe ({side}) inked internal diagonal at ({x}, {y})"
                );
                assert_ne!(
                    &gpu_q_wire.rgba[idx][..3],
                    &q_wire_settings.ink,
                    "GPU quad wireframe ({side}) has ink at center ({x}, {y})"
                );
            }
        }
        // Confirm the outer authored left edge (around x = qw / 4, y = mid) is inked.
        let edge_inked = ((qw / 4 - 2)..=(qw / 4 + 2)).any(|x| {
            let px = gpu_q_wire.rgba[mid * qw + x];
            px[0].abs_diff(q_wire_settings.ink[0]) <= 2
                && px[1].abs_diff(q_wire_settings.ink[1]) <= 2
                && px[2].abs_diff(q_wire_settings.ink[2]) <= 2
        });
        assert!(
            edge_inked,
            "GPU quad wireframe ({side}) should ink outer border edge"
        );
    }

    // release_idle() clears GPU state and a subsequent GPU render succeeds cleanly.
    preview_raster::release_idle();
    let (after_release, b_after) =
        preview_raster::render_scene_opts(&scene, persp, base, Device::Gpu, true)
            .expect("gpu render after release_idle");
    assert_eq!(b_after, Backend::Gpu);
    assert_eq!(
        after_release.rgba, gpu_base.rgba,
        "GPU render after release_idle must match prior output"
    );
}

// ---------------------------------------------------------------------------
// Area 2: BKU1 0x10 RenderFrame & 0x1a RenderSequence (Rust + pure-Blood)
// ---------------------------------------------------------------------------

struct SessionGuard {
    manager: SessionManager,
    name: String,
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        let _ = self.manager.stop_with(&self.name, true);
    }
}

fn start_daemon(
    daemon: &Path,
    lib_dir: Option<&Path>,
    runtime_dir: &Path,
    frame_store: &Path,
    cycles_worker: Option<&Path>,
    name: &str,
) -> SessionGuard {
    let sdk = repo_root().join("bindings/blood");
    let mut manager = SessionManager::new(Some(runtime_dir.to_path_buf()), Default::default());
    manager.set_init_gpu(false);
    let worker_val = cycles_worker
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| NONEXISTENT_CYCLES_WORKER.to_owned());
    let mut launcher = DaemonLauncher::new(daemon)
        .env("BA_OFFLINE", "1")
        .env("BAKU_GPU", "0")
        .env("BAKU_FRAME_STORE", frame_store)
        .env("BA_CYCLES_WORKER", worker_val)
        .env("BAKU_BLOOD_SDK", &sdk);
    if let Some(dir) = lib_dir {
        launcher = launcher
            .env("LD_LIBRARY_PATH", prepend_env_path("LD_LIBRARY_PATH", dir))
            .env(
                "DYLD_LIBRARY_PATH",
                prepend_env_path("DYLD_LIBRARY_PATH", dir),
            );
    }
    manager.set_daemon_launcher(launcher);
    let _client = manager.ensure_running(name).expect("start ba-daemon");
    SessionGuard {
        manager,
        name: name.to_owned(),
    }
}

fn open_blend_via_cli(
    ba: &Path,
    daemon: &Path,
    lib_dir: Option<&Path>,
    runtime_dir: &Path,
    session: &str,
    blend_path: &Path,
) {
    let mut cmd = Command::new(ba);
    cmd.args(["--session", session, "--no-start", "session.open", "--path"])
        .arg(blend_path)
        .env("BAKU_RUNTIME_DIR", runtime_dir)
        .env("BAKU_DAEMON_BIN", daemon)
        .env("BA_OFFLINE", "1")
        .env("BAKU_GPU", "0")
        .env_remove("BAKU_SESSION")
        .env_remove("BAKU_TOKEN");
    if let Some(dir) = lib_dir {
        cmd.env("LD_LIBRARY_PATH", prepend_env_path("LD_LIBRARY_PATH", dir))
            .env(
                "DYLD_LIBRARY_PATH",
                prepend_env_path("DYLD_LIBRARY_PATH", dir),
            );
    }
    let out = cmd.output().expect("spawn ba session.open");
    assert!(
        out.status.success(),
        "ba session.open failed ({})\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn bku1_call(rt: &Path, session: &str, id: u32, call: &Call) -> Response {
    let (mut sock, token) =
        ba_supervisor::session::observe_socket(rt, session).expect("connect BKU1 socket");
    let wire = call
        .request(id, Some(&token), None)
        .expect("encode BKU1 call");
    sock.write_all(&wire).expect("write BKU1 call");
    sock.flush().expect("flush BKU1 call");
    let mut reader = BufReader::new(sock);
    loop {
        let frame = BkuFrame::read(&mut reader, id).expect("read BKU1 frame");
        if !matches!(frame.response, Response::Heartbeat {}) {
            return frame.response;
        }
    }
}

#[test]
fn bku1_rejects_unknown_engine_tag_4() {
    let bad_frame = Call::RenderFrame {
        session: "s".into(),
        frame: 1,
        width: 32,
        height: 32,
        percentage: 100,
        samples: 1,
        engine: 4,
        device: 1,
        file_format: 0,
        film_transparent: false,
        camera: None,
        scene: None,
        passes: vec![],
        path: None,
        use_cache: false,
    };
    assert!(
        bad_frame.request(1, None, None).is_err(),
        "Call::RenderFrame with engine=4 must be rejected by Call::request"
    );

    let bad_seq = Call::RenderSequence {
        session: "s".into(),
        start: None,
        end: None,
        step: None,
        frames: vec![1],
        width: 32,
        height: 32,
        percentage: 100,
        samples: 1,
        engine: 4,
        device: 1,
        file_format: 0,
        film_transparent: false,
        camera: None,
        scene: None,
        passes: vec![],
        output_dir: None,
        use_cache: false,
    };
    assert!(
        bad_seq.request(2, None, None).is_err(),
        "Call::RenderSequence with engine=4 must be rejected by Call::request"
    );
}

fn run_bku1_preview_suite(label: &str, ba: &Path, daemon: &Path, lib_dir: Option<&Path>) {
    let tmp = short_tempdir();
    let root = tmp.path();
    let rt = root.join("rt");
    let store = root.join("store");
    let session = "mpr";
    let cycles_worker = find_cycles_worker();

    let factory_path = root.join("factory.blend");
    let factory_bytes = ResetSpec {
        width: 32,
        height: 32,
        samples: 1,
        fps: 24,
        factory: true,
    }
    .encode()
    .expect("encode factory.blend");
    fs::write(&factory_path, factory_bytes).expect("write factory.blend");

    let _guard = start_daemon(
        daemon,
        lib_dir,
        &rt,
        &store,
        cycles_worker.as_deref(),
        session,
    );
    open_blend_via_cli(ba, daemon, lib_dir, &rt, session, &factory_path);

    let mut next_id = 1u32;
    let mut alloc_id = || {
        let id = next_id;
        next_id += 1;
        id
    };

    let gen0 = match bku1_call(
        &rt,
        session,
        alloc_id(),
        &Call::SessionInfo {
            session: session.into(),
            want_digest: false,
            camera: None,
        },
    ) {
        Response::SessionInfo {
            producer_generation,
            scene,
            ..
        } => {
            assert_eq!(scene, "Scene", "{label}: expected factory Scene");
            producer_generation
        }
        other => panic!("{label}: expected SessionInfo, got {other:?}"),
    };

    // 1. Uncached 0x10 RenderFrame: engine 2/3 x PNG (0) / OPEN_EXR (1), device AUTO (0) & CPU (1).
    for (engine, device) in [(2u8, 0u8), (2u8, 1u8), (3u8, 0u8), (3u8, 1u8)] {
        for (file_format, ext) in [(0u8, "png"), (1u8, "exr")] {
            let dst = root.join(format!("rf_e{engine}_d{device}.{ext}"));
            let resp = bku1_call(
                &rt,
                session,
                alloc_id(),
                &Call::RenderFrame {
                    session: session.into(),
                    frame: 1,
                    width: 32,
                    height: 32,
                    percentage: 100,
                    samples: 1,
                    engine,
                    device,
                    file_format,
                    film_transparent: false,
                    camera: Some("Camera".into()),
                    scene: Some("Scene".into()),
                    passes: vec![],
                    path: Some(dst.to_string_lossy().into_owned()),
                    use_cache: false,
                },
            );
            match resp {
                Response::RenderFrame {
                    path,
                    frame,
                    width,
                    height,
                    file_format: got_fmt,
                    bytes,
                    producer_generation,
                    cached,
                } => {
                    assert_eq!(path, dst.to_string_lossy(), "{label}");
                    assert_eq!((frame, width, height, got_fmt), (1, 32, 32, file_format));
                    assert!(bytes > 0, "{label}: empty output");
                    assert_eq!(
                        producer_generation, gen0,
                        "{label}: preview must not bump gen"
                    );
                    assert!(!cached, "{label}: uncached call reported cached=true");
                    if file_format == 0 {
                        let _ = assert_png(Path::new(&path), [32, 32]);
                    } else {
                        assert_beauty_exr(Path::new(&path), [32, 32], true, Some(false));
                    }
                }
                other => panic!(
                    "{label}: expected RenderFrame (engine={engine} dev={device} fmt={file_format}), got {other:?}"
                ),
            }
        }
    }

    // 2. film_transparent = true on both PNG and OPEN_EXR (engine = 2).
    for (file_format, ext) in [(0u8, "png"), (1u8, "exr")] {
        let dst = root.join(format!("rf_transp.{ext}"));
        let resp = bku1_call(
            &rt,
            session,
            alloc_id(),
            &Call::RenderFrame {
                session: session.into(),
                frame: 1,
                width: 64,
                height: 64,
                percentage: 100,
                samples: 1,
                engine: 2,
                device: 1,
                file_format,
                film_transparent: true,
                camera: Some("Camera".into()),
                scene: Some("Scene".into()),
                passes: vec![],
                path: Some(dst.to_string_lossy().into_owned()),
                use_cache: false,
            },
        );
        match resp {
            Response::RenderFrame { path, bytes, .. } => {
                assert!(bytes > 0);
                if file_format == 0 {
                    let img = assert_png(Path::new(&path), [64, 64]);
                    assert!(
                        img.pixels().any(|p| p.0[3] == 0),
                        "{label}: transparent PNG missing alpha=0 background"
                    );
                    assert!(
                        img.pixels().any(|p| p.0[3] == 255),
                        "{label}: transparent PNG missing alpha=255 foreground"
                    );
                } else {
                    assert_beauty_exr(Path::new(&path), [64, 64], true, Some(true));
                }
            }
            other => panic!("{label}: expected transparent RenderFrame, got {other:?}"),
        }
    }

    // 3. 0x1a RenderSequence: engine 2/3 x PNG/OPEN_EXR, cache hit/miss & distinct digests.
    let seq_call = |engine: u8, device: u8, file_format: u8, frames: Vec<i32>, dir: &Path| {
        Call::RenderSequence {
            session: session.into(),
            start: None,
            end: None,
            step: None,
            frames,
            width: 32,
            height: 32,
            percentage: 100,
            samples: 1,
            engine,
            device,
            file_format,
            film_transparent: false,
            camera: Some("Camera".into()),
            scene: Some("Scene".into()),
            passes: vec![],
            output_dir: Some(dir.to_string_lossy().into_owned()),
            use_cache: true,
        }
    };

    let mut run_seq = |engine: u8, file_format: u8, expect_cached: bool| -> String {
        let dir = root.join(format!("seq_e{engine}_f{file_format}"));
        let resp = bku1_call(
            &rt,
            session,
            alloc_id(),
            &seq_call(engine, 1, file_format, vec![1, 2], &dir),
        );
        match resp {
            Response::RenderSequence {
                sequence_digest,
                producer_generation,
                cached_count,
                rendered_count,
                frames,
            } => {
                assert_eq!(producer_generation, gen0, "{label}");
                assert_eq!(sequence_digest.len(), 64, "{label}");
                assert_eq!(frames.len(), 2, "{label}");
                if expect_cached {
                    assert_eq!(
                        (cached_count, rendered_count),
                        (2, 0),
                        "{label}: engine={engine} fmt={file_format} expected full cache hit"
                    );
                    assert!(frames.iter().all(|f| f.cached));
                } else {
                    assert_eq!(
                        (cached_count, rendered_count),
                        (0, 2),
                        "{label}: engine={engine} fmt={file_format} expected cache miss"
                    );
                    assert!(frames.iter().all(|f| !f.cached));
                }
                for f in &frames {
                    let p = Path::new(&f.path);
                    if file_format == 0 {
                        let _ = assert_png(p, [32, 32]);
                    } else {
                        assert_beauty_exr(p, [32, 32], true, Some(false));
                    }
                }
                sequence_digest
            }
            other => panic!(
                "{label}: expected RenderSequence (engine={engine} fmt={file_format}), got {other:?}"
            ),
        }
    };

    let wb_png_digest = run_seq(2, 0, false);
    assert_eq!(run_seq(2, 0, true), wb_png_digest);
    let wf_png_digest = run_seq(3, 0, false);
    assert_eq!(run_seq(3, 0, true), wf_png_digest);
    assert_ne!(
        wb_png_digest, wf_png_digest,
        "{label}: PNG digests must differ"
    );

    let wb_exr_digest = run_seq(2, 1, false);
    assert_eq!(run_seq(2, 1, true), wb_exr_digest);
    let wf_exr_digest = run_seq(3, 1, false);
    assert_eq!(run_seq(3, 1, true), wf_exr_digest);
    assert_ne!(
        wb_exr_digest, wf_exr_digest,
        "{label}: EXR digests must differ"
    );

    // 4. 0x10 RenderFrame with use_cache=true hits the cached frame from 0x1a.
    for engine in [2u8, 3u8] {
        for (file_format, ext) in [(0u8, "png"), (1u8, "exr")] {
            let dst = root.join(format!("hit_e{engine}_f{file_format}.{ext}"));
            let resp = bku1_call(
                &rt,
                session,
                alloc_id(),
                &Call::RenderFrame {
                    session: session.into(),
                    frame: 1,
                    width: 32,
                    height: 32,
                    percentage: 100,
                    samples: 1,
                    engine,
                    device: 1,
                    file_format,
                    film_transparent: false,
                    camera: Some("Camera".into()),
                    scene: Some("Scene".into()),
                    passes: vec![],
                    path: Some(dst.to_string_lossy().into_owned()),
                    use_cache: true,
                },
            );
            match resp {
                Response::RenderFrame {
                    path,
                    bytes,
                    cached,
                    producer_generation,
                    ..
                } => {
                    assert!(bytes > 0);
                    assert_eq!(producer_generation, gen0);
                    assert!(
                        cached,
                        "{label}: 0x10 use_cache=true should hit 0x1a cache (engine={engine} fmt={file_format})"
                    );
                    if file_format == 0 {
                        let _ = assert_png(Path::new(&path), [32, 32]);
                    } else {
                        assert_beauty_exr(Path::new(&path), [32, 32], true, Some(false));
                    }
                }
                other => panic!("{label}: expected cached RenderFrame, got {other:?}"),
            }
        }
    }

    // Also verify 0x1a with device = 0 (AUTO).
    let auto_dir = root.join("seq_auto");
    match bku1_call(
        &rt,
        session,
        alloc_id(),
        &seq_call(2, 0, 0, vec![3], &auto_dir),
    ) {
        Response::RenderSequence { frames, .. } => {
            assert_eq!(frames.len(), 1);
            let _ = assert_png(Path::new(&frames[0].path), [32, 32]);
        }
        other => panic!("{label}: expected AUTO RenderSequence, got {other:?}"),
    }

    // 5. Cache isolation from engine = 0 (CYCLES) when ba-cycles-worker is available.
    if cycles_worker.is_some() {
        let cycles_dir = root.join("seq_cycles_exr");
        let resp = bku1_call(
            &rt,
            session,
            alloc_id(),
            &seq_call(0, 1, 1, vec![1], &cycles_dir),
        );
        match resp {
            Response::RenderSequence {
                sequence_digest,
                cached_count,
                rendered_count,
                frames,
                ..
            } => {
                assert_eq!(
                    (cached_count, rendered_count),
                    (0, 1),
                    "{label}: Cycles must miss preview cache"
                );
                assert_eq!(frames.len(), 1);
                assert!(
                    !frames[0].cached,
                    "{label}: Cycles frame must not be cached"
                );
                assert_ne!(
                    sequence_digest, wb_exr_digest,
                    "{label}: Cycles digest == Workbench"
                );
                assert_ne!(
                    sequence_digest, wf_exr_digest,
                    "{label}: Cycles digest == Wireframe"
                );
            }
            other => panic!("{label}: expected Cycles RenderSequence, got {other:?}"),
        }

        // 0x10 Cycles PNG on frame 1 (already cached for engines 2 and 3) must also miss.
        let cycles_png = root.join("cycles_f1.png");
        let rf = bku1_call(
            &rt,
            session,
            alloc_id(),
            &Call::RenderFrame {
                session: session.into(),
                frame: 1,
                width: 32,
                height: 32,
                percentage: 100,
                samples: 1,
                engine: 0,
                device: 1,
                file_format: 0,
                film_transparent: false,
                camera: Some("Camera".into()),
                scene: Some("Scene".into()),
                passes: vec![],
                path: Some(cycles_png.to_string_lossy().into_owned()),
                use_cache: true,
            },
        );
        match rf {
            Response::RenderFrame { cached, bytes, .. } => {
                assert!(bytes > 0);
                assert!(!cached, "{label}: Cycles 0x10 must miss preview PNG cache");
            }
            other => panic!("{label}: expected Cycles RenderFrame, got {other:?}"),
        }
    } else {
        eprintln!("skipping {label} Cycles cache-isolation check: ba-cycles-worker not found");
    }
}

#[test]
fn bku1_preview_render_rust_daemon() {
    let (Some(ba), Some(daemon)) = (
        find_rust_bin(&["BA_NATIVE_CLI", "RUST_BA"], "ba"),
        find_rust_bin(&["BAKU_DAEMON_BIN", "RUST_DAEMON"], "ba-daemon"),
    ) else {
        eprintln!("skipping bku1_preview_render_rust_daemon: Rust ba or ba-daemon not built");
        return;
    };
    run_bku1_preview_suite("rust", &ba, &daemon, None);
}

#[test]
fn bku1_preview_render_blood_daemon() {
    let Some(host) = BloodHost::locate("bku1_preview_render_blood_daemon") else {
        return;
    };
    run_bku1_preview_suite("blood-host", &host.ba, &host.daemon, Some(&host.lib_dir));
}

// ---------------------------------------------------------------------------
// Area 3: `ba run --preset` and Blood `Film.engine` (Rust + pure-Blood)
// ---------------------------------------------------------------------------

fn run_ba_no_cycles(
    ba: &Path,
    daemon: &Path,
    lib_dir: Option<&Path>,
    blood_bin: &Path,
    runtime_dir: &Path,
    cfg_dir: &Path,
    work_dir: &Path,
    args: &[&str],
) -> Output {
    let sdk = repo_root().join("bindings/blood");
    let mut cmd = Command::new(ba);
    cmd.current_dir(work_dir)
        .args(args)
        .env("BAKU_RUNTIME_DIR", runtime_dir)
        .env("BAKU_DAEMON_BIN", daemon)
        .env("BAKU_BLOOD_SDK", &sdk)
        .env("BA_BLOOD_BIN", blood_bin)
        .env("XDG_CONFIG_HOME", cfg_dir)
        .env("BA_OFFLINE", "1")
        .env("BAKU_GPU", "0")
        // `ba-daemon`'s `seed_cycles_env()` ignores an invalid worker path at
        // startup, so setting a nonexistent path proves preview never spawns Cycles.
        .env("BA_CYCLES_WORKER", NONEXISTENT_CYCLES_WORKER)
        .env_remove("BA_CORE_CYCLES_WORKER")
        .env_remove("BA_CCL_WORKER")
        .env_remove("BAKU_SESSION")
        .env_remove("BAKU_TOKEN")
        .env_remove("BA_NATIVE");
    if let Some(dir) = blood_bin.parent() {
        cmd.env("PATH", prepend_env_path("PATH", dir));
    }
    if let Some(dir) = lib_dir {
        cmd.env("LD_LIBRARY_PATH", prepend_env_path("LD_LIBRARY_PATH", dir))
            .env(
                "DYLD_LIBRARY_PATH",
                prepend_env_path("DYLD_LIBRARY_PATH", dir),
            );
    }
    cmd.output().expect("spawn ba")
}

fn assert_ok(label: &str, step: &str, out: &Output) {
    assert!(
        out.status.success(),
        "{label} [{step}] failed ({})\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn run_ba_preset_and_film_suite(
    label: &str,
    ba: &Path,
    daemon: &Path,
    lib_dir: Option<&Path>,
    blood_bin: &Path,
) {
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let work = tmp.path().join("work");
    fs::create_dir_all(&rt).unwrap();
    fs::create_dir_all(&cfg).unwrap();
    fs::create_dir_all(&work).unwrap();

    let scene_script = work.join("scene.blood");
    fs::write(
        &scene_script,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.05, 0.06, 0.08)?
    let mat = s.material("Clay", baku.pbr(0.7, 0.65, 0.6, 0.0, 0.5))?
    let _ = s.box("Hero", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.0)?.mat(mat)?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "S1",
        camera: baku.camera(35.0).at(2.0, -4.0, 1.8).look_at(0.0, 0.0, 0.0),
    })?
}
"#,
    )
    .unwrap();
    let scene_str = scene_script.to_str().unwrap();

    // 1. --preset workbench --preview --render wb_preview.png (default preview size 400x400).
    let out = run_ba_no_cycles(
        ba,
        daemon,
        lib_dir,
        blood_bin,
        &rt,
        &cfg,
        &work,
        &[
            "run",
            scene_str,
            "--preset",
            "workbench",
            "--preview",
            "--render",
            "wb_preview.png",
            "--no-qa",
        ],
    );
    assert_ok(label, "preset workbench --preview", &out);
    let _ = assert_png(&work.join("wb_preview.png"), [400, 400]);

    // 2. Same-size 160x120 comparison: --preset workbench vs --preset=wireframe.
    let out_wb = run_ba_no_cycles(
        ba,
        daemon,
        lib_dir,
        blood_bin,
        &rt,
        &cfg,
        &work,
        &[
            "run",
            scene_str,
            "--preset",
            "workbench",
            "--size",
            "160x120",
            "--render",
            "wb.png",
            "--no-qa",
        ],
    );
    assert_ok(label, "preset workbench 160x120", &out_wb);
    let wb_img = assert_png(&work.join("wb.png"), [160, 120]);

    let out_wire = run_ba_no_cycles(
        ba,
        daemon,
        lib_dir,
        blood_bin,
        &rt,
        &cfg,
        &work,
        &[
            "run",
            scene_str,
            "--preset=wireframe",
            "--size",
            "160x120",
            "--render",
            "wire.png",
            "--no-qa",
        ],
    );
    assert_ok(label, "preset=wireframe 160x120", &out_wire);
    let wire_img = assert_png(&work.join("wire.png"), [160, 120]);
    assert_ne!(
        wb_img.as_raw(),
        wire_img.as_raw(),
        "{label}: wb.png and wire.png must differ at 160x120"
    );

    // 3. --preset workbench --frames 3 --frame-size 128x96 --out-dir seq.
    let out_seq = run_ba_no_cycles(
        ba,
        daemon,
        lib_dir,
        blood_bin,
        &rt,
        &cfg,
        &work,
        &[
            "run",
            scene_str,
            "--preset",
            "workbench",
            "--frames",
            "3",
            "--frame-size",
            "128x96",
            "--out-dir",
            "seq",
            "--no-qa",
        ],
    );
    assert_ok(label, "preset workbench --frames 3", &out_seq);
    for f in 1..=3 {
        let _ = assert_png(&work.join(format!("seq/frame_{f:04}.png")), [128, 96]);
    }

    // 4. Invalid --preset bogus must exit non-zero.
    let out_bad = run_ba_no_cycles(
        ba,
        daemon,
        lib_dir,
        blood_bin,
        &rt,
        &cfg,
        &work,
        &[
            "run",
            scene_str,
            "--preset",
            "bogus",
            "--render",
            "bogus.png",
            "--no-qa",
        ],
    );
    assert!(
        !out_bad.status.success(),
        "{label}: expected --preset bogus to exit non-zero"
    );

    // 5. Blood script calling s.render and s.render_exr with Film.engine = WORKBENCH | WIREFRAME.
    let film_script = work.join("film_engines.blood");
    fs::write(
        &film_script,
        r#"use baku

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.05, 0.06, 0.08)?
    let mat = s.material("Clay", baku.pbr(0.7, 0.65, 0.6, 0.0, 0.5))?
    let _ = s.box("Hero", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.0)?.mat(mat)?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "S1",
        camera: baku.camera(35.0).at(2.0, -4.0, 1.8).look_at(0.0, 0.0, 0.0),
    })?
    s.render(baku.Film { width: 160u32, height: 120u32, engine: "WORKBENCH" }, "f_wb.png", 1u32)?
    s.render(baku.Film { width: 160u32, height: 120u32, engine: "WIREFRAME" }, "f_wire.png", 1u32)?
    s.render_exr(baku.Film { width: 160u32, height: 120u32, engine: "WORKBENCH" }, 1u32, baku.ExrOptions { passes: "beauty", transparent_film: true }, "f_wb.exr")?
    s.render_exr(baku.Film { width: 160u32, height: 120u32, engine: "WIREFRAME" }, 1u32, baku.ExrOptions { passes: "beauty", transparent_film: false }, "f_wire.exr")?
}
"#,
    )
    .unwrap();
    let out_film = run_ba_no_cycles(
        ba,
        daemon,
        lib_dir,
        blood_bin,
        &rt,
        &cfg,
        &work,
        &["run", film_script.to_str().unwrap(), "--no-qa"],
    );
    assert_ok(
        label,
        "Blood Film.engine s.render / s.render_exr",
        &out_film,
    );

    let f_wb = assert_png(&work.join("f_wb.png"), [160, 120]);
    let f_wire = assert_png(&work.join("f_wire.png"), [160, 120]);
    assert_ne!(
        f_wb.as_raw(),
        f_wire.as_raw(),
        "{label}: f_wb.png and f_wire.png must differ"
    );
    assert_beauty_exr(&work.join("f_wb.exr"), [160, 120], false, Some(true));
    assert_beauty_exr(&work.join("f_wire.exr"), [160, 120], false, Some(false));
}

#[test]
fn ba_run_preset_and_film_engine_rust() {
    let (Some(ba), Some(daemon)) = (
        find_rust_bin(&["BA_NATIVE_CLI", "RUST_BA"], "ba"),
        find_rust_bin(&["BAKU_DAEMON_BIN", "RUST_DAEMON"], "ba-daemon"),
    ) else {
        eprintln!("skipping ba_run_preset_and_film_engine_rust: Rust ba or ba-daemon not built");
        return;
    };
    let Some(blood_bin) = find_blood_bin() else {
        eprintln!("skipping ba_run_preset_and_film_engine_rust: blood compiler not found");
        return;
    };
    run_ba_preset_and_film_suite("rust", &ba, &daemon, None, &blood_bin);
}

#[test]
fn ba_run_preset_and_film_engine_blood() {
    let Some(host) = BloodHost::locate("ba_run_preset_and_film_engine_blood") else {
        return;
    };
    let Some(blood_bin) = find_blood_bin() else {
        if env_flag("REQUIRE_BLOOD_HOST") {
            panic!(
                "ba_run_preset_and_film_engine_blood: REQUIRE_BLOOD_HOST is set, missing blood compiler"
            );
        }
        eprintln!("skipping ba_run_preset_and_film_engine_blood: blood compiler not found");
        return;
    };
    run_ba_preset_and_film_suite(
        "blood-host",
        &host.ba,
        &host.daemon,
        Some(&host.lib_dir),
        &blood_bin,
    );
}

// ---------------------------------------------------------------------------
// Area 4: Multi-frame camera orbit speed & persistent buffer reuse receipt
// ---------------------------------------------------------------------------

#[test]
fn native_engine_preview_cache_reused_across_camera_moves() {
    let _guard = lock_gpu();
    let bytes = ResetSpec {
        width: 320,
        height: 180,
        samples: 1,
        fps: 24,
        factory: true,
    }
    .encode()
    .expect("encode factory blend");
    let mut engine = NativeEngine::from_bytes(&bytes).expect("load factory blend");
    let settings = Settings {
        width: 320,
        height: 180,
        preset: Preset::Workbench,
        shading: Shading::Clay,
        ..Default::default()
    };

    let (hits0, misses0) = engine.preview_cache_stats();
    let f0 = engine.render_preview(settings).expect("preview frame 0");
    assert_eq!((f0.width, f0.height), (320, 180));
    let (hits1, misses1) = engine.preview_cache_stats();
    assert!(
        misses1 > misses0,
        "expected initial preview render to populate cache (before=({hits0},{misses0}), after=({hits1},{misses1}))"
    );

    for i in 1..5 {
        let angle = (i as f32) * 0.2;
        let cam = engine
            .find(Kind::Object, "Camera")
            .expect("find factory Camera");
        engine
            .set_vec(
                cam,
                "location",
                &[7.35 + angle.sin(), -6.92 + angle.cos() * 0.5, 4.95],
            )
            .expect("move factory Camera");
        let fi = engine
            .render_preview(settings)
            .expect("preview orbit frame");
        assert_eq!((fi.width, fi.height), (320, 180));
    }

    let (hits5, misses5) = engine.preview_cache_stats();
    eprintln!(
        "[receipt] NativeEngine preview_cache_stats: start=({hits0},{misses0}) f1=({hits1},{misses1}) f5=({hits5},{misses5})"
    );
    assert!(
        hits5 > 0 && hits5 > hits1,
        "expected cache hits across camera moves"
    );
    assert_eq!(
        misses5, misses1,
        "preview cache misses must stop increasing after frame 1 when only the camera moves"
    );
}

#[test]
fn preview_raster_orbit_speed_and_buffer_reuse() {
    let scene = build_orbit_scene_100k();
    let tris = scene.triangle_count();
    let settings = Settings {
        width: 1280,
        height: 720,
        preset: Preset::Workbench,
        shading: Shading::Clay,
        ..Default::default()
    };
    let orbit_cam = |i: usize, total: usize| {
        let angle = TAU * (i as f32) / (total as f32);
        let (s, c) = angle.sin_cos();
        Camera {
            eye: Vec3::new(7.0 * s, 1.5, 7.0 * c),
            target: Vec3::ZERO,
            up: Vec3::Y,
            projection: Projection::Perspective {
                vertical_fov: 45f32.to_radians(),
            },
            near: 0.05,
            far: 100.0,
            ..Default::default()
        }
    };

    // 10-frame CPU orbit at 1280x720 (need_depth = true and false).
    for need_depth in [true, false] {
        let mut times_ms = Vec::with_capacity(10);
        for i in 0..10 {
            let t0 = Instant::now();
            let (frame, backend) = preview_raster::render_scene_opts(
                &scene,
                orbit_cam(i, 10),
                settings,
                Device::Cpu,
                need_depth,
            )
            .expect("cpu orbit frame");
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(backend, Backend::Cpu);
            assert_eq!(frame.depth.is_empty(), !need_depth);
        }
        let (min_ms, med_ms) = min_and_median_ms(&times_ms);
        eprintln!(
            "[receipt] CPU 1280x720 {tris} tris need_depth={need_depth:<5} (10 frames): min={min_ms:.2} ms, median={med_ms:.2} ms"
        );
        #[cfg(not(debug_assertions))]
        assert!(
            med_ms < 5_000.0,
            "CPU orbit median unexpectedly slow: {med_ms:.2} ms"
        );
    }

    // 12-frame GPU orbit at 1280x720 with persistent buffer reuse assertions.
    let _guard = lock_gpu();
    if !require_gpu_or_skip("GPU orbit receipt") {
        return;
    }

    let t_warm = Instant::now();
    let (warm_frame, warm_backend) =
        preview_raster::render_scene_opts(&scene, orbit_cam(0, 12), settings, Device::Gpu, true)
            .expect("gpu orbit warmup");
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(warm_backend, Backend::Gpu);
    assert_eq!(warm_frame.depth.len(), 1280 * 720);
    let after_warmup = preview_raster::gpu_stats();

    let mut gpu_depth_ms = Vec::with_capacity(11);
    for i in 1..12 {
        let t0 = Instant::now();
        let (frame, backend) = preview_raster::render_scene_opts(
            &scene,
            orbit_cam(i, 12),
            settings,
            Device::Gpu,
            true,
        )
        .expect("gpu orbit frame");
        gpu_depth_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(backend, Backend::Gpu);
        assert_eq!(frame.depth.len(), 1280 * 720);
    }
    let after = preview_raster::gpu_stats();
    assert_eq!(
        after.uploads, after_warmup.uploads,
        "expected ZERO GPU mesh re-uploads during camera-only orbit (warmup={after_warmup:?}, after={after:?})"
    );
    assert!(
        after.hits >= after_warmup.hits + 11,
        "expected >= 11 GPU mesh cache hits across frames 2..=12 (warmup={after_warmup:?}, after={after:?})"
    );
    let (min_d, med_d) = min_and_median_ms(&gpu_depth_ms);
    eprintln!(
        "[receipt] GPU 1280x720 {tris} tris need_depth=true  (12 frames, warmup={warm_ms:.2} ms): min={min_d:.2} ms, median={med_d:.2} ms (uploads={}, hits={})",
        after.uploads - after_warmup.uploads,
        after.hits - after_warmup.hits
    );

    let before_nd = preview_raster::gpu_stats();
    let mut gpu_no_depth_ms = Vec::with_capacity(12);
    for i in 0..12 {
        let t0 = Instant::now();
        let (frame, backend) = preview_raster::render_scene_opts(
            &scene,
            orbit_cam(i, 12),
            settings,
            Device::Gpu,
            false,
        )
        .expect("gpu orbit no-depth frame");
        gpu_no_depth_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(backend, Backend::Gpu);
        assert!(frame.depth.is_empty());
    }
    let after_nd = preview_raster::gpu_stats();
    assert_eq!(
        after_nd.uploads, before_nd.uploads,
        "expected ZERO GPU mesh re-uploads on need_depth=false orbit"
    );
    assert!(
        after_nd.hits >= before_nd.hits + 12,
        "expected >= 12 GPU mesh cache hits on need_depth=false orbit"
    );
    let (min_nd, med_nd) = min_and_median_ms(&gpu_no_depth_ms);
    eprintln!(
        "[receipt] GPU 1280x720 {tris} tris need_depth=false (12 frames): min={min_nd:.2} ms, median={med_nd:.2} ms (uploads={}, hits={})",
        after_nd.uploads - before_nd.uploads,
        after_nd.hits - before_nd.hits
    );

    #[cfg(not(debug_assertions))]
    {
        assert!(
            med_d < 500.0,
            "GPU orbit (depth) median unexpectedly slow: {med_d:.2} ms"
        );
        assert!(
            med_nd < 500.0,
            "GPU orbit (no depth) median unexpectedly slow: {med_nd:.2} ms"
        );
    }
}
