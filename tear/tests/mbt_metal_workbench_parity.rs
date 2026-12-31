//! GPU workbench / wireframe parity invariants on a non-trivial multi-object
//! scene. Portable across Metal (macOS) and Vulkan (Linux): every frame is
//! rasterized by the real `preview_raster` GPU backend, with deterministic
//! visual metrics printed for cross-GPU comparison.
//!
//! Zero JSON fixtures: the only JSON values are in-process `render.frame`
//! parameters/response checked for the 960x540 default and reported GPU device.

use std::{
    env,
    f32::consts::{PI, TAU},
    fs,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
    time::Instant,
};

use ba_commands::{HandlerRegistry, NativeEngine, SessionState};
use ba_core::{
    bmesh::{Face, Mesh},
    dom::ResetSpec,
    preview_raster::{
        self, Backend, Camera, Device, Frame, Instance, PreparedMesh, PreparedScene, Preset,
        Projection, Settings, Shading,
    },
};
use glam::{Mat4, Vec3};

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn env_flag(key: &str) -> bool {
    env::var_os(key).is_some_and(|v| !v.is_empty() && v != "0")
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
// Deterministic geometry builders (private to this test binary)
// ---------------------------------------------------------------------------

fn push_face(mesh: &mut Mesh, verts: &[usize], smooth: bool) {
    let mut face = Face::new(verts.iter().copied());
    face.smooth = smooth;
    mesh.faces.push(face);
}

/// UV sphere made of authored quads plus triangle pole caps, outward CCW.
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
    for s in 0..sectors {
        push_face(mesh, &[top, ring_idx(0, s + 1), ring_idx(0, s)], smooth);
    }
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
                smooth,
            );
        }
    }
    let last = rings - 2;
    for s in 0..sectors {
        push_face(
            mesh,
            &[bot, ring_idx(last, s), ring_idx(last, s + 1)],
            smooth,
        );
    }
}

/// Torus around the Y axis with authored quads and outward CCW winding.
fn add_torus(
    mesh: &mut Mesh,
    major_radius: f32,
    minor_radius: f32,
    major_segments: usize,
    minor_segments: usize,
    smooth: bool,
) {
    assert!(major_segments >= 3 && minor_segments >= 3);
    let base = mesh.positions.len();
    let idx = |u: usize, v: usize| base + u * minor_segments + v;
    for u in 0..major_segments {
        let theta = TAU * (u as f32) / (major_segments as f32);
        let (sin_u, cos_u) = theta.sin_cos();
        for v in 0..minor_segments {
            let phi = TAU * (v as f32) / (minor_segments as f32);
            let (sin_v, cos_v) = phi.sin_cos();
            let r = major_radius + minor_radius * cos_v;
            mesh.positions
                .push(Vec3::new(r * cos_u, minor_radius * sin_v, r * sin_u));
        }
    }
    for u in 0..major_segments {
        for v in 0..minor_segments {
            let u1 = (u + 1) % major_segments;
            let v1 = (v + 1) % minor_segments;
            push_face(
                mesh,
                &[idx(u, v), idx(u, v1), idx(u1, v1), idx(u1, v)],
                smooth,
            );
        }
    }
}

/// Sloped planar ground grid (linear height in X and Z), quads facing +Y.
fn add_sloped_ground(
    mesh: &mut Mesh,
    nx: usize,
    nz: usize,
    x_range: (f32, f32),
    z_range: (f32, f32),
    height: impl Fn(f32, f32) -> f32,
) {
    let base = mesh.positions.len();
    let idx = |ix: usize, iz: usize| base + iz * (nx + 1) + ix;
    for iz in 0..=nz {
        let z = z_range.0 + (z_range.1 - z_range.0) * (iz as f32) / (nz as f32);
        for ix in 0..=nx {
            let x = x_range.0 + (x_range.1 - x_range.0) * (ix as f32) / (nx as f32);
            mesh.positions.push(Vec3::new(x, height(x, z), z));
        }
    }
    for iz in 0..nz {
        for ix in 0..nx {
            push_face(
                mesh,
                &[
                    idx(ix, iz),
                    idx(ix, iz + 1),
                    idx(ix + 1, iz + 1),
                    idx(ix + 1, iz),
                ],
                false,
            );
        }
    }
}

fn prepared(mesh: &Mesh) -> Arc<PreparedMesh> {
    Arc::new(PreparedMesh::from_bmesh(mesh).expect("prepare preview mesh"))
}

fn instance(mesh: Arc<PreparedMesh>, transform: Mat4) -> Instance {
    let flipped = transform.determinant() < 0.0;
    Instance {
        mesh,
        transform,
        flipped,
    }
}

fn sphere_mesh(radius: f32, rings: usize, sectors: usize) -> Arc<PreparedMesh> {
    let mut mesh = Mesh::default();
    add_uv_sphere(&mut mesh, Vec3::ZERO, radius, rings, sectors, true);
    prepared(&mesh)
}

fn torus_mesh(
    major: f32,
    minor: f32,
    major_segments: usize,
    minor_segments: usize,
) -> Arc<PreparedMesh> {
    let mut mesh = Mesh::default();
    add_torus(
        &mut mesh,
        major,
        minor,
        major_segments,
        minor_segments,
        true,
    );
    prepared(&mesh)
}

/// Non-trivial multi-instance scene: sloped ground, subdivided smooth sphere,
/// subdivided torus, and overlapping near/far occluders. The scene-level clay
/// color is varied by the caller (red / blue) to evaluate colored materials.
fn build_rich_scene() -> PreparedScene {
    let mut ground = Mesh::default();
    add_sloped_ground(&mut ground, 14, 10, (-5.5, 5.5), (-4.5, 4.5), |x, z| {
        -1.35 + 0.09 * x + 0.045 * z
    });
    let ground = prepared(&ground);
    let sphere = sphere_mesh(0.9, 32, 40);
    let torus = torus_mesh(0.9, 0.32, 56, 22);
    let near = sphere_mesh(0.55, 28, 34);
    let far = sphere_mesh(1.05, 32, 42);

    let instances = vec![
        instance(ground, Mat4::IDENTITY),
        instance(sphere, Mat4::from_translation(Vec3::new(-1.55, 0.4, 0.15))),
        instance(
            torus,
            Mat4::from_translation(Vec3::new(1.65, 0.4, 0.05))
                * Mat4::from_rotation_x(0.55)
                * Mat4::from_rotation_z(0.2),
        ),
        instance(near, Mat4::from_translation(Vec3::new(0.1, 0.55, 1.65))),
        instance(far, Mat4::from_translation(Vec3::new(-0.15, 0.15, -1.2))),
    ];
    let scene = PreparedScene {
        instances,
        ..Default::default()
    };
    assert!(
        scene.triangle_count() >= 9_000,
        "rich scene unexpectedly small: {} tris",
        scene.triangle_count()
    );
    scene
}

fn rich_camera() -> Camera {
    Camera {
        eye: Vec3::new(0.45, 1.65, 7.0),
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        projection: Projection::Perspective {
            vertical_fov: 42f32.to_radians(),
        },
        near: 0.05,
        far: 100.0,
        ..Default::default()
    }
}

/// Near red sphere in front of a far blue sphere along the camera axis.
struct OcclusionScenes {
    near_only: PreparedScene,
    far_only: PreparedScene,
    combined: PreparedScene,
}

fn build_occlusion_scenes() -> OcclusionScenes {
    let near_mesh = sphere_mesh(0.65, 30, 36);
    let far_mesh = sphere_mesh(0.9, 32, 40);
    let near_t = Mat4::from_translation(Vec3::new(0.12, 0.05, 1.5));
    let far_t = Mat4::from_translation(Vec3::new(-0.08, 0.0, -1.1));
    OcclusionScenes {
        near_only: PreparedScene {
            instances: vec![instance(near_mesh.clone(), near_t)],
            ..Default::default()
        },
        far_only: PreparedScene {
            instances: vec![instance(far_mesh.clone(), far_t)],
            ..Default::default()
        },
        combined: PreparedScene {
            instances: vec![instance(near_mesh, near_t), instance(far_mesh, far_t)],
            ..Default::default()
        },
    }
}

fn occlusion_camera() -> Camera {
    Camera {
        eye: Vec3::new(0.0, 0.35, 6.0),
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        projection: Projection::Perspective {
            vertical_fov: 45f32.to_radians(),
        },
        near: 0.05,
        far: 100.0,
        ..Default::default()
    }
}

/// 51,000-triangle dense multi-instance mesh for warm-frame throughput.
fn build_dense_scene() -> PreparedScene {
    let mesh = sphere_mesh(0.9, 51, 170);
    let instances = vec![
        instance(
            mesh.clone(),
            Mat4::from_translation(Vec3::new(-1.9, 0.0, 0.0)),
        ),
        instance(
            mesh.clone(),
            Mat4::from_translation(Vec3::new(0.0, 0.25, -0.2)),
        ),
        instance(mesh, Mat4::from_translation(Vec3::new(1.9, -0.1, 0.1))),
    ];
    let scene = PreparedScene {
        instances,
        ..Default::default()
    };
    assert!(
        scene.triangle_count() >= 50_000,
        "dense scene must have >=50k triangles, got {}",
        scene.triangle_count()
    );
    scene
}

// ---------------------------------------------------------------------------
// Deterministic frame statistics
// ---------------------------------------------------------------------------

const BG: [u8; 4] = [48, 50, 55, 255];

fn default_settings(width: usize, height: usize, preset: Preset) -> Settings {
    Settings {
        width,
        height,
        preset,
        shading: Shading::Clay,
        background: BG,
        ..Default::default()
    }
}

fn rgba_bytes(frame: &Frame) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(frame.rgba.len() * 4);
    for px in &frame.rgba {
        bytes.extend_from_slice(px);
    }
    bytes
}

fn frame_blake3(frame: &Frame) -> String {
    blake3::hash(&rgba_bytes(frame)).to_hex().to_string()
}

#[derive(Clone, Copy)]
struct RegionStats {
    mean: [f64; 3],
    std: [f64; 3],
    fg_fraction: f64,
}

fn region_stats(frame: &Frame, x0: usize, y0: usize, w: usize, h: usize) -> RegionStats {
    let mut sum = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    let mut fg = 0usize;
    let n = (w * h) as f64;
    for y in y0..(y0 + h) {
        for x in x0..(x0 + w) {
            let idx = y * frame.width + x;
            let px = frame.rgba[idx];
            for c in 0..3 {
                let v = f64::from(px[c]);
                sum[c] += v;
                sq[c] += v * v;
            }
            if frame.depth.get(idx).is_some_and(|z| z.is_finite()) {
                fg += 1;
            }
        }
    }
    let mut mean = [0.0; 3];
    let mut std = [0.0; 3];
    for c in 0..3 {
        mean[c] = sum[c] / n;
        let var = (sq[c] / n - mean[c] * mean[c]).max(0.0);
        std[c] = var.sqrt();
    }
    RegionStats {
        mean,
        std,
        fg_fraction: (fg as f64) / n,
    }
}

fn full_stats(frame: &Frame) -> RegionStats {
    region_stats(frame, 0, 0, frame.width, frame.height)
}

fn quadrant_stats(frame: &Frame) -> [RegionStats; 4] {
    let hw = frame.width / 2;
    let hh = frame.height / 2;
    [
        region_stats(frame, 0, 0, hw, hh),
        region_stats(frame, hw, 0, frame.width - hw, hh),
        region_stats(frame, 0, hh, hw, frame.height - hh),
        region_stats(frame, hw, hh, frame.width - hw, frame.height - hh),
    ]
}

fn foreground_mean_rgb(frame: &Frame) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    let mut n = 0usize;
    for (idx, px) in frame.rgba.iter().enumerate() {
        if frame.depth.get(idx).is_some_and(|z| z.is_finite()) {
            for c in 0..3 {
                sum[c] += f64::from(px[c]);
            }
            n += 1;
        }
    }
    if n == 0 {
        return [0.0; 3];
    }
    let nf = n as f64;
    [sum[0] / nf, sum[1] / nf, sum[2] / nf]
}

fn luminance_histogram(frame: &Frame) -> [u64; 8] {
    let mut hist = [0u64; 8];
    for px in &frame.rgba {
        let lum = (299 * u32::from(px[0]) + 587 * u32::from(px[1]) + 114 * u32::from(px[2])) / 1000;
        let bin = ((lum * 8) / 256).min(7) as usize;
        hist[bin] += 1;
    }
    hist
}

fn frame_mae(a: &Frame, b: &Frame) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    assert_eq!(a.rgba.len(), b.rgba.len());
    let mut sum = 0.0f64;
    for (pa, pb) in a.rgba.iter().zip(b.rgba.iter()) {
        for c in 0..4 {
            sum += f64::from(pa[c].abs_diff(pb[c]));
        }
    }
    sum / ((a.rgba.len() * 4) as f64)
}

fn min_and_median(samples: &[f64]) -> (f64, f64) {
    assert!(!samples.is_empty());
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[0], sorted[sorted.len() / 2])
}

fn render_gpu(scene: &PreparedScene, camera: Camera, settings: Settings) -> Frame {
    let (frame, backend) =
        preview_raster::render_scene_opts(scene, camera, settings, Device::Gpu, true)
            .expect("GPU preview render");
    assert_eq!(backend, Backend::Gpu, "expected true GPU backend");
    frame
}

fn print_summary(
    tag: &str,
    frame: &Frame,
    stats: RegionStats,
    cold_ms: f64,
    warm_min_ms: f64,
    warm_med_ms: f64,
    blake: &str,
) {
    let fg_mean = foreground_mean_rgb(frame);
    let hist = luminance_histogram(frame);
    eprintln!(
        "[parity-summary] tag={tag} size={}x{} fg_ratio={:.6} mean_rgb=({:.3},{:.3},{:.3}) fg_mean_rgb=({:.3},{:.3},{:.3}) lum_hist={:?} cold_ms={:.2} warm_min_ms={:.2} warm_median_ms={:.2} blake3={}",
        frame.width,
        frame.height,
        stats.fg_fraction,
        stats.mean[0],
        stats.mean[1],
        stats.mean[2],
        fg_mean[0],
        fg_mean[1],
        fg_mean[2],
        hist,
        cold_ms,
        warm_min_ms,
        warm_med_ms,
        blake,
    );
}

fn quadruple_stats_line(tag: &str, quads: &[RegionStats; 4]) {
    for (name, q) in ["TL", "TR", "BL", "BR"].iter().zip(quads.iter()) {
        eprintln!(
            "[quadrant] tag={tag} quadrant={name} mean_rgb=({:.3},{:.3},{:.3}) std_rgb=({:.3},{:.3},{:.3}) fg_ratio={:.6}",
            q.mean[0], q.mean[1], q.mean[2], q.std[0], q.std[1], q.std[2], q.fg_fraction,
        );
    }
}

fn is_ink_like(px: [u8; 4], ink: [u8; 3]) -> bool {
    px[0].abs_diff(ink[0]) <= 14 && px[1].abs_diff(ink[1]) <= 14 && px[2].abs_diff(ink[2]) <= 14
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn gpu_workbench_and_wireframe_parity_on_rich_scene() {
    let _guard = lock_gpu();
    if !require_gpu_or_skip("rich-scene GPU parity") {
        return;
    }

    let scene = build_rich_scene();
    let camera = rich_camera();
    eprintln!(
        "[parity-scene] instances={} triangles={} os={} arch={}",
        scene.instances.len(),
        scene.triangle_count(),
        env::consts::OS,
        env::consts::ARCH
    );

    let wb_settings = default_settings(960, 540, Preset::Workbench);
    preview_raster::release_idle();
    let t0 = Instant::now();
    let wb_cold = render_gpu(&scene, camera, wb_settings);
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!((wb_cold.width, wb_cold.height), (960, 540));
    assert_eq!(wb_cold.depth.len(), 960 * 540);

    let mut warm_ms = Vec::new();
    for _ in 0..8 {
        let t = Instant::now();
        let frame = render_gpu(&scene, camera, wb_settings);
        warm_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(
            frame.rgba, wb_cold.rgba,
            "warm GPU workbench frame differs from cold frame"
        );
    }
    let (wb_min, wb_median) = min_and_median(&warm_ms);
    assert!(
        wb_median < 500.0,
        "960x540 warm workbench median {wb_median:.2} ms is not fast"
    );

    let wb_stats = full_stats(&wb_cold);
    let wb_quads = quadrant_stats(&wb_cold);
    let wb_blake = frame_blake3(&wb_cold);
    print_summary(
        "workbench",
        &wb_cold,
        wb_stats,
        cold_ms,
        wb_min,
        wb_median,
        &wb_blake,
    );
    quadruple_stats_line("workbench", &wb_quads);

    // Foreground coverage and 2x2 quadrant color/variance invariants.
    assert!(
        wb_stats.fg_fraction > 0.15 && wb_stats.fg_fraction < 0.98,
        "unexpected foreground coverage {:.4}",
        wb_stats.fg_fraction
    );
    let mean_sum: f64 = wb_stats.mean.iter().sum();
    assert!(
        mean_sum > 45.0 && mean_sum < 700.0,
        "scene mean RGB out of range: {:?}",
        wb_stats.mean
    );
    for (i, q) in wb_quads.iter().enumerate() {
        assert!(
            q.fg_fraction > 0.02,
            "quadrant {i} has almost no foreground: {:.4}",
            q.fg_fraction
        );
        let max_std = q.std[0].max(q.std[1]).max(q.std[2]);
        assert!(
            max_std > 2.0,
            "quadrant {i} lacks shading/material variance: std={:?}",
            q.std
        );
    }

    // Deterministic repeat-render on the same GPU: pixel hash and MAE == 0.
    let wb_repeat = render_gpu(&scene, camera, wb_settings);
    assert_eq!(
        frame_mae(&wb_cold, &wb_repeat),
        0.0,
        "repeat GPU workbench MAE must be 0"
    );
    assert_eq!(frame_blake3(&wb_repeat), wb_blake);

    // Colored clay materials distinguish near/far or object materials; the
    // fixed directional key light produces a broad multi-bin luminance range.
    let hist_nonempty = luminance_histogram(&wb_cold)
        .iter()
        .filter(|&&c| c > 0)
        .count();
    assert!(
        hist_nonempty >= 4,
        "expected directional shading across multiple luminance bins, got {hist_nonempty}"
    );
    let mut red_settings = wb_settings;
    red_settings.clay = [216, 64, 56];
    let rich_red = render_gpu(&scene, camera, red_settings);
    let mut blue_settings = wb_settings;
    blue_settings.clay = [64, 100, 216];
    let rich_blue = render_gpu(&scene, camera, blue_settings);
    let red_mean = foreground_mean_rgb(&rich_red);
    let blue_mean = foreground_mean_rgb(&rich_blue);
    assert!(
        red_mean[0] > red_mean[2] + 30.0,
        "red clay foreground should be red-dominant: {red_mean:?}"
    );
    assert!(
        blue_mean[2] > blue_mean[0] + 30.0,
        "blue clay foreground should be blue-dominant: {blue_mean:?}"
    );
    eprintln!(
        "[colored-materials] red_fg_mean=({:.3},{:.3},{:.3}) blue_fg_mean=({:.3},{:.3},{:.3}) hist_bins={hist_nonempty}",
        red_mean[0], red_mean[1], red_mean[2], blue_mean[0], blue_mean[1], blue_mean[2]
    );

    // Wireframe: distinct crisp ink edge pixels vs the solid workbench frame.
    let wire_settings = default_settings(960, 540, Preset::Wireframe);
    let t1 = Instant::now();
    let wire_cold = render_gpu(&scene, camera, wire_settings);
    let wire_cold_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let mut wire_warm_ms = Vec::new();
    for _ in 0..4 {
        let t = Instant::now();
        let f = render_gpu(&scene, camera, wire_settings);
        wire_warm_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(
            f.rgba, wire_cold.rgba,
            "warm GPU wireframe frame differs from cold frame"
        );
    }
    let (wire_min, wire_median) = min_and_median(&wire_warm_ms);
    assert!(
        wire_median < 500.0,
        "960x540 warm wireframe median {wire_median:.2} ms is not fast"
    );
    let wire_stats = full_stats(&wire_cold);
    let wire_quads = quadrant_stats(&wire_cold);
    let wire_blake = frame_blake3(&wire_cold);
    print_summary(
        "wireframe",
        &wire_cold,
        wire_stats,
        wire_cold_ms,
        wire_min,
        wire_median,
        &wire_blake,
    );
    quadruple_stats_line("wireframe", &wire_quads);

    let mut ink_pixels = 0usize;
    let mut diff_pixels = 0usize;
    let mut ink_contrast_sum = 0.0f64;
    let total = (960 * 540) as f64;
    for (a, b) in wb_cold.rgba.iter().zip(wire_cold.rgba.iter()) {
        let differs = a != b;
        if differs {
            diff_pixels += 1;
        }
        if is_ink_like(*b, wire_settings.ink) {
            ink_pixels += 1;
            let d = f64::from(a[0].abs_diff(b[0]))
                + f64::from(a[1].abs_diff(b[1]))
                + f64::from(a[2].abs_diff(b[2]));
            ink_contrast_sum += d / 3.0;
        }
    }
    let ink_fraction = ink_pixels as f64 / total;
    let diff_fraction = diff_pixels as f64 / total;
    let mean_ink_contrast = ink_contrast_sum / (ink_pixels.max(1) as f64);
    eprintln!(
        "[wireframe-invariants] ink_pixels={ink_pixels} ink_fraction={ink_fraction:.6} diff_pixels={diff_pixels} diff_fraction={diff_fraction:.6} mean_contrast_vs_workbench={mean_ink_contrast:.3}"
    );
    assert_eq!(
        wire_stats.fg_fraction, wb_stats.fg_fraction,
        "wireframe coverage must match solid silhouette"
    );
    assert!(
        ink_pixels > 480 * 540 / 1000 && ink_fraction < 0.35,
        "wireframe edge pixel count out of range: {ink_pixels} ({ink_fraction:.4})"
    );
    assert!(
        diff_pixels > 480 * 540 / 1000,
        "wireframe should differ from workbench on many edge pixels: {diff_pixels}"
    );
    assert!(
        mean_ink_contrast > 25.0,
        "wireframe ink pixels are not crisp vs workbench: {mean_ink_contrast:.2}"
    );
    let wire_repeat = render_gpu(&scene, camera, wire_settings);
    assert_eq!(
        frame_mae(&wire_cold, &wire_repeat),
        0.0,
        "repeat GPU wireframe MAE must be 0"
    );
    assert_eq!(frame_blake3(&wire_repeat), wire_blake);
}

#[test]
fn gpu_occlusion_order_near_red_hides_far_blue() {
    let _guard = lock_gpu();
    if !require_gpu_or_skip("GPU occlusion ordering") {
        return;
    }

    let scenes = build_occlusion_scenes();
    let camera = occlusion_camera();
    let mut red = default_settings(400, 300, Preset::Workbench);
    red.clay = [215, 48, 48];
    let mut blue = red;
    blue.clay = [42, 84, 220];

    let near_red = render_gpu(&scenes.near_only, camera, red);
    let near_blue = render_gpu(&scenes.near_only, camera, blue);
    let far_blue = render_gpu(&scenes.far_only, camera, blue);
    let combined_red = render_gpu(&scenes.combined, camera, red);
    let combined_blue = render_gpu(&scenes.combined, camera, blue);

    let near_mean = foreground_mean_rgb(&near_red);
    let far_mean = foreground_mean_rgb(&far_blue);
    assert!(
        near_mean[0] > near_mean[2] + 40.0,
        "near red material must be red-dominant: {near_mean:?}"
    );
    assert!(
        far_mean[2] > far_mean[0] + 40.0,
        "far blue material must be blue-dominant: {far_mean:?}"
    );

    let mut near_pixels = 0usize;
    let mut far_pixels = 0usize;
    let mut overlap = 0usize;
    let mut combined_depth_win = 0usize;
    let mut red_match = 0usize;
    let mut near_blue_match = 0usize;
    let mut max_depth_diff = 0.0f32;
    for idx in 0..near_red.rgba.len() {
        let zn = near_red.depth[idx];
        let zf = far_blue.depth[idx];
        let zc = combined_red.depth[idx];
        if zn.is_finite() {
            near_pixels += 1;
        }
        if zf.is_finite() {
            far_pixels += 1;
        }
        if zn.is_finite() && zf.is_finite() {
            overlap += 1;
            // The near sphere is in front along the camera axis.
            if zn < zf && zc.is_finite() {
                combined_depth_win += 1;
                max_depth_diff = max_depth_diff.max((zc - zn).abs());
                if combined_red.rgba[idx] == near_red.rgba[idx] {
                    red_match += 1;
                }
            }
        } else if zn.is_finite() && combined_blue.rgba[idx] == near_blue.rgba[idx] {
            // Near-only pixels use the same near geometry/shading in both scenes.
            near_blue_match += 1;
        }
    }
    assert!(
        near_pixels > 0 && far_pixels > 0 && overlap > 400,
        "occlusion scene lacks overlap: near={near_pixels} far={far_pixels} overlap={overlap}"
    );
    assert_eq!(
        combined_depth_win, overlap,
        "near object must win depth everywhere it overlaps the far object"
    );
    assert_eq!(
        red_match, overlap,
        "combined red workbench must match near-only red pixels in occlusion region"
    );
    assert!(
        max_depth_diff <= f32::EPSILON,
        "combined occlusion depth drifted from near-only depth: {max_depth_diff}"
    );
    assert!(
        near_blue_match > 100,
        "near blue geometry should match across near-only/combined: {near_blue_match}"
    );

    // Verify far-only pixels outside the near silhouette survive in the combined scene.
    let mut far_survives = 0usize;
    let mut far_occluded = 0usize;
    for idx in 0..near_red.rgba.len() {
        let zn = near_red.depth[idx];
        let zf = far_blue.depth[idx];
        if zf.is_finite() && !zn.is_finite() {
            assert_eq!(
                combined_blue.rgba[idx], far_blue.rgba[idx],
                "unoccluded far blue pixel must match far-only render"
            );
            far_survives += 1;
        } else if zf.is_finite() && zn.is_finite() {
            far_occluded += 1;
            let px = combined_red.rgba[idx];
            assert!(
                px[0] > px[2] + 30,
                "near red must replace far blue in overlap pixel at {idx}: {px:?}"
            );
        }
    }
    assert!(far_survives > 100 && far_occluded == overlap);
    let frac = overlap as f64 / near_red.rgba.len() as f64;
    eprintln!(
        "[occlusion] near_pixels={near_pixels} far_pixels={far_pixels} overlap={overlap} overlap_fraction={frac:.6} still_visible_far={far_survives} near_mean_rgb=({:.3},{:.3},{:.3}) far_mean_rgb=({:.3},{:.3},{:.3})",
        near_mean[0], near_mean[1], near_mean[2], far_mean[0], far_mean[1], far_mean[2]
    );
}

#[test]
fn gpu_portrait_square_and_explicit_resolution() {
    let _guard = lock_gpu();
    if !require_gpu_or_skip("GPU resolution variants") {
        return;
    }
    let scene = build_rich_scene();
    let camera = rich_camera();
    for (label, w, h) in [
        ("portrait", 320, 480),
        ("square", 420, 420),
        ("explicit", 640, 360),
        ("wide", 800, 240),
    ] {
        let settings = default_settings(w, h, Preset::Workbench);
        let frame = render_gpu(&scene, camera, settings);
        assert_eq!((frame.width, frame.height), (w, h), "{label} frame size");
        assert_eq!(frame.rgba.len(), w * h, "{label} pixel count");
        assert_eq!(frame.depth.len(), w * h, "{label} depth count");
        let stats = full_stats(&frame);
        assert!(
            stats.fg_fraction > 0.1,
            "{label} {w}x{h} coverage too low: {:.4}",
            stats.fg_fraction
        );
        let repeat = render_gpu(&scene, camera, settings);
        assert_eq!(frame_mae(&frame, &repeat), 0.0, "{label} deterministic MAE");
        let wire = render_gpu(
            &scene,
            camera,
            Settings {
                preset: Preset::Wireframe,
                ..settings
            },
        );
        assert_eq!((wire.width, wire.height), (w, h), "{label} wire size");
        assert_ne!(
            frame.rgba, wire.rgba,
            "{label} wireframe must differ from solid workbench"
        );
        let hist = luminance_histogram(&frame);
        eprintln!(
            "[resolution] label={label} size={}x{} fg_ratio={:.6} mean_rgb=({:.3},{:.3},{:.3}) lum_hist={:?} blake3={}",
            w,
            h,
            stats.fg_fraction,
            stats.mean[0],
            stats.mean[1],
            stats.mean[2],
            hist,
            frame_blake3(&frame)
        );
    }
}

#[test]
fn gpu_dense_50k_triangle_warm_frame_speed() {
    let _guard = lock_gpu();
    if !require_gpu_or_skip("GPU dense 50k warm-frame speed") {
        return;
    }
    let scene = build_dense_scene();
    let camera = rich_camera();
    let settings = default_settings(960, 540, Preset::Workbench);

    preview_raster::release_idle();
    let t0 = Instant::now();
    let cold = render_gpu(&scene, camera, settings);
    let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!((cold.width, cold.height), (960, 540));
    let mut warm_ms = Vec::new();
    for _ in 0..10 {
        let t = Instant::now();
        let frame = render_gpu(&scene, camera, settings);
        warm_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(
            frame.rgba, cold.rgba,
            "dense warm frame must be deterministic"
        );
    }
    let (min_ms, median_ms) = min_and_median(&warm_ms);
    let max_ms = warm_ms.iter().copied().fold(0.0f64, f64::max);
    let stats = full_stats(&cold);
    let hist = luminance_histogram(&cold);
    eprintln!(
        "[dense-50k] triangles={} size=960x540 cold_ms={:.2} warm_min_ms={:.2} warm_median_ms={:.2} warm_max_ms={:.2} fg_ratio={:.6} mean_rgb=({:.3},{:.3},{:.3}) lum_hist={:?} blake3={}",
        scene.triangle_count(),
        cold_ms,
        min_ms,
        median_ms,
        max_ms,
        stats.fg_fraction,
        stats.mean[0],
        stats.mean[1],
        stats.mean[2],
        hist,
        frame_blake3(&cold),
    );
    assert!(
        median_ms < 1000.0,
        "50k-tri warm frame median {median_ms:.2} ms exceeded 1000 ms"
    );
    assert!(stats.fg_fraction > 0.1, "dense scene coverage too low");
}

fn upload_bmesh(eng: &mut NativeEngine, name: &str, mesh: &Mesh, smooth: bool) {
    let mut verts = Vec::with_capacity(mesh.positions.len() * 3);
    for p in &mesh.positions {
        verts.extend_from_slice(&[p.x, p.y, p.z]);
    }
    let mut face_verts = Vec::new();
    let mut face_sizes = Vec::with_capacity(mesh.faces.len());
    for face in &mesh.faces {
        face_sizes.push(face.corners.len() as i32);
        face_verts.extend(face.corners.iter().map(|c| c.vertex as i32));
    }
    eng.mesh_upload(name, &verts, &face_verts, &face_sizes, smooth)
        .unwrap_or_else(|e| panic!("mesh_upload {name}: {e:?}"));
}

/// Build the rich multi-object scene directly in NativeEngine (sloped ground,
/// sphere, torus, near occluder, far occluder) without script.run.
fn populate_handler_scene(eng: &mut NativeEngine) {
    let mut ground = Mesh::default();
    let nx = 12usize;
    let nz = 10usize;
    let idx = |ix: usize, iz: usize| iz * (nx + 1) + ix;
    for iz in 0..=nz {
        let y = -3.0 + 6.0 * (iz as f32) / (nz as f32);
        for ix in 0..=nx {
            let x = -4.0 + 8.0 * (ix as f32) / (nx as f32);
            let z = -1.25 + 0.1 * x + 0.05 * y;
            ground.positions.push(Vec3::new(x, y, z));
        }
    }
    for iz in 0..nz {
        for ix in 0..nx {
            push_face(
                &mut ground,
                &[
                    idx(ix, iz),
                    idx(ix + 1, iz),
                    idx(ix + 1, iz + 1),
                    idx(ix, iz + 1),
                ],
                false,
            );
        }
    }
    upload_bmesh(eng, "Cube", &ground, false);

    let mut sphere = Mesh::default();
    add_uv_sphere(&mut sphere, Vec3::new(-1.7, 0.1, 0.45), 0.9, 32, 40, true);
    upload_bmesh(eng, "Sphere", &sphere, true);

    let mut torus = Mesh::default();
    add_torus(&mut torus, 0.9, 0.32, 56, 22, true);
    torus.positions.iter_mut().for_each(|p| {
        *p = Vec3::new(p.x + 1.7, p.y + 0.1, p.z + 0.45);
    });
    upload_bmesh(eng, "Torus", &torus, true);

    let mut near = Mesh::default();
    add_uv_sphere(&mut near, Vec3::new(0.1, 0.8, 0.9), 0.55, 28, 34, true);
    upload_bmesh(eng, "NearRed", &near, true);

    let mut far = Mesh::default();
    add_uv_sphere(&mut far, Vec3::new(-0.15, -0.8, 0.15), 1.0, 32, 42, true);
    upload_bmesh(eng, "FarBlue", &far, true);
}

#[test]
fn workbench_handler_default_960x540_and_true_gpu_device() {
    let _guard = lock_gpu();
    if !require_gpu_or_skip("workbench handler default/device") {
        return;
    }

    let bytes = ResetSpec {
        width: 1920,
        height: 1080,
        samples: 1,
        fps: 24,
        factory: true,
    }
    .encode()
    .expect("encode factory blend");
    let mut eng = NativeEngine::from_bytes(&bytes).expect("load factory blend");
    let mut state = SessionState::new("workbench-parity");
    let mut cfg = ba_core::engine_abi::BaConfig {
        gpu: ba_core::engine_abi::GpuMode::On,
        ..Default::default()
    };
    let specs = ba_commands::spec_abi::SpecRegistry::load_all();
    let reg = HandlerRegistry::new();

    populate_handler_scene(&mut eng);
    eng.set_gpu_enabled(true);
    eng.set_gpu_enabled(true);
    let dir = tempfile::tempdir().expect("tempdir");

    let render = |eng: &mut NativeEngine,
                  state: &mut SessionState,
                  cfg: &mut ba_core::engine_abi::BaConfig,
                  params: serde_json::Value| {
        reg.dispatch("render.frame", &params, eng, state, cfg, &specs)
            .unwrap_or_else(|e| panic!("render.frame failed: {e:?}"))
    };

    // 1. Workbench default resolution 960x540 on 1920x1080 scene, reported GPU.
    let wb_path = dir.path().join("wb_default.png");
    let wb = render(
        &mut eng,
        &mut state,
        &mut cfg,
        serde_json::json!({
            "path": wb_path,
            "preset": "workbench",
            "device": "GPU",
            "attach": "none"
        }),
    );
    assert_eq!(wb["width"], 960);
    assert_eq!(wb["height"], 540);
    assert_eq!(
        wb["device"], "GPU",
        "workbench must report true GPU backend"
    );
    let wb_img = load_png(&wb_path);
    assert_eq!((wb_img.width(), wb_img.height()), (960, 540));
    assert!(
        wb_img.pixels().any(|p| !(p[0].abs_diff(BG[0]) <= 2
            && p[1].abs_diff(BG[1]) <= 2
            && p[2].abs_diff(BG[2]) <= 2)),
        "handler workbench rendered only background"
    );

    // 2. Wireframe default resolution/device.
    let wf_path = dir.path().join("wf_default.png");
    let wf = render(
        &mut eng,
        &mut state,
        &mut cfg,
        serde_json::json!({
            "path": wf_path,
            "preset": "wireframe",
            "device": "GPU",
            "attach": "none"
        }),
    );
    assert_eq!(wf["width"], 960);
    assert_eq!(wf["height"], 540);
    assert_eq!(wf["device"], "GPU");
    let wf_img = load_png(&wf_path);
    assert_eq!((wf_img.width(), wf_img.height()), (960, 540));
    assert_ne!(wb_img.as_raw(), wf_img.as_raw());

    // 3. Omitted device (AUTO) on GPU-enabled session also reports GPU.
    let auto_path = dir.path().join("wb_auto.png");
    let auto = render(
        &mut eng,
        &mut state,
        &mut cfg,
        serde_json::json!({
            "path": auto_path,
            "preset": "workbench",
            "width": 320,
            "height": 180,
            "attach": "none"
        }),
    );
    assert_eq!(auto["width"], 320);
    assert_eq!(auto["height"], 180);
    assert_eq!(auto["device"], "GPU");

    // 4. Explicit CPU reports CPU (no stale GPU state).
    let cpu_path = dir.path().join("wb_cpu.png");
    let cpu = render(
        &mut eng,
        &mut state,
        &mut cfg,
        serde_json::json!({
            "path": cpu_path,
            "preset": "workbench",
            "device": "CPU",
            "width": 160,
            "height": 90,
            "attach": "none"
        }),
    );
    assert_eq!(cpu["width"], 160);
    assert_eq!(cpu["height"], 90);
    assert_eq!(cpu["device"], "CPU");
    let cpu_img = load_png(&cpu_path);
    assert_eq!((cpu_img.width(), cpu_img.height()), (160, 90));

    // 5. Portrait, square, and explicit widths follow aspect-preserving defaults.
    let scene = eng.active_scene().expect("active scene");
    eng.set_i32(scene, "render.resolution_x", 1080).unwrap();
    eng.set_i32(scene, "render.resolution_y", 1920).unwrap();
    let portrait_path = dir.path().join("wb_portrait.png");
    let portrait = render(
        &mut eng,
        &mut state,
        &mut cfg,
        serde_json::json!({
            "path": portrait_path,
            "preset": "workbench",
            "device": "GPU",
            "attach": "none"
        }),
    );
    assert_eq!(portrait["width"], 540);
    assert_eq!(portrait["height"], 960);
    assert_eq!(portrait["device"], "GPU");
    let portrait_img = load_png(&portrait_path);
    assert_eq!((portrait_img.width(), portrait_img.height()), (540, 960));

    eng.set_i32(scene, "render.resolution_x", 1024).unwrap();
    eng.set_i32(scene, "render.resolution_y", 1024).unwrap();
    let square_path = dir.path().join("wb_square.png");
    let square = render(
        &mut eng,
        &mut state,
        &mut cfg,
        serde_json::json!({
            "path": square_path,
            "preset": "workbench",
            "device": "GPU",
            "attach": "none"
        }),
    );
    assert_eq!(square["width"], 960);
    assert_eq!(square["height"], 960);
    assert_eq!(square["device"], "GPU");

    let explicit_path = dir.path().join("wb_explicit.png");
    let explicit = render(
        &mut eng,
        &mut state,
        &mut cfg,
        serde_json::json!({
            "path": explicit_path,
            "preset": "workbench",
            "device": "GPU",
            "width": 400,
            "height": 240,
            "attach": "none"
        }),
    );
    assert_eq!(explicit["width"], 400);
    assert_eq!(explicit["height"], 240);
    assert_eq!(explicit["device"], "GPU");
    let explicit_img = load_png(&explicit_path);
    assert_eq!((explicit_img.width(), explicit_img.height()), (400, 240));
    eprintln!(
        "[handler] default=960x540 device=GPU wireframe_device=GPU auto_device=GPU cpu_device=CPU portrait=540x960 square=960x960 explicit=400x240"
    );
}

fn load_png(path: &Path) -> image::RgbaImage {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "invalid PNG {}",
        path.display()
    );
    image::load_from_memory(&bytes)
        .unwrap_or_else(|e| panic!("decode {}: {e}", path.display()))
        .to_rgba8()
}
