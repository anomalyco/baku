//! Standalone CPU/GPU preview rasterizer benchmark (10k / 100k / 1M triangles).
//!
//! Run:
//!   cargo run --release -p ba-core --example preview_bench -- [all|cpu|gpu|parity]

use ba_core::bmesh::{Face, Mesh};
use ba_core::preview_raster::{
    self, Camera, Device, Frame, PreparedMesh, PreparedScene, Preset, Projection, Settings, Shading,
};
use glam::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use std::time::Instant;

/// Build a deterministic multi-sphere + ground-grid scene with approximately `target_tris`
/// triangles (using authored quads so wireframe also exercises quad triangulation & edge masks).
fn build_scene(target_tris: usize, smooth: bool) -> (Mesh, usize) {
    let mut mesh = Mesh::default();
    // 5 UV spheres arranged in depth (exercises overdraw, smooth normals, frustum, silhouettes).
    let spheres = [
        (Vec3::new(0.0, 0.0, 0.0), 1.35),
        (Vec3::new(-2.1, 0.2, -0.8), 1.05),
        (Vec3::new(2.0, -0.1, -0.6), 1.10),
        (Vec3::new(-0.9, 0.9, -2.2), 1.25),
        (Vec3::new(1.1, -0.7, -2.5), 1.20),
    ];
    let tris_per_sphere = (target_tris / spheres.len()).max(64);
    // Each quad = 2 tris; rings * segs * 2 ~= tris_per_sphere, segs = 2 * rings.
    let rings = ((tris_per_sphere as f64 / 4.0).sqrt().round() as usize).max(4);
    let segs = rings * 2;
    let mut total_tris = 0usize;

    for &(center, radius) in &spheres {
        let base = mesh.positions.len();
        // Top & bottom poles + (rings - 1) latitude rings.
        mesh.positions.push(center + Vec3::new(0.0, radius, 0.0));
        for r in 1..rings {
            let theta = PI * (r as f32) / (rings as f32);
            let (st, ct) = theta.sin_cos();
            for s in 0..segs {
                let phi = TAU * (s as f32) / (segs as f32);
                let (sp, cp) = phi.sin_cos();
                mesh.positions
                    .push(center + Vec3::new(st * cp, ct, st * sp) * radius);
            }
        }
        let bottom = mesh.positions.len();
        mesh.positions.push(center + Vec3::new(0.0, -radius, 0.0));

        // Top cap triangles.
        for s in 0..segs {
            let s_next = (s + 1) % segs;
            let mut f = Face::new([base, base + 1 + s_next, base + 1 + s]);
            f.smooth = smooth;
            mesh.faces.push(f);
            total_tris += 1;
        }
        // Middle quads.
        for r in 0..(rings - 2) {
            let r0 = base + 1 + r * segs;
            let r1 = r0 + segs;
            for s in 0..segs {
                let s_next = (s + 1) % segs;
                let mut f = Face::new([r0 + s, r0 + s_next, r1 + s_next, r1 + s]);
                f.smooth = smooth;
                mesh.faces.push(f);
                total_tris += 2;
            }
        }
        // Bottom cap triangles.
        let last_ring = base + 1 + (rings - 2) * segs;
        for s in 0..segs {
            let s_next = (s + 1) % segs;
            let mut f = Face::new([bottom, last_ring + s, last_ring + s_next]);
            f.smooth = smooth;
            mesh.faces.push(f);
            total_tris += 1;
        }
    }
    (mesh, total_tris)
}

fn orbit_camera(i: usize, total: usize) -> Camera {
    let angle = TAU * (i as f32) / (total as f32) * 0.25;
    Camera {
        eye: Vec3::new(angle.sin() * 6.5, 1.2, angle.cos() * 6.5),
        target: Vec3::new(0.0, 0.0, -0.8),
        up: Vec3::Y,
        projection: Projection::Perspective {
            vertical_fov: 45f32.to_radians(),
        },
        near: 0.05,
        far: 100.0,
        shift: Vec2::ZERO,
        pixel_aspect: 1.0,
    }
}

fn bench_one(
    backend: &str,
    label: &str,
    w: usize,
    h: usize,
    tris: usize,
    iters: usize,
    mut run: impl FnMut(Camera) -> Frame,
) {
    let warm = run(orbit_camera(0, iters));
    let mut checksum = 0u64;
    for px in warm.rgba.iter().step_by(97) {
        checksum = checksum
            .wrapping_mul(131)
            .wrapping_add(u32::from_le_bytes(*px) as u64);
    }
    let mut times = Vec::with_capacity(iters);
    for i in 0..iters {
        let cam = orbit_camera(i, iters);
        let t0 = Instant::now();
        let frame = run(cam);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        checksum ^= frame.rgba[frame.rgba.len() / 2][0] as u64;
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let median = times[times.len() / 2];
    let min = times[0];
    println!("{backend},{label},{w}x{h},{tris},{iters},{median:.3},{min:.3},{checksum:016x}");
}

fn run_parity() {
    if !preview_raster::gpu_available() {
        println!("parity: skipped (GPU unavailable)");
        return;
    }
    let cases = [
        (
            "wb_flat",
            Preset::Workbench,
            Shading::Flat,
            false,
            [48, 50, 55, 255],
            false,
        ),
        (
            "wb_smooth",
            Preset::Workbench,
            Shading::Clay,
            true,
            [48, 50, 55, 255],
            false,
        ),
        (
            "wb_matcap",
            Preset::Workbench,
            Shading::Matcap,
            true,
            [48, 50, 55, 255],
            false,
        ),
        (
            "wire_flat",
            Preset::Wireframe,
            Shading::Flat,
            false,
            [48, 50, 55, 255],
            false,
        ),
        (
            "transparent_ssaa",
            Preset::Workbench,
            Shading::Clay,
            true,
            [0, 0, 0, 0],
            true,
        ),
    ];
    println!("parity_mode,mae,psnr_db,max_depth_err,depth_mismatch_px");
    let cam = orbit_camera(0, 8);
    for &(label, preset, shading, smooth, background, ssaa) in &cases {
        let (mesh, _) = build_scene(10_000, smooth);
        let scene = PreparedScene::from_mesh(Arc::new(
            PreparedMesh::from_bmesh(&mesh).expect("prepare mesh"),
        ));
        let settings = Settings {
            width: 640,
            height: 360,
            preset,
            shading,
            background,
            ssaa,
            ..Default::default()
        };
        let (cpu, _) = preview_raster::render_scene_opts(&scene, cam, settings, Device::Cpu, true)
            .expect("cpu render");
        let (gpu, _) = preview_raster::render_scene_opts(&scene, cam, settings, Device::Gpu, true)
            .expect("gpu render");
        let mut abs_sum = 0f64;
        let mut sq_sum = 0f64;
        let channels = (cpu.rgba.len() * 4) as f64;
        for (a, b) in cpu.rgba.iter().zip(&gpu.rgba) {
            for c in 0..4 {
                let d = f64::from(a[c]) - f64::from(b[c]);
                abs_sum += d.abs();
                sq_sum += d * d;
            }
        }
        let mae = abs_sum / channels;
        let mse = sq_sum / channels;
        let psnr = if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        };
        let mut max_depth_err = 0f32;
        let mut depth_mismatch = 0usize;
        for (&dc, &dg) in cpu.depth.iter().zip(&gpu.depth) {
            match (dc.is_finite(), dg.is_finite()) {
                (true, true) => max_depth_err = max_depth_err.max((dc - dg).abs()),
                (false, false) => {}
                _ => depth_mismatch += 1,
            }
        }
        println!("{label},{mae:.4},{psnr:.2},{max_depth_err:.6},{depth_mismatch}");
    }

    // Confirm GPU mesh buffer cache does not re-upload during an orbit loop.
    let (mesh, _) = build_scene(10_000, true);
    let scene = PreparedScene::from_mesh(Arc::new(
        PreparedMesh::from_bmesh(&mesh).expect("prepare mesh"),
    ));
    let settings = Settings {
        width: 640,
        height: 360,
        ..Default::default()
    };
    let _ = preview_raster::render_scene_opts(&scene, orbit_camera(0, 8), settings, Device::Gpu, false)
        .expect("gpu warmup");
    let before = preview_raster::gpu_stats();
    for i in 1..8 {
        let _ = preview_raster::render_scene_opts(
            &scene,
            orbit_camera(i, 8),
            settings,
            Device::Gpu,
            false,
        )
        .expect("gpu orbit");
    }
    let after = preview_raster::gpu_stats();
    println!(
        "gpu_stats_before: uploads={} hits={} frames={} cached_meshes={}",
        before.uploads, before.hits, before.frames, before.cached_meshes
    );
    println!(
        "gpu_stats_after:  uploads={} hits={} frames={} cached_meshes={} (delta_uploads={})",
        after.uploads,
        after.hits,
        after.frames,
        after.cached_meshes,
        after.uploads.saturating_sub(before.uploads)
    );
}

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_else(|| "all".to_owned());
    let (do_cpu, do_gpu, do_parity) = match arg.as_str() {
        "all" => (true, true, true),
        "cpu" => (true, false, false),
        "gpu" => (false, true, true),
        "parity" => (false, false, true),
        other => {
            eprintln!("usage: preview_bench [all|cpu|gpu|parity] (got '{other}')");
            std::process::exit(2);
        }
    };

    let has_gpu = (do_gpu || do_parity) && preview_raster::gpu_available();
    if do_gpu && !has_gpu {
        eprintln!("note: GPU preview backend unavailable; skipping gpu rows");
    }

    if do_cpu || (do_gpu && has_gpu) {
        let sizes = [(1280usize, 720usize), (1920, 1080)];
        let targets = [10_000usize, 100_000, 1_000_000];
        let modes = [
            ("wb_flat", Preset::Workbench, Shading::Flat, false),
            ("wb_smooth", Preset::Workbench, Shading::Clay, true),
            ("wb_matcap", Preset::Workbench, Shading::Matcap, true),
            ("wire_flat", Preset::Wireframe, Shading::Flat, false),
        ];

        println!("backend,mode,res,tris,iters,median_ms,min_ms,checksum");
        for &target in &targets {
            for &(label, preset, shading, smooth) in &modes {
                let (mesh, tris) = build_scene(target, smooth);
                let scene = PreparedScene::from_mesh(Arc::new(
                    PreparedMesh::from_bmesh(&mesh).expect("prepare mesh"),
                ));
                for &(w, h) in &sizes {
                    let iters = if target >= 1_000_000 { 7 } else { 11 };
                    let settings = Settings {
                        width: w,
                        height: h,
                        preset,
                        shading,
                        ..Default::default()
                    };
                    if do_cpu {
                        bench_one("cpu_raw", label, w, h, tris, iters, |cam| {
                            preview_raster::render(&mesh, cam, settings).expect("cpu_raw render")
                        });
                        bench_one("cpu_cached", label, w, h, tris, iters, |cam| {
                            preview_raster::render_scene_opts(
                                &scene,
                                cam,
                                settings,
                                Device::Cpu,
                                true,
                            )
                            .expect("cpu_cached render")
                            .0
                        });
                        bench_one("cpu_rgba", label, w, h, tris, iters, |cam| {
                            preview_raster::render_scene_opts(
                                &scene,
                                cam,
                                settings,
                                Device::Cpu,
                                false,
                            )
                            .expect("cpu_rgba render")
                            .0
                        });
                    }
                    if do_gpu && has_gpu {
                        bench_one("gpu", label, w, h, tris, iters, |cam| {
                            preview_raster::render_scene_opts(
                                &scene,
                                cam,
                                settings,
                                Device::Gpu,
                                true,
                            )
                            .expect("gpu render")
                            .0
                        });
                        bench_one("gpu_rgba", label, w, h, tris, iters, |cam| {
                            preview_raster::render_scene_opts(
                                &scene,
                                cam,
                                settings,
                                Device::Gpu,
                                false,
                            )
                            .expect("gpu_rgba render")
                            .0
                        });
                    }
                }
            }
        }
    }

    if do_parity {
        run_parity();
    }
}
