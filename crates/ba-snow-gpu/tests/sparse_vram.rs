use std::{
    collections::HashMap,
    process::Command,
    sync::{Arc, Mutex, PoisonError},
    time::Instant,
};

/// Serializes in-process GPU sessions so `sequential_high_res_solves_release_vram_cleanly`
/// can observe `GpuContext` drop without racing sibling tests in this binary.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

use ba_fluid_gpu::{
    collider::{ColliderKeyframe, ColliderShape},
    gpu_context::{GpuContext, gpu_available},
};
use ba_snow_gpu::{
    SnowCollider, SnowConfig, SnowMaterial, SnowParticle, SnowSceneConfig, SnowSession, SnowSolver,
    Volume, VolumeShape,
};
use bytemuck::Zeroable;
use glam::Quat;

fn gpu() -> bool {
    if !gpu_available() {
        eprintln!("skipping: no GPU adapter");
        return false;
    }
    true
}

/// Queries this process's GPU memory usage in MiB via `nvidia-smi`, returning
/// `Some(0)` when the process holds no active CUDA/Vulkan context on NVIDIA, or
/// `None` if `nvidia-smi` is unavailable.
fn process_vram_mib() -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let my_pid = std::process::id();
    let text = String::from_utf8_lossy(&out.stdout);
    let mut sum = 0u64;
    for line in text.lines() {
        let mut parts = line.split(',').map(str::trim);
        if let (Some(pid_s), Some(mem_s)) = (parts.next(), parts.next())
            && pid_s.parse::<u32>().ok() == Some(my_pid)
            && let Ok(mib) = mem_s.parse::<u64>()
        {
            sum += mib;
        }
    }
    Some(sum)
}

fn ground() -> SnowCollider {
    SnowCollider::new(
        "ground",
        ColliderShape::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        },
    )
    .grip(0.5, 0.0)
}

fn slab(min: [f32; 3], max: [f32; 3], spacing: f32) -> Vec<SnowParticle> {
    let n = [0, 1, 2].map(|k| ((max[k] - min[k]) / spacing).round() as usize);
    let mut out = Vec::with_capacity(n[0] * n[1] * n[2]);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let p = [x, y, z].map(|i| (i as f32 + 0.5) * spacing);
                let pos = [min[0] + p[0], min[1] + p[1], min[2] + p[2]];
                out.push(SnowParticle {
                    position: pos,
                    fill: 1.0,
                    overburden: (max[2] - pos[2]).max(0.0),
                    ..Zeroable::zeroed()
                });
            }
        }
    }
    out
}

fn canonical(mut pts: Vec<SnowParticle>) -> Vec<SnowParticle> {
    pts.sort_by(|a, b| {
        a.position[0]
            .to_bits()
            .cmp(&b.position[0].to_bits())
            .then_with(|| a.position[1].to_bits().cmp(&b.position[1].to_bits()))
            .then_with(|| a.position[2].to_bits().cmp(&b.position[2].to_bits()))
            .then_with(|| a.compaction.to_bits().cmp(&b.compaction.to_bits()))
            .then_with(|| a.damage.to_bits().cmp(&b.damage.to_bits()))
    });
    pts
}

fn assert_closed_manifold(indices: &[u32]) {
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    for t in indices.as_chunks::<3>().0 {
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            *edges.entry((t[i], t[j])).or_insert(0) += 1;
            *edges.entry((t[j], t[i])).or_insert(0) -= 1;
        }
    }
    let unpaired = edges.values().filter(|&&n| n != 0).count();
    assert_eq!(unpaired, 0, "mesh must be a closed watertight manifold");
}

fn surface_height_map(pts: &[SnowParticle], bin: f32) -> HashMap<(i32, i32), f32> {
    let mut map: HashMap<(i32, i32), f32> = HashMap::new();
    for p in pts {
        let key = (
            (p.position[0] / bin).floor() as i32,
            (p.position[1] / bin).floor() as i32,
        );
        map.entry(key)
            .and_modify(|z| *z = z.max(p.position[2]))
            .or_insert(p.position[2]);
    }
    map
}

#[test]
fn paged_sleeping_tiles_match_resident_and_stitch_watertight_mesh() {
    if !gpu() {
        return;
    }
    let _guard = lock_gpu();
    let cell = 0.015;
    // 2.0 m strip spans ~5 macro-tiles (each 32 * 0.015 = 0.48 m).
    let (r, x0, x1, frames) = (0.18f32, -0.55f32, 0.55f32, 20);
    let lie = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let keys: Vec<ColliderKeyframe> = (0..=frames)
        .map(|f| {
            let x = x0 + (x1 - x0) * f as f32 / frames as f32;
            ColliderKeyframe {
                frame: f,
                translation: [x, 0.0, r + 0.04],
                rotation: (Quat::from_rotation_y((x - x0) / r) * lie).to_array(),
            }
        })
        .collect();
    let make_cfg = |tile_vram_target: u64| SnowConfig {
        cell,
        min: [-1.15, -0.35, -0.05],
        max: [1.15, 0.35, 0.55],
        colliders: vec![
            ground(),
            SnowCollider::new(
                "wheel",
                ColliderShape::Cylinder {
                    center: [0.0; 3],
                    radius: r,
                    half_height: 0.06,
                },
            )
            .keys(keys.clone())
            .grip(0.4, 0.0),
        ],
        rest_frames: 3,
        tile_vram_target,
        ..Default::default()
    };
    let points = slab([-1.0, -0.24, 0.0], [1.0, 0.24, 0.12], cell * 0.5);

    let mut resident = SnowSolver::new(make_cfg(u64::MAX)).unwrap();
    resident.add(&points, true).unwrap();

    let mut paged = SnowSolver::new(make_cfg(1)).unwrap();
    paged.add(&points, true).unwrap();
    assert!(
        paged.vram_stats().parked_tiles > 0,
        "at-rest particles must park directly to host when target=1"
    );

    let mut saw_parked_mid = 0u32;
    for f in 0..(frames + 8) {
        let sr = resident.step_frame().unwrap();
        let sp = paged.step_frame().unwrap();
        assert_eq!(sp.particles, sr.particles, "frame {f} particle count");
        saw_parked_mid = saw_parked_mid.max(sp.parked_tiles);
        if f == frames / 2 {
            // Exercise mid-solve slabbed meshing + GPU active-window restore.
            let mr = resident.mesh().unwrap();
            let mp = paged.mesh().unwrap();
            assert_closed_manifold(&mp.indices);
            assert_eq!(mp.positions.len(), mr.positions.len(), "mid mesh verts");
            assert_eq!(mp.indices.len(), mr.indices.len(), "mid mesh indices");
        }
    }
    assert!(saw_parked_mid > 0, "must keep sleeping macro-tiles parked");

    let pr = canonical(resident.read_particles().unwrap());
    let pp = canonical(paged.read_particles().unwrap());
    assert_eq!(pr.len(), pp.len());
    let mut max_pos_err = 0.0f32;
    let mut max_comp_err = 0.0f32;
    for (a, b) in pr.iter().zip(&pp) {
        for k in 0..3 {
            max_pos_err = max_pos_err.max((a.position[k] - b.position[k]).abs());
        }
        max_comp_err = max_comp_err.max((a.compaction - b.compaction).abs());
    }
    let mr = resident.mesh().unwrap();
    let mp = paged.mesh().unwrap();
    assert_closed_manifold(&mp.indices);
    assert_eq!(mp.positions.len(), mr.positions.len(), "final mesh verts");
    assert_eq!(mp.indices.len(), mr.indices.len(), "final mesh indices");

    // `refine_mesh` accumulates neighbor sums in vertex-index order, so match
    // vertices spatially rather than by raw `to_bits()` sort order.
    let (max_mesh_err, _) = nearest_point_errors(&mr.positions, &mp.positions, cell);

    eprintln!(
        "paged vs resident: max_pos_err={max_pos_err:.3e} max_comp_err={max_comp_err:.3e} max_mesh_err={max_mesh_err:.3e} max_parked_tiles={saw_parked_mid} final_parked_tiles={}",
        paged.vram_stats().parked_tiles
    );
    assert!(max_pos_err < 1e-6, "max_pos_err={max_pos_err}");
    assert!(max_comp_err < 1e-6, "max_comp_err={max_comp_err}");
    assert!(max_mesh_err < 1e-6, "max_mesh_err={max_mesh_err}");
}

fn nearest_point_errors(a: &[[f32; 3]], b: &[[f32; 3]], bin: f32) -> (f32, f64) {
    let mut grid: HashMap<(i32, i32, i32), Vec<[f32; 3]>> = HashMap::new();
    let key_of = |p: [f32; 3]| {
        (
            (p[0] / bin).floor() as i32,
            (p[1] / bin).floor() as i32,
            (p[2] / bin).floor() as i32,
        )
    };
    for &p in b {
        grid.entry(key_of(p)).or_default().push(p);
    }
    let mut max_d = 0.0f32;
    let mut sum_sq = 0.0f64;
    for &p in a {
        let (kx, ky, kz) = key_of(p);
        let mut best_sq = f32::MAX;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(kx + dx, ky + dy, kz + dz)) {
                        for &q in bucket {
                            let ex = p[0] - q[0];
                            let ey = p[1] - q[1];
                            let ez = p[2] - q[2];
                            let d2 = ex * ex + ey * ey + ez * ez;
                            if d2 < best_sq {
                                best_sq = d2;
                            }
                        }
                    }
                }
            }
        }
        let d = best_sq.sqrt();
        max_d = max_d.max(d);
        sum_sq += f64::from(best_sq);
    }
    (max_d, (sum_sq / a.len().max(1) as f64).sqrt())
}

fn nearest_position_errors(a: &[SnowParticle], b: &[SnowParticle], bin: f32) -> (f32, f64) {
    let pa: Vec<[f32; 3]> = a.iter().map(|p| p.position).collect();
    let pb: Vec<[f32; 3]> = b.iter().map(|p| p.position).collect();
    nearest_point_errors(&pa, &pb, bin)
}

#[test]
fn active_tile_sleeping_matches_full_domain_on_impact() {
    if !gpu() {
        return;
    }
    let _guard = lock_gpu();
    let cell = 0.015;
    // Choose fps so the elastic P-wave (c_p ~ 21 m/s) travels less than one
    // 4-cell wake ring (0.06 m) per frame, testing exact active/ghost-ring
    // stress and momentum conservation without artificial wave reflection.
    let fps = 480.0;
    let key = |frame, z| ColliderKeyframe {
        frame,
        translation: [0.0, 0.0, z],
        rotation: Quat::IDENTITY.to_array(),
    };
    let impactor = SnowCollider::new(
        "stamp",
        ColliderShape::Box {
            center: [0.0, 0.0, 0.04],
            half_extents: [0.05, 0.05, 0.04],
        },
    )
    .keys(vec![key(0, 0.122), key(12, 0.098), key(16, 0.098)])
    .grip(0.4, 0.0);

    let make_cfg = |active_tiles: bool, tile_vram_target: u64, fps: f32| SnowConfig {
        cell,
        fps,
        min: [-1.9, -0.35, -0.05],
        max: [1.9, 0.35, 0.45],
        gravity: [0.0, 0.0, 0.0],
        colliders: vec![ground(), impactor.clone()],
        rest_speed: 1e-6,
        rest_frames: 16,
        active_tiles,
        tile_vram_target,
        ..Default::default()
    };
    let points = slab([-1.8, -0.24, 0.0], [1.8, 0.24, 0.12], cell * 0.5);

    let mut full = SnowSolver::new(make_cfg(false, u64::MAX, fps)).unwrap();
    full.add(&points, true).unwrap();
    for _ in 0..8 {
        full.step_frame().unwrap();
    }

    let mut sparse = SnowSolver::new(make_cfg(true, 1, fps)).unwrap();
    sparse.add(&points, true).unwrap();
    let mut peak_active_ratio = 0.0f64;
    for _ in 0..8 {
        let st = sparse.step_frame().unwrap();
        peak_active_ratio =
            peak_active_ratio.max(f64::from(st.active_blocks) / f64::from(st.blocks.max(1)));
    }

    let pf = full.read_particles().unwrap();
    let ps = sparse.read_particles().unwrap();
    assert_eq!(pf.len(), ps.len());

    // Confirm the impact actually carved a real indentation under the stamp.
    let center_top = ps
        .iter()
        .filter(|p| p.position[0].abs() < 0.03 && p.position[1].abs() < 0.03)
        .map(|p| p.position[2])
        .fold(0.0f32, f32::max);
    assert!(
        center_top < 0.112,
        "impactor must deform snow: center_top={center_top}"
    );

    let hf = surface_height_map(&pf, cell);
    let hs = surface_height_map(&ps, cell);
    let mut max_h_err = 0.0f32;
    let mut mean_h_err = 0.0f64;
    let mut count = 0usize;
    for (k, &zf) in &hf {
        if let Some(&zs) = hs.get(k) {
            let d = (zf - zs).abs();
            max_h_err = max_h_err.max(d);
            mean_h_err += f64::from(d);
            count += 1;
        }
    }
    mean_h_err /= count.max(1) as f64;

    let (max_p_err, rms_p_err) = nearest_position_errors(&pf, &ps, cell);

    // Also measure 24 fps stepping speedup (active-tile vs full-domain),
    // excluding one-time device/pipeline creation.
    drop((full, sparse));
    let mut full24 = SnowSolver::new(SnowConfig {
        rest_speed: 0.03,
        ..make_cfg(false, u64::MAX, 24.0)
    })
    .unwrap();
    full24.add(&points, true).unwrap();
    let t0 = Instant::now();
    for _ in 0..6 {
        full24.step_frame().unwrap();
    }
    let full_ms = t0.elapsed().as_secs_f64() * 1000.0;
    drop(full24);

    let mut sparse24 = SnowSolver::new(SnowConfig {
        rest_speed: 0.03,
        ..make_cfg(true, 0, 24.0)
    })
    .unwrap();
    sparse24.add(&points, true).unwrap();
    let t1 = Instant::now();
    for _ in 0..6 {
        sparse24.step_frame().unwrap();
    }
    let sparse_ms = t1.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "active-tile vs full-domain: center_top={center_top:.4} max_h_err={max_h_err:.3e} mean_h_err={mean_h_err:.3e} max_p_err={max_p_err:.3e} rms_p_err={rms_p_err:.3e} peak_active_ratio={peak_active_ratio:.3} | 24fps full={full_ms:.1}ms sparse={sparse_ms:.1}ms ({:.1}x)",
        full_ms / sparse_ms.max(0.1)
    );
    assert!(
        peak_active_ratio < 0.5,
        "expected most of the strip to stay asleep, got {peak_active_ratio:.3}"
    );
    assert!(
        max_h_err < 1e-4,
        "surface height mismatch: max_h_err={max_h_err:.3e}"
    );
    assert!(
        max_p_err < 1e-4,
        "particle position mismatch: max_p_err={max_p_err:.3e}"
    );
}

#[test]
fn sequential_high_res_solves_release_vram_cleanly() {
    if !gpu() {
        return;
    }
    let _guard = lock_gpu();
    // 1.1 x 2.3 x 0.7 m at 7 mm (with 0.25 m deep snow = ~15M particles).
    let make_scene = || {
        let key = |frame, z| ColliderKeyframe {
            frame,
            translation: [0.0, 0.0, z],
            rotation: Quat::IDENTITY.to_array(),
        };
        let boot = SnowCollider::new(
            "boot",
            ColliderShape::Box {
                center: [0.0, 0.0, 0.06],
                half_extents: [0.06, 0.14, 0.06],
            },
        )
        .keys(vec![key(0, 0.27), key(2, 0.18)])
        .grip(0.45, 0.0);
        SnowSceneConfig {
            solver: SnowConfig {
                cell: 0.007,
                min: [-0.55, -1.15, -0.05],
                max: [0.55, 1.15, 0.65],
                colliders: vec![ground(), boot],
                materials: vec![SnowMaterial::packed()],
                ..Default::default()
            },
            volumes: vec![Volume {
                shape: VolumeShape::Box {
                    min: [-0.52, -1.12, 0.0],
                    max: [0.52, 1.12, 0.25],
                },
                velocity: [0.0; 3],
                material: 0,
                at_rest: true,
            }],
            ..Default::default()
        }
    };

    let baseline_mib = process_vram_mib();
    for run in 0..2 {
        let t0 = Instant::now();
        let ctx = GpuContext::acquire().unwrap();
        let weak_ctx = Arc::downgrade(&ctx);
        let mut session = SnowSession::with_context(ctx, make_scene()).unwrap();
        let st1 = session.step().unwrap();
        let st2 = session.step().unwrap();
        let frame = session.frame().unwrap();
        let after_mesh = session.vram_stats();
        let during_mib = process_vram_mib();

        session.release_scratch();
        let after_scratch = session.vram_stats();
        assert_eq!(after_scratch.mesh, 0, "mesher scratch must be freed");
        assert_eq!(after_scratch.staging, 0, "staging buffer must be freed");
        assert!(
            after_scratch.total < after_mesh.total,
            "release_scratch must drop VRAM"
        );
        assert!(!frame.mesh.positions.is_empty());

        let peak_gb = after_mesh.peak as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "7mm run {run}: {:.2}s particles={} active=({},{}) parked_tiles={} peak={peak_gb:.2} GiB (particles={:.1}M grid={:.1}M mesh={:.1}M pages={:.1}M staging={:.1}M) after_scratch={:.1}M nvidia_mib={during_mib:?}",
            t0.elapsed().as_secs_f64(),
            st2.particles,
            st1.active,
            st2.active,
            after_mesh.parked_tiles,
            after_mesh.particles as f64 / (1024.0 * 1024.0),
            after_mesh.grid as f64 / (1024.0 * 1024.0),
            after_mesh.mesh as f64 / (1024.0 * 1024.0),
            after_mesh.pages as f64 / (1024.0 * 1024.0),
            after_mesh.staging as f64 / (1024.0 * 1024.0),
            after_scratch.total as f64 / (1024.0 * 1024.0),
        );
        assert!(
            peak_gb < 4.0,
            "1.1x2.3x0.7m @ 7mm peak VRAM should stay well under 4 GiB, got {peak_gb:.2} GiB"
        );

        drop(frame);
        drop(session);
        assert!(
            weak_ctx.upgrade().is_none(),
            "dropping SnowSession must release the shared GpuContext when no other solver is live"
        );
        let after_drop_mib = process_vram_mib();
        eprintln!(
            "7mm run {run} after drop: baseline_mib={baseline_mib:?} after_drop_mib={after_drop_mib:?}"
        );
        if let (Some(base), Some(after)) = (baseline_mib, after_drop_mib) {
            assert!(
                after <= base + 64,
                "process VRAM did not return to baseline: base={base} MiB after={after} MiB"
            );
        }
    }
}

#[test]
#[ignore = "heavy 8 m @ 4 mm rolling treaded-tire benchmark; run with --release -- --ignored --nocapture"]
fn rolling_treaded_tire_8m_at_4mm_benchmark() {
    if !gpu() {
        return;
    }
    let _guard = lock_gpu();
    let cell = 0.004f32;
    let depth = 0.08f32;
    let r = 0.28f32;
    let lug_h = 0.014f32; // 14 mm tread lugs (3.5 cells)
    let half_w = 0.10f32;
    let n_lugs = 20usize;
    let (x0, x1, frames) = (-3.6f32, 3.6f32, 48i32);
    let axle_z = r + 0.036; // carcass sinks to z=0.036 (44 mm), lugs to z=0.022 (58 mm)

    let lie = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let wheel_keys: Vec<ColliderKeyframe> = (0..=frames)
        .map(|f| {
            let x = x0 + (x1 - x0) * f as f32 / frames as f32;
            let theta = (x - x0) / r;
            ColliderKeyframe {
                frame: f,
                translation: [x, 0.0, axle_z],
                rotation: (Quat::from_rotation_y(theta) * lie).to_array(),
            }
        })
        .collect();

    let mut colliders = vec![
        ground(),
        SnowCollider::new(
            "tire_carcass",
            ColliderShape::Cylinder {
                center: [0.0; 3],
                radius: r,
                half_height: half_w,
            },
        )
        .keys(wheel_keys)
        .grip(0.45, 0.0),
    ];

    // Add 20 radial tread lug bars sharing the wheel's exact rolling motion.
    for i in 0..n_lugs {
        let phi = (i as f32) * std::f32::consts::TAU / (n_lugs as f32);
        let lug_keys: Vec<ColliderKeyframe> = (0..=frames)
            .map(|f| {
                let x = x0 + (x1 - x0) * f as f32 / frames as f32;
                let theta = (x - x0) / r + phi;
                let rot = Quat::from_rotation_y(theta);
                let offset = rot * glam::Vec3::new(0.0, 0.0, -(r + lug_h * 0.5));
                ColliderKeyframe {
                    frame: f,
                    translation: [x + offset.x, 0.0, axle_z + offset.z],
                    rotation: rot.to_array(),
                }
            })
            .collect();
        colliders.push(
            SnowCollider::new(
                format!("lug_{i}"),
                ColliderShape::Box {
                    center: [0.0; 3],
                    half_extents: [0.014, half_w * 0.92, lug_h * 0.5],
                },
            )
            .keys(lug_keys)
            .grip(0.5, 0.0),
        );
    }

    let t_init = Instant::now();
    let mut session = SnowSession::new(SnowSceneConfig {
        solver: SnowConfig {
            cell,
            min: [-4.05, -0.60, -0.04],
            max: [4.05, 0.60, 0.25],
            colliders,
            materials: vec![SnowMaterial::packed()],
            rest_frames: 4,
            // Force eager paging so the initial chunked add doesn't hold 1 GiB
            // of far-away sleeping snow unnecessarily.
            tile_vram_target: 512 * 1024 * 1024,
            ..Default::default()
        },
        volumes: vec![Volume {
            shape: VolumeShape::Box {
                min: [-4.0, -0.58, 0.0],
                max: [4.0, 0.58, depth],
            },
            velocity: [0.0; 3],
            material: 0,
            at_rest: true,
        }],
        ..Default::default()
    })
    .unwrap();
    let init_s = t_init.elapsed().as_secs_f64();
    let init_vram = session.vram_stats();
    eprintln!(
        "8m@4mm init: {init_s:.2}s total_particles={} parked_tiles={} host_parked={:.2} GiB gpu_vram={:.1} MiB",
        session.solver().stats().particles,
        init_vram.parked_tiles,
        init_vram.host_parked_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        init_vram.total as f64 / (1024.0 * 1024.0),
    );

    let t_sim = Instant::now();
    let mut max_active_ratio = 0.0f64;
    let mut sum_active_ratio = 0.0f64;
    let mut peak_nvidia_mib = 0u64;
    let total_frames = frames + 6;
    for f in 0..total_frames {
        let st = session.step().unwrap();
        let ratio = f64::from(st.active_blocks) / f64::from(st.blocks.max(1));
        max_active_ratio = max_active_ratio.max(ratio);
        sum_active_ratio += ratio;
        if f % 8 == 0 || f == total_frames - 1 {
            if let Some(m) = process_vram_mib() {
                peak_nvidia_mib = peak_nvidia_mib.max(m);
            }
            eprintln!(
                "  f{:02}: active={}/{} ({:.2}%) resident={} parked_tiles={} vram={:.2} GiB peak={:.2} GiB sub={} nv={} MiB",
                st.frame,
                st.active_blocks,
                st.blocks,
                ratio * 100.0,
                st.resident_particles,
                st.parked_tiles,
                st.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                st.peak_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                st.substeps,
                peak_nvidia_mib,
            );
        }
    }
    let sim_s = t_sim.elapsed().as_secs_f64();
    let vs = session.vram_stats();
    let peak_gb = vs.peak as f64 / (1024.0 * 1024.0 * 1024.0);
    let mean_ratio = sum_active_ratio / f64::from(total_frames);

    // Verify crisp carved track and periodic tread-lug depth across the full 8 m strip
    // using two single-pass bounded reads (centerline rut + undisturbed flank).
    let track_pts = session
        .solver()
        .read_particles_in_bounds([-3.35, -0.04, 0.0], [3.25, 0.04, 0.20])
        .unwrap();
    let flank_pts = session
        .solver()
        .read_particles_in_bounds([-3.35, 0.40, 0.0], [3.25, 0.48, 0.20])
        .unwrap();
    let mut carved_depths = Vec::new();
    let mut tread_reliefs = Vec::new();
    let mut station_vmax = Vec::new();
    for k in 0..10 {
        let xc = -3.2 + 0.7 * k as f32;
        let mut bins: HashMap<i32, f32> = HashMap::new();
        let mut vmax = 0.0f32;
        for p in &track_pts {
            if (p.position[0] - xc).abs() > 0.10 {
                continue;
            }
            let v = (p.velocity[0] * p.velocity[0]
                + p.velocity[1] * p.velocity[1]
                + p.velocity[2] * p.velocity[2])
                .sqrt();
            vmax = vmax.max(v);
            let bx = ((p.position[0] - (xc - 0.10)) / cell).floor() as i32;
            bins.entry(bx)
                .and_modify(|z| *z = z.max(p.position[2]))
                .or_insert(p.position[2]);
        }
        assert!(!bins.is_empty(), "missing particles at x={xc}");
        let z_min = bins.values().copied().fold(f32::MAX, f32::min);
        let z_max = bins.values().copied().fold(f32::MIN, f32::max);
        carved_depths.push(depth - z_min);
        tread_reliefs.push(z_max - z_min);
        station_vmax.push(vmax);

        let flank_top = flank_pts
            .iter()
            .filter(|p| (p.position[0] - xc).abs() <= 0.02)
            .map(|p| p.position[2])
            .fold(0.0f32, f32::max);
        assert!(
            (flank_top - (depth - cell * 0.25)).abs() < 0.002,
            "undisturbed flank moved at x={xc}: {flank_top}"
        );
    }
    eprintln!("  station_vmax (m/s): {station_vmax:.4?}");

    eprintln!(
        "8m@4mm DONE: sim={sim_s:.2}s peak_vram={peak_gb:.2} GiB peak_nvidia={peak_nvidia_mib} MiB mean_active={:.2}% max_active={:.2}%",
        mean_ratio * 100.0,
        max_active_ratio * 100.0,
    );
    eprintln!("  carved_depths (m): {carved_depths:.4?}");
    eprintln!("  tread_reliefs (m): {tread_reliefs:.4?}");

    assert!(peak_gb < 6.0, "peak VRAM exceeded 6 GiB: {peak_gb:.2} GiB");
    assert!(
        mean_ratio < 0.20,
        "mean active-tile ratio too high: {:.2}%",
        mean_ratio * 100.0
    );
    for (i, (&d, &rel)) in carved_depths.iter().zip(&tread_reliefs).enumerate() {
        assert!(d > 0.035, "station {i} carved depth too shallow: {d:.4} m");
        assert!(rel > 0.006, "station {i} tread relief too weak: {rel:.4} m");
    }

    drop(session);
    let after_mib = process_vram_mib();
    eprintln!("8m@4mm after drop: nvidia_mib={after_mib:?}");
}