//! 5000-shard concrete/glass leaning structure collapse baked by ba-rigid-gpu::solve.
//! Writes per-frame joined box positions plus static topology/material buffers for Baku.
use anyhow::{Context, Result, bail, ensure};
use ba_rigid_gpu::{Body, Pose, Settings, Shape, estimate_bytes, solve};
use glam::{Quat, Vec3};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

const CONCRETE: u32 = 4200;
const GLASS: u32 = 800;
const SHARDS: usize = 5000;
const VERTS_PER_SHARD: usize = 8;
const FACES_PER_SHARD: usize = 6;
const FRAME_DEFAULT: u32 = 96;
const FPS: f32 = 24.0;

// Corner order: (-x,-y,-z), (+x,-y,-z), (+x,+y,-z), (-x,+y,-z),
//              (-x,-y,+z), (+x,-y,+z), (+x,+y,+z), (-x,+y,+z)
const QUAD_INDICES: [[u32; 4]; 6] = [
    [0, 3, 2, 1],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [3, 0, 4, 7],
    [1, 2, 6, 5],
];

struct Shard {
    half: Vec3,
    kind: u32, // 0 concrete, 1 glass
    tint: [f32; 4],
}

struct Args {
    out: PathBuf,
    frames: u32,
    substeps: u32,
    iterations: u32,
    budget_mb: u64,
}

fn parse_args() -> Result<Args> {
    let mut args = std::env::args().skip(1);
    let mut out = PathBuf::from("ba-rigid-showcase");
    let mut frames = FRAME_DEFAULT;
    let mut substeps = 12;
    let mut iterations = 12;
    let mut budget_mb = 1024;
    while let Some(arg) = args.next() {
        let mut value = |name: &str| -> Result<String> {
            args.next()
                .with_context(|| format!("missing value for {name}"))
        };
        match arg.as_str() {
            "--out" => out = PathBuf::from(value("--out")?),
            "--frames" => frames = value("--frames")?.parse()?,
            "--substeps" => substeps = value("--substeps")?.parse()?,
            "--iterations" => iterations = value("--iterations")?.parse()?,
            "--budget-mb" => budget_mb = value("--budget-mb")?.parse()?,
            "-h" | "--help" => {
                println!(
                    "usage: showcase [--out DIR] [--frames N] [--substeps N] [--iterations N] [--budget-mb N]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument {other}"),
        }
    }
    ensure!(frames >= 2, "at least two frames required");
    ensure!(substeps >= 1 && iterations >= 1, "invalid solver counts");
    Ok(Args {
        out,
        frames,
        substeps,
        iterations,
        budget_mb,
    })
}

fn hash01(a: u32, b: u32) -> f32 {
    let mut x = a
        .wrapping_mul(747_796_405)
        .wrapping_add(b.wrapping_mul(2_891_336_453))
        .wrapping_add(0x9e37_79b9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x as f32 / u32::MAX as f32
}

fn jitter(seed: u32, axis: u32, amp: f32) -> f32 {
    (hash01(seed, axis) * 2.0 - 1.0) * amp
}

fn box_corners(half: Vec3) -> [Vec3; 8] {
    [
        Vec3::new(-half.x, -half.y, -half.z),
        Vec3::new(half.x, -half.y, -half.z),
        Vec3::new(half.x, half.y, -half.z),
        Vec3::new(-half.x, half.y, -half.z),
        Vec3::new(-half.x, -half.y, half.z),
        Vec3::new(half.x, -half.y, half.z),
        Vec3::new(half.x, half.y, half.z),
        Vec3::new(-half.x, half.y, half.z),
    ]
}

fn build_bodies() -> Result<(Vec<Body>, Vec<Shard>)> {
    // Local structure space: +x along facade, +y depth, +z up.
    // Leaning initial geometry: 7 degrees about X plus 4 degrees about Y.
    let lean =
        Quat::from_rotation_y(4.0_f32.to_radians()) * Quat::from_rotation_x(7.0_f32.to_radians());

    struct Raw {
        pos: Vec3,
        rot: Quat,
        half: Vec3,
        kind: u32,
        velocity_scale: f32,
        tint: [f32; 4],
    }
    let concrete_tint = |id: u32| -> [f32; 4] {
        let base = 0.56 + 0.44 * hash01(id, 101);
        [
            (base * (0.95 + 0.10 * hash01(id, 102))).min(0.98),
            (base * (0.92 + 0.08 * hash01(id, 103))).min(0.98),
            (base * (0.88 + 0.08 * hash01(id, 104))).min(0.98),
            1.0,
        ]
    };
    let glass_tint = |id: u32| -> [f32; 4] {
        [
            0.52 + 0.16 * hash01(id, 201),
            0.92 + 0.06 * hash01(id, 202),
            0.88 + 0.07 * hash01(id, 203),
            1.0,
        ]
    };
    let mut raw: Vec<Raw> = Vec::with_capacity(SHARDS);

    // Concrete bricks: 4200 = plinth 18 x 7 x 2 + two piers 6 x 7 x 47.
    let half_c = Vec3::new(0.21, 0.07, 0.10); // 0.42 x 0.14 x 0.20 m
    let px = 0.42 + 0.004;
    let py = 0.14 + 0.003;
    let pz = 0.20 + 0.003;
    let base_z = 0.004;
    let mut brick_id = 0u32;

    // Plinth: 18 along x, 7 deep, 2 courses.
    for kz in 0..2 {
        let shift = if kz % 2 == 1 { 0.5 * px } else { 0.0 };
        for iy in 0..7 {
            for ix in 0..18 {
                let pos = Vec3::new(
                    (ix as f32 - 8.5) * px + shift,
                    (iy as f32 - 3.0) * py,
                    base_z + half_c.z + kz as f32 * pz,
                );
                let rot = Quat::from_euler(
                    glam::EulerRot::XYZ,
                    jitter(brick_id, 1, 0.0015),
                    jitter(brick_id, 2, 0.0015),
                    jitter(brick_id, 3, 0.0020),
                );
                raw.push(Raw {
                    pos,
                    rot,
                    half: half_c,
                    kind: 0,
                    velocity_scale: 0.0,
                    tint: concrete_tint(brick_id),
                });
                brick_id += 1;
            }
        }
    }

    // Two 6-brick-wide piers, 47 courses above the plinth, separated by a 6-brick atrium.
    for side in [-1.0_f32, 1.0] {
        let pier_x = side * 6.0 * px;
        for kz in 0..47 {
            let course = kz + 2;
            let shift = if course % 2 == 1 { 0.5 * px } else { 0.0 };
            for iy in 0..7 {
                for ix in 0..6 {
                    let pos = Vec3::new(
                        pier_x + (ix as f32 - 2.5) * px + shift,
                        (iy as f32 - 3.0) * py,
                        base_z + half_c.z + course as f32 * pz,
                    );
                    let rot = Quat::from_euler(
                        glam::EulerRot::XYZ,
                        jitter(brick_id, 1, 0.0018),
                        jitter(brick_id, 2, 0.0018),
                        jitter(brick_id, 3, 0.0025),
                    );
                    raw.push(Raw {
                        pos,
                        rot,
                        half: half_c,
                        kind: 0,
                        velocity_scale: pos.z / 10.0,
                        tint: concrete_tint(brick_id),
                    });
                    brick_id += 1;
                }
            }
        }
    }
    ensure!(
        raw.len() == CONCRETE as usize,
        "expected {CONCRETE} concrete shards, built {}",
        raw.len()
    );

    // Glass: 800 single-layer angled chevron bricks, 10 across x 80 tall.
    let half_g = Vec3::new(0.10, 0.05, 0.05); // 0.20 x 0.10 x 0.10 m
    let gx = 0.24;
    let gz = 0.106;
    let glass_base = base_z + 2.0 * pz + 0.016;
    let mut glass_id = 0u32;
    for iz in 0..80 {
        for ix in 0..10 {
            let pos = Vec3::new(
                (ix as f32 - 4.5) * gx,
                0.0,
                glass_base + half_g.z + iz as f32 * gz,
            );
            let sign = if (ix + iz) % 2 == 0 { 1.0 } else { -1.0 };
            let angle = sign * 14.0_f32.to_radians() + jitter(1_000_000 + glass_id, 3, 0.03);
            let rot = Quat::from_euler(
                glam::EulerRot::XYZ,
                jitter(2_000_000 + glass_id, 1, 0.008),
                jitter(2_000_000 + glass_id, 2, 0.008),
                angle,
            );
            raw.push(Raw {
                pos,
                rot,
                half: half_g,
                kind: 1,
                velocity_scale: pos.z / 10.0,
                tint: glass_tint(glass_id),
            });
            glass_id += 1;
        }
    }
    ensure!(
        raw.len() == SHARDS,
        "expected {SHARDS} total shards, built {}",
        raw.len()
    );

    // World transforms: apply lean, then lift so the lowest corner clears the ground.
    let mut transformed: Vec<(Vec3, Quat, Vec3, u32, f32, [f32; 4])> = Vec::with_capacity(SHARDS);
    let mut min_z = f32::INFINITY;
    for r in &raw {
        let pos = lean * r.pos;
        let rot = (lean * r.rot).normalize();
        let corners = box_corners(r.half);
        for c in corners {
            min_z = min_z.min((pos + rot * c).z);
        }
        transformed.push((pos, rot, r.half, r.kind, r.velocity_scale, r.tint));
    }
    let lift = (0.006 - min_z).max(0.0);
    let lift_vec = Vec3::new(0.0, 0.0, lift);

    let top = lean * Vec3::new(0.0, 0.0, 1.0);
    let lean_dir = Vec3::new(top.x, top.y, 0.0).normalize_or_zero();

    let mut bodies = Vec::with_capacity(SHARDS + 1);
    // Static ground slab first (top surface z = 0), matching the solver's pile fixture.
    let mut ground = Body::new(
        Shape::Box {
            half: Vec3::new(40.0, 40.0, 0.5),
        },
        Vec3::new(0.0, 0.0, -0.5),
        0.0,
    );
    ground.friction = 0.8;
    ground.restitution = 0.0;
    bodies.push(ground);
    let mut shards = Vec::with_capacity(SHARDS);
    for (i, (pos, rot, half, kind, vscale, tint)) in transformed.into_iter().enumerate() {
        let pos = pos + lift_vec;
        let mass = if kind == 0 { 27.6 } else { 5.0 };
        let mut body = Body::new(Shape::Box { half }, pos, mass);
        body.rotation = rot;
        // Small demolition impulse along the lean, plus deterministic disturbance.
        let seed = i as u32 + 17;
        let mut vel = lean_dir * (0.12 + 0.50 * vscale.clamp(0.0, 1.0));
        vel.x += jitter(seed, 7, 0.06);
        vel.y += jitter(seed, 8, 0.06);
        vel.z = jitter(seed, 9, 0.03);
        body.velocity = vel;
        let ang = if kind == 0 { 0.22 } else { 0.35 };
        body.angular_velocity = Vec3::new(
            jitter(seed, 11, ang),
            jitter(seed, 12, ang),
            jitter(seed, 13, ang * 0.7),
        );
        body.friction = if kind == 0 { 0.72 } else { 0.45 };
        body.restitution = if kind == 0 { 0.02 } else { 0.08 };
        body.linear_damping = if kind == 0 { 0.04 } else { 0.07 };
        body.angular_damping = if kind == 0 { 0.08 } else { 0.12 };
        bodies.push(body);
        shards.push(Shard { half, kind, tint });
    }
    ensure!(shards.len() == SHARDS && bodies.len() == SHARDS + 1);
    Ok((bodies, shards))
}

fn write_topology(out: &std::path::Path, shards: &[Shard]) -> Result<()> {
    let mut indices = Vec::with_capacity(SHARDS * FACES_PER_SHARD * 4);
    let mut materials = Vec::with_capacity(SHARDS * FACES_PER_SHARD);
    for (i, shard) in shards.iter().enumerate() {
        let base = (i * VERTS_PER_SHARD) as u32;
        for quad in QUAD_INDICES {
            for idx in quad {
                indices.push(base + idx);
            }
            materials.push(shard.kind);
        }
    }
    {
        let mut f = BufWriter::new(File::create(out.join("indices.bin"))?);
        for idx in &indices {
            f.write_all(&idx.to_le_bytes())?;
        }
        f.flush()?;
    }
    {
        let mut f = BufWriter::new(File::create(out.join("materials.bin"))?);
        for m in &materials {
            f.write_all(&m.to_le_bytes())?;
        }
        f.flush()?;
    }
    Ok(())
}

fn write_colors(out: &std::path::Path, shards: &[Shard]) -> Result<()> {
    let mut f = BufWriter::new(File::create(out.join("colors.bin"))?);
    for shard in shards {
        for _ in 0..VERTS_PER_SHARD {
            for v in shard.tint {
                f.write_all(&v.to_le_bytes())?;
            }
        }
    }
    f.flush()?;
    Ok(())
}

fn write_positions(out: &std::path::Path, poses: &[Vec<Pose>], shards: &[Shard]) -> Result<()> {
    let mut f = BufWriter::new(File::create(out.join("positions.bin"))?);
    for frame in poses {
        ensure!(frame.len() == shards.len(), "wrong shard count");
        for (pose, shard) in frame.iter().zip(shards) {
            ensure!(
                pose.position.is_finite()
                    && pose.rotation.is_finite()
                    && pose.rotation.length_squared() > 0.25,
                "non-finite solver pose"
            );
            let rot = pose.rotation.normalize();
            for c in box_corners(shard.half) {
                let p = pose.position + rot * c;
                for v in p.to_array() {
                    ensure!(v.is_finite(), "non-finite vertex");
                    f.write_all(&v.to_le_bytes())?;
                }
            }
        }
    }
    f.flush()?;
    Ok(())
}

fn json_escape(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            '"' => vec!['\\', '"'],
            '\\' => vec!['\\', '\\'],
            '\n' => vec!['\\', 'n'],
            _ => vec![c],
        })
        .collect()
}

fn main() -> Result<()> {
    let args = parse_args()?;
    fs::create_dir_all(&args.out).with_context(|| format!("create {}", args.out.display()))?;

    let (bodies, shards) = build_bodies()?;
    let settings = Settings {
        frames: args.frames,
        fps: FPS,
        gravity: Vec3::new(0.0, 0.0, -9.81),
        substeps: args.substeps,
        iterations: args.iterations,
        budget_bytes: args.budget_mb * 1024 * 1024,
    };

    let estimate = estimate_bytes(&bodies, settings).context("estimate_bytes")?;
    ensure!(
        estimate <= settings.budget_bytes,
        "estimate {estimate} exceeds budget {}",
        settings.budget_bytes
    );
    eprintln!(
        "scene: {SHARDS} shards ({CONCRETE} concrete, {GLASS} glass) + ground; {:#.1?}",
        estimate as f64 / (1024.0 * 1024.0)
    );

    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else if cfg!(windows) {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::VULKAN
    };
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    ensure!(
        info.device_type != wgpu::DeviceType::Cpu,
        "hardware adapter required, got {:?}",
        info.device_type
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("ba-rigid-gpu showcase"),
        required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))?;
    eprintln!(
        "adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );

    let start = Instant::now();
    let all_poses = solve(&device, &queue, &bodies, settings).context("ba-rigid-gpu::solve")?;
    let solve_ms = start.elapsed().as_secs_f64() * 1000.0;
    ensure!(
        all_poses.len() >= args.frames as usize,
        "solve returned {} frames, expected at least {}",
        all_poses.len(),
        args.frames
    );
    ensure!(
        all_poses.iter().all(|f| f.len() == bodies.len()),
        "solve returned wrong body count"
    );
    let poses: Vec<Vec<Pose>> = all_poses
        .into_iter()
        .take(args.frames as usize)
        .map(|frame| frame.into_iter().skip(1).take(SHARDS).collect())
        .collect();
    let frames = poses.len();
    eprintln!("solved {frames} frames in {solve_ms:.0} ms");

    // Audit actual motion from solver output.
    let mut max_disp = 0.0_f32;
    let mut sum_disp = 0.0_f64;
    let mut moved_05 = 0usize;
    let mut final_min_z = f32::INFINITY;
    let mut final_max_radius = 0.0_f32;
    let mut start_min = Vec3::splat(f32::INFINITY);
    let mut start_max = Vec3::splat(f32::NEG_INFINITY);
    let mut end_min = Vec3::splat(f32::INFINITY);
    let mut end_max = Vec3::splat(f32::NEG_INFINITY);
    let mut frame_motion = Vec::with_capacity(frames);
    for (fi, frame) in poses.iter().enumerate() {
        let mut moved_here = 0usize;
        for (i, pose) in frame.iter().enumerate() {
            let d = pose.position.distance(poses[0][i].position);
            if fi + 1 == frames {
                max_disp = max_disp.max(d);
                sum_disp += d as f64;
                if d > 0.5 {
                    moved_05 += 1;
                }
            }
            if d > 0.05 {
                moved_here += 1;
            }
            let rot = pose.rotation.normalize();
            for c in box_corners(shards[i].half) {
                let p = pose.position + rot * c;
                if fi == 0 {
                    start_min = start_min.min(p);
                    start_max = start_max.max(p);
                }
                if fi + 1 == frames {
                    end_min = end_min.min(p);
                    end_max = end_max.max(p);
                    final_min_z = final_min_z.min(p.z);
                    final_max_radius = final_max_radius.max(Vec3::new(p.x, p.y, 0.0).length());
                }
            }
        }
        frame_motion.push(moved_here);
    }
    let mean_disp = sum_disp / SHARDS as f64;
    eprintln!(
        "audit: max_disp={max_disp:.3} m, mean_disp={mean_disp:.3} m, moved>0.5m={moved_05}/{SHARDS}, final_z=[{:.3},{:.3}], max_radius={final_max_radius:.2}",
        end_min.z, end_max.z
    );
    ensure!(
        frames < 24 || (mean_disp > 0.02 && max_disp > 0.25),
        "solver produced no meaningful collapse (mean {mean_disp:.4}, max {max_disp:.4})"
    );

    write_topology(&args.out, &shards)?;
    write_colors(&args.out, &shards)?;
    write_positions(&args.out, &poses, &shards)?;

    let frame_bytes = SHARDS * VERTS_PER_SHARD * 3 * 4;
    let mut manifest = String::new();
    {
        let j = &mut manifest;
        writeln!(j, "{{")?;
        writeln!(j, "  \"kind\": \"baku.rigid-gpu.showcase/1\",")?;
        writeln!(j, "  \"solver\": \"ba-rigid-gpu::solve\",")?;
        writeln!(j, "  \"adapter\": \"{}\",", json_escape(&info.name))?;
        writeln!(j, "  \"backend\": \"{:?}\",", info.backend)?;
        writeln!(j, "  \"shards\": {SHARDS},")?;
        writeln!(j, "  \"concrete\": {CONCRETE},")?;
        writeln!(j, "  \"glass\": {GLASS},")?;
        writeln!(j, "  \"vertices_per_shard\": {VERTS_PER_SHARD},")?;
        writeln!(j, "  \"vertices\": {},", SHARDS * VERTS_PER_SHARD)?;
        writeln!(j, "  \"faces\": {},", SHARDS * FACES_PER_SHARD)?;
        writeln!(j, "  \"indices\": {},", SHARDS * FACES_PER_SHARD * 4)?;
        writeln!(j, "  \"frames\": {frames},")?;
        writeln!(j, "  \"fps\": {FPS},")?;
        writeln!(j, "  \"width\": 1920,")?;
        writeln!(j, "  \"height\": 1080,")?;
        writeln!(j, "  \"frame_bytes\": {frame_bytes},")?;
        writeln!(j, "  \"position_bytes\": {},", frame_bytes * frames)?;
        writeln!(j, "  \"substeps\": {},", args.substeps)?;
        writeln!(j, "  \"iterations\": {},", args.iterations)?;
        writeln!(j, "  \"estimate_bytes\": {estimate},")?;
        writeln!(j, "  \"solve_ms\": {:.1},", solve_ms)?;
        writeln!(j, "  \"max_displacement_m\": {:.4},", max_disp)?;
        writeln!(j, "  \"mean_displacement_m\": {:.4},", mean_disp)?;
        writeln!(j, "  \"moved_over_0_5m\": {moved_05},")?;
        writeln!(j, "  \"final_min_z\": {:.4},", final_min_z)?;
        writeln!(j, "  \"final_max_radius\": {:.4},", final_max_radius)?;
        writeln!(
            j,
            "  \"start_bounds\": [[{:.3},{:.3},{:.3}],[{:.3},{:.3},{:.3}]],",
            start_min.x, start_min.y, start_min.z, start_max.x, start_max.y, start_max.z
        )?;
        writeln!(
            j,
            "  \"end_bounds\": [[{:.3},{:.3},{:.3}],[{:.3},{:.3},{:.3}]],",
            end_min.x, end_min.y, end_min.z, end_max.x, end_max.y, end_max.z
        )?;
        writeln!(
            j,
            "  \"frame_moved_over_0_05m\": [{}],",
            frame_motion
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )?;
        writeln!(j, "  \"positions_file\": \"positions.bin\",")?;
        writeln!(j, "  \"indices_file\": \"indices.bin\",")?;
        writeln!(j, "  \"materials_file\": \"materials.bin\",")?;
        writeln!(j, "  \"colors_file\": \"colors.bin\"")?;
        writeln!(j, "}}")?;
    }
    fs::write(args.out.join("manifest.json"), manifest)?;
    eprintln!("wrote {}", args.out.display());
    Ok(())
}
