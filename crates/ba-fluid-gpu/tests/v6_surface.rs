//! Half-pitch GPU surfacing: physical page growth, virtual addressing,
//! closed seams, reconstruction parity and explicit capacity failure.
use ba_fluid_gpu::config::DomainConfig;
use ba_fluid_gpu::error::FluidError;
use ba_fluid_gpu::gpu_context::GpuContext;
use ba_fluid_gpu::mesher::{FluidMesh, GpuMesher};
use ba_fluid_gpu::types::GpuParticle;
use glam::Vec3;
use wgpu::util::DeviceExt as _;

const H: f32 = 1.0 / 128.0;

fn domain(resolution: [u32; 3]) -> DomainConfig {
    let mut d = DomainConfig {
        resolution,
        domain_min: [0.0; 3],
        domain_max: resolution.map(|n| n as f32 * (2.0 * H)),
        ..DomainConfig::default()
    };
    d.liquid.v6 = true;
    d.liquid.max_particles = 100_000;
    d.meshing.max_vertices = 100_000;
    d.meshing.max_triangles = 200_000;
    d.memory_budget.max_vram_bytes = 16 << 30;
    d
}

fn particle(d: &DomainConfig, p: Vec3) -> GpuParticle {
    let volume = H.powi(3);
    GpuParticle {
        pos_mass: (p * H).extend(d.liquid.rest_density * volume).to_array(),
        vel_vol: [0., 0., 0., volume],
        c2_flags: [0., 0., 0., f32::from_bits(1)],
        ..GpuParticle::default()
    }
}

fn ball(d: &DomainConfig, centre: Vec3, r: i32) -> Vec<GpuParticle> {
    let mut out = vec![];
    for z in -r..=r {
        for y in -r..=r {
            for x in -r..=r {
                if x * x + y * y + z * z <= r * r {
                    out.push(particle(
                        d,
                        centre + Vec3::new(x as f32, y as f32, z as f32),
                    ));
                }
            }
        }
    }
    out
}

fn upload(ctx: &GpuContext, particles: &[GpuParticle]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("v6-surface-particles"),
            contents: bytemuck::cast_slice(particles),
            usage: wgpu::BufferUsages::STORAGE,
        })
}

fn check_mesh(mesh: &FluidMesh, count: usize) {
    assert!(!mesh.vertex_overflow && !mesh.triangle_overflow);
    assert!(mesh.triangle_count() > 100);
    assert_eq!(mesh.open_boundary_stats(), (0, 0));
    assert_eq!(mesh.normals.len(), mesh.vertex_count());
    assert!(
        mesh.normals
            .iter()
            .all(|n| (Vec3::from(*n).length() - 1.).abs() < 1e-3)
    );
    let target = count as f64 * f64::from(H).powi(3);
    let error = mesh.signed_volume() / target - 1.;
    assert!(error.abs() < 0.01, "volume error: {error}");
}

#[test]
fn half_pitch_over_twenty_million_cells_matches_local_crop() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([281, 273, 275]);
    d.liquid.max_particles = 5_000_000;
    let n = d.total_cells().unwrap();
    assert!(n > 20_000_000 && n * 8 * 16 > 1 << 31);
    // The old planned pool itself exceeds 2 GiB, not just the virtual grid.
    assert!(u64::from(d.liquid.max_particles / 16) * 512 * 16 > 1 << 31);
    let mut legacy = d.clone();
    legacy.liquid.v6 = false;
    assert_eq!(legacy.effective_surface_scale(1 << 31), 1);
    assert_eq!(d.effective_surface_scale(1 << 31), 2);
    let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
    assert_eq!(mesher.config().meshing.surface_scale, 2);
    let centre = Vec3::splat(504.);
    let p = ball(&d, centre, 20);
    let buf = upload(&ctx, &p);
    let before = mesher.live_buffer_bytes();
    let mesh = mesher.extract(&buf, p.len() as u32).unwrap();
    check_mesh(&mesh, p.len());
    let after = mesher.live_buffer_bytes();
    eprintln!(
        "{:?} pressure={n} vertices={} triangles={} volume={} target={} bytes={before}->{after} peak={} ms={}",
        ctx.summary,
        mesh.vertex_count(),
        mesh.triangle_count(),
        mesh.signed_volume(),
        p.len() as f32 * H.powi(3),
        mesher.reserved_bytes(),
        mesh.extract_ms
    );
    assert!(after < 64 << 20 && after <= mesher.reserved_bytes());
    // More than staging alone: this sphere forces a compaction replay.
    assert!(after > before + (2 << 20));
    for (&p, &normal) in mesh.positions.iter().zip(&mesh.normals) {
        let radial = (Vec3::from(p) - centre * H).normalize();
        assert!(radial.dot(Vec3::from(normal)) > 0.8);
    }
    let mut crop = domain([40; 3]);
    // Shift page boundaries by three fine samples in every direction.
    crop.domain_min = [461. * H; 3];
    crop.domain_max = [541. * H; 3];
    let mut local = GpuMesher::new(ctx.clone(), crop).unwrap();
    let reference = local.extract(&buf, p.len() as u32).unwrap();
    check_mesh(&reference, p.len());
    assert_eq!(mesh.triangle_count(), reference.triangle_count());
    assert_eq!(mesh.vertex_count(), reference.vertex_count());
    assert!((mesh.signed_volume() / reference.signed_volume() - 1.).abs() < 1e-5);
}

#[test]
fn unfiltered_isotropic_control_is_unchanged() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([32; 3]);
    d.meshing.sdf_smoothing_iters = 0;
    d.meshing.anisotropic = false;
    let p = ball(&d, Vec3::splat(32.), 10);
    let buf = upload(&ctx, &p);
    let run = |d| {
        GpuMesher::new(ctx.clone(), d)
            .unwrap()
            .extract(&buf, p.len() as u32)
            .unwrap()
    };
    let a = run(d.clone());
    d.liquid.v6 = false;
    let b = run(d);
    check_mesh(&a, p.len());
    check_mesh(&b, p.len());
    assert_eq!(a.triangle_count(), b.triangle_count());
    assert_eq!(a.active_cells, b.active_cells);
    assert!((a.signed_volume() / b.signed_volume() - 1.).abs() < 1e-5);
}

#[test]
fn over_budget_front_is_rejected_and_pool_can_be_reused() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([128; 3]);
    d.liquid.max_particles = 1_000_000;
    d.meshing.enabled = false;
    let solver_bytes = d.estimate_vram_bytes();
    d.meshing.enabled = true;
    d.memory_budget.max_vram_bytes = solver_bytes + (1 << 20);
    assert!(matches!(
        d.validate(),
        Err(FluidError::MemoryBudgetExceeded { .. })
    ));
    d.memory_budget.max_vram_bytes = solver_bytes + (110 << 20);
    let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
    assert_eq!(mesher.config().meshing.surface_scale, 2);
    assert!(solver_bytes + mesher.reserved_bytes() <= d.memory_budget.max_vram_bytes);
    let mut scattered = vec![];
    for z in 0..16 {
        for y in 0..16 {
            for x in 0..16 {
                scattered.push(particle(
                    &d,
                    Vec3::new(x as f32, y as f32, z as f32) * 16. + Vec3::splat(8.),
                ));
            }
        }
    }
    let buf = upload(&ctx, &scattered);
    let before = mesher.live_buffer_bytes();
    let err = mesher.extract(&buf, scattered.len() as u32).unwrap_err();
    eprintln!("{err}");
    assert!(matches!(err, FluidError::BufferOverflow {
        kind: "half-pitch surface bricks", needed, capacity,
    } if needed > capacity));
    assert_eq!(mesher.live_buffer_bytes(), before);
    let p = ball(&d, Vec3::splat(56.), 8);
    check_mesh(
        &mesher.extract(&upload(&ctx, &p), p.len() as u32).unwrap(),
        p.len(),
    );
}

#[test]
fn tilted_sheet_pca_keeps_both_faces_through_closing_and_uniform_boost() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([36; 3]);
    d.meshing.sdf_smoothing_iters = 2;
    let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
    let centre = Vec3::splat(36.);
    let tangent = Vec3::new(0.8, 0., 0.6);
    let normal = tangent.cross(Vec3::Y);
    let mut p = Vec::new();
    for x in -18..=18 {
        for y in -18..=18 {
            for offset in [-0.5, 0.5] {
                p.push(particle(
                    &d,
                    centre + tangent * x as f32 + Vec3::Y * y as f32 + offset * normal,
                ));
            }
        }
    }
    let still = mesher.extract(&upload(&ctx, &p), p.len() as u32).unwrap();
    check_mesh(&still, p.len());
    let mut faces = [0u32; 2];
    let mut max_error = 0f32;
    for (&point, &n) in still.positions.iter().zip(&still.normals) {
        let q = Vec3::from(point) / H - centre;
        if q.dot(tangent).abs() < 12. && q.y.abs() < 12. {
            let signed = q.dot(normal);
            max_error = max_error.max((signed.abs() - 1.).abs());
            assert!(normal.dot(Vec3::from(n)) * signed.signum() > 0.90);
            faces[usize::from(signed > 0.)] += 1;
        }
    }
    eprintln!("sheet faces={faces:?} max thickness error per face={max_error}");
    assert!(faces.into_iter().all(|n| n > 400));
    assert!(max_error < 0.3);
    for particle in &mut p {
        particle.vel_vol[..3].copy_from_slice(&[8., -4., 1.]);
    }
    let boosted = mesher.extract(&upload(&ctx, &p), p.len() as u32).unwrap();
    check_mesh(&boosted, p.len());
    assert_eq!(still.triangle_count(), boosted.triangle_count());
}

#[test]
fn thinning_crown_keeps_a_single_connected_rim_between_grid_planes() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([48; 3]);
    d.meshing.particle_radius_voxels = 1.6;
    let mut m = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
    // Stagger successive rings by the golden angle. The lip flares out
    // and thins from ~2 particles per sample to less than one.
    for phase in [0.0, 0.41, 0.83] {
        let mut p = Vec::new();
        for layer in 0..48 {
            let t = layer as f32 / 47.;
            let r = 25. + 11. * t.powi(4);
            let count = (std::f32::consts::TAU * r * (2. - 1.6 * t)) as usize;
            for j in 0..count {
                let a = j as f32 * std::f32::consts::TAU / count as f32 + 2.399963 * layer as f32;
                let x = Vec3::new(48. + r * a.cos(), 48. + r * a.sin(), 22. + layer as f32);
                p.push(particle(&d, x + Vec3::splat(phase)));
            }
        }
        let mesh = m.extract(&upload(&ctx, &p), p.len() as u32).unwrap();
        let mut links = vec![Vec::new(); mesh.vertex_count()];
        for &[a, b, c] in mesh.indices.as_chunks::<3>().0 {
            for (i, j) in [(a, b), (b, c), (c, a)] {
                links[i as usize].push(j);
                links[j as usize].push(i);
            }
        }
        let mut seen = vec![false; links.len()];
        check_mesh(&mesh, p.len());
        let mut stack = vec![0u32];
        while let Some(j) = stack.pop() {
            if !std::mem::replace(&mut seen[j as usize], true) {
                stack.extend_from_slice(&links[j as usize]);
            }
        }
        assert!(seen.iter().all(|&s| s), "disconnected rim at phase {phase}");
        let top = mesh
            .positions
            .iter()
            .map(|x| x[2] / H - phase)
            .fold(0f32, f32::max);
        assert!(top > 59., "lost the thinning lip at phase {phase}: {top}");
    }
}

#[test]
fn ballistic_water_retains_volume_position_and_motion_without_whitewater() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([32; 3]);
    d.liquid.whitewater.enabled = false;
    let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
    let mut p = particle(&d, Vec3::new(20.33, 26.02, 31.71));
    p.c2_flags[3] = f32::from_bits(1 | (1 << 22));
    p.vel_vol[..3].copy_from_slice(&[2., -0.2, 1.5]);
    let mesh = mesher.extract(&upload(&ctx, &[p]), 1).unwrap();
    assert_eq!(mesh.open_boundary_stats(), (0, 0));
    assert!((mesh.signed_volume() / f64::from(p.vel_vol[3]) - 1.).abs() < 1e-4);
    let center = Vec3::from_slice(&p.pos_mass);
    let mut centroid = Vec3::ZERO;
    for ((&point, &normal), &v) in mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .zip(&mesh.velocities)
    {
        let point = Vec3::from(point);
        centroid += point;
        assert!((point - center).normalize().dot(Vec3::from(normal)) > 0.999);
        assert_eq!(v, p.vel_vol[..3]);
    }
    assert!((centroid / mesh.vertex_count() as f32 - center).length() < H * 1e-4);
    let mut mixed = ball(&d, Vec3::splat(45.), 7);
    let bulk = mesher
        .extract(&upload(&ctx, &mixed), mixed.len() as u32)
        .unwrap();
    mixed.push(p);
    let both = mesher
        .extract(&upload(&ctx, &mixed), mixed.len() as u32)
        .unwrap();
    assert_eq!(
        both.vertex_count(),
        bulk.vertex_count() + mesh.vertex_count()
    );
    assert!(
        ((both.signed_volume() - bulk.signed_volume()) / mesh.signed_volume() - 1.).abs() < 0.01
    );
}
