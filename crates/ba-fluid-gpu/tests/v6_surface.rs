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

fn drop_particle(d: &DomainConfig, x: Vec3, volume: f32, velocity: Vec3) -> GpuParticle {
    let mut p = particle(d, x);
    p.pos_mass[3] *= volume;
    p.vel_vol = velocity.extend(volume * H.powi(3)).to_array();
    p.c2_flags[3] = f32::from_bits(1 | (1 << 22));
    p
}

#[test]
fn randomized_polydisperse_cloud_has_no_intersections_or_missing_momentum() {
    use glam::DVec3;
    let ctx = GpuContext::acquire().unwrap();
    let d = domain([32; 3]);
    let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
    let mut seed = 0x6615u32;
    let mut draw = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16777216.
    };
    for _ in 0..4 {
        let mut cloud = Vec::new();
        let mut volume = 0.;
        let mut moment = DVec3::ZERO;
        let mut flow = DVec3::ZERO;
        for _ in 0..512 {
            let x = Vec3::new(draw(), draw(), draw()) * 15. + Vec3::splat(23.);
            let v = Vec3::new(draw(), draw(), draw()) * 10. - Vec3::splat(5.);
            let p = drop_particle(&d, x, 0.02 + 5. * draw().powi(3), v);
            let vol = f64::from(p.vel_vol[3]);
            volume += vol;
            moment += vol * Vec3::from_slice(&p.pos_mass).as_dvec3();
            flow += vol * v.as_dvec3();
            cloud.push(p);
        }
        let mesh = mesher
            .extract(&upload(&ctx, &cloud), cloud.len() as u32)
            .unwrap();
        assert!(!mesh.vertex_overflow && !mesh.triangle_overflow);
        assert_eq!(mesh.active_cells, 0);
        assert_eq!(mesh.open_boundary_stats(), (0, 0));
        assert!((mesh.signed_volume() / volume - 1.).abs() < 1e-5);
        let mut spheres = Vec::new();
        let mut actual_moment = DVec3::ZERO;
        let mut actual_flow = DVec3::ZERO;
        for (i, shell) in mesh.positions.as_chunks::<42>().0.iter().enumerate() {
            let centre = shell
                .iter()
                .map(|p| Vec3::from(*p).as_dvec3())
                .sum::<DVec3>()
                / 42.;
            let radius = shell
                .iter()
                .map(|p| Vec3::from(*p).as_dvec3().distance(centre))
                .fold(0., f64::max);
            // Independent all-pairs oracle on the emitted circumspheres:
            // disjoint balls imply no triangle from one can cut another.
            for &(q, r) in &spheres {
                assert!(centre.distance(q) > radius + r);
            }
            spheres.push((centre, radius));
            let point = |j: u32| Vec3::from(mesh.positions[j as usize]).as_dvec3() - centre;
            let mut vol = 0.;
            for &[a, b, c] in mesh.indices[i * 240..(i + 1) * 240].as_chunks::<3>().0 {
                vol += point(a).dot(point(b).cross(point(c))) / 6.;
            }
            actual_moment += vol * centre;
            actual_flow += vol * Vec3::from(mesh.velocities[i * 42]).as_dvec3();
        }
        assert!((2..cloud.len()).contains(&spheres.len()));
        assert!(moment.distance(actual_moment) / volume < 1e-5);
        assert!(flow.distance(actual_flow) / volume < 1e-5);
    }
}

#[test]
fn record_replay_coalesces_before_testing_either_output_limit() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([32; 3]);
    d.meshing.max_vertices = 42;
    d.meshing.max_triangles = 80;
    let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
    // A storage-only source, more live records than the whole GPU window,
    // and a partial second window containing retired IDs.
    let centre = Vec3::new(17.035, 19.08, 20.14);
    let mut p = Vec::new();
    let mut mass = 0.;
    let mut momentum = 0.;
    let mut volume = 0.;
    for i in 0..5003 {
        let mut q = drop_particle(&d, centre, 0.001, Vec3::X * (i % 2) as f32);
        if i % 2 == 0 {
            q.pos_mass[3] *= 3.;
        }
        if i % 9 == 0 {
            q.c2_flags[3] = 0.;
        } else {
            mass += f64::from(q.pos_mass[3]);
            momentum += f64::from(q.pos_mass[3] * q.vel_vol[0]);
            volume += f64::from(q.vel_vol[3]);
        }
        p.push(q);
    }
    let mesh = mesher.extract(&upload(&ctx, &p), p.len() as u32).unwrap();
    assert_eq!((mesh.vertex_count(), mesh.triangle_count()), (42, 80));
    assert!(!mesh.vertex_overflow && !mesh.triangle_overflow);
    assert!((mesh.signed_volume() / volume - 1.).abs() < 1e-5);
    assert!((f64::from(mesh.velocities[0][0]) - momentum / mass).abs() < 1e-6);
    assert!(mesher.live_buffer_bytes() <= mesher.reserved_bytes());

    let mut mixed = ball(&d, Vec3::splat(46.), 5);
    d.meshing.max_vertices = 8192;
    d.meshing.max_triangles = 16384;
    let bulk = GpuMesher::new(ctx.clone(), d.clone())
        .unwrap()
        .extract(&upload(&ctx, &mixed), mixed.len() as u32)
        .unwrap();
    check_mesh(&bulk, mixed.len());
    mixed.extend(p);
    mixed.push(drop_particle(&d, Vec3::splat(30.13), 1., Vec3::X));
    for (nv, nt) in [(1, 2), (2, 1), (1, 1)] {
        d.meshing.max_vertices = bulk.vertex_count() as u32 + 42 * nv;
        d.meshing.max_triangles = bulk.triangle_count() as u32 + 80 * nt;
        let mesh = GpuMesher::new(ctx.clone(), d.clone())
            .unwrap()
            .extract(&upload(&ctx, &mixed), mixed.len() as u32)
            .unwrap();
        assert_eq!(
            (mesh.vertex_overflow, mesh.triangle_overflow),
            (nv == 1, nt == 1)
        );
        assert_eq!(mesh.vertex_count(), bulk.vertex_count() + 42);
        assert_eq!(mesh.triangle_count(), bulk.triangle_count() + 80);
        assert_eq!(mesh.open_boundary_stats(), (0, 0));
        assert!(((mesh.signed_volume() - bulk.signed_volume()) / volume - 1.).abs() < 0.01);
    }
}

#[test]
fn half_pitch_at_a_tenth_millimetre_and_concentrated_moments() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([32; 3]);
    let h = 0.00005f32;
    d.domain_max = [64. * h; 3];
    d.meshing.sdf_smoothing_iters = 0;
    let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
    let mut p = ball(&d, Vec3::splat(32.17), 10);
    for (i, q) in p.iter_mut().enumerate() {
        for x in &mut q.pos_mass[..3] {
            *x *= h / H;
        }
        q.vel_vol[3] = h.powi(3);
        q.pos_mass[3] = q.vel_vol[3] * d.liquid.rest_density;
        if i % 2 == 0 {
            q.c1_age[3] = -1.;
        }
    }
    let mesh = mesher.extract(&upload(&ctx, &p), p.len() as u32).unwrap();
    assert_eq!(mesh.open_boundary_stats(), (0, 0));
    assert!((mesh.signed_volume() / (p.len() as f64 * f64::from(h).powi(3)) - 1.).abs() < 0.01);
    // 6144 * 8 * 65536 exceeds i32. Momentum reaches the limit even
    // sooner. All contributors have the same velocity in both signs.
    let mut q = p[0];
    q.pos_mass = (Vec3::splat(32.5 * h))
        .extend(8. * h.powi(3) * d.liquid.rest_density)
        .to_array();
    let velocity = Vec3::new(49., -31., 4.);
    q.vel_vol = velocity.extend(8. * h.powi(3)).to_array();
    let pile = vec![q; 6144];
    let mesh = mesher
        .extract(&upload(&ctx, &pile), pile.len() as u32)
        .unwrap();
    assert!(!mesh.is_empty());
    assert_eq!(mesh.open_boundary_stats(), (0, 0));
    for v in mesh.velocities {
        assert!(Vec3::from(v).distance(velocity) < 0.1, "{v:?}");
    }
}

#[test]
fn compact_pca_keeps_a_tilted_sheet_across_lattice_phases() {
    let ctx = GpuContext::acquire().unwrap();
    let mut d = domain([48; 3]);
    d.meshing.surface_scale = 1;
    d.meshing.sdf_smoothing_iters = 0;
    let tangent = Vec3::new(0.8, 0., 0.6);
    let normal = tangent.cross(Vec3::Y);
    for radius in [0.6, 1.0, 1.25, 1.6] {
        d.meshing.particle_radius_voxels = radius;
        let mut profiles = [Vec::new(), Vec::new()];
        for (profile, kr) in profiles.iter_mut().zip([1.5, 3.]) {
            d.meshing.anisotropic_kr = kr;
            let mut mesher = GpuMesher::new(ctx.clone(), d.clone()).unwrap();
            for phase in [0.0, 0.27, 0.5, 0.91] {
                let centre = Vec3::splat(24. + phase);
                let mut p = Vec::new();
                for x in -13..=13 {
                    for y in -12..=12 {
                        let point = centre + tangent * x as f32 + Vec3::Y * y as f32;
                        let mut q = particle(&d, 2. * point);
                        q.pos_mass[3] *= 8.;
                        q.vel_vol[3] *= 8.;
                        p.push(q);
                    }
                }
                let mesh = mesher.extract(&upload(&ctx, &p), p.len() as u32).unwrap();
                assert_eq!(mesh.open_boundary_stats(), (0, 0));
                assert!(!mesh.is_empty());
                let mut ends = [0f32; 2];
                let mut gap = 0f32;
                let mut faces = [0; 2];
                for point in &mesh.positions {
                    let off = Vec3::from(*point) / (2. * H) - centre;
                    let x = off.dot(tangent);
                    let z = off.dot(normal);
                    ends[0] = ends[0].max(x);
                    ends[1] = ends[1].max(-x);
                    if x.abs() < 10. && off.y.abs() < 9. {
                        faces[usize::from(z > 0.)] += 1;
                        gap = gap.max((z.abs() - 0.5).abs());
                    }
                }
                profile.extend(ends);
                assert!(ends.iter().all(|&x| x > 12.5));
                assert!(faces.iter().all(|&n| n > 200));
                assert!(gap < 0.4, "radius={radius}, phase={phase}, gap={gap}");
            }
        }
        // The former absolute minor-axis floor erased all dependence on
        // aspect ratio at these radii, even at well-resolved sheet edges.
        assert!(
            profiles[0]
                .iter()
                .zip(&profiles[1])
                .any(|(a, b)| (a - b).abs() > 0.005)
        );
    }
}
