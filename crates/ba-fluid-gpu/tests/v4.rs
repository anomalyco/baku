//! V4 physical regression. Use the same authored 3D take for baseline and
//! treatment; measure geometry in world space, never shaded pixel variance.
use ba_fluid_gpu::{
    LiquidRecipe,
    config::{DomainConfig, LiquidPreset},
    emitter::{LiquidEmitter, LiquidEmitterShape as Shape},
    mesher::FluidMesh,
    session::FluidSession,
};

fn source(id: &str, shape: Shape, initial_velocity: [f32; 3], jitter: f32) -> LiquidEmitter {
    LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: id.into(),
        shape,
        initial_velocity,
        jitter,
        particles_per_cell: 3,
        continuous: false,
        start_frame: 0,
        end_frame: None,
        enabled: true,
    }
}

fn splash() -> FluidSession {
    let mut s = FluidSession::new();
    let mut domain = DomainConfig {
        resolution: [128, 96, 80],
        domain_min: [-0.576, -0.432, 0.],
        domain_max: [0.576, 0.432, 0.72],
        fps: 144.,
        ..Default::default()
    };
    LiquidRecipe::from_preset(LiquidPreset::ArterialBlood).apply(&mut domain);
    s.init_domain(domain).unwrap();
    for e in [
        source(
            "pool",
            Shape::Box {
                min: [-0.55, -0.412, 0.009],
                max: [0.55, 0.412, 0.102],
            },
            [0.; 3],
            0.73,
        ),
        source(
            "head",
            Shape::Jet {
                origin: [-0.225, 0.140, 0.340],
                direction: [0.46, -0.28, -1.],
                radius: 0.093,
            },
            [1.87, -1.15, -4.05],
            0.76,
        ),
        source(
            "aftershock",
            Shape::Jet {
                origin: [0.188, 0.091, 0.375],
                direction: [-0.34, -0.12, -1.],
                radius: 0.060,
            },
            [-1.17, -0.42, -3.55],
            0.7,
        ),
    ] {
        s.add_emitter(e).unwrap();
    }
    s.validate_scene_strict().unwrap();
    s
}

// Rasterize the first unbroken foreground patch to a common physical
// 4.5 mm lattice. RMS Laplacian at 9 mm separation in inverse metres.
// This metric is independent of MC tessellation, shading and camera.
fn roughness(mesh: &FluidMesh) -> f64 {
    const W: usize = 176;
    const H: usize = 24;
    const P: f32 = 0.0045;
    let mut surface = vec![0.0f32; W * H];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let [[ax, ay, az], [bx, by, bz], [cx, cy, cz]] = tri.map(|i| {
            let [x, y, z] = mesh.positions[i as usize];
            [(x + 0.41) / P, (y + 0.36) / P, z]
        });
        let det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if det <= 1e-7 {
            continue;
        }
        let xmin = ax.min(bx).min(cx).ceil() as usize;
        let xmax = (ax.max(bx).max(cx) as usize).min(W - 1);
        let ymin = ay.min(by).min(cy).ceil() as usize;
        let ymax = (ay.max(by).max(cy) as usize).min(H - 1);
        for y in ymin..=ymax {
            for x in xmin..=xmax {
                let dx = x as f32 - ax;
                let dy = y as f32 - ay;
                let u = (dx * (cy - ay) - dy * (cx - ax)) / det;
                let v = (dy * (bx - ax) - dx * (by - ay)) / det;
                if u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001 {
                    surface[x + y * W] = surface[x + y * W].max(az + u * (bz - az) + v * (cz - az));
                }
            }
        }
    }
    let mut rms = 0.;
    for y in 2..H - 2 {
        for x in 2..W - 2 {
            let k = x + y * W;
            assert!(surface[k] > 0.05);
            let lap = surface[k - 2] + surface[k + 2] + surface[k - 2 * W] + surface[k + 2 * W]
                - 4. * surface[k];
            rms += f64::from(lap).powi(2);
        }
    }
    (rms / ((W - 4) * (H - 4)) as f64).sqrt() / 0.009_f64.powi(2)
}

#[test]
#[ignore = "120-frame V4 reference shot, release hardware benchmark"]
fn glass_splash_120() {
    let mut s = splash();
    let mut initial = 0.;
    let mut worst = 0.0_f64;
    let mut step = 0.;
    let mut extract = 0.;
    let mut noise = 0.;
    let mut peak = 0;
    let mut buffer_peak = 0;
    let mut split = 0_u64;
    let mut retired = 0_u64;
    let mut reseeded = 0_u64;
    let mut grid = 0.0_f64;
    let mut reference = 0.0;
    let mut error = 0.0_f64;
    for _ in 0..8 {
        let b = s.step_frame().unwrap().liquid.unwrap().band.unwrap();
        split += u64::from(b.refined);
        retired += u64::from(b.retired);
        reseeded += u64::from(b.reseeded);
    }
    for f in 1..=120 {
        let t = s.step_frame().unwrap().liquid.unwrap();
        let m = s.extract_mesh().unwrap();
        assert!(!m.vertex_overflow && !m.triangle_overflow);
        let v = m.signed_volume();
        if f == 1 {
            initial = v;
        }
        let change = 100. * (v / initial - 1.);
        worst = worst.max(change.abs());
        step += t.step_ms;
        extract += m.extract_ms;
        peak = peak.max(t.particle_count);
        buffer_peak = buffer_peak.max(s.liquid_live_bytes());
        if f <= 6 {
            noise += roughness(&m);
        }
        let b = t.band.unwrap();
        let represented = b.particle_volume_m3 + b.grid_volume_m3;
        if f == 1 {
            reference = represented;
        }
        error = error.max((100. * (represented / reference - 1.)).abs());
        grid = grid.max(b.grid_volume_m3);
        retired += u64::from(b.retired);
        split += u64::from(b.refined);
        reseeded += u64::from(b.reseeded);
        if matches!(f, 1 | 2 | 3 | 6 | 10 | 20 | 30 | 45 | 60 | 90 | 120) {
            eprintln!(
                "F{f} V={v:.7} drift={change:.5}% particles={} tris={} max_speed={} clamps={} band={b:?}",
                t.particle_count,
                m.triangle_count(),
                t.max_speed,
                t.primary_speed_clamps
            );
        }
        if f == 1 || f == 120 {
            assert_eq!(m.open_boundary_stats(), (0, 0));
        }
    }
    eprintln!(
        "V4 step={:.3} extract={:.3} peak={peak} noise={:.6} worst={worst:.6}% retired={retired} split={split} reseeded={reseeded} max_grid_m3={grid} physical_error={error:.7}% gpu_bytes={} peak_buffers={buffer_peak}",
        step / 120.,
        extract / 120.,
        noise / 6.,
        s.liquid_buffer_bytes()
    );
    assert!(buffer_peak > 0 && buffer_peak <= s.liquid_buffer_bytes());
    assert!(grid > 0.001 && retired > 0 && reseeded > 0 && split > 0);
    assert!(error < 0.001 && worst < 0.5);
    // Frozen f1a61d3: 47.78 m^-1 on both Vulkan and Metal.
    assert!(
        noise / 6. < 23.89,
        "foreground failed to halve V3 RMS noise"
    );
}

use ba_fluid_gpu::{
    capillary::{CapillaryConfig, Drop, Grout, Pool},
    gpu_context::{GpuContext, gpu_available},
    shallow_water::{ShallowWaterConfig, ShallowWaterSolver},
    thin_film::{ThinFilmConfig, ThinFilmSolver},
};

fn dish() -> ShallowWaterConfig {
    ShallowWaterConfig {
        resolution: [512, 512],
        origin_xy: [-0.256; 2],
        size_xy: [0.512; 2],
        surface_z: 0.0026,
        base_depth_m: 0.0026,
        drag_rate: 9.,
        sponge_border: false,
        capillary: Some(CapillaryConfig::default()),
        ..Default::default()
    }
}

#[test]
fn capillary_front_and_film_are_separate_from_mass() {
    if !gpu_available() {
        return;
    }
    let ctx = GpuContext::acquire().unwrap();
    let mut cfg = dish();
    let cap = cfg.capillary.as_mut().unwrap();
    cap.drops.push(Drop {
        frame: 1,
        center: [0.; 2],
        radius_m: 0.004,
        impulse_m_s: -0.055,
        volume_ml: 0.,
    });
    let mut sw = ShallowWaterSolver::new(ctx.clone(), cfg).unwrap();
    let mut radii = vec![];
    for frame in 1..=20 {
        let stats = sw.step_frame(1. / 96.).unwrap();
        assert!((stats.total_volume_m3 - 0.512 * 0.512 * 0.0026).abs() < 1e-9);
        if [1, 6, 12, 20].contains(&frame) {
            let waves = sw.wave_state().unwrap();
            let mut energy = 0_f64;
            let mut radius = 0_f64;
            let mut amp = 0_f32;
            for (i, w) in waves.iter().enumerate() {
                let e = f64::from(w[0]).powi(2);
                energy += e;
                radius += e * ((i % 512) as f64 - 255.5).hypot((i / 512) as f64 - 255.5);
                amp = amp.max(w[0].abs());
            }
            eprintln!(
                "wave F{frame} r_mm={} max_um={}",
                radius / energy,
                amp * 1e6
            );
            assert!(amp > 3e-6 && amp < 0.00081);
            radii.push(radius / energy);
        }
    }
    assert!(radii[3] > 30. && radii.windows(2).all(|r| r[1] > r[0] + 4.));
    let mesh = sw.extract_mesh().unwrap();
    assert!(mesh.positions.iter().any(|p| p[2] > 0.002640));
    assert!(mesh.normals.iter().any(|n| n[0].abs() > 0.003));
    let film_cfg = ThinFilmConfig {
        resolution: [512, 512],
        height_m: 0.512,
        width_m: 0.512,
        origin: [0.; 3],
        tangent_u: [1., 0., 0.],
        tangent_v: [0., 1., 0.],
        capillary: Some(CapillaryConfig {
            pool: Some(Pool {
                center: [0.256; 2],
                radii: [0.1; 2],
                depth_m: None,
            }),
            drops: vec![Drop {
                frame: 2,
                center: [0.26; 2],
                radius_m: 0.005,
                impulse_m_s: -0.04,
                volume_ml: 0.1,
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut film = ThinFilmSolver::new(ctx, film_cfg).unwrap();
    let initial = film.step_frame(1. / 96., None).unwrap().total_volume_m3;
    let mut v = 0.;
    for _ in 0..4 {
        v = film.step_frame(1. / 96., None).unwrap().total_volume_m3;
    }
    eprintln!(
        "film initial={initial} with drop={v} added_ml={}",
        (v - initial) * 1e6
    );
    assert!(((v - initial) * 1e6 - 0.1).abs() < 0.005);
    let wave = film
        .wave_state()
        .unwrap()
        .iter()
        .map(|w| w[0].abs())
        .fold(0., f32::max);
    eprintln!("thin film wave height {wave}");
    assert!(wave > 1e-5);
    let mesh = film.extract_mesh(0.00001, 1.).unwrap();
    assert_eq!(mesh.open_boundary_stats(), (0, 0));
}

#[test]
fn capillary_grout_leads_pinned_plateau() {
    if !gpu_available() {
        return;
    }
    let mut cfg = dish();
    let cap = cfg.capillary.as_mut().unwrap();
    cap.pool = Some(Pool {
        center: [0., 0.],
        radii: [0.093, 0.093],
        depth_m: None,
    });
    cap.grout = Some(Grout {
        spacing: [0.36, 0.36],
        offset: [0., 0.],
        width_m: 0.007,
        depth_m: 0.0021,
    });
    cap.yield_pa = 3.8;
    let mut sw = ShallowWaterSolver::new(GpuContext::acquire().unwrap(), cfg).unwrap();
    let first = sw.step_frame(1. / 96.).unwrap().total_volume_m3;
    let mut lead = 0;
    for f in 2..=72 {
        let v = sw.step_frame(1. / 96.).unwrap().total_volume_m3;
        assert!((v / first - 1.).abs() < 0.0001);
        if f % 12 == 0 {
            let bulk = sw.read_state().unwrap();
            let front = |y: usize| {
                (256_usize..512)
                    .rfind(|&x| bulk[x + y * 512_usize][0] > 0.00015)
                    .unwrap() as i32
                    - 256
            };
            lead = front(256) - front(268);
            eprintln!(
                "channel F{f}: joint={} mm plateau={} mm lead={lead} mm, drift={:.7}%",
                front(256),
                front(268),
                (v / first - 1.) * 100.
            );
        }
    }
    assert!(lead >= 10);
}

#[test]
#[ignore = "real 4M and 10M marker allocations and multi-row dispatches"]
fn wide_marker_capacity() {
    for sheets in [8, 20] {
        let budget = 500_000 * sheets;
        let mut d = DomainConfig {
            resolution: [136, 112, 144],
            domain_min: [0.; 3],
            domain_max: [1.36, 1.12, 1.44],
            fps: 120.,
            gravity: [0.; 3],
            ..Default::default()
        };
        d.liquid.max_particles = budget;
        d.liquid.whitewater.enabled = false;
        // Request more splits than the pool can satisfy. Check all slots
        // are usable and unserved requests retain their parent's volume.
        d.liquid.surface_particles_per_cell = 16;
        d.liquid.pressure_iters = 4;
        let mut s = FluidSession::new();
        s.init_domain(d).unwrap();
        for i in 0..sheets {
            let z = 0.04 + i as f32 * 0.07;
            let mut e = source(
                &format!("film-{i}"),
                Shape::Box {
                    min: [0.04, 0.04, z],
                    max: [1.29, 1.04, z + 0.04],
                },
                [0.; 3],
                0.5,
            );
            e.particles_per_cell = 10;
            s.add_emitter(e).unwrap();
        }
        let mut initial = None;
        for step in 1..=3 {
            let t = s.step_frame().unwrap().liquid.unwrap();
            let b = t.band.unwrap();
            let v = b.grid_volume_m3 + b.particle_volume_m3;
            let first = *initial.get_or_insert(v);
            eprintln!(
                "capacity={budget} F{step} actual={} bytes={} ms={:.3} volume={v} deferred={}",
                t.particle_count, t.resident_bytes, t.step_ms, b.deferred_splits
            );
            assert_eq!(t.particle_count, budget);
            assert!(b.deferred_splits > 0);
            assert!((v / first - 1.).abs() < 0.00001);
            assert!(v > 0.048 * f64::from(sheets) && v < 0.051 * f64::from(sheets));
        }
    }
}

#[test]
fn fallback_only_changes_sampling_pitch() {
    let mut d = DomainConfig {
        resolution: [128, 96, 80],
        ..Default::default()
    };
    let coarse = {
        let mut control = d.clone();
        control.meshing.surface_scale = 1;
        control.estimate_vram_bytes()
    };
    let fine = d.estimate_vram_bytes();
    assert!(fine > coarse);
    assert_eq!(d.effective_surface_scale(u64::MAX), 2);
    assert_eq!(d.effective_surface_scale(64 << 20), 1);
    d.memory_budget.max_vram_bytes = coarse + (fine - coarse) / 4;
    let mut s = FluidSession::new();
    s.init_domain(d.clone()).unwrap();
    assert_eq!(s.surface_scale(), 1);
    let resolved = s.domain().unwrap();
    assert_eq!(resolved.resolution, d.resolution);
    assert_eq!(resolved.liquid, d.liquid);
    d.memory_budget.max_vram_bytes = coarse - 1;
    assert!(matches!(
        s.init_domain(d),
        Err(ba_fluid_gpu::FluidError::MemoryBudgetExceeded { .. })
    ));
}

#[test]
fn full_size_bed_preserves_a_flat_lake_and_picks_up_an_edge_drop() {
    if !gpu_available() {
        return;
    }
    let mut config = dish();
    config.resolution = [1024; 2];
    let cap = config.capillary.as_mut().unwrap();
    cap.bed = (0..1024 * 1024)
        .map(|i| if i % 1024 < 512 { -0.001 } else { 0. })
        .collect();
    cap.drops = vec![Drop {
        frame: 2,
        center: [-0.256, 0.],
        radius_m: 0.004,
        volume_ml: 0.03,
        impulse_m_s: -0.02,
    }];
    let mut sw = ShallowWaterSolver::new(GpuContext::acquire().unwrap(), config).unwrap();
    let mass = sw.step_frame(1. / 120.).unwrap().total_volume_m3;
    assert!(
        sw.read_state()
            .unwrap()
            .iter()
            .all(|s| (s[3] + s[0] - 0.0026).abs() < 1e-7 && s[1].abs() < 1e-7)
    );
    let added = (sw.step_frame(1. / 120.).unwrap().total_volume_m3 - mass) * 1e6;
    assert!(
        (added - 0.03).abs() < 0.00005,
        "deposited {added} ml at clipped boundary"
    );
    let waves = sw.wave_state().unwrap();
    assert_eq!(waves.len(), 1024 * 1024);
    assert!(waves.iter().any(|s| s[0].abs() > 0.00001));
}

#[test]
fn production_surface_binding_boundary_and_budget_have_distinct_remedies() {
    use ba_fluid_gpu::config::SurfaceFallback;
    let mut d = DomainConfig {
        resolution: [214, 331, 184],
        ..Default::default()
    };
    d.liquid.max_particles = 10_000_000;
    d.memory_budget.max_vram_bytes = 31_000_000_000;
    let binding = i32::MAX as u64;
    assert_eq!(d.effective_surface_scale(binding), 2);
    d.resolution = [155, 454, 237];
    let scratch = 2_187_440_196;
    assert_eq!(d.effective_surface_scale(scratch), 2);
    for (a, b, name) in [
        (binding, u64::MAX, "max_storage_buffer_binding_size"),
        (scratch, binding, "max_buffer_size"),
    ] {
        let reason = d.surface_fallback(a, b).unwrap();
        assert_eq!(
            reason,
            SurfaceFallback::Device {
                samples: 266_761 * 512,
                bytes: scratch,
                name,
                limit: binding
            }
        );
        assert!(reason.to_string().contains(name));
        assert!(!reason.fix_hint().contains("max_vram_bytes"));
    }
    d.memory_budget.max_vram_bytes = d.estimate_vram_bytes() - 1;
    let reason = d.surface_fallback(scratch, scratch).unwrap();
    assert!(matches!(reason, SurfaceFallback::Budget { .. }));
    assert!(reason.fix_hint().contains("max_vram_bytes"));
    assert!(matches!(
        d.surface_fallback(binding, binding),
        Some(SurfaceFallback::Device { .. })
    ));
}

#[test]
fn large_virtual_grid_keeps_half_pitch_when_sparse_pool_fits() {
    use ba_fluid_gpu::{gpu_context::GpuContext, mesher::GpuMesher};
    let ctx = GpuContext::acquire().unwrap();
    eprintln!("surface limits: {:?}", ctx.summary);
    let mut d = DomainConfig {
        resolution: [155, 454, 237],
        ..Default::default()
    };
    d.liquid.max_particles = 32_768;
    d.meshing.max_vertices = 32_768;
    d.meshing.max_triangles = 65_536;
    d.memory_budget.max_vram_bytes = 31_000_000_000;
    let mesher = GpuMesher::new(ctx, d).unwrap();
    assert_eq!(mesher.config().meshing.surface_scale, 2);
}
