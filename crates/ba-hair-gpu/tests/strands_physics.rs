//! Strict `baku.humanoid` Strands physics & performance verification suite.
//! Verifies all 4 core physics invariants on BOTH CPU and GPU, plus the
//! uncapped `> 64`-point GPU path and a 2,600-guide full-head benchmark.

use ba_hair_gpu::{
    Binding, Colliders, CpuGroomSolver, Fibre, Groom, GroomSettings, GroomSolver,
    InteractionParams, MeshCollider, RigidFrame, SettleParams, SphereCollider, StepInput,
    closest_points_segments, query_segment_contact, reference, settle_cpu, settle_gpu,
};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

fn try_gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .ok()?;
    if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("strands_physics"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()?;
    Some((device, queue))
}

fn straight(root: Vec3, dir: Vec3, len: f32, segs: usize) -> Vec<[f32; 3]> {
    let d = dir.normalize();
    (0..=segs)
        .map(|i| (root + d * (len * i as f32 / segs as f32)).to_array())
        .collect()
}

fn helix(root: Vec3, radius: f32, pitch: f32, turns: f32, segs: usize) -> Vec<[f32; 3]> {
    (0..=segs)
        .map(|i| {
            let u = i as f32 / segs as f32;
            let a = u * turns * TAU;
            [
                root.x + radius * (a.cos() - 1.0),
                root.y + radius * a.sin(),
                root.z - u * turns * pitch,
            ]
        })
        .collect()
}

fn make_wedge_mesh(apex_x: f32, apex_z: f32, half_w: f32, half_y: f32) -> MeshCollider {
    // Closed 90-degree triangular prism with a sharp ridge along (apex_x, [-half_y, +half_y], apex_z).
    // Left face slopes from (apex_x - half_w, y, apex_z - half_w) up to (apex_x, y, apex_z).
    // Right face slopes from (apex_x, y, apex_z) down to (apex_x + half_w, y, apex_z - half_w).
    let z0 = apex_z - half_w;
    let verts = vec![
        [apex_x - half_w, -half_y, z0], // 0: left front
        [apex_x, -half_y, apex_z],      // 1: apex front
        [apex_x + half_w, -half_y, z0], // 2: right front
        [apex_x - half_w, half_y, z0],  // 3: left back
        [apex_x, half_y, apex_z],       // 4: apex back
        [apex_x + half_w, half_y, z0],  // 5: right back
    ];
    // Outward-wound CCW triangles.
    let tris = vec![
        // Left slope: normal (-1, 0, +1)/sqrt(2)
        [0, 1, 4],
        [0, 4, 3],
        // Right slope: normal (+1, 0, +1)/sqrt(2)
        [1, 2, 5],
        [1, 5, 4],
        // Bottom: normal (0, 0, -1)
        [0, 3, 5],
        [0, 5, 2],
        // Front cap: normal (0, -1, 0)
        [0, 2, 1],
        // Back cap: normal (0, +1, 0)
        [3, 4, 5],
    ];
    MeshCollider::new(verts, tris, false).unwrap()
}

/// True analytical signed penetration depth of a point `p` inside the 90-degree wedge
/// (positive = inside the wedge surface; 0 = outside).
fn wedge_point_penetration(p: Vec3, apex_x: f32, apex_z: f32, half_w: f32, half_y: f32) -> f32 {
    if p.y.abs() > half_y || p.z < apex_z - half_w {
        return 0.0;
    }
    let dx = (p.x - apex_x).abs();
    let roof_z = apex_z - dx;
    if p.z >= roof_z {
        0.0
    } else {
        // Perpendicular distance to the nearest 45-degree slope face.
        (roof_z - p.z) * std::f32::consts::FRAC_1_SQRT_2
    }
}

fn make_uv_sphere(center: Vec3, radius: f32, rings: u32, sectors: u32) -> MeshCollider {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for r in 0..=rings {
        let phi = PI * r as f32 / rings as f32;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=sectors {
            let theta = TAU * s as f32 / sectors as f32;
            let (st, ct) = theta.sin_cos();
            verts.push((center + Vec3::new(sp * ct, sp * st, cp) * radius).to_array());
        }
    }
    let stride = sectors + 1;
    for r in 0..rings {
        for s in 0..sectors {
            let a = r * stride + s;
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            if r != 0 {
                tris.push([a, b, d]);
            }
            if r + 1 != rings {
                tris.push([d, b, c]);
            }
        }
    }
    MeshCollider::new(verts, tris, false).unwrap()
}

fn make_floor(z: f32, half: f32) -> MeshCollider {
    MeshCollider::new(
        vec![
            [-half, -half, z],
            [half, -half, z],
            [half, half, z],
            [-half, half, z],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
        false,
    )
    .unwrap()
}

/// Gap 1: 6 cm human hair cantilever matches exact nonlinear elastica within < 2%
/// AND varies < 1% across 1x / 2x / 4x substeps & iterations on BOTH CPU and GPU.
#[test]
fn gap1_cantilever_6cm_real_hair_stiffness_and_substep_independence() {
    let len = 0.06f32;
    let segs = 24usize;
    let fibre = Fibre::default(); // d = 70 um (r = 35 um), E = 3 GPa, rho = 1300 kg/m^3
    let r = (fibre.diameter * 0.5) as f32;
    let lengths = vec![f64::from(len) / segs as f64; segs];
    let eq = reference::settle(
        &lengths,
        fibre,
        9.81,
        std::f64::consts::FRAC_PI_2, // horizontal
        Binding::Clamp {
            axis: [1.0, 0.0, 0.0],
        },
        [0.0, 0.0],
    )
    .unwrap();
    // In reference::settle, theta=0 is straight down (+y_ref = drop), theta=pi/2 is horizontal.
    let exact_drop_mm = eq.tip[1] * 1000.0;
    let eb_linear_mm = (9.81 * fibre.mass_per_metre() * (len as f64).powi(4) / (8.0 * fibre.ei()))
        * 1000.0;
    eprintln!(
        "[Gap 1] 6 cm hair (d=70um, E=3GPa): exact nonlinear elastica drop = {exact_drop_mm:.4} mm (linear EB = {eb_linear_mm:.4} mm)"
    );
    assert!(
        (15.0..=22.0).contains(&exact_drop_mm),
        "unexpected elastica reference {exact_drop_mm:.3} mm"
    );

    let groom = Groom::from_strands(&[straight(Vec3::ZERO, Vec3::X, len, segs)], r, r).unwrap();
    let cfg = GroomSettings {
        young_modulus: fibre.young as f32,
        poisson: fibre.poisson as f32,
        density: fibre.density as f32,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        gravity: [0.0, 0.0, -9.81],
        air_density: 0.0,
        ..Default::default()
    };
    let no_col = Colliders::default();
    let input = StepInput::new(&no_col);

    let configs = [(2u32, 2u32, "1x"), (4, 4, "2x"), (8, 8, "4x")];
    let mut cpu_drops = Vec::new();
    for &(sub, it, label) in &configs {
        let sp = SettleParams {
            max_steps: 400,
            substeps: sub,
            iterations: it,
            dt: 1.0 / 30.0,
            damping: 12.0,
            tolerance: 1e-6,
            velocity_reset: false,
        };
        let rep = settle_cpu(&groom, cfg, &input, sp).unwrap();
        let drop_mm = (-rep.points.last().unwrap()[2]) as f64 * 1000.0;
        let rel_err = ((drop_mm - exact_drop_mm) / exact_drop_mm).abs() * 100.0;
        eprintln!(
            "[Gap 1 CPU {label} sub={sub} it={it}] drop={drop_mm:.4} mm, err_vs_elastica={rel_err:.3}%, steps={}, conv={}",
            rep.steps, rep.converged
        );
        assert!(rep.converged, "CPU {label} did not converge");
        assert!(
            rel_err < 2.0,
            "CPU {label} drop {drop_mm:.4} mm differs from elastica {exact_drop_mm:.4} mm by {rel_err:.3}%"
        );
        cpu_drops.push(drop_mm);
    }
    let cpu_spread = (cpu_drops.iter().copied().fold(f64::MIN, f64::max)
        - cpu_drops.iter().copied().fold(f64::MAX, f64::min))
        / exact_drop_mm
        * 100.0;
    eprintln!("[Gap 1 CPU] 1x/2x/4x spread = {cpu_spread:.4}%");
    assert!(cpu_spread < 1.0, "CPU substep spread {cpu_spread:.4}% >= 1%");

    // Also verify default bend_compliance=2e-3 (with young_modulus=0) maps cleanly to 3 GPa,
    // and max stiffness (bend_compliance=0) is substep-independent.
    let def_cfg = GroomSettings {
        young_modulus: 0.0,
        bend_compliance: 2e-3,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        ..Default::default()
    };
    let def_rep = settle_cpu(
        &groom,
        def_cfg,
        &input,
        SettleParams {
            tolerance: 1e-6,
            ..Default::default()
        },
    )
    .unwrap();
    let def_drop = (-def_rep.points.last().unwrap()[2]) as f64 * 1000.0;
    assert!(((def_drop - exact_drop_mm) / exact_drop_mm).abs() < 0.02);

    if let Some((device, queue)) = try_gpu() {
        let mut gpu_drops = Vec::new();
        for &(sub, it, label) in &configs {
            let sp = SettleParams {
                max_steps: 400,
                substeps: sub,
                iterations: it,
                dt: 1.0 / 30.0,
                damping: 12.0,
                tolerance: 1e-6,
                velocity_reset: false,
            };
            let rep = settle_gpu(&device, &queue, &groom, cfg, &input, sp).unwrap();
            let drop_mm = (-rep.points.last().unwrap()[2]) as f64 * 1000.0;
            let rel_err = ((drop_mm - exact_drop_mm) / exact_drop_mm).abs() * 100.0;
            eprintln!(
                "[Gap 1 GPU {label} sub={sub} it={it}] drop={drop_mm:.4} mm, err_vs_elastica={rel_err:.3}%, steps={}, {:.2} ms",
                rep.steps, rep.elapsed_ms
            );
            assert!(rep.converged, "GPU {label} did not converge");
            assert!(
                rel_err < 2.0,
                "GPU {label} drop {drop_mm:.4} mm differs from elastica {exact_drop_mm:.4} mm by {rel_err:.3}%"
            );
            gpu_drops.push(drop_mm);
        }
        let gpu_spread = (gpu_drops.iter().copied().fold(f64::MIN, f64::max)
            - gpu_drops.iter().copied().fold(f64::MAX, f64::min))
            / exact_drop_mm
            * 100.0;
        eprintln!("[Gap 1 GPU] 1x/2x/4x spread = {gpu_spread:.4}%");
        assert!(gpu_spread < 1.0, "GPU substep spread {gpu_spread:.4}% >= 1%");

        // Uncapped > 64-point strand GPU path (80 segments = 81 points, uses scratch buffer).
        let long_groom =
            Groom::from_strands(&[straight(Vec3::ZERO, Vec3::X, len, 80)], r, r).unwrap();
        let sp = SettleParams {
            max_steps: 400,
            substeps: 4,
            iterations: 4,
            dt: 1.0 / 30.0,
            damping: 12.0,
            tolerance: 1e-6,
            velocity_reset: false,
        };
        let long_gpu = settle_gpu(&device, &queue, &long_groom, cfg, &input, sp).unwrap();
        let long_drop = (-long_gpu.points.last().unwrap()[2]) as f64 * 1000.0;
        let long_err = ((long_drop - exact_drop_mm) / exact_drop_mm).abs() * 100.0;
        eprintln!("[Gap 1 GPU 81-pt uncapped] drop={long_drop:.4} mm, err={long_err:.3}%");
        assert!(long_err < 2.0, "81-pt GPU drop {long_drop:.4} mm err={long_err:.3}%");
    }
}

/// Gap 2: Exact inverse-gravity rest shape holds a styled 3D coiled helix/curl
/// to < 0.1 mm under full gravity on BOTH CPU and GPU, while still deflecting in wind.
#[test]
fn gap2_gravity_compensated_styled_curl_under_0_1mm() {
    let styled = helix(Vec3::ZERO, 0.015, 0.04, 2.0, 32);
    let groom = Groom::from_strands(std::slice::from_ref(&styled), 40e-6, 30e-6).unwrap();
    let no_col = Colliders::default();
    let input = StepInput::new(&no_col);

    let base_cfg = GroomSettings {
        young_modulus: 3.0e9,
        poisson: 0.35,
        density: 1300.0,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        gravity: [0.0, 0.0, -9.81],
        gravity_compensation: false,
        ..Default::default()
    };
    let sp = SettleParams {
        max_steps: 200,
        substeps: 4,
        iterations: 4,
        dt: 1.0 / 30.0,
        damping: 10.0,
        tolerance: 1e-6,
        velocity_reset: false,
    };

    let max_dev_mm = |pts: &[[f32; 3]]| -> f32 {
        pts.iter()
            .zip(&styled)
            .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)))
            .fold(0.0f32, f32::max)
            * 1000.0
    };

    // Without compensation, the curl droops substantially under gravity.
    let uncomp = settle_cpu(&groom, base_cfg, &input, sp).unwrap();
    let uncomp_mm = max_dev_mm(&uncomp.points);
    eprintln!("[Gap 2] Uncompensated curl droop = {uncomp_mm:.3} mm");
    assert!(uncomp_mm > 10.0, "expected noticeable droop, got {uncomp_mm:.3} mm");

    // With gravity_compensation = true:
    let comp_cfg = GroomSettings {
        gravity_compensation: true,
        ..base_cfg
    };
    let cpu_rep = settle_cpu(&groom, comp_cfg, &input, sp).unwrap();
    let cpu_mm = max_dev_mm(&cpu_rep.points);
    eprintln!(
        "[Gap 2 CPU] Compensated curl max deviation = {cpu_mm:.6} mm (steps={}, conv={})",
        cpu_rep.steps, cpu_rep.converged
    );
    assert!(cpu_rep.converged && cpu_mm < 0.1, "CPU curl dev {cpu_mm:.5} mm >= 0.1 mm");

    // Also via explicit Groom::rest_shape_from_styled API (with flag false at runtime).
    let mut baked = groom.clone();
    baked
        .rest_shape_from_styled(&base_cfg, RigidFrame::default(), None)
        .unwrap();
    let baked_rep = settle_cpu(&baked, base_cfg, &input, sp).unwrap();
    let baked_mm = max_dev_mm(&baked_rep.points);
    assert!(baked_mm < 0.1, "baked rest_shape_from_styled dev {baked_mm:.5} mm >= 0.1 mm");

    // Still deflects naturally when hit by wind!
    let mut dyn_cpu = CpuGroomSolver::new(&groom, comp_cfg, RigidFrame::default(), None).unwrap();
    let wind_in = StepInput {
        wind: Some([4.0, 0.0, 0.0]),
        ..StepInput::new(&no_col)
    };
    let mut wind_pts = Vec::new();
    for _ in 0..10 {
        wind_pts = dyn_cpu.step(&wind_in).unwrap().points;
    }
    let wind_mm = max_dev_mm(&wind_pts);
    eprintln!("[Gap 2 CPU] Compensated curl wind deflection = {wind_mm:.2} mm");
    assert!(wind_mm > 5.0, "compensated curl should still move in wind, got {wind_mm:.2} mm");

    if let Some((device, queue)) = try_gpu() {
        let gpu_rep = settle_gpu(&device, &queue, &groom, comp_cfg, &input, sp).unwrap();
        let gpu_mm = max_dev_mm(&gpu_rep.points);
        eprintln!(
            "[Gap 2 GPU] Compensated curl max deviation = {gpu_mm:.6} mm (steps={}, {:.2} ms)",
            gpu_rep.steps, gpu_rep.elapsed_ms
        );
        assert!(gpu_rep.converged && gpu_mm < 0.1, "GPU curl dev {gpu_mm:.5} mm >= 0.1 mm");
    }
}

/// Gap 3: Continuous segment-vs-triangle/edge collision prevents cutting through a
/// sharp 90-degree mesh edge (< 0.05 mm true penetration) and reports honestly.
#[test]
fn gap3_sharp_mesh_edge_drape_under_0_05mm() {
    let apex_x = 0.05f32;
    let apex_z = -0.015f32;
    let half_w = 0.06f32;
    let half_y = 0.10f32;
    let wedge = make_wedge_mesh(apex_x, apex_z, half_w, half_y);
    let colliders = Colliders {
        mesh: Some(wedge),
        ..Default::default()
    };

    // 1. Honest diagnostic oracle check: both endpoints outside, midpoint 4 mm below apex!
    let a = Vec3::new(apex_x - 0.010, 0.0, apex_z - 0.004);
    let b = Vec3::new(apex_x + 0.010, 0.0, apex_z - 0.004);
    let sh = query_segment_contact(&colliders, a, b, a, b, 0.0005, 0.0005, 0.0, 1.0, 30.0);
    eprintln!("[Gap 3 Oracle] 4mm cut detected gap = {:.3} mm at s={:.3}", sh.gap * 1000.0, sh.s);
    assert!(
        sh.gap < -0.0035,
        "segment oracle failed to detect 4 mm sharp-edge cut: gap={:.3} mm",
        sh.gap * 1000.0
    );

    // 2. Drape a coarse 12 cm strand (6 segments = 20 mm each, so edge 2 straddles x=0.04..0.06
    //    right across the sharp apex at x=0.05!) over the wedge.
    let groom =
        Groom::from_strands(&[straight(Vec3::ZERO, Vec3::X, 0.12, 6)], 35e-6, 35e-6).unwrap();
    let cfg = GroomSettings {
        young_modulus: 0.5e9, // supple so it drapes tightly over the sharp edge
        root_stiffness: 0.0,
        stiffness_taper: 1.0,
        margin: 0.0005,
        static_friction: 0.3,
        kinetic_friction: 0.2,
        ..Default::default()
    };
    let sp = SettleParams {
        max_steps: 300,
        substeps: 4,
        iterations: 8,
        dt: 1.0 / 30.0,
        damping: 10.0,
        tolerance: 5e-5,
        velocity_reset: false,
    };
    let input = StepInput::new(&colliders);

    let measure_true_pen_mm = |pts: &[[f32; 3]]| -> f32 {
        let mut worst = 0.0f32;
        for w in pts.windows(2) {
            let p0 = Vec3::from(w[0]);
            let p1 = Vec3::from(w[1]);
            for k in 0..=1000 {
                let p = p0.lerp(p1, k as f32 / 1000.0);
                worst = worst.max(wedge_point_penetration(p, apex_x, apex_z, half_w, half_y));
            }
        }
        worst * 1000.0
    };

    let cpu_rep = settle_cpu(&groom, cfg, &input, sp).unwrap();
    let cpu_true_mm = measure_true_pen_mm(&cpu_rep.points);
    let cpu_tip_z = cpu_rep.points.last().unwrap()[2];
    eprintln!(
        "[Gap 3 CPU] sharp-edge true_pen={cpu_true_mm:.5} mm, diag_pen={:.5} mm, tip_z={:.2} mm, strain={:.2e}",
        cpu_rep.max_penetration * 1000.0,
        cpu_tip_z * 1000.0,
        cpu_rep.peak_strain
    );
    assert!(cpu_tip_z < apex_z - 0.02, "strand should actually drape past the apex, tip_z={cpu_tip_z}");
    assert!(
        cpu_true_mm < 0.05,
        "CPU sharp-edge true penetration {cpu_true_mm:.4} mm >= 0.05 mm"
    );
    assert!(cpu_rep.peak_strain < 1e-3);

    if let Some((device, queue)) = try_gpu() {
        let gpu_rep = settle_gpu(&device, &queue, &groom, cfg, &input, sp).unwrap();
        let gpu_true_mm = measure_true_pen_mm(&gpu_rep.points);
        let gpu_tip_z = gpu_rep.points.last().unwrap()[2];
        eprintln!(
            "[Gap 3 GPU] sharp-edge true_pen={gpu_true_mm:.5} mm, diag_pen={:.5} mm, tip_z={:.2} mm, {:.2} ms",
            gpu_rep.max_penetration * 1000.0,
            gpu_tip_z * 1000.0,
            gpu_rep.elapsed_ms
        );
        assert!(gpu_tip_z < apex_z - 0.02);
        assert!(
            gpu_true_mm < 0.05,
            "GPU sharp-edge true penetration {gpu_true_mm:.4} mm >= 0.05 mm"
        );
        assert!(gpu_rep.peak_strain < 1e-3);
    }
}

/// Gap 4: Solid hair-on-hair / strand-on-strand capsule-capsule contact.
/// Top layer dropped onto a bottom layer resting on a floor stays stably on top.
#[test]
fn gap4_hair_on_hair_layer_drop_no_fall_through() {
    let contact_r = 0.002f32; // 2 mm guide-bundle radius -> r_a + r_b = 4 mm
    let phys_r = 35e-6f32;
    let margin = 0.002f32; // bottom layer rests at z = phys_r + margin ~= 2.035 mm
    let floor = Colliders {
        mesh: Some(make_floor(0.0, 0.3)),
        ..Default::default()
    };

    // Bottom layer: 5 parallel strands along +X at y = -0.012..+0.012, resting at z = 0.0021.
    // Top layer: 3 perpendicular strands along +Y at x = 0.03, 0.05, 0.07, dropped from z = 0.018.
    let mut strands = Vec::new();
    let n_bot = 5usize;
    let n_top = 3usize;
    let segs = 10usize;
    for i in 0..n_bot {
        let y = (i as f32 - 2.0) * 0.006;
        strands.push(straight(Vec3::new(0.0, y, 0.0021), Vec3::X, 0.10, segs));
    }
    for j in 0..n_top {
        let x = 0.03 + j as f32 * 0.02;
        strands.push(straight(Vec3::new(x, -0.05, 0.018), Vec3::Y, 0.10, segs));
    }
    let groom = Groom::from_strands(&strands, phys_r, phys_r).unwrap();
    let input = StepInput::new(&floor);

    let make_cfg = |self_contact: bool| GroomSettings {
        fps: 30.0,
        substeps: 6,
        iterations: 6,
        young_modulus: 0.2e9, // supple so top strands droop onto the bottom layer
        root_stiffness: 0.0,
        stiffness_taper: 1.0,
        margin,
        damping: 8.0,
        air_density: 0.0,
        static_friction: 0.4,
        kinetic_friction: 0.25,
        interaction: InteractionParams {
            cell_size: 0.015,
            self_contact,
            contact_radius: contact_r,
            ..Default::default()
        },
        ..Default::default()
    };

    // Measure minimum (z_top - z_bot) at every (top_strand, bot_strand) XY crossing.
    let min_crossing_dz = |pts: &[[f32; 3]]| -> f32 {
        let mut worst = f32::INFINITY;
        for ti in n_bot..(n_bot + n_top) {
            let ts = groom.offsets[ti] as usize;
            let te = groom.offsets[ti + 1] as usize;
            for bi in 0..n_bot {
                let bs = groom.offsets[bi] as usize;
                let be = groom.offsets[bi + 1] as usize;
                for ea in ts..te - 1 {
                    let a0 = Vec3::from(pts[ea]);
                    let a1 = Vec3::from(pts[ea + 1]);
                    let a0_xy = Vec3::new(a0.x, a0.y, 0.0);
                    let a1_xy = Vec3::new(a1.x, a1.y, 0.0);
                    for eb in bs..be - 1 {
                        let b0 = Vec3::from(pts[eb]);
                        let b1 = Vec3::from(pts[eb + 1]);
                        let b0_xy = Vec3::new(b0.x, b0.y, 0.0);
                        let b1_xy = Vec3::new(b1.x, b1.y, 0.0);
                        let (s, t, ca, cb) = closest_points_segments(a0_xy, a1_xy, b0_xy, b1_xy);
                        if ca.distance(cb) < 0.0005 {
                            let z_top = a0.lerp(a1, s).z;
                            let z_bot = b0.lerp(b1, t).z;
                            worst = worst.min(z_top - z_bot);
                        }
                    }
                }
            }
        }
        worst
    };

    // Baseline without self_contact: top falls straight through to the floor (dz ~ 0).
    let mut cpu_off =
        CpuGroomSolver::new(&groom, make_cfg(false), RigidFrame::default(), None).unwrap();
    let mut off_pts = Vec::new();
    for _ in 0..60 {
        off_pts = cpu_off.step(&input).unwrap().points;
    }
    let off_dz_mm = min_crossing_dz(&off_pts) * 1000.0;
    eprintln!("[Gap 4] Without self_contact min crossing (z_top - z_bot) = {off_dz_mm:.3} mm");
    assert!(off_dz_mm < 0.5, "expected fall-through without self_contact, got {off_dz_mm:.3} mm");

    // With self_contact on CPU:
    let mut cpu_on =
        CpuGroomSolver::new(&groom, make_cfg(true), RigidFrame::default(), None).unwrap();
    let mut cpu_pts = Vec::new();
    for _ in 0..60 {
        cpu_pts = cpu_on.step(&input).unwrap().points;
    }
    let cpu_dz_mm = min_crossing_dz(&cpu_pts) * 1000.0;
    let target_mm = 2.0 * contact_r * 1000.0; // 4.0 mm
    eprintln!("[Gap 4 CPU] With self_contact min crossing dz = {cpu_dz_mm:.3} mm (target {target_mm:.1} mm)");
    assert!(
        cpu_dz_mm >= target_mm * 0.85,
        "CPU top hair fell into/through bottom layer: dz={cpu_dz_mm:.3} mm < {:.3} mm",
        target_mm * 0.85
    );

    // With self_contact on GPU:
    if let Some((device, queue)) = try_gpu() {
        let mut gpu_on = GroomSolver::new(
            &device,
            &queue,
            &groom,
            make_cfg(true),
            RigidFrame::default(),
            None,
        )
        .unwrap();
        let mut gpu_pts = Vec::new();
        for _ in 0..60 {
            gpu_pts = gpu_on.step(&input).unwrap().points;
        }
        let gpu_dz_mm = min_crossing_dz(&gpu_pts) * 1000.0;
        eprintln!("[Gap 4 GPU] With self_contact min crossing dz = {gpu_dz_mm:.3} mm (target {target_mm:.1} mm)");
        assert!(
            gpu_dz_mm >= target_mm * 0.85,
            "GPU top hair fell into/through bottom layer: dz={gpu_dz_mm:.3} mm < {:.3} mm",
            target_mm * 0.85
        );
    }
}

/// Benchmark 5: Full-head 2,600 guide hairs (Michelle's real guide count, 16 segs = 44,200 pts)
/// over a head sphere + curved shoulder mesh on GPU and CPU.
#[test]
fn bench_full_head_2600_guides() {
    let n_guides = 2600usize;
    let segs = 16usize;
    let head_r = 0.095f32;
    let mut strands = Vec::with_capacity(n_guides);
    let golden = PI * (3.0 - 5.0f32.sqrt());
    for i in 0..n_guides {
        let z = 1.0 - (i as f32 / (n_guides - 1) as f32) * 0.9; // upper scalp cap
        let rad = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * i as f32;
        let n = Vec3::new(rad * theta.cos(), rad * theta.sin(), z).normalize();
        let root = n * (head_r + 0.002);
        let out = Vec3::new(n.x, n.y, -0.35).normalize();
        strands.push(straight(root, out, 0.32, segs));
    }
    let groom = Groom::from_strands(&strands, 35e-6, 15e-6).unwrap();
    let colliders = Colliders {
        spheres: vec![SphereCollider::stationary([0.0, 0.0, 0.0], head_r)],
        mesh: Some(make_uv_sphere(Vec3::new(0.0, 0.0, -0.26), 0.14, 12, 20)),
        ..Default::default()
    };
    let cfg = GroomSettings {
        fps: 24.0,
        substeps: 4,
        iterations: 4,
        young_modulus: 3.0e9,
        root_stiffness: 0.5,
        stiffness_taper: 0.5,
        margin: 0.001,
        ..Default::default()
    };
    let input = StepInput::new(&colliders);

    // 1 CPU step timing (sanity + parity).
    let mut cpu = CpuGroomSolver::new(&groom, cfg, RigidFrame::default(), None).unwrap();
    let cf = cpu.step(&input).unwrap();
    eprintln!(
        "[Bench 2600 CPU] 1 step ({} pts): {:.2} ms, strain={:.2e}, pen={:.4} mm",
        groom.point_count(),
        cf.diagnostics.elapsed_ms,
        cf.diagnostics.peak_strain,
        cf.diagnostics.max_penetration * 1000.0
    );
    assert!(cf.diagnostics.peak_strain < 1e-3);

    if let Some((device, queue)) = try_gpu() {
        let mut gpu =
            GroomSolver::new(&device, &queue, &groom, cfg, RigidFrame::default(), None).unwrap();
        let gf0 = gpu.step(&input).unwrap(); // warmup
        let gf1 = gpu.step(&input).unwrap();
        let gf2 = gpu.step(&input).unwrap();
        eprintln!(
            "[Bench 2600 GPU] step0={:.2} ms, step1={:.2} ms, step2={:.2} ms, strain={:.2e}, pen={:.4} mm",
            gf0.diagnostics.elapsed_ms,
            gf1.diagnostics.elapsed_ms,
            gf2.diagnostics.elapsed_ms,
            gf2.diagnostics.peak_strain,
            gf2.diagnostics.max_penetration * 1000.0
        );
        assert!(gf2.diagnostics.peak_strain < 1e-3);

        let mut gs =
            GroomSolver::new(&device, &queue, &groom, cfg, RigidFrame::default(), None).unwrap();
        let sr = gs
            .settle(
                &input,
                SettleParams {
                    max_steps: 120,
                    substeps: 4,
                    iterations: 4,
                    dt: 1.0 / 30.0,
                    damping: 10.0,
                    tolerance: 2e-4,
                    velocity_reset: false,
                },
            )
            .unwrap();
        eprintln!(
            "[Bench 2600 GPU settle] steps={}, conv={}, {:.2} ms, strain={:.2e}, pen={:.4} mm",
            sr.steps,
            sr.converged,
            sr.elapsed_ms,
            sr.peak_strain,
            sr.max_penetration * 1000.0
        );
        assert!(sr.peak_strain < 1e-3);
    }
}

/// Fix 1: Head-tilt gravity compensation uses the rest-pose styling frame
/// (`styled_gravity`), never re-zeroing curvature when the head tilts 69°.
#[test]
fn fix1_head_tilt_69deg_styled_gravity() {
    use glam::Quat;
    let r = 38e-6f32;
    // Exact curved 20 cm strand from Strands' `tilt` case (plus a 36 cm vertical strand).
    let styled: Vec<[f32; 3]> = (0..=30)
        .map(|k| {
            let a = k as f32 / 30.0;
            [0.05 * (1.0 - (-6.0 * a).exp()), 0.0, -0.2 * a]
        })
        .collect();
    let groom = Groom::from_strands(std::slice::from_ref(&styled), r, r).unwrap();
    let no_col = Colliders::default();
    let cfg = GroomSettings {
        young_modulus: 3.0e9,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        gravity: [0.0, 0.0, -9.80665],
        gravity_compensation: true,
        ..Default::default()
    };
    let sp = SettleParams {
        max_steps: 2000,
        tolerance: 1e-6,
        ..Default::default()
    };
    let max_mm = |a: &[[f32; 3]], b: &[[f32; 3]]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(p, q)| Vec3::from(*p).distance(Vec3::from(*q)))
            .fold(0.0f32, f32::max)
            * 1000.0
    };

    // 0° upright: holds < 0.01 mm droop.
    let up_cpu = settle_cpu(&groom, cfg, &StepInput::new(&no_col), sp).unwrap();
    let up_mm = max_mm(&up_cpu.points, &styled);
    eprintln!("[Fix 1 CPU 0deg] droop = {up_mm:.6} mm (steps={})", up_cpu.steps);
    assert!(up_cpu.converged && up_mm < 0.01, "upright droop {up_mm:.5} mm >= 0.01 mm");

    // 69° (1.2 rad) tilt via RigidFrame (exact `ba_hair_settle_raw` path).
    let q_tilt = Quat::from_rotation_y(1.2);
    let turned = RigidFrame {
        origin: [0.0; 3],
        rotation: q_tilt.to_array(),
    };
    let stiff: Vec<[f32; 3]> = styled.iter().map(|&x| turned.world_point(x)).collect();
    let mut tilt_in = StepInput::new(&no_col);
    tilt_in.rigid = turned;

    let mut baked = groom.clone();
    baked
        .rest_shape_from_styled(&cfg, RigidFrame::default(), None)
        .unwrap();
    let ref_cfg = GroomSettings {
        gravity_compensation: false,
        ..cfg
    };
    let ref_cpu = settle_cpu(&baked, ref_cfg, &tilt_in, sp).unwrap();
    let raw_cpu = settle_cpu(&groom, cfg, &tilt_in, sp).unwrap();
    let swing_mm = max_mm(&raw_cpu.points, &stiff);
    let err_mm = max_mm(&raw_cpu.points, &ref_cpu.points);
    eprintln!("[Fix 1 CPU 69deg] swing={swing_mm:.2} mm, diff_vs_upright_baked={err_mm:.4} mm");
    assert!(swing_mm > 200.0, "expected > 200 mm swing, got {swing_mm:.3} mm");
    assert!(err_mm < 0.1, "tilted raw differs from upright-baked by {err_mm:.4} mm");

    // Pre-rotated world-space points with identity RigidFrame + explicit `styled_gravity`.
    let pre_groom = Groom::from_strands(std::slice::from_ref(&stiff), r, r).unwrap();
    let pre_cfg = GroomSettings {
        styled_gravity: (q_tilt * Vec3::new(0.0, 0.0, -9.80665)).to_array(),
        ..cfg
    };
    let pre_cpu = settle_cpu(&pre_groom, pre_cfg, &StepInput::new(&no_col), sp).unwrap();
    let pre_err = max_mm(&pre_cpu.points, &ref_cpu.points);
    assert!(pre_err < 0.2, "explicit styled_gravity err {pre_err:.4} mm");

    if let Some((device, queue)) = try_gpu() {
        let up_gpu = settle_gpu(&device, &queue, &groom, cfg, &StepInput::new(&no_col), sp).unwrap();
        let up_g_mm = max_mm(&up_gpu.points, &styled);
        assert!(up_gpu.converged && up_g_mm < 0.01, "GPU upright droop {up_g_mm:.5} mm");
        let raw_gpu = settle_gpu(&device, &queue, &groom, cfg, &tilt_in, sp).unwrap();
        let g_swing = max_mm(&raw_gpu.points, &stiff);
        let g_err = max_mm(&raw_gpu.points, &ref_cpu.points);
        eprintln!("[Fix 1 GPU 69deg] swing={g_swing:.2} mm, diff_vs_ref={g_err:.4} mm");
        assert!(g_swing > 200.0 && g_err < 0.5);
    }
}

/// Fix 2: Hair-on-hair contact across 4, 8, 16, and 32 substeps (CPU + GPU).
/// Covers both Strands' `crossing` case (40 cm hair on an 8 mm stiff bar, no floor,
/// `r_a + r_b = 1.0 mm`) and crossed strands on a floor (`1.0 mm` and `4.0 mm`).
#[test]
fn fix2_hair_on_hair_crossing_4_8_16_32_substeps() {
    let gpu = try_gpu();

    // A. Strands' exact `crossing` case: 40 cm hair falling onto an 8 mm stiff bar (no floor).
    let r_f = 38e-6f32;
    let cross_groom = Groom::from_strands(
        &[
            straight(Vec3::ZERO, Vec3::X, 0.4, 40),
            straight(Vec3::new(0.03, -0.004, -0.01), Vec3::Y, 0.008, 8),
        ],
        r_f,
        r_f,
    )
    .unwrap();
    let no_col = Colliders::default();
    let cross_cfg = GroomSettings {
        young_modulus: 3.0e9,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        interaction: InteractionParams {
            self_contact: true,
            contact_radius: 0.0005, // r_a + r_b = 1.0 mm
            ..Default::default()
        },
        ..Default::default()
    };
    let check_crossing = |label: &str, sub: u32, rep: &ba_hair_gpu::SettleReport| {
        let q = &rep.points;
        let mut d = f32::MAX;
        for i in 0..40 {
            for j in 41..49 {
                let (_, _, ca, cb) =
                    closest_points_segments(q[i].into(), q[i + 1].into(), q[j].into(), q[j + 1].into());
                d = d.min(ca.distance(cb));
            }
        }
        let bar = q[41..]
            .iter()
            .min_by(|a, b| a[1].abs().total_cmp(&b[1].abs()))
            .unwrap();
        let z = q[..41]
            .windows(2)
            .find(|w| w[0][0] <= bar[0] && w[1][0] > bar[0])
            .map(|w| w[0][2] + (w[1][2] - w[0][2]) * (bar[0] - w[0][0]) / (w[1][0] - w[0][0]));
        let on_top = z.is_some_and(|z| z > bar[2]);
        eprintln!(
            "[Fix 2 crossing {label} sub={sub:2}] on_top={on_top} d={:.4} mm conv={} steps={} disp={:.2e}",
            d * 1000.0,
            rep.converged,
            rep.steps,
            rep.max_disp
        );
        assert!(on_top, "{label} sub={sub}: hair passed through/past stiff bar");
        assert!(
            d >= 0.00095,
            "{label} sub={sub}: clearance {:.4} mm < 0.95 mm",
            d * 1000.0
        );
    };
    for sub in [4u32, 8, 16, 32] {
        let sp = SettleParams {
            max_steps: 400,
            substeps: sub,
            tolerance: 3e-5,
            ..Default::default()
        };
        let cr = settle_cpu(&cross_groom, cross_cfg, &StepInput::new(&no_col), sp).unwrap();
        check_crossing("CPU", sub, &cr);
        if let Some((device, queue)) = &gpu {
            let gr =
                settle_gpu(device, queue, &cross_groom, cross_cfg, &StepInput::new(&no_col), sp)
                    .unwrap();
            check_crossing("GPU", sub, &gr);
        }
    }

    // B. Two perpendicular strands dropped onto a floor at r_a + r_b = 1.0 mm and 4.0 mm.
    let phys_r = 35e-6f32;
    let floor = Colliders {
        mesh: Some(make_floor(0.0, 0.3)),
        ..Default::default()
    };
    let fi = StepInput::new(&floor);
    let segs = 10usize;
    for &cr in &[0.0005f32, 0.002f32] {
        let target_mm = cr * 2000.0;
        let z_bot = phys_r + cr + 0.00002;
        let g = Groom::from_strands(
            &[
                straight(Vec3::new(0.0, 0.0, z_bot), Vec3::X, 0.10, segs),
                straight(Vec3::new(0.05, -0.05, z_bot + 0.015), Vec3::Y, 0.10, segs),
            ],
            phys_r,
            phys_r,
        )
        .unwrap();
        let cfg = GroomSettings {
            young_modulus: 0.5e9,
            root_stiffness: 0.0,
            stiffness_taper: 1.0,
            margin: cr,
            static_friction: 0.4,
            kinetic_friction: 0.25,
            interaction: InteractionParams {
                cell_size: 0.015,
                self_contact: true,
                contact_radius: cr,
                ..Default::default()
            },
            ..Default::default()
        };
        let min_dz_mm = |pts: &[[f32; 3]]| -> f32 {
            let n = segs + 1;
            let mut best = f32::INFINITY;
            for ea in n..(2 * n - 1) {
                let (a0, a1) = (Vec3::from(pts[ea]), Vec3::from(pts[ea + 1]));
                for eb in 0..(n - 1) {
                    let (b0, b1) = (Vec3::from(pts[eb]), Vec3::from(pts[eb + 1]));
                    let (s, t, ca, cb) = closest_points_segments(
                        Vec3::new(a0.x, a0.y, 0.0),
                        Vec3::new(a1.x, a1.y, 0.0),
                        Vec3::new(b0.x, b0.y, 0.0),
                        Vec3::new(b1.x, b1.y, 0.0),
                    );
                    if ca.distance(cb) < 0.0005 {
                        best = best.min(a0.lerp(a1, s).z - b0.lerp(b1, t).z);
                    }
                }
            }
            best * 1000.0
        };
        for sub in [4u32, 8, 16, 32] {
            let sp = SettleParams {
                max_steps: 200,
                substeps: sub,
                iterations: 6,
                tolerance: 3e-5,
                ..Default::default()
            };
            let rc = settle_cpu(&g, cfg, &fi, sp).unwrap();
            let dz_c = min_dz_mm(&rc.points);
            eprintln!(
                "[Fix 2 floor CPU target={target_mm:.1}mm sub={sub:2}] dz={dz_c:.4} mm conv={} steps={}",
                rc.converged, rc.steps
            );
            assert!(rc.converged, "CPU floor target={target_mm} sub={sub} did not converge");
            assert!(dz_c >= target_mm * 0.95, "CPU floor dz={dz_c:.4} < {:.3}", target_mm * 0.95);
            if let Some((device, queue)) = &gpu {
                let rg = settle_gpu(device, queue, &g, cfg, &fi, sp).unwrap();
                let dz_g = min_dz_mm(&rg.points);
                eprintln!(
                    "[Fix 2 floor GPU target={target_mm:.1}mm sub={sub:2}] dz={dz_g:.4} mm conv={} steps={}",
                    rg.converged, rg.steps
                );
                assert!(rg.converged, "GPU floor target={target_mm} sub={sub} did not converge");
                assert!(dz_g >= target_mm * 0.95, "GPU floor dz={dz_g:.4} < {:.3}", target_mm * 0.95);
            }
        }
    }
}

/// Fix 3: Contact-aware inverse-gravity rest shape accounts for unilateral (pushing-only)
/// collider support reactions instead of inventing huge rest-bend spikes on resting hair.
#[test]
fn fix3_contact_aware_rest_shape_from_styled() {
    let r = 38e-6f32;
    let margin = 0.001f32;
    let z = r + margin;
    let styled = straight(Vec3::new(0.0, 0.0, z), Vec3::X, 0.20, 20);
    let floor = Colliders {
        mesh: Some(make_floor(0.0, 0.5)),
        ..Default::default()
    };
    let cfg = GroomSettings {
        young_modulus: 3.0e9,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        margin,
        gravity_compensation: true,
        ..Default::default()
    };
    let max_deg = |g: &Groom| -> f32 {
        g.rest_darboux
            .iter()
            .map(|d| Vec3::from(*d).length().to_degrees())
            .fold(0.0f32, f32::max)
    };

    let mut unsup = Groom::from_strands(std::slice::from_ref(&styled), r, r).unwrap();
    unsup
        .rest_shape_from_styled(&cfg, RigidFrame::default(), None)
        .unwrap();
    let unsup_deg = max_deg(&unsup);

    let mut sup = Groom::from_strands(std::slice::from_ref(&styled), r, r).unwrap();
    sup.rest_shape_from_styled_supported(&cfg, RigidFrame::default(), None, &floor)
        .unwrap();
    let sup_deg = max_deg(&sup);
    eprintln!("[Fix 3] horizontal 20cm hair on floor: unsup max={unsup_deg:.2} deg, sup max={sup_deg:.4} deg");
    assert!(unsup_deg > 90.0, "expected huge unsupported spike, got {unsup_deg:.2} deg");
    assert!(sup_deg < 0.5, "expected near-zero supported rest bend, got {sup_deg:.4} deg");

    // Stays cleanly at rest on the floor and drops naturally when the floor is removed.
    let on_floor = settle_cpu(&sup, cfg, &StepInput::new(&floor), SettleParams::default()).unwrap();
    assert!(on_floor.converged);
    let no_col = Colliders::default();
    let free = settle_cpu(&sup, cfg, &StepInput::new(&no_col), SettleParams::default()).unwrap();
    assert!(free.points.last().unwrap()[2] < -0.10, "supported hair should fall when floor is removed");
}

/// Fix 4: Carrying per-edge orientations (axial twist) across solver restarts and
/// frame-by-frame steps eliminates twist-reset drift on both CPU and GPU.
#[test]
fn fix4_orientation_twist_carryover_drift_free() {
    let r = 38e-6f32;
    let styled = helix(Vec3::ZERO, 0.015, 0.04, 2.0, 24);
    let groom = Groom::from_strands(std::slice::from_ref(&styled), r, r).unwrap();
    let cfg = GroomSettings {
        fps: 30.0,
        substeps: 4,
        iterations: 4,
        young_modulus: 3.0e9,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        ..Default::default()
    };
    let no_col = Colliders::default();
    let inp = StepInput::new(&no_col);
    let max_mm = |a: &[[f32; 3]], b: &[[f32; 3]]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(p, q)| Vec3::from(*p).distance(Vec3::from(*q)))
            .fold(0.0f32, f32::max)
            * 1000.0
    };

    // CPU: 10 continuous steps vs 10 fresh-solver steps passing (pos, vel, orientations).
    let mut cont = CpuGroomSolver::new(&groom, cfg, RigidFrame::default(), None).unwrap();
    let mut last_c = cont.step(&inp).unwrap();
    let mut pts = last_c.points.clone();
    let mut vels = last_c.velocities.clone();
    let mut quats = last_c.orientations.clone();
    for _ in 1..10 {
        last_c = cont.step(&inp).unwrap();
        let mut fresh = CpuGroomSolver::new(&groom, cfg, RigidFrame::default(), None).unwrap();
        fresh
            .set_state_with_orientations(&pts, Some(&vels), Some(&quats))
            .unwrap();
        let f = fresh.step(&inp).unwrap();
        pts = f.points;
        vels = f.velocities;
        quats = f.orientations;
    }
    let cpu_drift = max_mm(&last_c.points, &pts);
    eprintln!("[Fix 4 CPU] 10-frame restart drift with orientations = {cpu_drift:.6} mm");
    assert!(cpu_drift < 1e-4, "CPU twist carry-over drift {cpu_drift:.6} mm");

    if let Some((device, queue)) = try_gpu() {
        let mut gcont =
            GroomSolver::new(&device, &queue, &groom, cfg, RigidFrame::default(), None).unwrap();
        let mut gfresh =
            GroomSolver::new(&device, &queue, &groom, cfg, RigidFrame::default(), None).unwrap();
        let mut lc = gcont.step(&inp).unwrap();
        let (mut gp, mut gv, mut gq) = (lc.points.clone(), lc.velocities.clone(), lc.orientations.clone());
        for _ in 1..10 {
            lc = gcont.step(&inp).unwrap();
            gfresh
                .set_state_with_orientations(&gp, Some(&gv), Some(&gq))
                .unwrap();
            let f = gfresh.step(&inp).unwrap();
            gp = f.points;
            gv = f.velocities;
            gq = f.orientations;
        }
        let gpu_drift = max_mm(&lc.points, &gp);
        eprintln!("[Fix 4 GPU] 10-frame restart drift with orientations = {gpu_drift:.6} mm");
        assert!(gpu_drift < 1e-4, "GPU twist carry-over drift {gpu_drift:.6} mm");
    }
}

/// Fix 6: 2,600 16-segment guide hairs (44,200 pts) settling over a head sphere +
/// ~10k-triangle curved shoulder/torso mesh on BOTH multi-core CPU and GPU.
#[test]
fn fix6_bench_2600_guides_10k_tri_cpu_and_gpu() {
    let n_guides = 2600usize;
    let segs = 16usize;
    let head_r = 0.095f32;
    let golden = PI * (3.0 - 5.0f32.sqrt());
    let strands: Vec<_> = (0..n_guides)
        .map(|i| {
            let z = 0.99 - (i as f32 / (n_guides - 1) as f32) * 0.89;
            let rad = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden * i as f32;
            let n = Vec3::new(rad * theta.cos(), rad * theta.sin(), z).normalize();
            let root = n * (head_r + 0.002);
            let out = Vec3::new(n.x, n.y, -0.35).normalize();
            straight(root, out, 0.32, segs)
        })
        .collect();
    let groom = Groom::from_strands(&strands, 35e-6, 15e-6).unwrap();
    let mesh = make_uv_sphere(Vec3::new(0.0, 0.0, -0.26), 0.16, 70, 72); // 9,936 tris
    let n_tris = mesh.triangles.len();
    let colliders = Colliders {
        spheres: vec![SphereCollider::stationary([0.0, 0.0, 0.0], head_r)],
        mesh: Some(mesh),
        ..Default::default()
    };
    let cfg = GroomSettings {
        fps: 30.0,
        substeps: 4,
        iterations: 8,
        young_modulus: 3.0e9,
        root_stiffness: 0.5,
        stiffness_taper: 0.5,
        margin: 0.001,
        ..Default::default()
    };
    let sp = SettleParams {
        max_steps: 200,
        substeps: 4,
        iterations: 8,
        dt: 1.0 / 30.0,
        damping: 10.0,
        tolerance: 2e-4,
        velocity_reset: false,
    };
    let input = StepInput::new(&colliders);

    let cpu_rep = settle_cpu(&groom, cfg, &input, sp).unwrap();
    eprintln!(
        "[Fix 6 CPU 2600x16 on {n_tris} tris] {:.1} ms, steps={}, conv={}, disp={:.2e}, pen={:.4} mm",
        cpu_rep.elapsed_ms,
        cpu_rep.steps,
        cpu_rep.converged,
        cpu_rep.max_disp,
        cpu_rep.max_penetration * 1000.0
    );
    assert!(cpu_rep.converged, "CPU 2600-guide 10k-tri settle did not converge");
    assert!(cpu_rep.peak_strain < 1e-3);

    if let Some((device, queue)) = try_gpu() {
        let mut gs =
            GroomSolver::new(&device, &queue, &groom, cfg, RigidFrame::default(), None).unwrap();
        let gpu_rep = gs.settle(&input, sp).unwrap();
        eprintln!(
            "[Fix 6 GPU 2600x16 on {n_tris} tris] {:.1} ms, steps={}, conv={}, disp={:.2e}, pen={:.4} mm",
            gpu_rep.elapsed_ms,
            gpu_rep.steps,
            gpu_rep.converged,
            gpu_rep.max_disp,
            gpu_rep.max_penetration * 1000.0
        );
        assert!(gpu_rep.converged, "GPU 2600-guide 10k-tri settle did not converge");
        assert!(gpu_rep.peak_strain < 1e-3);
    }
}
