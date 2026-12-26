//! End-to-end CPU, GPU, parity, physical-invariant and scale tests for the
//! variable-length CSR XPBD-Cosserat hair & fur engine.

use ba_hair_gpu::{
    CapsuleCollider, ChildBinding, Colliders, CpuGroomSolver, ForceField, ForceFieldKind, FurLayer,
    Groom, GroomSettings, GroomSolver, InteractionParams, MeshCollider, RigidFrame, RootBinding,
    SettleParams, SkinMesh, SphereCollider, StepInput, SurfaceMaps, curl_noise_3d,
    interpolate_children_cpu, interpolate_children_gpu, settle_cpu, settle_gpu,
};
use glam::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};
use std::time::Instant;

fn try_gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let backend = if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else if cfg!(windows) {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::VULKAN
    };
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backend;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .ok()?;
    if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        return None;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

fn max_strain(groom: &Groom, pts: &[[f32; 3]]) -> f32 {
    let mut worst = 0.0f32;
    for s in 0..groom.strand_count() {
        let a = groom.offsets[s] as usize;
        let b = groom.offsets[s + 1] as usize;
        for i in a..b - 1 {
            let l0 = Vec3::from(groom.points[i + 1]).distance(Vec3::from(groom.points[i]));
            let l1 = Vec3::from(pts[i + 1]).distance(Vec3::from(pts[i]));
            worst = worst.max((l1 / l0 - 1.0).abs());
        }
    }
    worst
}

fn make_plane_mesh(z: f32, half: f32, tilt_rad: f32, double_sided: bool) -> MeshCollider {
    let (s, c) = tilt_rad.sin_cos();
    let rot = |x: f32, y: f32| [x * c, y, z - x * s];
    let verts = vec![
        rot(-half, -half),
        rot(half, -half),
        rot(half, half),
        rot(-half, half),
    ];
    let tris = vec![[0, 1, 2], [0, 2, 3]];
    MeshCollider::new(verts, tris, double_sided).unwrap()
}

fn make_uv_sphere_mesh(center: Vec3, radius: f32, rings: u32, sectors: u32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for r in 0..=rings {
        let phi = std::f32::consts::PI * r as f32 / rings as f32;
        let (sp, cp) = phi.sin_cos();
        for s in 0..=sectors {
            let theta = TAU * s as f32 / sectors as f32;
            let (st, ct) = theta.sin_cos();
            let p = center + Vec3::new(sp * ct, sp * st, cp) * radius;
            verts.push(p.to_array());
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
    (verts, tris)
}

fn straight_strand(root: Vec3, dir: Vec3, length: f32, segs: usize) -> Vec<[f32; 3]> {
    let d = dir.normalize();
    (0..=segs)
        .map(|i| (root + d * (length * i as f32 / segs as f32)).to_array())
        .collect()
}

fn helix_strand(root: Vec3, radius: f32, pitch: f32, turns: f32, segs: usize) -> Vec<[f32; 3]> {
    (0..=segs)
        .map(|i| {
            let u = i as f32 / segs as f32;
            let a = u * turns * TAU;
            [
                root.x + (a.cos() - 1.0) * radius,
                root.y + a.sin() * radius,
                root.z - u * pitch * turns,
            ]
        })
        .collect()
}

#[test]
fn variable_length_csr_inextensibility_and_uncapped_colliders() {
    // Mix 4-seg fur, 8-seg guard, 17-seg (non-power-of-two!), 32-seg and 64-seg hair.
    let strands = vec![
        straight_strand(Vec3::new(-0.1, 0.0, 0.2), Vec3::X, 0.02, 4),
        straight_strand(Vec3::new(-0.05, 0.0, 0.2), Vec3::X, 0.05, 8),
        straight_strand(Vec3::new(0.0, 0.0, 0.2), Vec3::X, 0.12, 17),
        straight_strand(Vec3::new(0.05, 0.0, 0.2), Vec3::X, 0.25, 32),
        straight_strand(Vec3::new(0.1, 0.0, 0.2), Vec3::X, 0.40, 64),
    ];
    let groom = Groom::from_strands(&strands, 50e-6, 10e-6).unwrap();

    // 24 spheres + 12 capsules (far beyond old MAX_COLLIDERS = 8) + floor mesh.
    let mut colliders = Colliders::default();
    for i in 0..24 {
        colliders.spheres.push(SphereCollider::stationary(
            [-0.2 + i as f32 * 0.03, 0.0, 0.02],
            0.025,
        ));
    }
    for i in 0..12 {
        let x = -0.15 + i as f32 * 0.05;
        colliders.capsules.push(CapsuleCollider::stationary(
            [x, -0.1, -0.02],
            [x, 0.1, -0.02],
            0.02,
        ));
    }
    colliders.mesh = Some(make_plane_mesh(-0.08, 1.0, 0.0, false));

    let settings = GroomSettings {
        substeps: 8,
        iterations: 6,
        bend_compliance: 5e-3,
        root_stiffness: 0.2,
        ..Default::default()
    };
    let mut cpu = CpuGroomSolver::new(&groom, settings, RigidFrame::default(), None).unwrap();
    let input = StepInput::new(&colliders);
    let mut last = cpu.step(&input).unwrap();
    for _ in 0..11 {
        last = cpu.step(&input).unwrap();
    }
    let strain = max_strain(&groom, &last.points);
    assert!(strain < 1e-4, "CPU strain {strain}");
    assert!(
        last.diagnostics.max_penetration < 5e-4,
        "CPU pen {} m",
        last.diagnostics.max_penetration
    );
    // All points stay above floor.
    for p in &last.points {
        assert!(p[2] >= -0.08 - 1e-4, "below floor: {p:?}");
    }
}

#[test]
fn deforming_skin_mesh_root_tracking_and_growth_direction() {
    let verts0 = vec![
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.2, 0.2, 0.0],
        [0.0, 0.2, 0.0],
    ];
    let tris = vec![[0, 1, 2], [0, 2, 3]];
    let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut skin = SkinMesh::new(verts0.clone(), tris)
        .unwrap()
        .with_uvs(uvs)
        .unwrap();

    // Two fur strands growing straight along +Z (skin normal) from triangle interiors.
    let strands = vec![
        straight_strand(Vec3::new(0.12, 0.05, 0.0), Vec3::Z, 0.04, 6),
        straight_strand(Vec3::new(0.05, 0.12, 0.0), Vec3::new(0.3, 0.0, 1.0), 0.04, 6),
    ];
    let mut groom = Groom::from_strands(&strands, 45e-6, 8e-6).unwrap();
    groom.bind_to_mesh(&skin).unwrap();

    let settings = GroomSettings {
        gravity: [0.0; 3],
        air_density: 0.0,
        bend_compliance: 1e-6,
        twist_compliance: 1e-6,
        root_stiffness: 1.0,
        stiffness_taper: 1.0,
        damping: 8.0,
        angular_damping: 8.0,
        substeps: 8,
        iterations: 10,
        ..Default::default()
    };
    let mut solver = CpuGroomSolver::new(&groom, settings, RigidFrame::default(), Some(&skin)).unwrap();
    let colliders = Colliders::default();

    // Rotate the skin patch 90 deg around Y (so +Z normal becomes +X!) and translate by (0.5, -0.2, 0.3).
    let rot = Quat::from_rotation_y(FRAC_PI_2);
    let shift = Vec3::new(0.5, -0.2, 0.3);
    let verts1: Vec<[f32; 3]> = verts0
        .iter()
        .map(|&v| (rot * Vec3::from(v) + shift).to_array())
        .collect();
    skin.advance_positions(&verts1).unwrap();

    let mut frame = None;
    for _ in 0..30 {
        let input = StepInput {
            skin: Some(&skin),
            ..StepInput::new(&colliders)
        };
        frame = Some(solver.step(&input).unwrap());
    }
    let frame = frame.unwrap();

    // Verify exact barycentric root tracking for both strands.
    for s in 0..2 {
        let RootBinding::Surface(sb) = groom.bindings[s] else {
            panic!("expected surface binding");
        };
        let (expected_root, expected_q) = sb.eval_in(&skin, &skin.positions);
        let start = groom.offsets[s] as usize;
        let actual_root = Vec3::from(frame.points[start]);
        assert!(
            actual_root.distance(expected_root) < 1e-5,
            "strand {s} root drift: {actual_root:?} vs {expected_root:?}"
        );
        // Verify first-segment growth direction tracks the rotated skin tangent frame!
        let dir = (Vec3::from(frame.points[start + 1]) - actual_root).normalize();
        let expected_dir = (expected_q * Vec3::Z).normalize();
        assert!(
            dir.dot(expected_dir) > 0.99,
            "strand {s} growth dir {dir:?} vs expected {expected_dir:?}"
        );
    }
    // Strand 0 was along +Z, so after +90° Y rotation its tip must point strongly along +X.
    let tip0 = Vec3::from(frame.points[6]) - Vec3::from(frame.points[0]);
    assert!(tip0.normalize().dot(Vec3::X) > 0.95, "tip0={tip0:?}");
}

#[test]
fn shoulder_mesh_and_deforming_limb_zero_penetration() {
    let center0 = Vec3::new(0.08, 0.0, -0.14);
    let radius = 0.09;
    let (v0, tris) = make_uv_sphere_mesh(center0, radius, 16, 24);
    let mut mesh = MeshCollider::new(v0.clone(), tris, false).unwrap();

    let mut strands = Vec::new();
    for i in -3..=3 {
        let y = i as f32 * 0.015;
        strands.push(straight_strand(Vec3::new(0.0, y, 0.0), Vec3::X, 0.22, 18));
    }
    let groom = Groom::from_strands(&strands, 40e-6, 10e-6).unwrap();
    let settings = GroomSettings {
        substeps: 8,
        iterations: 8,
        bend_compliance: 5e-3,
        root_stiffness: 0.1,
        margin: 0.0015,
        ..Default::default()
    };
    let mut solver = CpuGroomSolver::new(&groom, settings, RigidFrame::default(), None).unwrap();

    // Move the spherical shoulder/limb upward slightly across 15 frames.
    for f in 0..15 {
        let dz = (f as f32) * 0.002;
        let c = center0 + Vec3::new(0.0, 0.0, dz);
        let vn: Vec<[f32; 3]> = v0
            .iter()
            .map(|&p| [p[0], p[1], p[2] + dz])
            .collect();
        mesh.advance_positions(&vn).unwrap();
        let colliders = Colliders {
            mesh: Some(mesh.clone()),
            ..Default::default()
        };
        let frame = solver.step(&StepInput::new(&colliders)).unwrap();
        assert!(
            frame.diagnostics.max_penetration < 5e-4,
            "frame {f} pen {} m",
            frame.diagnostics.max_penetration
        );
        assert!(max_strain(&groom, &frame.points) < 1e-3);
        // Check against inscribed sphere of the tessellated mesh.
        for p in &frame.points {
            let d = Vec3::from(*p).distance(c);
            assert!(d >= radius * 0.96, "frame {f} inside shoulder: d={d}");
        }
    }
}

#[test]
fn coulomb_friction_on_inclined_shoulder() {
    // 20-degree slope (tan 20° ≈ 0.364): mu_s=0.9 should grip much more than mu_s=0.0.
    let tilt = 20f32.to_radians();
    let mesh = make_plane_mesh(-0.02, 0.5, tilt, false);
    let colliders = Colliders {
        mesh: Some(mesh),
        ..Default::default()
    };
    // Strand runs horizontally along +Y just above the sloped plane, so gravity pulls it down-slope (+X).
    let strand = straight_strand(Vec3::new(0.0, 0.0, -0.015), Vec3::Y, 0.16, 12);
    let groom = Groom::from_strands(&[strand], 40e-6, 40e-6).unwrap();

    let run = |mu_s: f32, mu_k: f32| -> f32 {
        let settings = GroomSettings {
            substeps: 10,
            iterations: 8,
            bend_compliance: 0.05,
            root_stiffness: 0.0,
            air_density: 0.0,
            damping: 0.5,
            static_friction: mu_s,
            kinetic_friction: mu_k,
            margin: 0.001,
            ..Default::default()
        };
        let mut s = CpuGroomSolver::new(&groom, settings, RigidFrame::default(), None).unwrap();
        let mut tip_x = 0.0;
        for _ in 0..20 {
            let f = s.step(&StepInput::new(&colliders)).unwrap();
            tip_x = f.points.last().unwrap()[0];
        }
        tip_x
    };

    let slick = run(0.0, 0.0);
    let grippy = run(0.9, 0.7);
    assert!(
        slick > 0.03 && grippy < slick * 0.35,
        "expected friction to resist sliding: slick={slick:.4} m, grippy={grippy:.4} m"
    );
}

#[test]
fn cosserat_curl_memory_springs_back() {
    let rest = helix_strand(Vec3::ZERO, 0.015, 0.04, 1.5, 24);
    let groom = Groom::from_strands(std::slice::from_ref(&rest), 45e-6, 20e-6).unwrap();
    let total_len: f32 = rest
        .windows(2)
        .map(|w| Vec3::from(w[1]).distance(Vec3::from(w[0])))
        .sum();
    let rest_tip_z = rest.last().unwrap()[2];

    let settings = GroomSettings {
        gravity: [0.0; 3],
        air_density: 0.0,
        bend_compliance: 1e-6,
        twist_compliance: 1e-6,
        root_stiffness: 1.0,
        stiffness_taper: 0.8,
        damping: 6.0,
        angular_damping: 6.0,
        substeps: 8,
        iterations: 12,
        ..Default::default()
    };
    let mut solver = CpuGroomSolver::new(&groom, settings, RigidFrame::default(), None).unwrap();
    // Pull the curl completely straight downward.
    let pulled = straight_strand(Vec3::ZERO, Vec3::NEG_Z, total_len, 24);
    solver.set_positions(&pulled).unwrap();
    let pulled_tip_z = pulled.last().unwrap()[2];

    let colliders = Colliders::default();
    let mut last = None;
    for _ in 0..40 {
        last = Some(solver.step(&StepInput::new(&colliders)).unwrap());
    }
    let last = last.unwrap();
    let recovered_tip_z = last.points.last().unwrap()[2];
    let recovery = (recovered_tip_z - pulled_tip_z) / (rest_tip_z - pulled_tip_z);
    assert!(
        recovery > 0.5,
        "curl did not spring back: pulled={pulled_tip_z:.4}, recovered={recovered_tip_z:.4}, rest={rest_tip_z:.4} (recovery={recovery:.2})"
    );
    assert!(max_strain(&groom, &last.points) < 1e-4);
}

#[test]
fn strand_strand_volume_preservation_and_clumping() {
    // Tight bundle of 16 parallel vertical strands.
    let mut strands = Vec::new();
    for iy in 0..4 {
        for ix in 0..4 {
            let x = (ix as f32 - 1.5) * 0.002;
            let y = (iy as f32 - 1.5) * 0.002;
            strands.push(straight_strand(Vec3::new(x, y, 0.0), Vec3::NEG_Z, 0.16, 12));
        }
    }
    let mut groom = Groom::from_strands(&strands, 40e-6, 20e-6).unwrap();
    groom.clump_ids = vec![0; groom.strand_count()];
    let colliders = Colliders::default();

    let tip_spread = |interaction: InteractionParams| -> f32 {
        let settings = GroomSettings {
            substeps: 6,
            iterations: 6,
            bend_compliance: 0.02,
            root_stiffness: 0.05,
            air_density: 0.0,
            damping: 3.0,
            interaction,
            ..Default::default()
        };
        let mut s = CpuGroomSolver::new(&groom, settings, RigidFrame::default(), None).unwrap();
        let mut pts = Vec::new();
        for _ in 0..16 {
            pts = s.step(&StepInput::new(&colliders)).unwrap().points;
        }
        let tips: Vec<Vec3> = (0..groom.strand_count())
            .map(|i| Vec3::from(pts[groom.offsets[i + 1] as usize - 1]))
            .collect();
        let mean = tips.iter().copied().sum::<Vec3>() / tips.len() as f32;
        (tips.iter().map(|t| t.distance_squared(mean)).sum::<f32>() / tips.len() as f32).sqrt()
    };

    let base = tip_spread(InteractionParams::default());
    let fluffy = tip_spread(InteractionParams {
        cell_size: 0.02,
        repulsion: 8.0,
        target_density: 1.0,
        friction: 2.0,
        ..Default::default()
    });
    let clumped = tip_spread(InteractionParams {
        cell_size: 0.02,
        friction: 12.0,
        clump: 400.0,
        cohesion: 80.0,
        ..Default::default()
    });
    assert!(
        fluffy > base * 2.0,
        "volume repulsion should expand bundle: base={base:.5}, fluffy={fluffy:.5}"
    );
    assert!(
        clumped < base * 0.6,
        "clumping/cohesion should tighten bundle: base={base:.5}, clumped={clumped:.5}"
    );
}

#[test]
fn curl_noise_is_divergence_free_and_drag_is_anisotropic() {
    let eps = 1e-3f32;
    for p in [
        Vec3::new(0.3, -0.7, 1.2),
        Vec3::new(-2.1, 0.4, 0.9),
        Vec3::new(1.5, 2.3, -0.5),
    ] {
        let dx = (curl_noise_3d(p + Vec3::X * eps, 1.7).x
            - curl_noise_3d(p - Vec3::X * eps, 1.7).x)
            / (2.0 * eps);
        let dy = (curl_noise_3d(p + Vec3::Y * eps, 1.7).y
            - curl_noise_3d(p - Vec3::Y * eps, 1.7).y)
            / (2.0 * eps);
        let dz = (curl_noise_3d(p + Vec3::Z * eps, 1.7).z
            - curl_noise_3d(p - Vec3::Z * eps, 1.7).z)
            / (2.0 * eps);
        assert!((dx + dy + dz).abs() < 1e-3, "div = {}", dx + dy + dz);
    }

    // Wind along +X deflects a vertical strand (normal) strongly while a +X strand (axial) barely moves.
    let g_vert = Groom::from_strands(&[straight_strand(Vec3::ZERO, Vec3::NEG_Z, 0.2, 12)], 40e-6, 40e-6).unwrap();
    let g_horz = Groom::from_strands(&[straight_strand(Vec3::ZERO, Vec3::X, 0.2, 12)], 40e-6, 40e-6).unwrap();
    let settings = GroomSettings {
        gravity: [0.0; 3],
        wind: [8.0, 0.0, 0.0],
        normal_drag: 1.5,
        tangent_drag: 0.05,
        root_stiffness: 0.0,
        bend_compliance: 0.01,
        ..Default::default()
    };
    let c = Colliders::default();
    let fv = CpuGroomSolver::new(&g_vert, settings, RigidFrame::default(), None)
        .unwrap()
        .step(&StepInput::new(&c))
        .unwrap();
    let fh = CpuGroomSolver::new(&g_horz, settings, RigidFrame::default(), None)
        .unwrap()
        .step(&StepInput::new(&c))
        .unwrap();
    let dv = Vec3::from(*fv.points.last().unwrap()).distance(Vec3::new(0.0, 0.0, -0.2));
    let dh = Vec3::from(*fh.points.last().unwrap()).distance(Vec3::new(0.2, 0.0, 0.0));
    assert!(dv > 0.05 && dh < 1e-4, "dv={dv}, dh={dh}");
}

#[test]
fn one_shot_settle_cpu_converges_monotonically_and_deterministically() {
    let strands = vec![
        straight_strand(Vec3::new(0.0, 0.0, 0.0), Vec3::X, 0.16, 12),
        straight_strand(Vec3::new(0.0, 0.04, 0.0), Vec3::X, 0.16, 12),
    ];
    let groom = Groom::from_strands(&strands, 40e-6, 15e-6).unwrap();
    let colliders = Colliders {
        mesh: Some(make_plane_mesh(-0.06, 0.5, 0.0, false)),
        ..Default::default()
    };
    let settings = GroomSettings {
        bend_compliance: 0.05,
        root_stiffness: 0.0,
        air_density: 0.0,
        margin: 0.001,
        ..Default::default()
    };
    let params = SettleParams {
        max_steps: 200,
        substeps: 4,
        iterations: 8,
        dt: 1.0 / 30.0,
        damping: 12.0,
        tolerance: 2e-4,
        velocity_reset: true,
    };
    let input = StepInput::new(&colliders);
    let r1 = settle_cpu(&groom, settings, &input, params).unwrap();
    let r2 = settle_cpu(&groom, settings, &input, params).unwrap();

    assert_eq!(r1.points, r2.points, "settle must be deterministic");
    assert!(r1.converged, "did not converge: steps={} disp={}", r1.steps, r1.max_disp);
    assert!(r1.peak_strain < 1e-3, "strain={}", r1.peak_strain);
    assert!(r1.max_penetration < 5e-4, "pen={}", r1.max_penetration);
    // Monotone potential energy decay (allow tiny 1e-12 floating-point contact rounding).
    let e0 = r1.energy_history[0];
    let e_end = *r1.energy_history.last().unwrap();
    assert!(e_end < e0, "energy did not decrease: {e0} -> {e_end}");
    for w in r1.energy_history.windows(2) {
        assert!(w[1] <= w[0] + 1e-11, "energy increased: {} -> {}", w[0], w[1]);
    }
}

#[test]
fn multilayer_fur_interpolation_parting_and_determinism() {
    // Two-quad scalp split down x = 0: left (part 0) combs -X, right (part 1) combs +X.
    let verts = vec![
        [-0.1, -0.1, 0.0],
        [0.0, -0.1, 0.0],
        [0.1, -0.1, 0.0],
        [-0.1, 0.1, 0.0],
        [0.0, 0.1, 0.0],
        [0.1, 0.1, 0.0],
    ];
    let uvs = vec![
        [0.0, 0.0],
        [0.5, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 1.0],
        [1.0, 1.0],
    ];
    let tris = vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];
    let skin = SkinMesh::new(verts, tris).unwrap().with_uvs(uvs).unwrap();

    let strands = vec![
        straight_strand(Vec3::new(-0.05, -0.05, 0.0), Vec3::new(-1.0, 0.0, 0.2), 0.08, 6),
        straight_strand(Vec3::new(-0.05, 0.05, 0.0), Vec3::new(-1.0, 0.0, 0.2), 0.08, 6),
        straight_strand(Vec3::new(0.05, -0.05, 0.0), Vec3::new(1.0, 0.0, 0.2), 0.08, 6),
        straight_strand(Vec3::new(0.05, 0.05, 0.0), Vec3::new(1.0, 0.0, 0.2), 0.08, 6),
    ];
    let mut groom = Groom::from_strands(&strands, 50e-6, 10e-6).unwrap();
    groom.part_ids = vec![0, 0, 1, 1];

    let maps = SurfaceMaps {
        part_ids: vec![0, 0, 1, 1],
        ..Default::default()
    };
    let layers = [
        FurLayer::undercoat(400),
        FurLayer::guard(200),
        FurLayer::whisker(),
    ];

    let a = interpolate_children_cpu(&groom, &groom.points, &skin, &maps, &layers).unwrap();
    let b = interpolate_children_cpu(&groom, &groom.points, &skin, &maps, &layers).unwrap();
    assert_eq!(a.strand_count(), 604);
    assert_eq!(a.points, b.points);
    assert_eq!(a.radii, b.radii);
    assert_eq!(a.surface_uv, b.surface_uv);

    // Zero bridging across the x = 0 parting line + valid tapered radii + valid UVs.
    for s in 0..a.strand_count() {
        let start = a.offsets[s] as usize;
        let end = a.offsets[s + 1] as usize;
        let root = a.points[start];
        let tip = a.points[end - 1];
        if a.part_ids[s] == 0 {
            assert!(tip[0] < root[0] - 0.01, "left strand bridged right: {root:?} -> {tip:?}");
        } else {
            assert!(tip[0] > root[0] + 0.01, "right strand bridged left: {root:?} -> {tip:?}");
        }
        assert!(a.radii[start] > a.radii[end - 1]);
        for i in start..end {
            assert!(a.radii[i].is_finite() && a.radii[i] > 0.0);
            assert!(a.points[i].iter().all(|v| v.is_finite()));
        }
        let uv = a.surface_uv[s];
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
    }
    // Whiskers (last 4 strands) must match the 4 guides verbatim.
    for g in 0..4 {
        let s = 600 + g;
        let cs = a.offsets[s] as usize;
        let ce = a.offsets[s + 1] as usize;
        let gp = groom.strand_points(g);
        assert_eq!(ce - cs, gp.len());
        for (cp, rp) in a.points[cs..ce].iter().zip(gp) {
            assert!(Vec3::from(*cp).distance(Vec3::from(*rp)) < 1e-6);
        }
    }
}

#[test]
fn gpu_vs_cpu_parity_and_settle_and_interp() {
    let Some((device, queue)) = try_gpu() else {
        eprintln!("skipping GPU parity test: no hardware adapter");
        return;
    };

    let strands = vec![
        straight_strand(Vec3::new(-0.04, 0.0, 0.05), Vec3::X, 0.06, 5),
        straight_strand(Vec3::new(0.0, 0.01, 0.05), Vec3::X, 0.14, 12),
        helix_strand(Vec3::new(0.03, -0.02, 0.08), 0.01, 0.03, 1.0, 16),
        straight_strand(Vec3::new(0.0, -0.01, 0.05), Vec3::new(1.0, 0.2, 0.0), 0.18, 24),
    ];
    let mut groom = Groom::from_strands(&strands, 45e-6, 12e-6).unwrap();
    groom.clump_ids = vec![0, 0, 1, 0];

    let colliders = Colliders {
        spheres: vec![SphereCollider::stationary([0.08, 0.0, -0.02], 0.035)],
        capsules: vec![CapsuleCollider::stationary(
            [0.02, -0.08, -0.03],
            [0.02, 0.08, -0.03],
            0.02,
        )],
        mesh: Some(make_plane_mesh(-0.07, 0.5, 0.08, false)),
    };
    let fields = [ForceField {
        kind: ForceFieldKind::Vortex,
        position: [0.0, 0.0, 0.0],
        direction: [0.0, 0.0, 1.0],
        strength: 1.5,
        radius: 0.5,
    }];
    let settings = GroomSettings {
        substeps: 6,
        iterations: 6,
        wind: [1.5, 0.3, 0.0],
        wind_turbulence: 0.8,
        bend_compliance: 2e-3,
        twist_compliance: 2e-3,
        root_stiffness: 0.4,
        interaction: InteractionParams {
            cell_size: 0.025,
            repulsion: 2.0,
            target_density: 1.0,
            friction: 1.5,
            clump: 20.0,
            cohesion: 5.0,
            ..Default::default()
        },
        ..Default::default()
    };

    let mut cpu = CpuGroomSolver::new(&groom, settings, RigidFrame::default(), None).unwrap();
    let mut gpu =
        GroomSolver::new(&device, &queue, &groom, settings, RigidFrame::default(), None).unwrap();

    let input = StepInput {
        force_fields: &fields,
        ..StepInput::new(&colliders)
    };
    let mut max_diff = 0.0f32;
    for f in 0..8 {
        let cf = cpu.step(&input).unwrap();
        let gf = gpu.step(&input).unwrap();
        assert!(gf.diagnostics.peak_strain < 1e-4, "gpu strain {}", gf.diagnostics.peak_strain);
        assert!(gf.diagnostics.max_penetration < 5e-4, "gpu pen {}", gf.diagnostics.max_penetration);
        for (a, b) in cf.points.iter().zip(&gf.points) {
            max_diff = max_diff.max(Vec3::from(*a).distance(Vec3::from(*b)));
        }
        assert!(max_diff < 5e-4, "frame {f} CPU/GPU max_diff = {max_diff} m");
    }
    eprintln!("CPU-vs-GPU 8-frame parity max_diff = {:.6} mm", max_diff * 1000.0);

    // GPU one-shot settle.
    let settle_cfg = GroomSettings {
        bend_compliance: 0.02,
        root_stiffness: 0.1,
        air_density: 0.0,
        ..Default::default()
    };
    let sp = SettleParams {
        max_steps: 200,
        dt: 1.0 / 30.0,
        tolerance: 3e-4,
        ..Default::default()
    };
    let sr1 = settle_gpu(&device, &queue, &groom, settle_cfg, &StepInput::new(&colliders), sp).unwrap();
    let sr2 = settle_gpu(&device, &queue, &groom, settle_cfg, &StepInput::new(&colliders), sp).unwrap();
    assert_eq!(sr1.points, sr2.points, "GPU settle must be deterministic");
    assert!(sr1.converged, "GPU settle did not converge: disp={}", sr1.max_disp);
    assert!(sr1.peak_strain < 1e-4);
    assert!(sr1.max_penetration < 5e-4);
    eprintln!(
        "GPU settle: {} steps, {:.2} ms, strain={:.2e}, pen={:.2e} m",
        sr1.steps, sr1.elapsed_ms, sr1.peak_strain, sr1.max_penetration
    );

    // GPU vs CPU child interpolation parity.
    let skin = SkinMesh::new(
        vec![
            [-0.1, -0.1, 0.05],
            [0.1, -0.1, 0.05],
            [0.1, 0.1, 0.05],
            [-0.1, 0.1, 0.05],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let mut curly = FurLayer::hair(200);
    curly.curl_amplitude = 0.004;
    curly.curl_frequency = 3.0;
    let layers = [FurLayer::undercoat(300), FurLayer::guard(200), curly];
    let maps = SurfaceMaps::default();
    let cc = interpolate_children_cpu(&groom, &sr1.points, &skin, &maps, &layers).unwrap();
    let cg =
        interpolate_children_gpu(&device, &queue, &groom, &sr1.points, &skin, &maps, &layers)
            .unwrap();
    let mut interp_diff = 0.0f32;
    for (a, b) in cc.points.iter().zip(&cg.points) {
        interp_diff = interp_diff.max(Vec3::from(*a).distance(Vec3::from(*b)));
    }
    assert!(interp_diff < 1e-4, "interp CPU/GPU diff = {interp_diff}");
    eprintln!("Interp CPU-vs-GPU parity max_diff = {:.6} mm", interp_diff * 1000.0);
}

#[test]
#[ignore = "GPU scale benchmark; run with --release -- --ignored --nocapture"]
fn gpu_scale_benchmark_32k_guides_and_100k_fur() {
    let (device, queue) = try_gpu().expect("hardware GPU required for benchmark");

    // 1. 8,192 and 32,768 8-segment fur guide rods on a 1m x 1m skin patch + floor mesh collider.
    let skin = SkinMesh::new(
        vec![
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap()
    .with_uvs(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    .unwrap();
    let colliders = Colliders {
        mesh: Some(make_plane_mesh(-0.002, 0.8, 0.0, false)),
        ..Default::default()
    };

    for &(side, label) in &[(91usize, "8k (8,281)"), (182usize, "32k (33,124)")] {
        let mut strands = Vec::with_capacity(side * side);
        for iy in 0..side {
            for ix in 0..side {
                let x = -0.45 + 0.9 * ix as f32 / (side - 1) as f32;
                let y = -0.45 + 0.9 * iy as f32 / (side - 1) as f32;
                strands.push(straight_strand(
                    Vec3::new(x, y, 0.0),
                    Vec3::new(0.4, 0.0, 1.0),
                    0.05,
                    6,
                ));
            }
        }
        let mut groom = Groom::from_strands(&strands, 50e-6, 8e-6).unwrap();
        let t_bind = Instant::now();
        groom.bind_to_mesh(&skin).unwrap();
        let bind_ms = t_bind.elapsed().as_secs_f64() * 1000.0;

        let settings = GroomSettings {
            substeps: 4,
            iterations: 4,
            wind: [2.0, 0.5, 0.0],
            wind_turbulence: 1.0,
            root_stiffness: 0.6,
            bend_compliance: 5e-4,
            interaction: InteractionParams {
                cell_size: 0.03,
                repulsion: 1.5,
                target_density: 2.0,
                friction: 1.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut solver =
            GroomSolver::new(&device, &queue, &groom, settings, RigidFrame::default(), Some(&skin))
                .unwrap();
        let input = StepInput {
            skin: Some(&skin),
            ..StepInput::new(&colliders)
        };
        // Warmup
        let _ = solver.step(&input).unwrap();
        let t0 = Instant::now();
        let mut last = None;
        for _ in 0..5 {
            last = Some(solver.step(&input).unwrap());
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        let last = last.unwrap();
        assert!(last.diagnostics.peak_strain < 1e-3);
        assert!(
            last.diagnostics.max_penetration < 5e-4,
            "{label} pen={} m",
            last.diagnostics.max_penetration
        );
        eprintln!(
            "BENCH {label} guides ({} pts): bind={bind_ms:.2} ms, step={avg_ms:.2} ms/frame (incl. readback), strain={:.2e}, pen={:.2e} m",
            groom.point_count(),
            last.diagnostics.peak_strain,
            last.diagnostics.max_penetration
        );

        if side == 91 {
            // 100,000 interpolated multi-layer fur strands (70k undercoat + 30k guard) from 8,281 guides!
            let layers = [FurLayer::undercoat(70_000), FurLayer::guard(30_000)];
            let ts = Instant::now();
            let binding = ChildBinding::build(
                &groom,
                &last.points,
                &skin,
                &SurfaceMaps::default(),
                &layers,
            )
            .unwrap();
            let scatter_ms = ts.elapsed().as_secs_f64() * 1000.0;
            let te = Instant::now();
            let curves = binding.eval_gpu(&device, &queue, &last.points).unwrap();
            let eval_ms = te.elapsed().as_secs_f64() * 1000.0;
            let resident = ba_hair_gpu::GpuChildEvaluator::new(&device, &queue, &binding).unwrap();
            let _ = resident.eval(&last.points).unwrap();
            let tr = Instant::now();
            for _ in 0..5 {
                let _ = resident.eval(&last.points).unwrap();
            }
            let res_ms = tr.elapsed().as_secs_f64() * 1000.0 / 5.0;
            assert_eq!(curves.strand_count(), 100_000);
            eprintln!(
                "BENCH 100k fur children ({} pts): scatter+bind={scatter_ms:.2} ms, oneshot_gpu={eval_ms:.2} ms, resident_gpu+readback={res_ms:.2} ms/frame",
                curves.point_count()
            );
        }
    }

    // 2. Full human head: 1,024 x 32-seg 40 cm strands settling & stepping over a 720-tri curved shoulder mesh!
    let (sv, st) = make_uv_sphere_mesh(Vec3::new(0.0, 0.0, -0.22), 0.14, 16, 24);
    let shoulder_col = Colliders {
        mesh: Some(MeshCollider::new(sv, st, false).unwrap()),
        ..Default::default()
    };
    let mut head_strands = Vec::with_capacity(1024);
    for i in 0..1024 {
        let a = TAU * i as f32 / 1024.0;
        let r = 0.06 + 0.02 * ((i * 7) % 5) as f32 / 4.0;
        let dir = Vec3::new(a.cos(), a.sin(), -0.15).normalize();
        head_strands.push(straight_strand(
            Vec3::new(a.cos() * r, a.sin() * r, 0.02),
            dir,
            0.40,
            32,
        ));
    }
    let head_groom = Groom::from_strands(&head_strands, 35e-6, 10e-6).unwrap();
    let head_cfg = GroomSettings {
        substeps: 4,
        iterations: 6,
        bend_compliance: 0.02,
        twist_compliance: 0.02,
        root_stiffness: 0.05,
        margin: 0.001,
        ..Default::default()
    };
    let mut head_solver =
        GroomSolver::new(&device, &queue, &head_groom, head_cfg, RigidFrame::default(), None)
            .unwrap();
    let h_in = StepInput::new(&shoulder_col);
    let sr = head_solver
        .settle(
            &h_in,
            SettleParams {
                max_steps: 250,
                substeps: 4,
                iterations: 6,
                dt: 1.0 / 30.0,
                damping: 10.0,
                tolerance: 1.5e-4,
                velocity_reset: false,
            },
        )
        .unwrap();
    let t_step = Instant::now();
    for _ in 0..5 {
        let _ = head_solver.step(&h_in).unwrap();
    }
    let head_step_ms = t_step.elapsed().as_secs_f64() * 1000.0 / 5.0;
    eprintln!(
        "BENCH full-head 1,024 x 32-seg 40cm ({} pts) over 720-tri shoulder: settle={:.2} ms (steps={}, converged={}, strain={:.2e}, pen={:.2e} m), step={head_step_ms:.2} ms/frame",
        head_groom.point_count(),
        sr.elapsed_ms,
        sr.steps,
        sr.converged,
        sr.peak_strain,
        sr.max_penetration,
    );
    assert!(sr.peak_strain < 1e-3);
    assert!(sr.max_penetration < 5e-4);
}
#[test]
fn settle_40cm_strand_over_shoulder_within_1mm_of_equilibrium() {
    // 1. Free-hanging 40 cm (32-seg) strand starting completely horizontal -> exact equilibrium is (0, 0, -0.40).
    let free_groom =
        Groom::from_strands(&[straight_strand(Vec3::ZERO, Vec3::X, 0.40, 32)], 35e-6, 10e-6)
            .unwrap();
    let free_cfg = GroomSettings {
        bend_compliance: 1.0, // limp strand -> exact vertical gravity equilibrium
        twist_compliance: 1.0,
        root_stiffness: 0.0,
        ..Default::default()
    };
    let no_col = Colliders::default();
    let sp = SettleParams::default();
    let free_cpu = settle_cpu(&free_groom, free_cfg, &StepInput::new(&no_col), sp).unwrap();
    let free_tip = Vec3::from(*free_cpu.points.last().unwrap());
    let free_err = free_tip.distance(Vec3::new(0.0, 0.0, -0.40));
    assert!(
        free_cpu.converged && free_err < 0.001,
        "40 cm free strand stopped early! converged={} steps={} tip={free_tip:?} err={:.3} mm",
        free_cpu.converged,
        free_cpu.steps,
        free_err * 1000.0
    );

    // 2. 40 cm (32-seg) strand draping over a curved 3D shoulder mesh (720 tris).
    let (sv, st) = make_uv_sphere_mesh(Vec3::new(0.09, 0.0, -0.18), 0.10, 16, 24);
    let shoulder = Colliders {
        mesh: Some(MeshCollider::new(sv, st, false).unwrap()),
        ..Default::default()
    };
    let drape_groom = Groom::from_strands(
        &[straight_strand(Vec3::new(0.0, 0.0, 0.0), Vec3::X, 0.40, 32)],
        35e-6,
        10e-6,
    )
    .unwrap();
    let drape_cfg = GroomSettings {
        bend_compliance: 0.02,
        twist_compliance: 0.02,
        root_stiffness: 0.0,
        margin: 0.001,
        static_friction: 0.35,
        kinetic_friction: 0.22,
        ..Default::default()
    };
    let input = StepInput::new(&shoulder);
    // Long-horizon reference (1,200 steps, ultra-tight 1e-7 m tolerance).
    let ref_sp = SettleParams {
        max_steps: 1200,
        tolerance: 1e-7,
        ..sp
    };
    let ref_rep = settle_cpu(&drape_groom, drape_cfg, &input, ref_sp).unwrap();
    let cpu_rep = settle_cpu(&drape_groom, drape_cfg, &input, sp).unwrap();
    let cpu_err = cpu_rep
        .points
        .iter()
        .zip(&ref_rep.points)
        .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)))
        .fold(0.0f32, f32::max);
    eprintln!(
        "40cm shoulder CPU settle: steps={}, converged={}, max_disp={:.4} mm, err_vs_eq={:.4} mm",
        cpu_rep.steps, cpu_rep.converged, cpu_rep.max_disp * 1000.0, cpu_err * 1000.0
    );
    assert!(
        cpu_rep.converged && cpu_err < 0.001,
        "40 cm shoulder CPU settle err={:.3} mm (steps={}, converged={}, max_disp={:.4} mm)",
        cpu_err * 1000.0,
        cpu_rep.steps,
        cpu_rep.converged,
        cpu_rep.max_disp * 1000.0
    );
    assert!(cpu_rep.peak_strain < 1e-3);
    assert!(cpu_rep.max_penetration < 5e-4);

    if let Some((device, queue)) = try_gpu() {
        let mut gs =
            GroomSolver::new(&device, &queue, &drape_groom, drape_cfg, RigidFrame::default(), None)
                .unwrap();
        let gpu_rep = gs.settle(&input, sp).unwrap();
        let mut gs_ref =
            GroomSolver::new(&device, &queue, &drape_groom, drape_cfg, RigidFrame::default(), None)
                .unwrap();
        let gpu_ref = gs_ref.settle(&input, ref_sp).unwrap();
        let gpu_err = gpu_rep
            .points
            .iter()
            .zip(&gpu_ref.points)
            .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)))
            .fold(0.0f32, f32::max);
        eprintln!(
            "40cm shoulder GPU settle: steps={}, {:.2} ms, err_vs_eq={:.4} mm, strain={:.2e}, pen={:.2e} m (free_err={:.4} mm)",
            gpu_rep.steps,
            gpu_rep.elapsed_ms,
            gpu_err * 1000.0,
            gpu_rep.peak_strain,
            gpu_rep.max_penetration,
            free_err * 1000.0,
        );
        assert!(
            gpu_rep.converged && gpu_err < 0.001,
            "40 cm shoulder GPU settle err={:.3} mm (steps={}, converged={})",
            gpu_err * 1000.0,
            gpu_rep.steps,
            gpu_rep.converged
        );
        assert!(gpu_rep.peak_strain < 1e-3);
        assert!(gpu_rep.max_penetration < 5e-4);
    }
}