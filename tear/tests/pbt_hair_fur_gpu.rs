//! Property-based tests for the variable-length CSR XPBD-Cosserat hair & fur
//! engine (`ba-hair-gpu`): CPU invariants and hardware GPU parity.

use ba_hair_gpu::{
    CapsuleCollider, Colliders, CpuGroomSolver, FurLayer, Groom, GroomSettings, GroomSolver,
    InteractionParams, MeshCollider, RigidFrame, RootBinding, SettleParams, SkinMesh,
    SphereCollider, StepInput, SurfaceMaps, interpolate_children_cpu, interpolate_children_gpu,
    settle_cpu, settle_gpu,
};
use glam::{Quat, Vec3};
use std::f32::consts::TAU;
use tear_pbt::prelude::*;

fn straight(root: Vec3, dir: Vec3, len: f32, segs: usize) -> Vec<[f32; 3]> {
    let d = dir.normalize();
    (0..=segs)
        .map(|i| (root + d * (len * i as f32 / segs as f32)).to_array())
        .collect()
}

fn plane_mesh(z: f32, half: f32, tilt: f32) -> MeshCollider {
    let (s, c) = tilt.sin_cos();
    let r = |x: f32, y: f32| [x * c, y, z - x * s];
    MeshCollider::new(
        vec![r(-half, -half), r(half, -half), r(half, half), r(-half, half)],
        vec![[0, 1, 2], [0, 2, 3]],
        false,
    )
    .unwrap()
}

fn peak_strain(groom: &Groom, pts: &[[f32; 3]]) -> f32 {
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

#[test]
fn p_hair_fur_inextensible_variable_length() {
    property(r#gen::usize_range(4..=48), |_cx, segs| {
        let strands = vec![
            straight(Vec3::new(0.0, 0.0, 0.1), Vec3::X, 0.03, 4),
            straight(Vec3::new(0.0, 0.02, 0.1), Vec3::X, 0.008 * segs as f32, segs),
        ];
        let groom = Groom::from_strands(&strands, 45e-6, 10e-6).unwrap();
        let colliders = Colliders {
            spheres: (0..10)
                .map(|i| SphereCollider::stationary([i as f32 * 0.03, 0.01, -0.02], 0.018))
                .collect(),
            capsules: vec![CapsuleCollider::stationary(
                [0.05, -0.1, -0.05],
                [0.05, 0.1, -0.05],
                0.015,
            )],
            mesh: Some(plane_mesh(-0.09, 1.0, 0.0)),
        };
        let settings = GroomSettings {
            substeps: 6,
            iterations: 6,
            wind: [2.0, -0.5, 0.0],
            wind_turbulence: 0.5,
            ..Default::default()
        };
        let mut solver = CpuGroomSolver::new(&groom, settings, RigidFrame::default(), None).unwrap();
        let input = StepInput::new(&colliders);
        for _ in 0..5 {
            let f = solver.step(&input).unwrap();
            prop_assert!(peak_strain(&groom, &f.points) < 1e-3);
            prop_assert!(f.diagnostics.max_penetration < 5e-4);
        }
    })
    .runs(16)
    .property_id("P-HAIR-FUR-1")
    .title("Variable-length CSR strands stay inextensible (<0.1%) and clear of uncapped colliders")
    .seed(0x507A_0001)
    .check();
}

#[test]
fn p_hair_fur_deforming_skin_root_tracking() {
    property(
        r#gen::f64_range(-std::f64::consts::PI..=std::f64::consts::PI),
        |_cx, angle| {
            let v0 = vec![
                [0.0, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [0.2, 0.2, 0.0],
                [0.0, 0.2, 0.0],
            ];
            let mut skin = SkinMesh::new(v0.clone(), vec![[0, 1, 2], [0, 2, 3]]).unwrap();
            let mut groom =
                Groom::from_strands(&[straight(Vec3::new(0.11, 0.04, 0.0), Vec3::Z, 0.03, 5)], 40e-6, 8e-6)
                    .unwrap();
            groom.bind_to_mesh(&skin).unwrap();

            let settings = GroomSettings {
                gravity: [0.0; 3],
                air_density: 0.0,
                bend_compliance: 1e-6,
                twist_compliance: 1e-6,
                root_stiffness: 1.0,
                damping: 8.0,
                angular_damping: 8.0,
                substeps: 6,
                iterations: 8,
                ..Default::default()
            };
            let mut solver =
                CpuGroomSolver::new(&groom, settings, RigidFrame::default(), Some(&skin)).unwrap();
            let rot = Quat::from_axis_angle(Vec3::new(0.3, 0.9, 0.2).normalize(), angle as f32);
            let shift = Vec3::new(0.25, -0.15, 0.4);
            let v1: Vec<[f32; 3]> = v0
                .iter()
                .map(|&p| (rot * Vec3::from(p) + shift).to_array())
                .collect();
            skin.advance_positions(&v1).unwrap();
            let colliders = Colliders::default();
            let mut last = None;
            for _ in 0..16 {
                last = Some(
                    solver
                        .step(&StepInput {
                            skin: Some(&skin),
                            ..StepInput::new(&colliders)
                        })
                        .unwrap(),
                );
            }
            let f = last.unwrap();
            let RootBinding::Surface(sb) = groom.bindings[0] else {
                panic!("expected surface binding");
            };
            let (exp_p, exp_q) = sb.eval_in(&skin, &skin.positions);
            prop_assert!(Vec3::from(f.points[0]).distance(exp_p) < 1e-5);
            let dir = (Vec3::from(f.points[1]) - Vec3::from(f.points[0])).normalize();
            prop_assert!(dir.dot(exp_q * Vec3::Z) > 0.98);
        },
    )
    .runs(16)
    .property_id("P-HAIR-FUR-2")
    .title("Deforming-mesh surface bindings track exact barycentric root and tangent growth frame")
    .seed(0x507A_0002)
    .check();
}

#[test]
fn p_hair_fur_coulomb_friction_slope() {
    property(r#gen::f64_range(12.0..=28.0), |_cx, deg| {
        let tilt = (deg as f32).to_radians();
        let colliders = Colliders {
            mesh: Some(plane_mesh(-0.02, 0.5, tilt)),
            ..Default::default()
        };
        let groom = Groom::from_strands(
            &[straight(Vec3::new(0.0, 0.0, -0.015), Vec3::Y, 0.14, 10)],
            40e-6,
            40e-6,
        )
        .unwrap();
        let slide = |mu: f32| -> f32 {
            let cfg = GroomSettings {
                substeps: 8,
                iterations: 6,
                bend_compliance: 0.05,
                root_stiffness: 0.0,
                air_density: 0.0,
                damping: 0.5,
                static_friction: mu,
                kinetic_friction: mu * 0.8,
                ..Default::default()
            };
            let mut s = CpuGroomSolver::new(&groom, cfg, RigidFrame::default(), None).unwrap();
            let mut x = 0.0;
            for _ in 0..28 {
                let f = s.step(&StepInput::new(&colliders)).unwrap();
                x = f.points.last().unwrap()[0];
            }
            x
        };
        let slick = slide(0.0);
        let grippy = slide(1.0);
        prop_assert!(
            slick > 0.01 && grippy < slick * 0.5,
            "deg={deg} slick={slick} grippy={grippy}"
        );
    })
    .runs(10)
    .property_id("P-HAIR-FUR-3")
    .title("Coulomb friction resists down-slope sliding on inclined triangle-mesh shoulders")
    .seed(0x507A_0003)
    .check();
}

#[test]
fn p_hair_fur_settle_converges_and_is_deterministic() {
    property(r#gen::f64_range(0.03..=0.09), |_cx, drop_h| {
        let groom = Groom::from_strands(&[straight(Vec3::ZERO, Vec3::X, 0.14, 10)], 40e-6, 15e-6)
            .unwrap();
        let colliders = Colliders {
            mesh: Some(plane_mesh(-(drop_h as f32), 0.5, 0.0)),
            ..Default::default()
        };
        let cfg = GroomSettings {
            bend_compliance: 0.05,
            root_stiffness: 0.0,
            air_density: 0.0,
            ..Default::default()
        };
        let sp = SettleParams {
            max_steps: 220,
            dt: 1.0 / 30.0,
            damping: 12.0,
            tolerance: 2e-4,
            velocity_reset: true,
            ..Default::default()
        };
        let input = StepInput::new(&colliders);
        let a = settle_cpu(&groom, cfg, &input, sp).unwrap();
        let b = settle_cpu(&groom, cfg, &input, sp).unwrap();
        prop_assert_eq!(a.points, b.points);
        prop_assert!(a.converged);
        prop_assert!(a.peak_strain < 1e-3);
        prop_assert!(a.max_penetration < 5e-4);
        prop_assert!(*a.energy_history.last().unwrap() < a.energy_history[0]);
        for w in a.energy_history.windows(2) {
            prop_assert!(w[1] <= w[0] + 1e-11);
        }
    })
    .runs(10)
    .property_id("P-HAIR-FUR-4")
    .title("One-shot settle converges deterministically with monotone energy decay and zero stretch")
    .seed(0x507A_0004)
    .check();
}

#[test]
fn p_hair_fur_curl_memory_and_volume() {
    property(r#gen::f64_range(0.01..=0.02), |_cx, radius| {
        let r = radius as f32;
        let segs = 20usize;
        let rest: Vec<[f32; 3]> = (0..=segs)
            .map(|i| {
                let u = i as f32 / segs as f32;
                let a = u * 1.25 * TAU;
                [(a.cos() - 1.0) * r, a.sin() * r, -u * 0.05]
            })
            .collect();
        let len: f32 = rest
            .windows(2)
            .map(|w| Vec3::from(w[1]).distance(Vec3::from(w[0])))
            .sum();
        let groom = Groom::from_strands(std::slice::from_ref(&rest), 45e-6, 20e-6).unwrap();
        let cfg = GroomSettings {
            gravity: [0.0; 3],
            air_density: 0.0,
            bend_compliance: 1e-6,
            twist_compliance: 1e-6,
            root_stiffness: 1.0,
            stiffness_taper: 0.9,
            damping: 6.0,
            angular_damping: 6.0,
            substeps: 6,
            iterations: 10,
            ..Default::default()
        };
        let mut s = CpuGroomSolver::new(&groom, cfg, RigidFrame::default(), None).unwrap();
        let pulled = straight(Vec3::ZERO, Vec3::NEG_Z, len, segs);
        s.set_positions(&pulled).unwrap();
        let c = Colliders::default();
        let mut z = pulled.last().unwrap()[2];
        for _ in 0..30 {
            z = s.step(&StepInput::new(&c)).unwrap().points.last().unwrap()[2];
        }
        let recovery = (z - pulled.last().unwrap()[2]) / (rest.last().unwrap()[2] - pulled.last().unwrap()[2]);
        prop_assert!(recovery > 0.45);
    })
    .runs(8)
    .property_id("P-HAIR-FUR-5")
    .title("Cosserat Darboux bend/twist memory recovers pulled-straight helical curls")
    .seed(0x507A_0005)
    .check();
}

#[test]
fn p_hair_fur_multilayer_children_parting_and_determinism() {
    property(r#gen::usize_range(20..=200), |_cx, count| {
        let skin = SkinMesh::new(
            vec![
                [-0.1, -0.1, 0.0],
                [0.0, -0.1, 0.0],
                [0.1, -0.1, 0.0],
                [-0.1, 0.1, 0.0],
                [0.0, 0.1, 0.0],
                [0.1, 0.1, 0.0],
            ],
            vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]],
        )
        .unwrap();
        let mut groom = Groom::from_strands(
            &[
                straight(Vec3::new(-0.05, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.2), 0.08, 6),
                straight(Vec3::new(0.05, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.2), 0.08, 6),
            ],
            50e-6,
            10e-6,
        )
        .unwrap();
        groom.part_ids = vec![0, 1];
        let maps = SurfaceMaps {
            part_ids: vec![0, 0, 1, 1],
            ..Default::default()
        };
        let layers = [
            FurLayer::undercoat(count as u32),
            FurLayer::guard((count / 2) as u32),
            FurLayer::whisker(),
        ];
        let a = interpolate_children_cpu(&groom, &groom.points, &skin, &maps, &layers).unwrap();
        let b = interpolate_children_cpu(&groom, &groom.points, &skin, &maps, &layers).unwrap();
        prop_assert_eq!(a.strand_count(), count + count / 2 + 2);
        prop_assert_eq!(a.points, b.points);
        prop_assert_eq!(a.radii, b.radii);
        for s in 0..a.strand_count() {
            let i0 = a.offsets[s] as usize;
            let i1 = a.offsets[s + 1] as usize - 1;
            prop_assert!(a.radii[i0] > a.radii[i1] && a.radii[i1] > 0.0);
            if a.part_ids[s] == 0 {
                prop_assert!(a.points[i1][0] < a.points[i0][0]);
            } else {
                prop_assert!(a.points[i1][0] > a.points[i0][0]);
            }
        }
    })
    .runs(16)
    .property_id("P-HAIR-FUR-6")
    .title("Multi-layer fur child interpolation is deterministic and never bridges parting masks")
    .seed(0x507A_0006)
    .check();
}

#[test]
fn p_hair_fur_gpu_cpu_parity() {
    if !ba_fluid_gpu::gpu_context::gpu_available() {
        return;
    }
    let gpu = ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap();
    property(r#gen::f64_range(0.08..=0.20), |_cx, len| {
        let l = len as f32;
        let groom = Groom::from_strands(
            &[
                straight(Vec3::new(0.0, -0.01, 0.04), Vec3::X, l * 0.5, 6),
                straight(Vec3::new(0.0, 0.01, 0.04), Vec3::X, l, 16),
            ],
            40e-6,
            10e-6,
        )
        .unwrap();
        let colliders = Colliders {
            spheres: vec![SphereCollider::stationary([0.05, 0.0, -0.02], 0.025)],
            mesh: Some(plane_mesh(-0.06, 0.5, 0.05)),
            ..Default::default()
        };
        let cfg = GroomSettings {
            substeps: 6,
            iterations: 6,
            wind: [1.0, 0.2, 0.0],
            wind_turbulence: 0.4,
            interaction: InteractionParams {
                cell_size: 0.025,
                repulsion: 1.5,
                target_density: 1.0,
                friction: 1.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut cs = CpuGroomSolver::new(&groom, cfg, RigidFrame::default(), None).unwrap();
        let mut gs =
            GroomSolver::new(&gpu.device, &gpu.queue, &groom, cfg, RigidFrame::default(), None)
                .unwrap();
        let input = StepInput::new(&colliders);
        for _ in 0..4 {
            let cf = cs.step(&input).unwrap();
            let gf = gs.step(&input).unwrap();
            prop_assert!(gf.diagnostics.peak_strain < 1e-3);
            prop_assert!(gf.diagnostics.max_penetration < 5e-4);
            for (a, b) in cf.points.iter().zip(&gf.points) {
                prop_assert!(Vec3::from(*a).distance(Vec3::from(*b)) < 5e-4);
            }
        }
        let sp = SettleParams {
            max_steps: 160,
            dt: 1.0 / 30.0,
            tolerance: 3e-4,
            ..Default::default()
        };
        let sr = settle_gpu(&gpu.device, &gpu.queue, &groom, cfg, &input, sp).unwrap();
        prop_assert!(sr.peak_strain < 1e-3);
        prop_assert!(sr.max_penetration < 5e-4);

        let skin = SkinMesh::new(
            vec![
                [-0.05, -0.05, 0.04],
                [0.05, -0.05, 0.04],
                [0.05, 0.05, 0.04],
                [-0.05, 0.05, 0.04],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap();
        let layers = [FurLayer::undercoat(60), FurLayer::guard(40)];
        let cc =
            interpolate_children_cpu(&groom, &sr.points, &skin, &SurfaceMaps::default(), &layers)
                .unwrap();
        let cg = interpolate_children_gpu(
            &gpu.device,
            &gpu.queue,
            &groom,
            &sr.points,
            &skin,
            &SurfaceMaps::default(),
            &layers,
        )
        .unwrap();
        for (a, b) in cc.points.iter().zip(&cg.points) {
            prop_assert!(Vec3::from(*a).distance(Vec3::from(*b)) < 1e-4);
        }
    })
    .runs(4)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-HAIR-FUR-7")
    .title("GPU and CPU groom solvers and child interpolators agree within 0.5 mm")
    .seed(0x507A_0007)
    .check();
}
fn uv_sphere_mesh(center: Vec3, radius: f32, rings: u32, sectors: u32) -> MeshCollider {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for r in 0..=rings {
        let phi = std::f32::consts::PI * r as f32 / rings as f32;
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

/// Regression gate for `baku.humanoid` Strands feedback: a 40 cm strand over a
/// shoulder mesh must converge to < 1 mm of true static gravity equilibrium
/// (never stopping early) and complete in milliseconds on GPU.
#[test]
fn p_hair_fur_40cm_shoulder_settle_equilibrium_and_speed() {
    let gpu = ba_fluid_gpu::gpu_context::gpu_available()
        .then(|| ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap());

    property(r#gen::f64_range(0.07..=0.12), |_cx, sx| {
        let shoulder = Colliders {
            mesh: Some(uv_sphere_mesh(Vec3::new(sx as f32, 0.0, -0.18), 0.10, 12, 18)),
            ..Default::default()
        };
        let groom =
            Groom::from_strands(&[straight(Vec3::ZERO, Vec3::X, 0.40, 32)], 35e-6, 10e-6).unwrap();
        let cfg = GroomSettings {
            bend_compliance: 0.02,
            twist_compliance: 0.02,
            root_stiffness: 0.0,
            margin: 0.001,
            static_friction: 0.35,
            kinetic_friction: 0.22,
            ..Default::default()
        };
        let input = StepInput::new(&shoulder);
        let sp = SettleParams::default();
        let reference = settle_cpu(
            &groom,
            cfg,
            &input,
            SettleParams {
                max_steps: 1200,
                tolerance: 1e-7,
                ..sp
            },
        )
        .unwrap();

        let cpu_rep = settle_cpu(&groom, cfg, &input, sp).unwrap();
        let cpu_err = cpu_rep
            .points
            .iter()
            .zip(&reference.points)
            .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)))
            .fold(0.0f32, f32::max);
        prop_assert!(cpu_rep.converged);
        prop_assert!(cpu_err < 0.001, "CPU 40cm err = {} mm", cpu_err * 1000.0);
        prop_assert!(cpu_rep.peak_strain < 1e-3);
        prop_assert!(cpu_rep.max_penetration < 5e-4);

        if let Some(gpu) = &gpu {
            let mut solver =
                GroomSolver::new(&gpu.device, &gpu.queue, &groom, cfg, RigidFrame::default(), None)
                    .unwrap();
            let gpu_rep = solver.settle(&input, sp).unwrap();
            let mut ref_solver =
                GroomSolver::new(&gpu.device, &gpu.queue, &groom, cfg, RigidFrame::default(), None)
                    .unwrap();
            let gpu_ref = ref_solver
                .settle(
                    &input,
                    SettleParams {
                        max_steps: 1200,
                        tolerance: 1e-7,
                        ..sp
                    },
                )
                .unwrap();
            let gpu_err = gpu_rep
                .points
                .iter()
                .zip(&gpu_ref.points)
                .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)))
                .fold(0.0f32, f32::max);
            prop_assert!(gpu_rep.converged);
            prop_assert!(gpu_err < 0.001, "GPU 40cm err = {} mm", gpu_err * 1000.0);
            prop_assert!(gpu_rep.peak_strain < 1e-3);
            prop_assert!(gpu_rep.max_penetration < 5e-4);
            prop_assert!(
                gpu_rep.elapsed_ms < 500.0,
                "GPU 40cm settle too slow: {} ms",
                gpu_rep.elapsed_ms
            );
        }
    })
    .runs(4)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-HAIR-FUR-8")
    .title("40 cm strand over shoulder mesh settles within < 1 mm of true gravity equilibrium in ms")
    .seed(0x507A_0008)
    .check();
}

/// P-HAIR-FUR-9: 6 cm cantilever matches exact f64 nonlinear elastica within < 2%
/// and varies < 1% across 1x/2x/4x substeps & iterations (CPU + GPU).
#[test]
fn p_hair_fur_cantilever_elastica_and_substep_independence() {
    let gpu = ba_fluid_gpu::gpu_context::gpu_available()
        .then(|| ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap());
    property(r#gen::f64_range(2.0e9..=4.0e9), |_cx, young| {
        let len = 0.06f32;
        let segs = 20usize;
        let fibre = ba_hair_gpu::Fibre {
            young,
            ..Default::default()
        };
        let r = (fibre.diameter * 0.5) as f32;
        let eq = ba_hair_gpu::reference::settle(
            &vec![f64::from(len) / segs as f64; segs],
            fibre,
            9.81,
            std::f64::consts::FRAC_PI_2,
            ba_hair_gpu::Binding::Clamp {
                axis: [1.0, 0.0, 0.0],
            },
            [0.0, 0.0],
        )
        .unwrap();
        let exact = eq.tip[1];
        let groom =
            Groom::from_strands(&[straight(Vec3::ZERO, Vec3::X, len, segs)], r, r).unwrap();
        let cfg = GroomSettings {
            young_modulus: young as f32,
            poisson: fibre.poisson as f32,
            density: fibre.density as f32,
            root_stiffness: 1.0,
            stiffness_taper: 1.0,
            ..Default::default()
        };
        let no_col = Colliders::default();
        let input = StepInput::new(&no_col);
        let mut cpu_drops = Vec::new();
        let mut gpu_drops = Vec::new();
        for (sub, it) in [(2u32, 2u32), (4, 4), (8, 8)] {
            let sp = SettleParams {
                max_steps: 300,
                substeps: sub,
                iterations: it,
                damping: 12.0,
                tolerance: 1e-6,
                ..Default::default()
            };
            let cr = settle_cpu(&groom, cfg, &input, sp).unwrap();
            let cd = (-cr.points.last().unwrap()[2]) as f64;
            prop_assert!(cr.converged);
            prop_assert!(((cd - exact) / exact).abs() < 0.02);
            cpu_drops.push(cd);
            if let Some(gpu) = &gpu {
                let gr = settle_gpu(&gpu.device, &gpu.queue, &groom, cfg, &input, sp).unwrap();
                let gd = (-gr.points.last().unwrap()[2]) as f64;
                prop_assert!(gr.converged);
                prop_assert!(((gd - exact) / exact).abs() < 0.02);
                gpu_drops.push(gd);
            }
        }
        let spread = |v: &[f64]| {
            (v.iter().copied().fold(f64::MIN, f64::max)
                - v.iter().copied().fold(f64::MAX, f64::min))
                / exact
        };
        prop_assert!(spread(&cpu_drops) < 0.01);
        if !gpu_drops.is_empty() {
            prop_assert!(spread(&gpu_drops) < 0.01);
        }
    })
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-HAIR-FUR-9")
    .title("6 cm cantilever matches exact nonlinear elastica < 2% and is < 1% substep-invariant")
    .seed(0x507A_0009)
    .check();
}

/// P-HAIR-FUR-10: Gravity-compensated styled 3D curls hold equilibrium to < 0.1 mm (CPU + GPU).
#[test]
fn p_hair_fur_gravity_compensated_curl_equilibrium() {
    let gpu = ba_fluid_gpu::gpu_context::gpu_available()
        .then(|| ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap());
    property(r#gen::f64_range(0.010..=0.020), |_cx, rad| {
        let rad = rad as f32;
        let segs = 28usize;
        let styled: Vec<[f32; 3]> = (0..=segs)
            .map(|i| {
                let u = i as f32 / segs as f32;
                let a = u * 1.75 * TAU;
                [rad * (a.cos() - 1.0), rad * a.sin(), -u * 0.07]
            })
            .collect();
        let groom = Groom::from_strands(std::slice::from_ref(&styled), 40e-6, 30e-6).unwrap();
        let cfg = GroomSettings {
            young_modulus: 3.0e9,
            root_stiffness: 1.0,
            stiffness_taper: 1.0,
            gravity_compensation: true,
            ..Default::default()
        };
        let no_col = Colliders::default();
        let input = StepInput::new(&no_col);
        let sp = SettleParams {
            max_steps: 120,
            tolerance: 1e-6,
            ..Default::default()
        };
        let dev = |pts: &[[f32; 3]]| {
            pts.iter()
                .zip(&styled)
                .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)))
                .fold(0.0f32, f32::max)
        };
        let cr = settle_cpu(&groom, cfg, &input, sp).unwrap();
        prop_assert!(cr.converged && dev(&cr.points) < 1e-4);
        if let Some(gpu) = &gpu {
            let gr = settle_gpu(&gpu.device, &gpu.queue, &groom, cfg, &input, sp).unwrap();
            prop_assert!(gr.converged && dev(&gr.points) < 1e-4);
        }
    })
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-HAIR-FUR-10")
    .title("Gravity-compensated styled 3D curls hold equilibrium within < 0.1 mm")
    .seed(0x507A_000A)
    .check();
}

/// P-HAIR-FUR-11: Sharp 90-degree mesh-edge drape has < 0.05 mm true segment penetration (CPU + GPU).
#[test]
fn p_hair_fur_sharp_edge_drape_no_cut_through() {
    let gpu = ba_fluid_gpu::gpu_context::gpu_available()
        .then(|| ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap());
    property(r#gen::f64_range(0.044..=0.056), |_cx, ax| {
        let apex_x = ax as f32;
        let apex_z = -0.015f32;
        let hw = 0.06f32;
        let hy = 0.10f32;
        let z0 = apex_z - hw;
        let wedge = MeshCollider::new(
            vec![
                [apex_x - hw, -hy, z0],
                [apex_x, -hy, apex_z],
                [apex_x + hw, -hy, z0],
                [apex_x - hw, hy, z0],
                [apex_x, hy, apex_z],
                [apex_x + hw, hy, z0],
            ],
            vec![
                [0, 1, 4],
                [0, 4, 3],
                [1, 2, 5],
                [1, 5, 4],
                [0, 3, 5],
                [0, 5, 2],
                [0, 2, 1],
                [3, 4, 5],
            ],
            false,
        )
        .unwrap();
        let col = Colliders {
            mesh: Some(wedge),
            ..Default::default()
        };
        let groom =
            Groom::from_strands(&[straight(Vec3::ZERO, Vec3::X, 0.12, 6)], 35e-6, 35e-6).unwrap();
        let cfg = GroomSettings {
            young_modulus: 0.5e9,
            root_stiffness: 0.0,
            stiffness_taper: 1.0,
            margin: 0.0005,
            ..Default::default()
        };
        let sp = SettleParams {
            max_steps: 250,
            tolerance: 5e-5,
            ..Default::default()
        };
        let true_pen = |pts: &[[f32; 3]]| {
            let mut worst = 0.0f32;
            for w in pts.windows(2) {
                let (a, b) = (Vec3::from(w[0]), Vec3::from(w[1]));
                for k in 0..=400 {
                    let p = a.lerp(b, k as f32 / 400.0);
                    let roof = apex_z - (p.x - apex_x).abs();
                    if p.z < roof && p.z >= z0 && p.y.abs() <= hy {
                        worst = worst.max((roof - p.z) * std::f32::consts::FRAC_1_SQRT_2);
                    }
                }
            }
            worst
        };
        let input = StepInput::new(&col);
        let cr = settle_cpu(&groom, cfg, &input, sp).unwrap();
        prop_assert!(true_pen(&cr.points) < 5e-5);
        if let Some(gpu) = &gpu {
            let gr = settle_gpu(&gpu.device, &gpu.queue, &groom, cfg, &input, sp).unwrap();
            prop_assert!(true_pen(&gr.points) < 5e-5);
        }
    })
    .runs(3)
    .suppress_health_check(HealthCheck::TooSlow)
    .property_id("P-HAIR-FUR-11")
    .title("Sharp mesh-edge drape keeps true segment penetration < 0.05 mm")
    .seed(0x507A_000B)
    .check();
}

/// P-HAIR-FUR-12: Solid hair-on-hair capsule-capsule contact stops top strands falling through (CPU + GPU).
#[test]
fn p_hair_fur_strand_on_strand_stacking() {
    let gpu = ba_fluid_gpu::gpu_context::gpu_available()
        .then(|| ba_fluid_gpu::gpu_context::GpuContext::acquire().unwrap());
    let cr = 0.002f32;
    let floor = Colliders {
        mesh: Some(plane_mesh(0.0, 0.3, 0.0)),
        ..Default::default()
    };
    let mut strands = Vec::new();
    for i in 0..4 {
        let y = (i as f32 - 1.5) * 0.006;
        strands.push(straight(Vec3::new(0.0, y, 0.0021), Vec3::X, 0.10, 10));
    }
    for j in 0..2 {
        let x = 0.04 + j as f32 * 0.02;
        strands.push(straight(Vec3::new(x, -0.05, 0.016), Vec3::Y, 0.10, 10));
    }
    let groom = Groom::from_strands(&strands, 35e-6, 35e-6).unwrap();
    let cfg = GroomSettings {
        fps: 30.0,
        substeps: 6,
        iterations: 6,
        young_modulus: 0.2e9,
        root_stiffness: 0.0,
        stiffness_taper: 1.0,
        margin: 0.002,
        damping: 8.0,
        air_density: 0.0,
        interaction: InteractionParams {
            cell_size: 0.015,
            self_contact: true,
            contact_radius: cr,
            ..Default::default()
        },
        ..Default::default()
    };
    let min_dz = |pts: &[[f32; 3]]| {
        let mut worst = f32::INFINITY;
        for ti in 4..6 {
            let (ts, te) = (groom.offsets[ti] as usize, groom.offsets[ti + 1] as usize);
            for bi in 0..4 {
                let (bs, be) = (groom.offsets[bi] as usize, groom.offsets[bi + 1] as usize);
                for ea in ts..te - 1 {
                    let (a0, a1) = (Vec3::from(pts[ea]), Vec3::from(pts[ea + 1]));
                    for eb in bs..be - 1 {
                        let (b0, b1) = (Vec3::from(pts[eb]), Vec3::from(pts[eb + 1]));
                        let (s, t, ca, cb) = ba_hair_gpu::closest_points_segments(
                            Vec3::new(a0.x, a0.y, 0.0),
                            Vec3::new(a1.x, a1.y, 0.0),
                            Vec3::new(b0.x, b0.y, 0.0),
                            Vec3::new(b1.x, b1.y, 0.0),
                        );
                        if ca.distance(cb) < 0.0005 {
                            worst = worst.min(a0.lerp(a1, s).z - b0.lerp(b1, t).z);
                        }
                    }
                }
            }
        }
        worst
    };
    let input = StepInput::new(&floor);
    let mut cpu = CpuGroomSolver::new(&groom, cfg, RigidFrame::default(), None).unwrap();
    let mut cp = Vec::new();
    for _ in 0..50 {
        cp = cpu.step(&input).unwrap().points;
    }
    assert!(min_dz(&cp) >= 2.0 * cr * 0.85, "CPU dz={}", min_dz(&cp));
    if let Some(gpu) = &gpu {
        let mut gs =
            GroomSolver::new(&gpu.device, &gpu.queue, &groom, cfg, RigidFrame::default(), None)
                .unwrap();
        let mut gp = Vec::new();
        for _ in 0..50 {
            gp = gs.step(&input).unwrap().points;
        }
        assert!(min_dz(&gp) >= 2.0 * cr * 0.85, "GPU dz={}", min_dz(&gp));
    }
}