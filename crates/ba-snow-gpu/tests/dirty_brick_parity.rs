//! Differential parity gate: dirty-brick incremental GPU remeshing vs
//! full-domain GPU remeshing on a multi-frame coupled moving-boot +
//! dripping-blood snow solve.

use std::collections::HashMap;
use std::sync::Arc;

use ba_fluid_gpu::{
    DomainConfig, LiquidConfig, LiquidPreset,
    collider::{Collider, ColliderKeyframe, ColliderShape},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    gpu_context::{GpuContext, gpu_available},
    session::FluidSession,
};
use ba_snow_gpu::{
    CoupledStepper, SnowCollider, SnowConfig, SnowLiquidCoupling, SnowMaterial, SnowMesh,
    SnowSceneConfig, SnowSession, Volume, VolumeShape, derive_stain_color,
};

fn assert_watertight_and_valid(mesh: &SnowMesh, label: &str) {
    assert!(!mesh.positions.is_empty(), "{label}: empty mesh");
    assert_eq!(mesh.indices.len() % 3, 0, "{label}: non-triangle indices");
    let nv = mesh.positions.len();
    for (i, p) in mesh.positions.iter().enumerate() {
        assert!(p.iter().all(|c| c.is_finite()), "{label}: pos[{i}]={p:?}");
    }
    for (i, n) in mesh.normals.iter().enumerate() {
        assert!(n.iter().all(|c| c.is_finite()), "{label}: nrm[{i}]={n:?}");
    }
    for (i, s) in mesh.surface.iter().enumerate() {
        assert!(s.iter().all(|c| c.is_finite()), "{label}: surf[{i}]={s:?}");
    }
    for (i, st) in mesh.stain.iter().enumerate() {
        assert!(st.iter().all(|c| c.is_finite()), "{label}: stain[{i}]={st:?}");
    }
    let mut edges: HashMap<(u32, u32), i32> = HashMap::with_capacity(mesh.indices.len());
    let mut degen = 0usize;
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        assert!(
            (i0 as usize) < nv && (i1 as usize) < nv && (i2 as usize) < nv,
            "{label}: OOB index ({i0}, {i1}, {i2}) >= {nv}"
        );
        let a = glam::DVec3::from(mesh.positions[i0 as usize].map(f64::from));
        let b = glam::DVec3::from(mesh.positions[i1 as usize].map(f64::from));
        let c = glam::DVec3::from(mesh.positions[i2 as usize].map(f64::from));
        if (b - a).cross(c - a).length_squared() <= 0.0 {
            degen += 1;
        }
        for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
            *edges.entry((u, v)).or_insert(0) += 1;
            *edges.entry((v, u)).or_insert(0) -= 1;
        }
    }
    let unpaired = edges.values().filter(|&&c| c != 0).count();
    assert_eq!(unpaired, 0, "{label}: {unpaired} unpaired seam half-edges");
    assert_eq!(degen, 0, "{label}: {degen} degenerate triangles");
}

#[derive(Default, Debug)]
struct ParityDelta {
    max_pos_m: f32,
    max_nrm_deg: f32,
    max_surf: f32,
    max_wet: f32,
    max_stain_a: f32,
    max_stain_rgb: f32,
    max_glaze: f32,
}

fn compare_meshes_spatial(inc: &SnowMesh, full: &SnowMesh, cell: f32, label: &str) -> ParityDelta {
    assert_eq!(
        inc.positions.len(),
        full.positions.len(),
        "{label}: vertex count mismatch (inc={} full={})",
        inc.positions.len(),
        full.positions.len()
    );
    assert_eq!(
        inc.indices.len(),
        full.indices.len(),
        "{label}: index count mismatch (inc={} full={})",
        inc.indices.len(),
        full.indices.len()
    );
    assert_eq!(inc.stain.len(), full.stain.len(), "{label}: stain len");
    assert_eq!(inc.glaze.len(), full.glaze.len(), "{label}: glaze len");

    let bin = cell * 0.5;
    let key_of = |p: [f32; 3]| {
        (
            (p[0] / bin).floor() as i32,
            (p[1] / bin).floor() as i32,
            (p[2] / bin).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(full.positions.len());
    for (i, &p) in full.positions.iter().enumerate() {
        grid.entry(key_of(p)).or_default().push(i);
    }

    let mut out = ParityDelta::default();
    for (i, &p) in inc.positions.iter().enumerate() {
        let (kx, ky, kz) = key_of(p);
        let mut best_j = usize::MAX;
        let mut best_d2 = f32::MAX;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(kx + dx, ky + dy, kz + dz)) {
                        for &j in bucket {
                            let q = full.positions[j];
                            let d2 = (p[0] - q[0]).powi(2)
                                + (p[1] - q[1]).powi(2)
                                + (p[2] - q[2]).powi(2);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_j = j;
                            }
                        }
                    }
                }
            }
        }
        assert_ne!(best_j, usize::MAX, "{label}: unmatched vertex {i} at {p:?}");
        out.max_pos_m = out.max_pos_m.max(best_d2.sqrt());

        let ni = inc.normals[i];
        let nf = full.normals[best_j];
        let dot = (ni[0] * nf[0] + ni[1] * nf[1] + ni[2] * nf[2]).clamp(-1.0, 1.0);
        out.max_nrm_deg = out.max_nrm_deg.max(dot.acos().to_degrees());

        for c in 0..4 {
            let e = (inc.surface[i][c] - full.surface[best_j][c]).abs();
            if c == 2 {
                out.max_wet = out.max_wet.max(e);
            } else {
                out.max_surf = out.max_surf.max(e);
            }
        }
        if !inc.stain.is_empty() {
            let si = inc.stain[i];
            let sf = full.stain[best_j];
            out.max_stain_a = out.max_stain_a.max((si[3] - sf[3]).abs());
            if si[3] >= 1e-3 && sf[3] >= 1e-3 {
                for c in 0..3 {
                    out.max_stain_rgb = out.max_stain_rgb.max((si[c] - sf[c]).abs());
                }
            }
        }
        if !inc.glaze.is_empty() {
            out.max_glaze = out.max_glaze.max((inc.glaze[i] - full.glaze[best_j]).abs());
        }
    }
    out
}

#[test]
fn dirty_brick_incremental_matches_full_remesh_coupled_boot_and_blood() {
    if !gpu_available() {
        return;
    }
    let ctx = GpuContext::acquire().expect("gpu");
    let cell = 0.02_f32;
    // 2.6m x 2.6m bed = ~33x33 blocks in XY so a localized boot + blood drip
    // leaves the majority of bricks untouched (genuinely exercising dirty-brick
    // incremental extraction, halo refinement, and stitching).
    let hx = 1.30_f32;
    let frames = 10u32;
    let boot_keys = vec![
        ColliderKeyframe {
            frame: 0,
            translation: [-0.18, 0.0, 0.14],
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
        ColliderKeyframe {
            frame: 5,
            translation: [0.0, 0.0, 0.07],
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
        ColliderKeyframe {
            frame: frames as i32 + 1,
            translation: [0.22, 0.0, 0.09],
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
    ];
    let snow_cfg = SnowSceneConfig {
        solver: SnowConfig {
            cell,
            fps: 24.0,
            min: [-hx - 0.2, -hx - 0.2, -0.06],
            max: [hx + 0.2, hx + 0.2, 0.65],
            materials: vec![SnowMaterial::packed()],
            colliders: vec![
                SnowCollider::new(
                    "floor",
                    ColliderShape::Plane {
                        normal: [0.0, 0.0, 1.0],
                        offset: 0.0,
                    },
                )
                .grip(0.5, 40.0),
                SnowCollider::new(
                    "boot",
                    ColliderShape::Box {
                        center: [0.0, 0.0, 0.06],
                        half_extents: [0.10, 0.055, 0.06],
                    },
                )
                .keys(boot_keys)
                .grip(0.45, 60.0),
            ],
            ..SnowConfig::default()
        },
        volumes: vec![Volume {
            shape: VolumeShape::Box {
                min: [-hx, -hx, 0.0],
                max: [hx, hx, 0.12],
            },
            velocity: [0.0; 3],
            material: 0,
            at_rest: true,
        }],
        ..SnowSceneConfig::default()
    };
    let mut snow = SnowSession::with_context(Arc::clone(&ctx), snow_cfg).expect("snow");

    let mut fluid = FluidSession::new();
    fluid
        .init_domain(DomainConfig {
            domain_min: [-0.45, -0.45, 0.0],
            domain_max: [0.45, 0.45, 0.45],
            resolution: [48, 48, 24],
            fps: 24.0,
            liquid: LiquidConfig::from_preset(LiquidPreset::ArterialBlood),
            ..DomainConfig::default()
        })
        .expect("fluid init");
    fluid
        .add_obstacle(Collider {
            id: "floor".into(),
            shape: ColliderShape::Plane {
                normal: [0.0, 0.0, 1.0],
                offset: 0.0,
            },
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: Vec::new(),
            pivot: None,
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        })
        .expect("fluid floor");
    fluid
        .add_emitter(LiquidEmitter {
            id: "blood_drip".into(),
            shape: LiquidEmitterShape::Jet {
                origin: [0.05, 0.10, 0.24],
                direction: [0.0, 0.0, -1.0],
                radius: 0.045,
            },
            initial_velocity: [0.0, 0.0, -4.0],
            continuous: true,
            particles_per_cell: 8,
            start_frame: 0,
            end_frame: Some(6),
            jitter: 0.5,
            enabled: true,
            keyframes: Vec::new(),
            phase: None,
        })
        .expect("blood emitter");

    let coupling = SnowLiquidCoupling {
        stain_color: derive_stain_color(LiquidPreset::ArterialBlood, None),
        ..SnowLiquidCoupling::default()
    };
    CoupledStepper::prepare(&mut fluid, &mut snow, &coupling).expect("prepare");

    let mut worst = ParityDelta::default();
    let mut incremental_frames = 0usize;
    let mut min_ratio = 1.0f64;
    let mut peak_stain = 0.0f32;
    let mut peak_wet = 0.0f32;

    for f in 1..=frames {
        CoupledStepper::step_frame(&mut fluid, &mut snow, &coupling).expect("step");
        if f == 6 {
            snow.release_scratch();
            assert_eq!(snow.vram_stats().mesh, 0, "release_scratch must zero mesh VRAM");
        }
        let inc = snow.solver_mut().mesh().expect("inc mesh");
        let (committed, total) = snow.solver().last_mesh_bricks();
        if f > 1 && committed < total {
            incremental_frames += 1;
            min_ratio = min_ratio.min(f64::from(committed) / f64::from(total));
        }
        // Calling mesh() again with zero state change must commit 0 bricks.
        if f == 4 {
            let again = snow.solver_mut().mesh().expect("repeat mesh");
            assert_eq!(snow.solver().last_mesh_bricks().0, 0, "idle re-mesh must commit 0 bricks");
            assert_eq!(again, inc, "idle re-mesh must be identical");
        }

        let full = snow.solver_mut().mesh_full().expect("full mesh");
        assert_watertight_and_valid(&inc, &format!("inc_f{f}"));
        assert_watertight_and_valid(&full, &format!("full_f{f}"));

        for s in &inc.stain {
            peak_stain = peak_stain.max(s[3]);
        }
        for s in &inc.surface {
            peak_wet = peak_wet.max(s[2]);
        }

        let d = compare_meshes_spatial(&inc, &full, cell, &format!("f{f}"));
        eprintln!(
            "dirty-vs-full f{f}: bricks={committed}/{total} ({:.1}%) verts={} pos={:.3e}m nrm={:.4}deg surf={:.3e} wet={:.3e} stain_a={:.3e} stain_rgb={:.3e} glaze={:.3e}",
            100.0 * f64::from(committed) / f64::from(total.max(1)),
            inc.positions.len(),
            d.max_pos_m,
            d.max_nrm_deg,
            d.max_surf,
            d.max_wet,
            d.max_stain_a,
            d.max_stain_rgb,
            d.max_glaze,
        );
        assert!(d.max_pos_m < 1e-4, "f{f}: max_pos_m={}", d.max_pos_m);
        assert!(d.max_nrm_deg < 0.5, "f{f}: max_nrm_deg={}", d.max_nrm_deg);
        assert!(d.max_surf < 1e-3, "f{f}: max_surf={}", d.max_surf);
        assert!(d.max_wet < 1e-3, "f{f}: max_wet={}", d.max_wet);
        assert!(d.max_stain_a < 1e-3, "f{f}: max_stain_a={}", d.max_stain_a);
        assert!(d.max_stain_rgb < 1e-3, "f{f}: max_stain_rgb={}", d.max_stain_rgb);
        assert!(d.max_glaze < 1e-3, "f{f}: max_glaze={}", d.max_glaze);

        worst.max_pos_m = worst.max_pos_m.max(d.max_pos_m);
        worst.max_nrm_deg = worst.max_nrm_deg.max(d.max_nrm_deg);
        worst.max_surf = worst.max_surf.max(d.max_surf);
        worst.max_wet = worst.max_wet.max(d.max_wet);
        worst.max_stain_a = worst.max_stain_a.max(d.max_stain_a);
        worst.max_stain_rgb = worst.max_stain_rgb.max(d.max_stain_rgb);
        worst.max_glaze = worst.max_glaze.max(d.max_glaze);
    }

    eprintln!(
        "dirty-vs-full SUMMARY: inc_frames={incremental_frames}/{} min_commit_ratio={:.1}% peak_stain={peak_stain:.3} peak_wet={peak_wet:.3} worst={worst:?}",
        frames - 1,
        min_ratio * 100.0
    );
    assert!(
        incremental_frames >= 6,
        "expected most frames to take incremental dirty-brick path, got {incremental_frames}"
    );
    assert!(
        min_ratio < 0.5,
        "expected localized boot+blood to commit < 50% of bricks, got {:.1}%",
        min_ratio * 100.0
    );
    assert!(peak_wet > 0.05, "expected non-trivial coupled wetness, got {peak_wet}");
    assert!(peak_stain > 0.05, "expected non-trivial coupled blood stain, got {peak_stain}");
}