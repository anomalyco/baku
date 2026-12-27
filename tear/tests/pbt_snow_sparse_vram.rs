//! Property and invariant tests for sparse active-tile snow paging, watertight
//! slabbed meshing, and automatic post-solve VRAM release.

use std::{collections::HashMap, sync::Arc};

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

fn assert_watertight(indices: &[u32]) {
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    for t in indices.as_chunks::<3>().0 {
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            *edges.entry((t[i], t[j])).or_insert(0) += 1;
            *edges.entry((t[j], t[i])).or_insert(0) -= 1;
        }
    }
    assert!(
        edges.values().all(|&n| n == 0),
        "stitched snow mesh has unpaired boundary half-edges"
    );
}

/// Exact mirror of `couple.wgsl`'s 9-bit particle temperature codec.
fn decode_liq_temp(flags: u32, src_temp_c: f32) -> f32 {
    let q = (flags >> 23) & 0x1ff;
    if q == 0 {
        return src_temp_c;
    }
    -60.0 + ((q - 1) as f32 / 510.0) * 180.0
}

fn encode_liq_temp(flags: u32, t_c: f32) -> u32 {
    let q = 1 + ((t_c + 60.0) * (510.0 / 180.0)).round().clamp(0.0, 510.0) as u32;
    (flags & !(0x1ff << 23)) | ((q & 0x1ff) << 23)
}

#[test]
fn pbt_quantized_liquid_temp_cooling_conserves_enthalpy() {
    // Sweep source temperatures and small/large cooling fractions, verifying
    // that summing `actual_dt = t_p - decode(encode(t_new))` over thousands of
    // steps never exceeds the particle's initial sensible heat above 0 C.
    for &src in &[0.5f32, 5.0, 20.0, 37.0, 85.0] {
        for &alpha in &[0.001f32, 0.005, 0.02, 0.15, 0.8] {
            let mut flags = 1u32;
            let mut deposited = 0.0f64;
            for _ in 0..2000 {
                let t_p = decode_liq_temp(flags, src);
                let dt_p = t_p * alpha;
                if dt_p.abs() < 0.05 {
                    break;
                }
                let t_new = (t_p - dt_p).clamp(-60.0, 120.0);
                let encoded = encode_liq_temp(flags, t_new);
                let t_quant = decode_liq_temp(encoded, src);
                let actual_dt = t_p - t_quant;
                if encoded == flags || actual_dt == 0.0 {
                    continue;
                }
                deposited += f64::from(actual_dt);
                flags = encoded;
            }
            let t_final = f64::from(decode_liq_temp(flags, src));
            let err = (deposited + t_final - f64::from(src)).abs();
            assert!(
                err < 1e-4,
                "enthalpy leak for src={src} alpha={alpha}: deposited={deposited} t_final={t_final} err={err}"
            );
            assert!(
                deposited <= f64::from(src) + 0.2,
                "deposited heat exceeded initial sensible heat: src={src} deposited={deposited}"
            );
        }
    }
}

#[test]
fn pbt_paged_snow_matches_resident_across_impact_offsets_and_releases_gpu() {
    if !gpu_available() {
        return;
    }
    let cell = 0.02f32;
    let points = slab([-1.1, -0.22, 0.0], [1.1, 0.22, 0.12], cell * 0.5);
    // Test impacts centered on a macro-tile interior, a macro-tile boundary,
    // and near the strip end (macro-tile width = 16 * 0.02 = 0.32 m).
    for &impact_x in &[-0.65f32, 0.0, 0.42] {
        let key = |frame, z| ColliderKeyframe {
            frame,
            translation: [impact_x, 0.0, z],
            rotation: Quat::IDENTITY.to_array(),
        };
        let make_cfg = |tile_vram_target: u64| SnowConfig {
            cell,
            min: [-1.25, -0.35, -0.05],
            max: [1.25, 0.35, 0.45],
            colliders: vec![
                ground(),
                SnowCollider::new(
                    "stamp",
                    ColliderShape::Box {
                        center: [0.0, 0.0, 0.04],
                        half_extents: [0.06, 0.06, 0.04],
                    },
                )
                .keys(vec![key(0, 0.14), key(4, 0.06), key(6, 0.16)])
                .grip(0.4, 0.0),
            ],
            materials: vec![SnowMaterial::packed()],
            rest_frames: 2,
            tile_vram_target,
            ..Default::default()
        };

        let ctx = GpuContext::acquire().unwrap();
        let weak = Arc::downgrade(&ctx);
        let mut resident = SnowSolver::with_context(Arc::clone(&ctx), make_cfg(u64::MAX)).unwrap();
        let mut paged = SnowSolver::with_context(ctx, make_cfg(1)).unwrap();
        resident.add(&points, true).unwrap();
        paged.add(&points, true).unwrap();
        assert!(paged.vram_stats().parked_tiles > 0);

        for _ in 0..8 {
            let sr = resident.step_frame().unwrap();
            let sp = paged.step_frame().unwrap();
            assert_eq!(sp.particles, sr.particles);
        }
        let pr = canonical(resident.read_particles().unwrap());
        let pp = canonical(paged.read_particles().unwrap());
        assert_eq!(pr, pp, "paged vs resident mismatch at impact_x={impact_x}");

        let mr = resident.mesh().unwrap();
        let mp = paged.mesh().unwrap();
        assert_watertight(&mp.indices);
        assert_eq!(mp.positions.len(), mr.positions.len());
        assert_eq!(mp.indices.len(), mr.indices.len());

        paged.release_scratch();
        let vs = paged.vram_stats();
        assert_eq!(vs.mesh, 0);
        assert_eq!(vs.staging, 0);

        drop(resident);
        drop(paged);
        assert!(
            weak.upgrade().is_none(),
            "GpuContext must be released once all SnowSolvers drop"
        );
    }
}

#[test]
fn pbt_snow_session_chunked_volume_and_zero_active_fast_path() {
    if !gpu_available() {
        return;
    }
    let ctx = GpuContext::acquire().unwrap();
    let weak = Arc::downgrade(&ctx);
    let mut session = SnowSession::with_context(
        ctx,
        SnowSceneConfig {
            solver: SnowConfig {
                cell: 0.02,
                min: [-1.0, -0.4, -0.05],
                max: [1.0, 0.4, 0.4],
                colliders: vec![ground()],
                tile_vram_target: 1,
                ..Default::default()
            },
            volumes: vec![Volume {
                shape: VolumeShape::Box {
                    min: [-0.9, -0.3, 0.0],
                    max: [0.9, 0.3, 0.12],
                },
                velocity: [0.0; 3],
                material: 0,
                at_rest: true,
            }],
            ..Default::default()
        },
    )
    .unwrap();
    let st = session.step().unwrap();
    assert_eq!(st.active, 0);
    assert_eq!(st.sorts, 0, "zero-active frame must skip layout sorts");
    assert_eq!(st.grid_blocks, 0);
    assert_eq!(st.resident_particles, 0, "all resting snow stays parked");
    assert!(st.parked_particles > 0);
    let frame = session.frame().unwrap();
    assert!(!frame.mesh.positions.is_empty());
    assert_watertight(&frame.mesh.indices);
    session.release_scratch();
    assert_eq!(session.vram_stats().mesh, 0);
    drop(session);
    assert!(weak.upgrade().is_none());
}