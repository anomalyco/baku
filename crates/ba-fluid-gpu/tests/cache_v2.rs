//! Integration tests for the version-2 fluid cache formats: BFLD v2, BSAT v2,
//! BNST v2, sequence repacking, and the decoupled closing / QEM meshing path.

use std::f32::consts::TAU;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use ba_fluid_gpu::config::{FoamConfig, LiquidConfig, LiquidPreset, WhitewaterConfig};
use ba_fluid_gpu::emitter::{LiquidEmitter, LiquidEmitterShape};
use ba_fluid_gpu::export::{
    BFLUID_HEADER_LEN, BFLUID_MAGIC, BFLUID_V2_FLAG_INDEX_ROTATIONS, BFLUID_V2_FLAG_NORMAL_OVERRIDES,
    BFLUID_V2_FLAG_NORMALS_OCT16, BFLUID_V2_FLAG_POS_QUANTIZED, BFLUID_V2_FLAG_RECOMPUTE_NORMALS,
    BFLUID_V2_FLAG_SPHERES_QUANTIZED, BFLUID_V2_FLAG_VEL_F16, BFLUID_V2_FLAG_WW_DERIVE_LIFE,
    BFLUID_V2_FLAG_WW_LIFETIME_F16, BFLUID_V2_FLAG_WW_POS_QUANTIZED, BFLUID_V2_FLAG_WW_RADIUS_U16,
    BFLUID_V2_FLAG_WW_SLOT_U32_DELTA, BFLUID_V2_FLAG_WW_VEL_F16, BFLUID_V2_HEADER_LEN,
    BFLUID_V2_HEADER_PREFIX_LEN, BFLUID_VERSION, BFLUID_VERSION_V1, BFLUID_VERSION_V2, BfluidFrame,
    BfluidHeader, BfluidParts, BfluidWriteOptions, read_bfluid_bytes, read_bfluid_file,
    read_bfluid_header, read_bfluid_parts_bytes, write_bfluid_bytes,
    write_bfluid_v1_bytes, write_bfluid_v2_bytes, write_bfluid_v2_file,
};
use ba_fluid_gpu::gpu_context::GpuContext;
use ba_fluid_gpu::mesher::{
    BALLISTIC_SPHERE_INDICES, BALLISTIC_SPHERE_TRIANGLES, BALLISTIC_SPHERE_VERTICES,
    BallisticSphere, ExtractedFluidMesh, FluidMesh, GpuMesher, append_ballistic_spheres,
    compute_normals_with_fallback, infer_trailing_sphere_transform,
    split_trailing_ballistic_spheres,
};
use ba_fluid_gpu::nested::{
    BNST_HEADER_LEN, BNST_HEADER_PREFIX_LEN, BNST_MAGIC, BNST_VERSION, BNST_VERSION_V1,
    BNST_VERSION_V2, BnstCompression, CoarseCell, CoarseSnapshot, read_bnst_bytes, read_bnst_file,
    write_bnst_bytes, write_bnst_v1_bytes, write_bnst_v2_bytes, write_bnst_v2_file,
};
use ba_fluid_gpu::sequence::{
    Layer, MANIFEST, Output, RepackOptions, RepackReport, SCALAR_MAGIC, SCALAR_V2_HEADER_LEN,
    SCALAR_V2_HEADER_PREFIX_LEN, SCALAR_VERSION_V1, SCALAR_VERSION_V2, Sequence, Surface,
    decode_scalars_bytes, encode_scalars_v1_bytes, encode_scalars_v2_bytes, read_scalars_header,
    repack_sequence_dir,
};
use ba_fluid_gpu::session::FluidSession;
use ba_fluid_gpu::types::GpuParticle;
use ba_fluid_gpu::{
    CacheCompression, DomainConfig, DomainTransform, FluidError, GpuWhitewater, MeshingConfig,
    SolverMode,
};
use serde_json::json;
use tempfile::tempdir;
use wgpu::util::DeviceExt as _;

fn acquire_gpu(test: &str) -> Option<Arc<GpuContext>> {
    match GpuContext::acquire() {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            eprintln!("[cache_v2] skipping {test}: no GPU ({err})");
            None
        }
    }
}

fn is_invalid_geometry<T>(result: Result<T, FluidError>) -> bool {
    matches!(result, Err(FluidError::InvalidGeometry(_)))
}

fn read_u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn write_u32_at(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_f32_at(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn reseal_bfld_v2(bytes: &mut [u8]) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..BFLUID_V2_HEADER_PREFIX_LEN]);
    hasher.update(&bytes[BFLUID_V2_HEADER_LEN..]);
    let digest = hasher.finalize();
    bytes[BFLUID_V2_HEADER_PREFIX_LEN..BFLUID_V2_HEADER_LEN].copy_from_slice(digest.as_bytes());
}

fn reseal_bsat_v2(bytes: &mut [u8]) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..SCALAR_V2_HEADER_PREFIX_LEN]);
    hasher.update(&bytes[SCALAR_V2_HEADER_LEN..]);
    let digest = hasher.finalize();
    bytes[SCALAR_V2_HEADER_PREFIX_LEN..SCALAR_V2_HEADER_LEN].copy_from_slice(digest.as_bytes());
}

fn reseal_bnst(bytes: &mut [u8]) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&bytes[..BNST_HEADER_PREFIX_LEN]);
    hasher.update(&bytes[BNST_HEADER_LEN..]);
    let digest = hasher.finalize();
    bytes[BNST_HEADER_PREFIX_LEN..BNST_HEADER_LEN].copy_from_slice(digest.as_bytes());
}

fn assert_positions_bits_eq(a: &[[f32; 3]], b: &[[f32; 3]]) {
    assert_eq!(a.len(), b.len());
    for (pa, pb) in a.iter().zip(b) {
        assert_eq!(pa.map(f32::to_bits), pb.map(f32::to_bits));
    }
}

fn assert_mesh_bits_eq(a: &FluidMesh, b: &FluidMesh) {
    assert_positions_bits_eq(&a.positions, &b.positions);
    assert_positions_bits_eq(&a.normals, &b.normals);
    assert_positions_bits_eq(&a.velocities, &b.velocities);
    assert_eq!(a.indices, b.indices);
}

fn assert_whitewater_bits_eq(a: &[GpuWhitewater], b: &[GpuWhitewater]) {
    assert_eq!(a.len(), b.len());
    for (wa, wb) in a.iter().zip(b) {
        assert_eq!(wa.pos_life.map(f32::to_bits), wb.pos_life.map(f32::to_bits));
        assert_eq!(wa.vel_kind.map(f32::to_bits), wb.vel_kind.map(f32::to_bits));
        assert_eq!(wa.meta.map(f32::to_bits), wb.meta.map(f32::to_bits));
    }
}

fn small_frame() -> BfluidFrame {
    let mesh = FluidMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.6, 0.8]; 3],
        velocities: vec![[0.5, -0.25, 0.125]; 3],
        indices: vec![0, 1, 2],
        ..Default::default()
    };
    let whitewater = vec![
        GpuWhitewater {
            pos_life: [1.0, 2.0, 3.0, 0.9],
            vel_kind: [0.5, -0.25, 0.125, 0.0],
            meta: [0.002, 0.317, 0.1, 1.5],
        },
        GpuWhitewater {
            pos_life: [-1.0, 0.5, 2.5, 0.4],
            vel_kind: [0.0, 0.5, -0.5, 1.0],
            meta: [0.003, 0.283, 0.2, 2.5],
        },
    ];
    BfluidFrame {
        frame: 9,
        mesh,
        whitewater,
    }
}

// ---------------------------------------------------------------------------
// 1. Lossless BFLD v2
// ---------------------------------------------------------------------------

#[test]
fn bfld_v2_lossless_bit_exact_including_neg_zero_subnormals_and_degenerate_tris() {
    assert_eq!(BFLUID_MAGIC, *b"BFLD");
    assert_eq!(BFLUID_VERSION_V1, 1);
    assert_eq!(BFLUID_VERSION_V2, 2);
    assert_eq!(BFLUID_VERSION, BFLUID_VERSION_V2);
    assert_eq!(BFLUID_HEADER_LEN, 24);
    assert_eq!(BFLUID_V2_HEADER_PREFIX_LEN, 64);
    assert_eq!(BFLUID_V2_HEADER_LEN, 96);
    assert_eq!(BALLISTIC_SPHERE_INDICES, BALLISTIC_SPHERE_TRIANGLES * 3);
    for (flag, bit) in [
        (BFLUID_V2_FLAG_POS_QUANTIZED, 1 << 0),
        (BFLUID_V2_FLAG_RECOMPUTE_NORMALS, 1 << 1),
        (BFLUID_V2_FLAG_NORMALS_OCT16, 1 << 2),
        (BFLUID_V2_FLAG_VEL_F16, 1 << 3),
        (BFLUID_V2_FLAG_INDEX_ROTATIONS, 1 << 4),
        (BFLUID_V2_FLAG_SPHERES_QUANTIZED, 1 << 5),
        (BFLUID_V2_FLAG_WW_POS_QUANTIZED, 1 << 6),
        (BFLUID_V2_FLAG_WW_VEL_F16, 1 << 7),
        (BFLUID_V2_FLAG_WW_RADIUS_U16, 1 << 8),
        (BFLUID_V2_FLAG_WW_LIFETIME_F16, 1 << 9),
        (BFLUID_V2_FLAG_WW_DERIVE_LIFE, 1 << 10),
        (BFLUID_V2_FLAG_WW_SLOT_U32_DELTA, 1 << 11),
    ] {
        assert_eq!(flag, bit);
    }

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut velocities = Vec::new();
    for j in 0..4usize {
        for i in 0..4usize {
            let mut p = [
                i as f32 * 0.25,
                j as f32 * 0.25,
                0.125 * ((i + j) as f32).sin(),
            ];
            if i == 1 && j == 1 {
                p[0] = -0.0;
                p[2] = f32::from_bits(1);
            }
            positions.push(p);
            let normal = if i == 2 && j == 0 {
                [0.0, -0.0, 1.0]
            } else if i == 3 && j == 3 {
                [f32::from_bits(3), 0.0, 0.0]
            } else {
                [0.3 + 0.01 * i as f32, -0.4 + 0.02 * j as f32, 0.866_025_4]
            };
            normals.push(normal);
            let mut v = [0.5 * (i as f32 - 1.5), -0.25 * j as f32 + 0.1, 0.125];
            if i == 3 && j == 2 {
                v[0] = -0.0;
                v[1] = f32::from_bits(2);
            }
            velocities.push(v);
        }
    }
    // Unreferenced vertex carrying negative zero and subnormals.
    positions.push([f32::from_bits(7), -0.0, 2.5]);
    normals.push([0.0, 0.0, -1.0]);
    velocities.push([f32::from_bits(5), -0.0, 0.0]);

    let mut indices = Vec::new();
    for j in 0..3usize {
        for i in 0..3usize {
            let a = (j * 4 + i) as u32;
            let b = a + 1;
            let c = a + 5;
            let d = a + 4;
            indices.extend([a, b, c, a, c, d]);
        }
    }
    // Degenerate triangles plus a deliberately reflected shared-edge pair that
    // forces meshopt to rotate corners in its decoded stream.
    indices.extend([0, 0, 0, 0, 1, 1, 0, 1, 2, 1, 0, 2]);

    let whitewater = vec![
        GpuWhitewater {
            pos_life: [-0.0, f32::from_bits(1), 1.25, 0.75],
            vel_kind: [0.0, -0.0, f32::from_bits(3), 0.0],
            meta: [0.0025, 1.73, -0.125, -3.5],
        },
        GpuWhitewater {
            pos_life: [2.5, -1.5, 0.5, 1.25],
            vel_kind: [0.5, -0.75, 1.5, 1.0],
            meta: [f32::from_bits(2), 1.91, 0.25, 7.5],
        },
        GpuWhitewater {
            pos_life: [0.25, 0.5, 0.75, -0.0],
            vel_kind: [-1.0, 0.25, 0.125, 2.0],
            meta: [0.01, 1.53, 0.5, f32::from_bits(1)],
        },
    ];

    let frame = BfluidFrame {
        frame: 17,
        mesh: FluidMesh {
            positions: positions.clone(),
            normals: normals.clone(),
            velocities: velocities.clone(),
            indices: indices.clone(),
            ..Default::default()
        },
        whitewater: whitewater.clone(),
    };

    let bytes = write_bfluid_v2_bytes(&frame, &[], &BfluidWriteOptions::lossless()).unwrap();
    let header: BfluidHeader = read_bfluid_header(&bytes).unwrap();
    assert_eq!(header.version, BFLUID_VERSION_V2);
    assert_eq!(header.frame, 17);
    assert_eq!(header.mc_vertices, positions.len());
    assert_eq!(header.mc_indices, indices.len());
    assert_eq!(header.sphere_count, 0);
    assert_eq!(header.whitewater_count, whitewater.len());
    assert_eq!(header.transform, DomainTransform::identity());
    assert_eq!(header.flags & BFLUID_V2_FLAG_POS_QUANTIZED, 0);
    assert_eq!(header.flags & BFLUID_V2_FLAG_VEL_F16, 0);
    assert_eq!(header.flags & BFLUID_V2_FLAG_NORMALS_OCT16, 0);
    assert_eq!(header.flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS, 0);
    assert_eq!(header.flags & BFLUID_V2_FLAG_WW_POS_QUANTIZED, 0);
    assert_eq!(header.flags & BFLUID_V2_FLAG_WW_RADIUS_U16, 0);
    assert_eq!(header.flags & BFLUID_V2_FLAG_WW_LIFETIME_F16, 0);
    assert_eq!(header.flags & BFLUID_V2_FLAG_WW_DERIVE_LIFE, 0);
    assert_eq!(header.flags & BFLUID_V2_FLAG_WW_SLOT_U32_DELTA, 0);
    assert_eq!(
        header.flags & BFLUID_V2_FLAG_INDEX_ROTATIONS,
        BFLUID_V2_FLAG_INDEX_ROTATIONS
    );

    let parts: BfluidParts = read_bfluid_parts_bytes(&bytes).unwrap();
    assert_eq!(parts.version, BFLUID_VERSION_V2);
    assert!(parts.ballistic_spheres.is_empty());
    assert_mesh_bits_eq(&parts.mesh, &frame.mesh);
    assert_whitewater_bits_eq(&parts.whitewater, &frame.whitewater);

    let decoded: BfluidFrame = read_bfluid_bytes(&bytes).unwrap();
    assert_eq!(decoded.frame, frame.frame);
    assert_mesh_bits_eq(&decoded.mesh, &frame.mesh);
    assert_whitewater_bits_eq(&decoded.whitewater, &frame.whitewater);
}

// ---------------------------------------------------------------------------
// 2. Lossless normal omission and custom-normal preservation
// ---------------------------------------------------------------------------

fn normal_fixture_mesh() -> FluidMesh {
    let mut positions = Vec::new();
    let mut velocities = Vec::new();
    for j in 0..3usize {
        for i in 0..3usize {
            positions.push([i as f32 * 0.5, j as f32 * 0.5, 0.1 * ((i + j) as f32).sin()]);
            velocities.push([0.1 * i as f32, 0.2, -0.3]);
        }
    }
    // Isolated vertex: no triangle references it, so normal falls back.
    positions.push([5.0, 6.0, 7.0]);
    velocities.push([0.0; 3]);
    let mut indices = Vec::new();
    for j in 0..2usize {
        for i in 0..2usize {
            let a = (j * 3 + i) as u32;
            let b = a + 1;
            let c = a + 4;
            let d = a + 3;
            indices.extend([a, b, c, a, c, d]);
        }
    }
    FluidMesh {
        positions,
        normals: Vec::new(),
        velocities,
        indices,
        ..Default::default()
    }
}

#[test]
fn bfld_v2_lossless_omits_normals_when_bit_exact_and_keeps_when_custom() {
    let tilted = DomainTransform::from_euler_xyz([10.0, -5.0, 2.0], [0.4, -0.2, 0.7]).unwrap();
    for (name, transform) in [
        ("identity", DomainTransform::identity()),
        ("tilted", tilted),
    ] {
        let mut mesh = normal_fixture_mesh();
        if transform.is_identity() {
            mesh.recompute_normals();
        } else {
            mesh.recompute_normals_for_transform(&transform);
        }
        let isolated = mesh.positions.len() - 1;
        let fallback = if transform.is_identity() {
            [0.0, 0.0, 1.0]
        } else {
            transform.dir_local_to_world([0.0, 0.0, 1.0])
        };
        assert_eq!(
            mesh.normals[isolated].map(f32::to_bits),
            fallback.map(f32::to_bits),
            "{name}: recomputed isolated fallback must follow the domain rotation"
        );
        let frame = BfluidFrame {
            frame: 3,
            mesh: mesh.clone(),
            whitewater: Vec::new(),
        };
        let mut options = BfluidWriteOptions::lossless();
        options.transform = transform;
        let bytes = write_bfluid_v2_bytes(&frame, &[], &options).unwrap();
        let header = read_bfluid_header(&bytes).unwrap();
        assert_eq!(header.version, BFLUID_VERSION_V2, "{name}");
        assert_eq!(header.transform, transform, "{name}");
        assert_eq!(
            header.flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS,
            BFLUID_V2_FLAG_RECOMPUTE_NORMALS,
            "{name}: bit-exact normals must be omitted and recomputed"
        );
        assert_eq!(header.flags & BFLUID_V2_FLAG_NORMALS_OCT16, 0, "{name}");
        let back = read_bfluid_bytes(&bytes).unwrap();
        assert_mesh_bits_eq(&back.mesh, &mesh);
        assert_eq!(
            back.mesh.normals[isolated].map(f32::to_bits),
            fallback.map(f32::to_bits),
            "{name}: decoded isolated fallback"
        );

        if transform.is_identity() {
            let default_bytes = write_bfluid_bytes(&frame).unwrap();
            let explicit =
                write_bfluid_v2_bytes(&frame, &[], &BfluidWriteOptions::lossless()).unwrap();
            assert_eq!(default_bytes, explicit);
            assert_eq!(
                read_bfluid_header(&default_bytes).unwrap().flags
                    & BFLUID_V2_FLAG_RECOMPUTE_NORMALS,
                BFLUID_V2_FLAG_RECOMPUTE_NORMALS
            );
        }

        let mut custom = normal_fixture_mesh();
        custom.normals = vec![[0.0, 0.6, 0.8]; custom.positions.len()];
        custom.normals[0] = [0.6, 0.0, 0.8];
        custom.normals[isolated] = [0.0, -0.8, 0.6];
        let custom_frame = BfluidFrame {
            frame: 4,
            mesh: custom.clone(),
            whitewater: Vec::new(),
        };
        let custom_bytes = write_bfluid_v2_bytes(&custom_frame, &[], &options).unwrap();
        let custom_header = read_bfluid_header(&custom_bytes).unwrap();
        assert_eq!(
            custom_header.flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS,
            0,
            "{name}"
        );
        assert_eq!(
            custom_header.flags & BFLUID_V2_FLAG_NORMALS_OCT16,
            0,
            "{name}"
        );
        let custom_back = read_bfluid_bytes(&custom_bytes).unwrap();
        assert_mesh_bits_eq(&custom_back.mesh, &custom);
    }
}

// ---------------------------------------------------------------------------
// 3. Visually lossless precision, flag selection and compression ratio
// ---------------------------------------------------------------------------

#[test]
fn bfld_v2_visually_lossless_precision_and_compression_ratio() {
    const GRID: usize = 100;
    let mut positions = Vec::with_capacity(GRID * GRID);
    let mut velocities = Vec::with_capacity(GRID * GRID);
    for j in 0..GRID {
        for i in 0..GRID {
            let x = i as f32 * 0.01;
            let y = j as f32 * 0.01;
            let z = 0.5 + 0.08 * (x * TAU * 1.5).sin() * (y * TAU * 1.1).cos();
            positions.push([x, y, z]);
            velocities.push([
                0.4 * (x * 7.0).sin(),
                0.3 * (y * 5.0).cos(),
                0.2 * (x + y).sin(),
            ]);
        }
    }
    let mut indices = Vec::new();
    for j in 0..(GRID - 1) {
        for i in 0..(GRID - 1) {
            let a = (j * GRID + i) as u32;
            let b = a + 1;
            let c = a + GRID as u32;
            let d = c + 1;
            indices.extend([a, b, d, a, d, c]);
        }
    }
    let normals = compute_normals_with_fallback(&positions, &indices, [0.0, 0.0, 1.0]).unwrap();
    let mesh = FluidMesh {
        positions: positions.clone(),
        normals: normals.clone(),
        velocities: velocities.clone(),
        indices: indices.clone(),
        ..Default::default()
    };
    let mc_v = mesh.vertex_count();
    let mc_t = mesh.triangle_count();
    assert_eq!(mc_v, 10_000);
    assert_eq!(mc_t, 19_602);

    let spheres: Vec<BallisticSphere> = (0..200usize)
        .map(|i| {
            let t = i as f32;
            BallisticSphere {
                centre: [
                    0.1 + 0.004 * t,
                    0.2 + 0.003 * (t * 1.3).sin(),
                    0.4 + 0.002 * (t * 0.7).cos(),
                ],
                radius: 0.002 + 0.000_01 * (i % 13) as f32,
                velocity: [0.5 * (t * 0.5).sin(), -0.25 * t.cos(), 0.125],
            }
        })
        .collect();

    let whitewater: Vec<GpuWhitewater> = (0..2000usize)
        .map(|i| {
            let t = i as f32;
            let lifetime = [2.0_f32, 2.25, 2.5, 3.0][i % 4];
            let birth = 0.5 + (i % 4) as f32 * 0.25;
            let life = lifetime - (2.0_f32 - birth).max(0.0);
            GpuWhitewater {
                pos_life: [
                    0.05 + 0.9 * (t * 0.073_1).sin().abs(),
                    0.05 + 0.9 * (t * 0.041_7).cos().abs(),
                    0.2 + 0.6 * (t * 0.017_3).sin().abs(),
                    life,
                ],
                vel_kind: [
                    0.5 * (t * 0.11).sin(),
                    -0.25 * (t * 0.19).cos(),
                    0.125 * (t * 0.23).sin(),
                    (i % 3) as f32,
                ],
                meta: [
                    0.0008 + (i % 17) as f32 * 0.000_07,
                    lifetime,
                    birth,
                    i as f32,
                ],
            }
        })
        .collect();

    let frame = BfluidFrame {
        frame: 7,
        mesh,
        whitewater: whitewater.clone(),
    };
    let dx = 0.01_f32;
    let pos_step = dx / 1024.0;
    let options = BfluidWriteOptions {
        compression: CacheCompression::VisuallyLossless,
        pos_step: Some(pos_step),
        transform: DomainTransform::identity(),
        ww_drop_time: Some(2.0),
        ww_radius_step: None,
        ww_lifetime_cap: Some(3.0),
    };
    let v2 = write_bfluid_v2_bytes(&frame, &spheres, &options).unwrap();
    let header = read_bfluid_header(&v2).unwrap();
    assert_eq!(header.version, BFLUID_VERSION_V2);
    assert_eq!(header.mc_vertices, mc_v);
    assert_eq!(header.mc_indices, indices.len());
    assert_eq!(header.sphere_count, 200);
    assert_eq!(header.whitewater_count, 2000);
    assert_eq!(header.expanded_vertices(), Some(mc_v + 200 * 42));
    assert_eq!(header.expanded_triangles(), Some(mc_t + 200 * 80));
    for flag in [
        BFLUID_V2_FLAG_POS_QUANTIZED,
        BFLUID_V2_FLAG_RECOMPUTE_NORMALS,
        BFLUID_V2_FLAG_VEL_F16,
        BFLUID_V2_FLAG_SPHERES_QUANTIZED,
        BFLUID_V2_FLAG_WW_POS_QUANTIZED,
        BFLUID_V2_FLAG_WW_VEL_F16,
        BFLUID_V2_FLAG_WW_RADIUS_U16,
        BFLUID_V2_FLAG_WW_LIFETIME_F16,
        BFLUID_V2_FLAG_WW_DERIVE_LIFE,
        BFLUID_V2_FLAG_WW_SLOT_U32_DELTA,
    ] {
        assert_eq!(
            header.flags & flag,
            flag,
            "missing flag {flag:#x} in {:#x}",
            header.flags
        );
    }
    assert_eq!(header.flags & BFLUID_V2_FLAG_NORMALS_OCT16, 0);

    let parts: BfluidParts = read_bfluid_parts_bytes(&v2).unwrap();
    assert_eq!(parts.version, BFLUID_VERSION_V2);
    assert_eq!(parts.mesh.vertex_count(), mc_v);
    assert_eq!(parts.mesh.triangle_count(), mc_t);
    assert_eq!(parts.ballistic_spheres.len(), 200);
    assert_eq!(parts.whitewater.len(), 2000);
    let mut max_pos_error = 0.0_f32;
    for (orig, decoded) in positions.iter().zip(&parts.mesh.positions) {
        for axis in 0..3 {
            max_pos_error = max_pos_error.max((orig[axis] - decoded[axis]).abs());
        }
    }
    assert!(
        max_pos_error <= 0.5 * pos_step + 1e-6,
        "max position error {max_pos_error} exceeds half step + 1e-6 (step {pos_step})"
    );

    let expanded: BfluidFrame = read_bfluid_bytes(&v2).unwrap();
    assert_eq!(
        expanded.mesh.vertex_count(),
        mc_v + 200 * BALLISTIC_SPHERE_VERTICES
    );
    assert_eq!(
        expanded.mesh.triangle_count(),
        mc_t + 200 * BALLISTIC_SPHERE_TRIANGLES
    );
    let extracted = ExtractedFluidMesh {
        mesh: parts.mesh.clone(),
        ballistic_spheres: parts.ballistic_spheres.clone(),
    };
    assert_eq!(
        extracted.total_vertex_count(),
        Some(mc_v + 200 * BALLISTIC_SPHERE_VERTICES)
    );
    assert_eq!(
        extracted.total_triangle_count(),
        Some(mc_t + 200 * BALLISTIC_SPHERE_TRIANGLES)
    );
    let expanded_mesh = extracted.into_expanded(&parts.transform).unwrap();
    assert_eq!(expanded_mesh.vertex_count(), expanded.mesh.vertex_count());
    assert_eq!(
        expanded_mesh.triangle_count(),
        expanded.mesh.triangle_count()
    );

    let mut v1_mesh = FluidMesh {
        positions,
        normals,
        velocities,
        indices,
        ..Default::default()
    };
    append_ballistic_spheres(&mut v1_mesh, &spheres, &DomainTransform::identity()).unwrap();
    let v1 = write_bfluid_v1_bytes(&BfluidFrame {
        frame: 7,
        mesh: v1_mesh,
        whitewater,
    })
    .unwrap();
    assert!(
        (v2.len() as u64) * 5 < v1.len() as u64,
        "visually lossless v2 ({} bytes) must be < v1/5 ({} bytes)",
        v2.len(),
        v1.len()
    );

    let dir = tempdir().unwrap();
    let v2_path = dir.path().join("frame_0007.bfluid");
    assert_eq!(
        write_bfluid_v2_file(&v2_path, &frame, &spheres, &options).unwrap(),
        v2.len()
    );
    assert_eq!(fs::read(&v2_path).unwrap(), v2);
    let disk = read_bfluid_file(&v2_path).unwrap();
    assert_eq!(disk.mesh.vertex_count(), expanded.mesh.vertex_count());
    assert_eq!(disk.mesh.triangle_count(), expanded.mesh.triangle_count());

    let v1_path = dir.path().join("frame_0007_v1.bfluid");
    let v1_raw = write_bfluid_v1_bytes(&small_frame()).unwrap();
    assert_eq!(read_bfluid_header(&v1_raw).unwrap().version, BFLUID_VERSION_V1);
    fs::write(&v1_path, &v1_raw).unwrap();
    let v1_disk = read_bfluid_file(&v1_path).unwrap();
    assert_eq!(fs::metadata(&v1_path).unwrap().len() as usize, v1_raw.len());
    assert_eq!(v1_disk.frame, 9);
}

// ---------------------------------------------------------------------------
// 4. Visually lossless fallbacks never overflow or underflow
// ---------------------------------------------------------------------------

#[test]
fn bfld_v2_fallbacks_never_overflow_or_underflow() {
    // Huge span: cannot fit i32 * pos_step quantization.
    let huge_frame = BfluidFrame {
        frame: 1,
        mesh: FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0e12, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        },
        whitewater: Vec::new(),
    };
    let huge_opts = BfluidWriteOptions {
        compression: CacheCompression::VisuallyLossless,
        pos_step: Some(1e-3),
        ..Default::default()
    };
    let huge_bytes = write_bfluid_v2_bytes(&huge_frame, &[], &huge_opts).unwrap();
    let huge_header = read_bfluid_header(&huge_bytes).unwrap();
    assert_eq!(huge_header.flags & BFLUID_V2_FLAG_POS_QUANTIZED, 0);
    let huge_back = read_bfluid_bytes(&huge_bytes).unwrap();
    assert_mesh_bits_eq(&huge_back.mesh, &huge_frame.mesh);

    // Velocity beyond f16 range falls back to lossless f32.
    let mut fast_frame = small_frame();
    fast_frame.frame = 2;
    fast_frame.whitewater.clear();
    fast_frame.mesh.velocities = vec![[100_000.0, -0.5, 0.25], [1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]];
    let fast_bytes =
        write_bfluid_v2_bytes(&fast_frame, &[], &BfluidWriteOptions::default()).unwrap();
    let fast_header = read_bfluid_header(&fast_bytes).unwrap();
    assert_eq!(fast_header.flags & BFLUID_V2_FLAG_VEL_F16, 0);
    let fast_back = read_bfluid_bytes(&fast_bytes).unwrap();
    assert_positions_bits_eq(&fast_back.mesh.velocities, &fast_frame.mesh.velocities);

    // A 1e-6 sphere radius must not underflow to zero.
    let tiny_sphere = vec![BallisticSphere {
        centre: [0.5, 0.25, 0.75],
        radius: 1.0e-6,
        velocity: [0.5, -0.25, 0.125],
    }];
    let empty = BfluidFrame {
        frame: 3,
        ..Default::default()
    };
    let sphere_opts = BfluidWriteOptions {
        compression: CacheCompression::VisuallyLossless,
        pos_step: Some(1.0e-3),
        ..Default::default()
    };
    let sphere_bytes = write_bfluid_v2_bytes(&empty, &tiny_sphere, &sphere_opts).unwrap();
    let sphere_header = read_bfluid_header(&sphere_bytes).unwrap();
    assert_eq!(
        sphere_header.flags & BFLUID_V2_FLAG_SPHERES_QUANTIZED,
        BFLUID_V2_FLAG_SPHERES_QUANTIZED
    );
    let sphere_parts = read_bfluid_parts_bytes(&sphere_bytes).unwrap();
    assert_eq!(sphere_parts.ballistic_spheres.len(), 1);
    let decoded_radius = sphere_parts.ballistic_spheres[0].radius;
    assert!(
        decoded_radius > 0.0,
        "tiny radius underflowed to {decoded_radius}"
    );
    assert!(
        ((decoded_radius - 1.0e-6) / 1.0e-6).abs() < 2.0e-3,
        "tiny radius {decoded_radius} lost precision"
    );

    // Custom unit normals encode with oct16 within tolerance.
    let oct_mesh = FluidMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.6, 0.8]; 3],
        velocities: vec![[0.0; 3]; 3],
        indices: vec![0, 1, 2],
        ..Default::default()
    };
    let oct_frame = BfluidFrame {
        frame: 4,
        mesh: oct_mesh,
        whitewater: Vec::new(),
    };
    let oct_bytes = write_bfluid_v2_bytes(&oct_frame, &[], &BfluidWriteOptions::default()).unwrap();
    let oct_header = read_bfluid_header(&oct_bytes).unwrap();
    assert_eq!(
        oct_header.flags & BFLUID_V2_FLAG_NORMALS_OCT16,
        BFLUID_V2_FLAG_NORMALS_OCT16
    );
    assert_eq!(oct_header.flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS, 0);
    let oct_back = read_bfluid_bytes(&oct_bytes).unwrap();
    for n in &oct_back.mesh.normals {
        let dot = n[0] * 0.0 + n[1] * 0.6 + n[2] * 0.8;
        assert!(dot > 0.9999, "oct16 normal dot {dot}");
    }

    // Non-unit custom normal stays lossless f32.
    let nonunit_mesh = FluidMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[2.0, 0.0, 0.0]; 3],
        velocities: vec![[0.0; 3]; 3],
        indices: vec![0, 1, 2],
        ..Default::default()
    };
    let nonunit_frame = BfluidFrame {
        frame: 5,
        mesh: nonunit_mesh,
        whitewater: Vec::new(),
    };
    let nonunit_bytes =
        write_bfluid_v2_bytes(&nonunit_frame, &[], &BfluidWriteOptions::default()).unwrap();
    let nonunit_header = read_bfluid_header(&nonunit_bytes).unwrap();
    assert_eq!(nonunit_header.flags & BFLUID_V2_FLAG_NORMALS_OCT16, 0);
    assert_eq!(nonunit_header.flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS, 0);
    let nonunit_back = read_bfluid_bytes(&nonunit_bytes).unwrap();
    assert_positions_bits_eq(&nonunit_back.mesh.normals, &nonunit_frame.mesh.normals);

    // Life not matching drop_time must not be derived.
    let mismatch = BfluidFrame {
        frame: 6,
        whitewater: vec![GpuWhitewater {
            pos_life: [0.5, 0.5, 0.5, 0.9],
            vel_kind: [0.25, -0.25, 0.5, 0.0],
            meta: [0.002, 1.0, 0.5, 3.0],
        }],
        ..Default::default()
    };
    let mismatch_opts = BfluidWriteOptions {
        compression: CacheCompression::VisuallyLossless,
        ww_drop_time: Some(2.0),
        ..Default::default()
    };
    let mismatch_bytes = write_bfluid_v2_bytes(&mismatch, &[], &mismatch_opts).unwrap();
    let mismatch_header = read_bfluid_header(&mismatch_bytes).unwrap();
    assert_eq!(mismatch_header.flags & BFLUID_V2_FLAG_WW_DERIVE_LIFE, 0);
    let mismatch_back = read_bfluid_bytes(&mismatch_bytes).unwrap();
    assert_eq!(
        mismatch_back.whitewater[0].pos_life[3].to_bits(),
        0.9_f32.to_bits()
    );

    // Tiny positive life must remain strictly positive.
    let tiny_life = BfluidFrame {
        frame: 7,
        whitewater: vec![GpuWhitewater {
            pos_life: [0.25, 0.25, 0.25, 1.0e-6],
            vel_kind: [0.25, -0.25, 0.0, 1.0],
            meta: [0.001, 1.0e-6, 0.0, 0.0],
        }],
        ..Default::default()
    };
    let tiny_life_opts = BfluidWriteOptions {
        compression: CacheCompression::VisuallyLossless,
        ww_drop_time: Some(0.0),
        ..Default::default()
    };
    let tiny_life_bytes = write_bfluid_v2_bytes(&tiny_life, &[], &tiny_life_opts).unwrap();
    let tiny_life_back = read_bfluid_bytes(&tiny_life_bytes).unwrap();
    let decoded_life = tiny_life_back.whitewater[0].pos_life[3];
    assert!(
        decoded_life > 0.0,
        "tiny life underflowed to {decoded_life}"
    );
    assert!((decoded_life - 1.0e-6).abs() < 1.0e-7);
}

// ---------------------------------------------------------------------------
// 5. BFLD v2 corruption, hostile headers and v1 backward compatibility
// ---------------------------------------------------------------------------

#[test]
fn bfld_v2_corruption_and_hostile_headers_with_valid_blake3() {
    let frame = small_frame();
    let base = write_bfluid_v2_bytes(&frame, &[], &BfluidWriteOptions::lossless()).unwrap();
    let base_header = read_bfluid_header(&base).unwrap();
    assert_eq!(base_header.version, BFLUID_VERSION_V2);
    assert_eq!(base_header.flags, 0);

    // Every truncation and trailing byte must fail cleanly.
    for len in 0..base.len() {
        assert!(
            is_invalid_geometry(read_bfluid_bytes(&base[..len])),
            "truncation at {len} bytes was accepted"
        );
    }
    let mut trailing = base.clone();
    trailing.push(0);
    assert!(is_invalid_geometry(read_bfluid_bytes(&trailing)));

    // Single-bit flips anywhere in header, checksum or payload must fail.
    let mut flipped = base.clone();
    for bit in [0x01_u8, 0x80] {
        for (offset, &original) in base.iter().enumerate() {
            flipped[offset] = original ^ bit;
            assert!(
                is_invalid_geometry(read_bfluid_bytes(&flipped)),
                "bit flip at byte {offset} mask {bit:#x} was accepted"
            );
            flipped[offset] = original;
        }
    }

    for version in [0u32, 3, u32::MAX] {
        let mut bytes = base.clone();
        write_u32_at(&mut bytes, 4, version);
        reseal_bfld_v2(&mut bytes);
        assert!(is_invalid_geometry(read_bfluid_bytes(&bytes)));
    }

    let mut unknown_flag = base.clone();
    write_u32_at(&mut unknown_flag, 28, 1 << 13);
    reseal_bfld_v2(&mut unknown_flag);
    assert!(is_invalid_geometry(read_bfluid_bytes(&unknown_flag)));

    let mut orphan_override = base.clone();
    write_u32_at(&mut orphan_override, 28, BFLUID_V2_FLAG_NORMAL_OVERRIDES);
    reseal_bfld_v2(&mut orphan_override);
    assert!(is_invalid_geometry(read_bfluid_bytes(&orphan_override)));

    let mut both_normal_flags = base.clone();
    write_u32_at(
        &mut both_normal_flags,
        28,
        BFLUID_V2_FLAG_RECOMPUTE_NORMALS | BFLUID_V2_FLAG_NORMALS_OCT16,
    );
    reseal_bfld_v2(&mut both_normal_flags);
    assert!(is_invalid_geometry(read_bfluid_bytes(&both_normal_flags)));

    let mut reserved = base.clone();
    write_u32_at(&mut reserved, 60, 1);
    reseal_bfld_v2(&mut reserved);
    assert!(is_invalid_geometry(read_bfluid_bytes(&reserved)));

    let mut zero_quat = base.clone();
    for byte in &mut zero_quat[32..60] {
        *byte = 0;
    }
    reseal_bfld_v2(&mut zero_quat);
    assert!(is_invalid_geometry(read_bfluid_bytes(&zero_quat)));

    let empty = write_bfluid_v2_bytes(
        &BfluidFrame {
            frame: 1,
            ..Default::default()
        },
        &[],
        &BfluidWriteOptions::lossless(),
    )
    .unwrap();
    assert_eq!(empty.len(), BFLUID_V2_HEADER_LEN);

    let mut bad_stride = empty.clone();
    write_u32_at(&mut bad_stride, 12, 1);
    write_u32_at(&mut bad_stride, 16, 4);
    reseal_bfld_v2(&mut bad_stride);
    assert!(is_invalid_geometry(read_bfluid_bytes(&bad_stride)));

    let mut indices_without_vertices = empty.clone();
    write_u32_at(&mut indices_without_vertices, 16, 3);
    reseal_bfld_v2(&mut indices_without_vertices);
    assert!(is_invalid_geometry(read_bfluid_bytes(
        &indices_without_vertices
    )));

    for flag in [
        BFLUID_V2_FLAG_POS_QUANTIZED,
        BFLUID_V2_FLAG_WW_RADIUS_U16,
        BFLUID_V2_FLAG_SPHERES_QUANTIZED,
    ] {
        let mut header_only = empty.clone();
        write_u32_at(&mut header_only, 28, flag);
        reseal_bfld_v2(&mut header_only);
        assert!(
            is_invalid_geometry(read_bfluid_bytes(&header_only)),
            "section flag {flag:#x} with zero count was accepted"
        );
    }

    let mut hostile_n = base.clone();
    write_u32_at(&mut hostile_n, 12, u32::MAX);
    reseal_bfld_v2(&mut hostile_n);
    assert!(is_invalid_geometry(read_bfluid_bytes(&hostile_n)));

    let mut hostile_m = base.clone();
    write_u32_at(&mut hostile_m, 16, u32::MAX);
    reseal_bfld_v2(&mut hostile_m);
    assert!(is_invalid_geometry(read_bfluid_bytes(&hostile_m)));

    let mut hostile_w = base.clone();
    write_u32_at(&mut hostile_w, 20, u32::MAX);
    reseal_bfld_v2(&mut hostile_w);
    assert!(is_invalid_geometry(read_bfluid_bytes(&hostile_w)));

    let mut hostile_s = empty.clone();
    write_u32_at(&mut hostile_s, 24, u32::MAX / 42);
    reseal_bfld_v2(&mut hostile_s);
    assert!(is_invalid_geometry(read_bfluid_bytes(&hostile_s)));

    // v1 backward compatibility.
    let v1 = write_bfluid_v1_bytes(&frame).unwrap();
    let v1_header = read_bfluid_header(&v1).unwrap();
    assert_eq!(v1_header.version, BFLUID_VERSION_V1);
    assert_eq!(v1_header.mc_vertices, frame.mesh.vertex_count());
    assert_eq!(v1_header.mc_indices, frame.mesh.indices.len());
    assert_eq!(v1_header.whitewater_count, frame.whitewater.len());
    let v1_parts = read_bfluid_parts_bytes(&v1).unwrap();
    assert_eq!(v1_parts.version, BFLUID_VERSION_V1);
    assert!(v1_parts.ballistic_spheres.is_empty());
    assert_mesh_bits_eq(&v1_parts.mesh, &frame.mesh);
    assert_whitewater_bits_eq(&v1_parts.whitewater, &frame.whitewater);
    let v1_frame = read_bfluid_bytes(&v1).unwrap();
    assert_mesh_bits_eq(&v1_frame.mesh, &frame.mesh);
    assert_whitewater_bits_eq(&v1_frame.whitewater, &frame.whitewater);

    // A v1 payload relabelled as v2 must be rejected, not misread.
    let mut v1_as_v2 = v1.clone();
    write_u32_at(&mut v1_as_v2, 4, BFLUID_VERSION_V2);
    assert!(is_invalid_geometry(read_bfluid_parts_bytes(&v1_as_v2)));
    assert!(is_invalid_geometry(read_bfluid_bytes(&v1_as_v2)));
}

// ---------------------------------------------------------------------------
// 6. BSAT v2 tags, tiny values, fallbacks and corruption
// ---------------------------------------------------------------------------

#[test]
fn bsat_v2_all_tags_tiny_values_and_corruption() {
    assert_eq!(SCALAR_MAGIC, *b"BSAT");
    assert_eq!(SCALAR_VERSION_V1, 1);
    assert_eq!(SCALAR_VERSION_V2, 2);
    assert_eq!(SCALAR_V2_HEADER_PREFIX_LEN, 24);
    assert_eq!(SCALAR_V2_HEADER_LEN, 56);

    // All-zero column compresses to a tiny file.
    let zeros = vec![0.0_f32; 100_000];
    let all_zero = encode_scalars_v2_bytes(
        3,
        100_000,
        &[("foam_edge", zeros)],
        CacheCompression::VisuallyLossless,
    )
    .unwrap();
    assert!(
        all_zero.len() < 200,
        "all-zero BSAT is {} bytes",
        all_zero.len()
    );
    assert_eq!(
        read_scalars_header(&all_zero).unwrap(),
        (SCALAR_VERSION_V2, 3, 100_000, 1)
    );
    let decoded_zero = decode_scalars_bytes(&all_zero, 3, 100_000).unwrap();
    assert!(decoded_zero[0].1.iter().all(|v| v.to_bits() == 0));

    // Constant f32 column also compresses to a tiny file.
    let constant = encode_scalars_v2_bytes(
        4,
        100_000,
        &[("foam_density", vec![0.42_f32; 100_000])],
        CacheCompression::VisuallyLossless,
    )
    .unwrap();
    assert!(
        constant.len() < 200,
        "constant BSAT is {} bytes",
        constant.len()
    );
    let decoded_const = decode_scalars_bytes(&constant, 4, 100_000).unwrap();
    assert!(
        decoded_const[0]
            .1
            .iter()
            .all(|v| v.to_bits() == 0.42_f32.to_bits())
    );

    // Lossless f32 column preserves -0.0, subnormals and extremes bit-for-bit.
    let exact_values = vec![
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(3),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        0.123_456_7,
        -3.5,
    ];
    let exact = encode_scalars_v2_bytes(
        5,
        exact_values.len(),
        &[("foam_density", exact_values.clone())],
        CacheCompression::Lossless,
    )
    .unwrap();
    assert_eq!(
        read_scalars_header(&exact).unwrap(),
        (SCALAR_VERSION_V2, 5, exact_values.len(), 1)
    );
    let decoded_exact = decode_scalars_bytes(&exact, 5, exact_values.len()).unwrap();
    for (orig, decoded) in exact_values.iter().zip(&decoded_exact[0].1) {
        assert_eq!(orig.to_bits(), decoded.to_bits());
    }

    // Tiny drop optics and foam values use scaled f16 without underflow;
    // clearance fields round strictly toward zero.
    let tiny_film = vec![5.8e-5_f32, 1.0e-9, 5.3e-4, 2.1e-5, 4.9e-4, 1.0e-9];
    let tiny_fog = vec![5.8e-5_f32, 0.0, 5.3e-4, 2.1e-5, 4.9e-4, 1.0e-9];
    let tiny_wall = vec![5.8e-5_f32, 1.0e-9, 5.3e-4, 2.1e-5, 4.9e-4, 1.0e-9];
    let foam_vals = vec![0.0031_f32, 0.001, 0.0028, 0.003_05, 0.0005, 0.0031];
    let tiny_len = tiny_film.len();
    let tiny_bytes = encode_scalars_v2_bytes(
        6,
        tiny_len,
        &[
            ("film_radius", tiny_film.clone()),
            ("fog_radius", tiny_fog.clone()),
            ("wall_limit", tiny_wall.clone()),
            ("foam_density", foam_vals.clone()),
        ],
        CacheCompression::VisuallyLossless,
    )
    .unwrap();
    assert_eq!(
        read_scalars_header(&tiny_bytes).unwrap(),
        (SCALAR_VERSION_V2, 6, tiny_len, 4)
    );
    let tiny_decoded = decode_scalars_bytes(&tiny_bytes, 6, tiny_len).unwrap();
    let field = |cols: &[(&'static str, Vec<f32>)], name: &str| {
        cols.iter().find(|(k, _)| *k == name).unwrap().1.clone()
    };
    for (name, orig) in [
        ("film_radius", &tiny_film),
        ("fog_radius", &tiny_fog),
        ("wall_limit", &tiny_wall),
    ] {
        let decoded = field(&tiny_decoded, name);
        for (&o, &d) in orig.iter().zip(&decoded) {
            if o == 0.0 {
                assert_eq!(d, 0.0, "{name}: zero");
                continue;
            }
            assert!(d > 0.0, "{name}: underflowed {o} -> {d}");
            assert!(d <= o, "{name}: rounded upward {o} -> {d}");
            assert!(
                (o - d).abs() / o < 2.0e-3,
                "{name}: relative error {} for {o} -> {d}",
                (o - d).abs() / o
            );
        }
    }
    let decoded_foam = field(&tiny_decoded, "foam_density");
    for (&o, &d) in foam_vals.iter().zip(&decoded_foam) {
        assert!(d > 0.0, "foam_density underflowed {o} -> {d}");
        assert!(
            (o - d).abs() / o < 2.0e-3,
            "foam_density relative error {} for {o} -> {d}",
            (o - d).abs() / o
        );
    }

    // f32::MAX and subnormal-only columns fall back to exact f32 columns.
    for (label, values) in [
        (
            "f32::MAX",
            vec![f32::MAX, 1.0, -2.5, 0.5, f32::MAX / 2.0, 0.0],
        ),
        (
            "subnormal",
            vec![
                f32::from_bits(1),
                -f32::from_bits(3),
                f32::from_bits(7),
                -f32::from_bits(2),
            ],
        ),
    ] {
        let n = values.len();
        let visual = encode_scalars_v2_bytes(
            7,
            n,
            &[("foam_density", values.clone())],
            CacheCompression::VisuallyLossless,
        )
        .unwrap();
        let lossless = encode_scalars_v2_bytes(
            7,
            n,
            &[("foam_density", values.clone())],
            CacheCompression::Lossless,
        )
        .unwrap();
        assert_eq!(visual, lossless, "{label}: expected lossless f32 fallback");
        let decoded = decode_scalars_bytes(&visual, 7, n).unwrap();
        for (orig, got) in values.iter().zip(&decoded[0].1) {
            assert_eq!(orig.to_bits(), got.to_bits(), "{label}");
        }
    }

    // v1 backward compatibility.
    let v1_values = vec![-0.0_f32, f32::from_bits(1), 0.5, -12.25];
    let v1 = encode_scalars_v1_bytes(8, v1_values.len(), &[("foam_density", v1_values.clone())])
        .unwrap();
    assert_eq!(
        read_scalars_header(&v1).unwrap(),
        (SCALAR_VERSION_V1, 8, v1_values.len(), 1)
    );
    let v1_decoded = decode_scalars_bytes(&v1, 8, v1_values.len()).unwrap();
    for (orig, got) in v1_values.iter().zip(&v1_decoded[0].1) {
        assert_eq!(orig.to_bits(), got.to_bits());
    }

    // Corruption modes.
    let frame = 9u32;
    let values = vec![0.1_f32, 0.2, 0.3, 0.4];
    let n = values.len();
    let scaled = encode_scalars_v2_bytes(
        frame,
        n,
        &[("foam_density", values.clone())],
        CacheCompression::VisuallyLossless,
    )
    .unwrap();
    let tag_offset = SCALAR_V2_HEADER_LEN + 4 + "foam_density".len();
    assert_eq!(scaled[tag_offset], 3);

    let mut checksum_flip = scaled.clone();
    checksum_flip[SCALAR_V2_HEADER_PREFIX_LEN] ^= 1;
    assert!(is_invalid_geometry(decode_scalars_bytes(
        &checksum_flip,
        frame,
        n
    )));

    let mut tag_unknown = scaled.clone();
    tag_unknown[tag_offset] = 4;
    reseal_bsat_v2(&mut tag_unknown);
    assert!(is_invalid_geometry(decode_scalars_bytes(
        &tag_unknown,
        frame,
        n
    )));

    let mut bad_flags = scaled.clone();
    write_u32_at(&mut bad_flags, 20, 1);
    reseal_bsat_v2(&mut bad_flags);
    assert!(is_invalid_geometry(read_scalars_header(&bad_flags)));
    assert!(is_invalid_geometry(decode_scalars_bytes(
        &bad_flags, frame, n
    )));

    let constant_bytes = encode_scalars_v2_bytes(
        frame,
        n,
        &[("foam_density", vec![0.42_f32; n])],
        CacheCompression::VisuallyLossless,
    )
    .unwrap();
    assert_eq!(constant_bytes[tag_offset], 1);
    let mut nan_const = constant_bytes.clone();
    write_f32_at(&mut nan_const, tag_offset + 1, f32::NAN);
    reseal_bsat_v2(&mut nan_const);
    assert!(is_invalid_geometry(decode_scalars_bytes(
        &nan_const, frame, n
    )));

    let mut negative_scale = scaled.clone();
    write_f32_at(&mut negative_scale, tag_offset + 1, -1.0);
    reseal_bsat_v2(&mut negative_scale);
    assert!(is_invalid_geometry(decode_scalars_bytes(
        &negative_scale,
        frame,
        n
    )));

    for len in 0..scaled.len() {
        assert!(
            is_invalid_geometry(decode_scalars_bytes(&scaled[..len], frame, n)),
            "BSAT truncation at {len} bytes was accepted"
        );
    }
    let mut trailing = scaled.clone();
    trailing.push(0);
    assert!(is_invalid_geometry(decode_scalars_bytes(
        &trailing, frame, n
    )));
    assert!(is_invalid_geometry(decode_scalars_bytes(
        &scaled,
        frame + 1,
        n
    )));
    assert!(is_invalid_geometry(decode_scalars_bytes(
        &scaled,
        frame,
        n + 1
    )));
}

// ---------------------------------------------------------------------------
// 7. BNST v2 lossless/compact modes, huge coordinates and corruption
// ---------------------------------------------------------------------------

fn snapshot_with(cells: Vec<CoarseCell>, dims: [u32; 3]) -> CoarseSnapshot {
    CoarseSnapshot {
        frame: 12,
        time_s: 0.5,
        dt: 1.0 / 24.0,
        dx: 0.01,
        dims,
        local_min: [-0.5, -0.5, 0.0],
        transform: DomainTransform::from_euler_xyz([0.5, -0.25, 1.0], [0.2, -0.3, 0.1]).unwrap(),
        cells,
    }
}

#[test]
fn bnst_v2_lossless_compact_modes_and_corruption() {
    assert_eq!(BNST_MAGIC, *b"BNST");
    assert_eq!(BNST_VERSION_V1, 1);
    assert_eq!(BNST_VERSION_V2, 2);
    assert_eq!(BNST_VERSION, BNST_VERSION_V2);
    assert_eq!(BNST_HEADER_PREFIX_LEN, 92);
    assert_eq!(BNST_HEADER_LEN, 124);

    // ppc = 8 grid quantized occupancies use the exact palette path.
    let ppc8_cells: Vec<CoarseCell> = (0..48usize)
        .map(|i| CoarseCell {
            ijk: [(i % 6) as u32, ((i / 6) % 8) as u32, 0],
            vel_world: [0.25 * (i % 5) as f32, -0.5, 0.125],
            occupancy: (i % 9) as f32 / 8.0,
        })
        .collect();
    let ppc8 = snapshot_with(ppc8_cells, [16, 16, 16]);
    let ppc8_bytes = write_bnst_v2_bytes(&ppc8, BnstCompression::Lossless).unwrap();
    let ppc8_flags = read_u32_at(&ppc8_bytes, 8);
    assert_eq!(ppc8_flags & 3, 0);
    assert_eq!((ppc8_flags >> 3) & 3, 1);
    assert_eq!(read_bnst_bytes(&ppc8_bytes).unwrap(), ppc8);
    let ppc8_compact = write_bnst_v2_bytes(&ppc8, BnstCompression::Compact).unwrap();
    assert_eq!((read_u32_at(&ppc8_compact, 8) >> 3) & 3, 1);
    assert_eq!(read_bnst_bytes(&ppc8_compact).unwrap(), ppc8);

    // 500 distinct occupancies: lossless exact, compact quantized within 1/255.
    let cells500: Vec<CoarseCell> = (0..500usize)
        .map(|i| CoarseCell {
            ijk: [(i % 100) as u32, (i / 100) as u32, 0],
            vel_world: [0.01 * i as f32, -0.5, 0.25],
            occupancy: i as f32 / 499.0,
        })
        .collect();
    let snap500 = snapshot_with(cells500, [100, 100, 10]);
    let lossless500 = write_bnst_v2_bytes(&snap500, BnstCompression::Lossless).unwrap();
    assert_eq!((read_u32_at(&lossless500, 8) >> 3) & 3, 0);
    assert_eq!(read_bnst_bytes(&lossless500).unwrap(), snap500);
    let compact500 = write_bnst_v2_bytes(&snap500, BnstCompression::Compact).unwrap();
    assert_eq!((read_u32_at(&compact500, 8) >> 3) & 3, 2);
    let read_compact = read_bnst_bytes(&compact500).unwrap();
    assert_eq!(read_compact.cells.len(), 500);
    for (orig, got) in snap500.cells.iter().zip(&read_compact.cells) {
        assert_eq!(orig.ijk, got.ijk);
        assert!(
            (orig.occupancy - got.occupancy).abs() <= 1.0 / 255.0 + 1e-6,
            "compact occupancy {} vs {}",
            orig.occupancy,
            got.occupancy
        );
    }

    // Compact falls back to f32 velocities when any |v| > 65504.
    let fast_cells = vec![
        CoarseCell {
            ijk: [0, 0, 0],
            vel_world: [70_000.0, 1.0, -2.0],
            occupancy: 0.5,
        },
        CoarseCell {
            ijk: [1, 0, 0],
            vel_world: [0.25, -0.5, 0.75],
            occupancy: 0.25,
        },
    ];
    let fast = snapshot_with(fast_cells, [8, 8, 8]);
    let fast_bytes = write_bnst_v2_bytes(&fast, BnstCompression::Compact).unwrap();
    assert_eq!(read_u32_at(&fast_bytes, 8) & (1 << 2), 0);
    let fast_read = read_bnst_bytes(&fast_bytes).unwrap();
    for (orig, got) in fast.cells.iter().zip(&fast_read.cells) {
        assert_eq!(
            orig.vel_world.map(f32::to_bits),
            got.vel_world.map(f32::to_bits)
        );
    }

    // Unsorted and duplicate cells round-trip in input order.
    let unsorted_cells = vec![
        CoarseCell {
            ijk: [3, 2, 1],
            vel_world: [1.0, 2.0, 3.0],
            occupancy: 0.75,
        },
        CoarseCell {
            ijk: [0, 0, 0],
            vel_world: [0.0, -1.0, 0.5],
            occupancy: 0.125,
        },
        CoarseCell {
            ijk: [3, 2, 1],
            vel_world: [-2.0, 0.0, 1.0],
            occupancy: 0.5,
        },
    ];
    let unsorted = snapshot_with(unsorted_cells, [8, 8, 8]);
    let unsorted_bytes = write_bnst_v2_bytes(&unsorted, BnstCompression::Lossless).unwrap();
    assert_eq!(read_bnst_bytes(&unsorted_bytes).unwrap(), unsorted);

    // u64 linear index mode when > u32::MAX cells fit in u64.
    let u64_cells = vec![
        CoarseCell {
            ijk: [65_535, 65_535, 1],
            vel_world: [0.5, -0.5, 0.25],
            occupancy: 0.5,
        },
        CoarseCell {
            ijk: [1234, 5678, 0],
            vel_world: [-0.25, 0.75, 0.125],
            occupancy: 0.25,
        },
    ];
    let u64_snap = snapshot_with(u64_cells, [65_536, 65_536, 2]);
    let u64_bytes = write_bnst_v2_bytes(&u64_snap, BnstCompression::Lossless).unwrap();
    assert_eq!(read_u32_at(&u64_bytes, 8) & 3, 1);
    assert_eq!(read_bnst_bytes(&u64_bytes).unwrap(), u64_snap);

    // IJK fallback when the linear cell count exceeds u64::MAX.
    let ijk_cells = vec![
        CoarseCell {
            ijk: [u32::MAX - 1, u32::MAX - 2, 3],
            vel_world: [0.5, 0.25, -0.125],
            occupancy: 0.5,
        },
        CoarseCell {
            ijk: [0, 1, 2],
            vel_world: [-0.5, 0.125, 0.25],
            occupancy: 0.125,
        },
    ];
    let ijk_snap = snapshot_with(ijk_cells, [u32::MAX, u32::MAX, 4]);
    let ijk_bytes = write_bnst_v2_bytes(&ijk_snap, BnstCompression::Lossless).unwrap();
    assert_eq!(read_u32_at(&ijk_bytes, 8) & 3, 2);
    assert_eq!(read_bnst_bytes(&ijk_bytes).unwrap(), ijk_snap);

    // Empty snapshot writes a header-only v2 frame.
    let empty = snapshot_with(Vec::new(), [8, 8, 8]);
    for compression in [BnstCompression::Lossless, BnstCompression::Compact] {
        let bytes = write_bnst_v2_bytes(&empty, compression).unwrap();
        assert_eq!(bytes.len(), BNST_HEADER_LEN);
        assert_eq!(read_u32_at(&bytes, 8), 0);
        assert_eq!(read_bnst_bytes(&bytes).unwrap(), empty);
    }
    let empty_v1 = write_bnst_v1_bytes(&empty).unwrap();
    assert_eq!(empty_v1.len(), BNST_HEADER_LEN);
    assert_eq!(read_u32_at(&empty_v1, 4), BNST_VERSION_V1);
    assert_eq!(read_bnst_bytes(&empty_v1).unwrap(), empty);

    // v1 backward compatibility, default writer and file round-trip.
    let v1_snap = snapshot_with(unsorted.cells.clone(), [8, 8, 8]);
    let v1 = write_bnst_v1_bytes(&v1_snap).unwrap();
    assert_eq!(read_u32_at(&v1, 4), BNST_VERSION_V1);
    assert_eq!(read_bnst_bytes(&v1).unwrap(), v1_snap);
    let default_v2 = write_bnst_bytes(&v1_snap).unwrap();
    assert_eq!(read_u32_at(&default_v2, 4), BNST_VERSION_V2);
    assert_eq!(read_bnst_bytes(&default_v2).unwrap(), v1_snap);

    let dir = tempdir().unwrap();
    let path = dir.path().join("nested_0012.bnst");
    write_bnst_v2_file(&path, &v1_snap, BnstCompression::Lossless).unwrap();
    assert_eq!(read_bnst_file(&path).unwrap(), v1_snap);
    let path_compact = dir.path().join("nested_compact.bnst");
    write_bnst_v2_file(&path_compact, &ppc8, BnstCompression::Compact).unwrap();
    assert_eq!(read_bnst_file(&path_compact).unwrap(), ppc8);

    // Corruption and hostile headers with a valid BLAKE3 digest.
    let small_snap = snapshot_with(
        vec![
            CoarseCell {
                ijk: [1, 1, 1],
                vel_world: [0.5, -0.25, 0.125],
                occupancy: 0.5,
            },
            CoarseCell {
                ijk: [0, 0, 0],
                vel_world: [-0.5, 0.25, 0.75],
                occupancy: 0.25,
            },
        ],
        [8, 8, 8],
    );
    let valid = write_bnst_v2_bytes(&small_snap, BnstCompression::Lossless).unwrap();

    let mut checksum = valid.clone();
    checksum[BNST_HEADER_PREFIX_LEN] ^= 1;
    assert!(is_invalid_geometry(read_bnst_bytes(&checksum)));
    let mut header_flip = valid.clone();
    header_flip[20] ^= 1;
    assert!(is_invalid_geometry(read_bnst_bytes(&header_flip)));

    let mut huge_count = valid.clone();
    huge_count[84..92].copy_from_slice(&(1u64 << 40).to_le_bytes());
    reseal_bnst(&mut huge_count);
    assert!(is_invalid_geometry(read_bnst_bytes(&huge_count)));

    let mut unknown_flags = valid.clone();
    let flags = read_u32_at(&valid, 8);
    write_u32_at(&mut unknown_flags, 8, flags | (1 << 8));
    reseal_bnst(&mut unknown_flags);
    assert!(is_invalid_geometry(read_bnst_bytes(&unknown_flags)));

    let mut bad_idx = valid.clone();
    write_u32_at(&mut bad_idx, 8, (flags & !3) | 3);
    reseal_bnst(&mut bad_idx);
    assert!(is_invalid_geometry(read_bnst_bytes(&bad_idx)));

    let mut bad_occ = valid.clone();
    write_u32_at(&mut bad_occ, 8, (flags & !(3 << 3)) | (3 << 3));
    reseal_bnst(&mut bad_occ);
    assert!(is_invalid_geometry(read_bnst_bytes(&bad_occ)));

    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(is_invalid_geometry(read_bnst_bytes(&trailing)));
    for len in 0..valid.len() {
        assert!(
            is_invalid_geometry(read_bnst_bytes(&valid[..len])),
            "BNST truncation at {len} bytes was accepted"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. Sequence v1 -> v2 repack with aligned scalars and legacy spray strides
// ---------------------------------------------------------------------------

struct V1Fixture {
    drops: Vec<GpuWhitewater>,
    drop_fields: [Vec<f32>; 3],
    liquid_vertices: usize,
    liquid_triangles: usize,
    liquid_mc_vertices: usize,
    liquid_scalar_bytes: usize,
    spray_scalar_bytes: usize,
    spray_stride: usize,
}

fn smooth_scalar_at(pos: [f32; 3]) -> f32 {
    0.5 + 0.45 * (pos[0] * 9.0 + pos[1] * 7.0 + pos[2] * 11.0).sin()
}

fn find_exact_split_radius(
    centre: [f32; 3],
    velocity: [f32; 3],
    transform: &DomainTransform,
) -> f32 {
    for radius in [
        0.5_f32, 0.25, 0.125, 0.0625, 0.75, 0.1, 0.05, 0.2, 0.4, 0.3, 0.6, 1.0, 0.8, 0.02, 0.01,
        0.15, 0.9, 0.7, 0.35, 0.12, 0.08, 0.04, 0.03, 0.025, 0.015, 0.0075,
    ] {
        let sphere = BallisticSphere {
            centre,
            velocity,
            radius,
        };
        let mut probe = FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        append_ballistic_spheres(&mut probe, &[sphere], transform).unwrap();
        let (v_end, i_end, split) = split_trailing_ballistic_spheres(&probe, transform, true);
        if v_end == 3 && i_end == 3 && split.len() == 1 {
            return radius;
        }
    }
    panic!("no exact-splittable radius found for centre {centre:?}");
}

fn duplicate_per_drop(values: &[f32], stride: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len() * stride);
    for &value in values {
        out.extend(std::iter::repeat_n(value, stride));
    }
    out
}

fn build_v1_sequence(dir: &Path, spray_stride: usize) -> V1Fixture {
    let tilted = DomainTransform::from_euler_xyz([10.0, -5.0, 2.0], [0.4, -0.2, 0.7]).unwrap();
    let n = 12usize;
    let mut positions = Vec::new();
    let mut velocities = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let x = 0.2 + i as f32 * 0.05;
            let y = 0.1 + j as f32 * 0.04;
            let z = 0.8 + 0.08 * (x * 4.0).sin() * (y * 5.0).cos();
            positions.push([x, y, z]);
            velocities.push([0.25 * (x * 3.0).sin(), -0.125, 0.5 * (y * 2.0).cos()]);
        }
    }
    let mut indices = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as u32;
            let b = a + 1;
            let c = a + n as u32 + 1;
            let d = a + n as u32;
            indices.extend([a, b, c, a, c, d]);
        }
    }
    let normals = compute_normals_with_fallback(&positions, &indices, [0.0, 0.0, 1.0]).unwrap();
    let mut mesh = FluidMesh {
        positions,
        normals,
        velocities,
        indices,
        ..Default::default()
    };
    let mc_vertices = mesh.vertex_count();

    let mut spheres = Vec::new();
    for i in 0..25usize {
        let centre = [
            1.25 + 0.5 * (i % 5) as f32,
            1.5 + 0.75 * (i / 5) as f32,
            2.0 + 0.25 * (i % 3) as f32,
        ];
        let velocity = [0.25 * (i % 3) as f32, -0.5 * (i % 4) as f32, 0.375];
        let radius = find_exact_split_radius(centre, velocity, &tilted);
        spheres.push(BallisticSphere {
            centre,
            velocity,
            radius,
        });
    }
    append_ballistic_spheres(&mut mesh, &spheres, &tilted).unwrap();
    let inferred = infer_trailing_sphere_transform(&mesh).expect("trailing tilted sphere");
    for shell_normal in [[0.0_f32, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        let expected = tilted.dir_local_to_world(shell_normal);
        let got = inferred.dir_local_to_world(shell_normal);
        for axis in 0..3 {
            assert!((expected[axis] - got[axis]).abs() < 1e-2);
        }
    }
    let expanded_vertices = mesh.vertex_count();
    let expanded_triangles = mesh.triangle_count();
    let foam_density: Vec<f32> = mesh
        .positions
        .iter()
        .map(|&p| smooth_scalar_at(p))
        .collect();
    let liquid_scalars = encode_scalars_v1_bytes(
        1,
        expanded_vertices,
        &[
            ("foam_density", foam_density),
            ("foam_edge", vec![0.0_f32; expanded_vertices]),
        ],
    )
    .unwrap();
    let liquid_bytes = write_bfluid_v1_bytes(&BfluidFrame {
        frame: 1,
        mesh,
        whitewater: Vec::new(),
    })
    .unwrap();

    let mut drops = Vec::new();
    let mut film_radius = Vec::new();
    let mut fog_radius = Vec::new();
    let mut wall_limit = Vec::new();
    for i in 0..100usize {
        let t = i as f32;
        let radius = 0.001 + (i % 5) as f32 * 0.0002;
        drops.push(GpuWhitewater {
            pos_life: [
                0.1 + 0.007 * t,
                0.2 + 0.003 * (t * 1.7).sin(),
                0.6 + 0.002 * (t * 0.9).cos(),
                1.0,
            ],
            vel_kind: [0.5 * t.sin(), -0.25, 0.75 * (t * 0.5).cos(), (i % 3) as f32],
            meta: [radius, 2.0, 0.5, i as f32],
        });
        film_radius.push(radius);
        fog_radius.push(if i.is_multiple_of(4) {
            0.0
        } else {
            0.25 * radius
        });
        wall_limit.push(2.0 * radius);
    }
    let spray_scalars = encode_scalars_v1_bytes(
        1,
        drops.len() * spray_stride,
        &[
            (
                "film_radius",
                duplicate_per_drop(&film_radius, spray_stride),
            ),
            ("fog_radius", duplicate_per_drop(&fog_radius, spray_stride)),
            ("wall_limit", duplicate_per_drop(&wall_limit, spray_stride)),
        ],
    )
    .unwrap();
    let spray_bytes = write_bfluid_v1_bytes(&BfluidFrame {
        frame: 1,
        mesh: FluidMesh::default(),
        whitewater: drops.clone(),
    })
    .unwrap();
    let spray_triangles = match spray_stride {
        6 => drops.len() * 8,
        42 => drops.len() * Surface::DROPLET_TRIANGLES,
        other => panic!("unsupported legacy spray stride {other}"),
    };

    fs::write(dir.join("frame_0001.bfluid"), &liquid_bytes).unwrap();
    fs::write(dir.join("frame_0001.scalars"), &liquid_scalars).unwrap();
    fs::write(dir.join("spray_0001.bfluid"), &spray_bytes).unwrap();
    fs::write(dir.join("spray_0001.scalars"), &spray_scalars).unwrap();
    let manifest = json!({
        "version": 9,
        "recipe": "cache-v2-fixture",
        "frame_start": 1,
        "frame_end": 1,
        "output": {
            "layers": ["liquid", "spray"],
            "preroll": 0,
            "stride": 1,
            "include_velocity": true,
            "no_mesh": false,
            "sidecar": null,
        },
        "fps": 24.0,
        "resolution": [64, 64, 64],
        "domain_min": [0.0, 0.0, 0.0],
        "domain_max": [1.0, 1.0, 1.0],
        "thin_film": null,
        "shallow_water": null,
        "foam": serde_json::to_value(FoamConfig::default()).unwrap(),
        "layers": {
            "liquid": [{
                "frame": 1,
                "vertices": expanded_vertices,
                "triangles": expanded_triangles,
                "bytes": liquid_bytes.len(),
                "blake3": blake3::hash(&liquid_bytes).to_hex().to_string(),
                "scalars": {
                    "bytes": liquid_scalars.len(),
                    "blake3": blake3::hash(&liquid_scalars).to_hex().to_string(),
                },
            }],
            "spray": [{
                "frame": 1,
                "vertices": drops.len() * spray_stride,
                "triangles": spray_triangles,
                "bytes": spray_bytes.len(),
                "blake3": blake3::hash(&spray_bytes).to_hex().to_string(),
                "scalars": {
                    "bytes": spray_scalars.len(),
                    "blake3": blake3::hash(&spray_scalars).to_hex().to_string(),
                },
            }],
        },
    });
    let seq: Sequence = serde_json::from_value(manifest).unwrap();
    seq.seal(dir).unwrap();
    V1Fixture {
        drops,
        drop_fields: [film_radius, fog_radius, wall_limit],
        liquid_vertices: expanded_vertices,
        liquid_triangles: expanded_triangles,
        liquid_mc_vertices: mc_vertices,
        liquid_scalar_bytes: liquid_scalars.len(),
        spray_scalar_bytes: spray_scalars.len(),
        spray_stride,
    }
}

fn copy_dir_flat(src: &Path, dst: &Path) {
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), dst.join(entry.file_name())).unwrap();
    }
}

fn assert_scalar_matches(got: f32, orig: f32, lossless: bool, label: &str) {
    if lossless {
        assert_eq!(got.to_bits(), orig.to_bits(), "{label}: {got} vs {orig}");
    } else if orig == 0.0 {
        assert_eq!(got, 0.0, "{label}: expected zero");
    } else {
        assert!(got > 0.0, "{label}: {orig} underflowed to {got}");
        assert!(got <= orig, "{label}: {orig} rounded upward to {got}");
        assert!(
            (orig - got).abs() / orig < 2.0e-3,
            "{label}: relative error for {orig} -> {got}"
        );
    }
}

fn check_playback(
    dir: &Path,
    seq: &Sequence,
    fixture: &V1Fixture,
    lossless: bool,
    expect_v2_scalars: bool,
) {
    let drops = fixture.drops.len();
    let spray_scalar_bytes = fs::read(dir.join("spray_0001.scalars")).unwrap();
    let (version, frame, vertices, columns) = read_scalars_header(&spray_scalar_bytes).unwrap();
    assert_eq!(
        version,
        if expect_v2_scalars {
            SCALAR_VERSION_V2
        } else {
            SCALAR_VERSION_V1
        }
    );
    assert_eq!(frame, 1);
    if expect_v2_scalars {
        assert_eq!(vertices, drops);
        assert_eq!(columns, 3);
    } else {
        assert_eq!(vertices, drops * fixture.spray_stride);
    }

    let spray: Surface = seq.load(dir, Layer::Spray, 1).unwrap();
    assert_eq!(spray.mesh.vertex_count(), drops * Surface::DROPLET_VERTICES);
    assert_eq!(
        spray.mesh.triangle_count(),
        drops * Surface::DROPLET_TRIANGLES
    );
    for (name, orig) in [
        ("film_radius", &fixture.drop_fields[0]),
        ("fog_radius", &fixture.drop_fields[1]),
        ("wall_limit", &fixture.drop_fields[2]),
    ] {
        let column = &spray.scalars.iter().find(|(k, _)| *k == name).unwrap().1;
        assert_eq!(column.len(), drops * Surface::DROPLET_VERTICES);
        for (drop_idx, &orig_value) in orig.iter().enumerate() {
            let base = drop_idx * Surface::DROPLET_VERTICES;
            let group = &column[base..base + Surface::DROPLET_VERTICES];
            let first = group[0];
            assert_scalar_matches(first, orig_value, lossless, name);
            for value in &group[1..] {
                assert_eq!(value.to_bits(), first.to_bits(), "{name}: 42x expansion");
            }
        }
    }

    let cloud: Surface = seq.load_spray_points(dir, 1).unwrap();
    assert_eq!(cloud.mesh.vertex_count(), drops);
    assert_eq!(cloud.mesh.triangle_count(), 0);
    for (name, orig) in [
        ("film_radius", &fixture.drop_fields[0]),
        ("fog_radius", &fixture.drop_fields[1]),
        ("wall_limit", &fixture.drop_fields[2]),
    ] {
        let column = &cloud.scalars.iter().find(|(k, _)| *k == name).unwrap().1;
        assert_eq!(column.len(), drops);
        for (i, &orig_value) in orig.iter().enumerate() {
            assert_scalar_matches(column[i], orig_value, lossless, name);
        }
    }

    let liquid: Surface = seq.load(dir, Layer::Liquid, 1).unwrap();
    assert_eq!(liquid.mesh.vertex_count(), fixture.liquid_vertices);
    assert_eq!(liquid.mesh.triangle_count(), fixture.liquid_triangles);
    let foam_density = &liquid
        .scalars
        .iter()
        .find(|(k, _)| *k == "foam_density")
        .unwrap()
        .1;
    let foam_edge = &liquid
        .scalars
        .iter()
        .find(|(k, _)| *k == "foam_edge")
        .unwrap()
        .1;
    assert_eq!(foam_density.len(), fixture.liquid_vertices);
    assert_eq!(foam_edge.len(), fixture.liquid_vertices);
    assert!(foam_edge.iter().all(|v| v.to_bits() == 0));
    for (i, (&position, &got)) in liquid
        .mesh
        .positions
        .iter()
        .zip(foam_density)
        .take(fixture.liquid_mc_vertices)
        .enumerate()
    {
        let expected = smooth_scalar_at(position);
        if lossless {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "foam_density[{i}] desynced from reordered position {}: {got} vs {expected}",
                position[0]
            );
        } else {
            assert!(
                (got - expected).abs() <= 0.01,
                "foam_density[{i}] desynced from reordered position: {got} vs {expected}"
            );
        }
    }
}

#[test]
fn repack_sequence_dir_v1_to_v2_preserves_alignment_and_reseals() {
    let base = tempdir().unwrap();
    let fixture = build_v1_sequence(base.path(), 42);
    assert!(base.path().join(MANIFEST).is_file());
    let seq = Sequence::open(base.path()).unwrap();
    seq.verify(base.path(), None).unwrap();

    let summary = seq.summary();
    assert_eq!(
        summary["liquid"]["scalar_bytes"].as_u64().unwrap() as usize,
        fixture.liquid_scalar_bytes
    );
    assert_eq!(
        summary["spray"]["scalar_bytes"].as_u64().unwrap() as usize,
        fixture.spray_scalar_bytes
    );
    let summarized: u64 = ["liquid", "spray"]
        .iter()
        .map(|name| summary[*name]["bytes"].as_u64().unwrap())
        .sum();
    assert_eq!(summarized, seq.file_totals().1 as u64);

    let tilted = DomainTransform::from_euler_xyz([10.0, -5.0, 2.0], [0.4, -0.2, 0.7]).unwrap();

    for reorder_mesh in [true, false] {
        let dir = tempdir().unwrap();
        copy_dir_flat(base.path(), dir.path());
        let options = RepackOptions {
            compression: CacheCompression::Lossless,
            pos_step: None,
            surface_scale: None,
            transform: Some(tilted),
            reorder_mesh,
        };
        let report: RepackReport = repack_sequence_dir(dir.path(), &options).unwrap();
        assert_eq!(report.frames_repacked, 2);
        assert_eq!(report.scalar_files_repacked, 2);
        assert_eq!(report.spheres_extracted, 25);
        assert!(report.bytes_after < report.bytes_before);
        let seq = Sequence::open(dir.path()).unwrap();
        seq.verify(dir.path(), None).unwrap();
        assert_eq!(
            read_scalars_header_version(&dir.path().join("spray_0001.scalars")),
            SCALAR_VERSION_V2
        );
        check_playback(dir.path(), &seq, &fixture, true, true);
    }

    let visual = tempdir().unwrap();
    copy_dir_flat(base.path(), visual.path());
    let options = RepackOptions::default();
    assert_eq!(options.compression, CacheCompression::VisuallyLossless);
    assert!(options.transform.is_none());
    let report = repack_sequence_dir(visual.path(), &options).unwrap();
    assert_eq!(report.frames_repacked, 2);
    assert_eq!(report.scalar_files_repacked, 2);
    assert_eq!(report.spheres_extracted, 25);
    assert!(report.bytes_after < report.bytes_before);
    let seq = Sequence::open(visual.path()).unwrap();
    seq.verify(visual.path(), None).unwrap();
    assert_eq!(
        read_scalars_header(&fs::read(visual.path().join("spray_0001.scalars")).unwrap())
            .unwrap()
            .2,
        fixture.drops.len()
    );
    check_playback(visual.path(), &seq, &fixture, false, true);

    // Repacking an already-v2 sequence is idempotent and remains valid.
    let lossless_again = tempdir().unwrap();
    copy_dir_flat(base.path(), lossless_again.path());
    let again_options = RepackOptions {
        compression: CacheCompression::Lossless,
        pos_step: None,
        surface_scale: None,
        transform: Some(tilted),
        reorder_mesh: true,
    };
    let first = repack_sequence_dir(lossless_again.path(), &again_options).unwrap();
    assert_eq!(first.spheres_extracted, 25);
    let second = repack_sequence_dir(lossless_again.path(), &again_options).unwrap();
    assert_eq!(second.frames_repacked, 0);
    assert_eq!(second.scalar_files_repacked, 0);
    assert_eq!(second.spheres_extracted, 0);
    let seq = Sequence::open(lossless_again.path()).unwrap();
    seq.verify(lossless_again.path(), None).unwrap();
    check_playback(lossless_again.path(), &seq, &fixture, true, true);

    // Legacy 42x and 6x octa spray scalar caches remain readable.
    for stride in [42usize, 6] {
        let legacy = tempdir().unwrap();
        let legacy_fixture = build_v1_sequence(legacy.path(), stride);
        let seq = Sequence::open(legacy.path()).unwrap();
        seq.verify(legacy.path(), None).unwrap();
        check_playback(legacy.path(), &seq, &legacy_fixture, true, false);
    }
}

fn read_scalars_header_version(path: &Path) -> u32 {
    read_scalars_header(&fs::read(path).unwrap()).unwrap().0
}

// ---------------------------------------------------------------------------
// 9. Meshing configuration, closing defaults and CPU QEM simplification
// ---------------------------------------------------------------------------

#[test]
fn meshing_config_closing_and_simplify_defaults_and_cpu_qem() {
    let mut config = MeshingConfig {
        closing_iters: None,
        sdf_smoothing_iters: 3,
        ..MeshingConfig::default()
    };
    assert_eq!(config.effective_closing_iters(), 2);
    config.sdf_smoothing_iters = 0;
    assert_eq!(config.effective_closing_iters(), 0);
    config.closing_iters = Some(2);
    assert_eq!(config.effective_closing_iters(), 2);
    config.sdf_smoothing_iters = 3;
    config.closing_iters = Some(0);
    assert_eq!(config.effective_closing_iters(), 0);
    config.sdf_smoothing_iters = 0;
    config.closing_iters = Some(1);
    assert_eq!(config.effective_closing_iters(), 1);

    let default_json = serde_json::to_value(MeshingConfig::default()).unwrap();
    let object = default_json.as_object().unwrap();
    assert!(!object.contains_key("closing_iters"));
    assert!(!object.contains_key("cull_interior_cavities"));
    assert!(!object.contains_key("simplify_error_voxels"));
    let reparsed: MeshingConfig = serde_json::from_value(default_json).unwrap();
    assert_eq!(reparsed, MeshingConfig::default());

    let mut invalid = MeshingConfig::default();
    for bad in [-1.0_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        invalid.simplify_error_voxels = bad;
        assert!(matches!(
            invalid.validate(),
            Err(FluidError::InvalidConfig(_))
        ));
    }
    invalid.simplify_error_voxels = 1000.0;
    assert!(invalid.validate().is_ok());

    let n = 28usize;
    let mut positions = Vec::new();
    let mut velocities = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let x = i as f32 / n as f32;
            let y = j as f32 / n as f32;
            let z = 0.001 * (x * TAU).sin() * (y * TAU).sin();
            positions.push([x, y, z]);
            velocities.push([0.0; 3]);
        }
    }
    let mut indices = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as u32;
            let b = a + 1;
            let c = a + n as u32 + 1;
            let d = a + n as u32;
            indices.extend([a, b, c, a, c, d]);
        }
    }
    let mut mesh = FluidMesh {
        positions,
        velocities,
        indices,
        ..Default::default()
    };
    mesh.recompute_normals();
    assert_eq!(mesh.vertex_count(), (n + 1) * (n + 1));
    let before = mesh.triangle_count();
    assert_eq!(before, 2 * n * n);
    mesh.simplify_absolute(0.02).unwrap();
    assert!(
        mesh.triangle_count() < before,
        "QEM did not reduce triangles: {} -> {}",
        before,
        mesh.triangle_count()
    );
    assert!(mesh.triangle_count() > 0);
    assert_eq!(mesh.positions.len(), mesh.normals.len());
    assert_eq!(mesh.positions.len(), mesh.velocities.len());
    assert!(mesh.indices.len().is_multiple_of(3));
    for &index in &mesh.indices {
        assert!((index as usize) < mesh.vertex_count());
    }
    for normal in &mesh.normals {
        assert!(normal.iter().all(|v| v.is_finite()));
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!((length - 1.0).abs() < 1e-3, "normal length {length}");
    }
    let mut bad = FluidMesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        velocities: vec![[0.0; 3]; 3],
        indices: vec![0, 1, 2],
        ..Default::default()
    };
    assert!(matches!(
        bad.simplify_absolute(-1.0).unwrap_err(),
        FluidError::InvalidConfig(_)
    ));
}

// ---------------------------------------------------------------------------
#[test]
fn smooth_ballistic_sphere_template_is_closed_manifold_and_volume_preserving() {
    use ba_fluid_gpu::mesher::{
        SMOOTH_BALLISTIC_SPHERE_TRIANGLES, SMOOTH_BALLISTIC_SPHERE_VERTICES,
        smooth_ballistic_sphere_template,
    };
    let tpl = smooth_ballistic_sphere_template();
    assert_eq!(tpl.positions.len(), SMOOTH_BALLISTIC_SPHERE_VERTICES);
    assert_eq!(tpl.indices.len(), SMOOTH_BALLISTIC_SPHERE_TRIANGLES * 3);
    assert_eq!(tpl.edges.len(), 1920);
    // Euler characteristic V - E + F = 2 for a closed genus-0 sphere.
    assert_eq!(
        tpl.positions.len() as isize - tpl.edges.len() as isize
            + SMOOTH_BALLISTIC_SPHERE_TRIANGLES as isize,
        2
    );
    for p in &tpl.positions {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-6, "non-unit vertex/normal {p:?}");
    }
    let mesh = FluidMesh {
        positions: tpl.positions.clone(),
        normals: tpl.positions.clone(),
        velocities: vec![[0.0; 3]; tpl.positions.len()],
        indices: tpl.indices.clone(),
        ..FluidMesh::default()
    };
    assert_eq!(mesh.open_boundary_stats(), (0, 0));
    let vol = mesh.signed_volume();
    assert!(vol > 0.0 && (vol - tpl.unit_volume).abs() < 1e-12);
    let analytic_unit = (4.0 / 3.0) * std::f64::consts::PI;
    assert!(tpl.unit_volume < analytic_unit && tpl.unit_volume > 0.99 * analytic_unit);

    let s = BallisticSphere {
        centre: [1.25, -0.5, 0.75],
        radius: 0.0065,
        velocity: [1.0, -2.0, 3.0],
    };
    let r_true = s.true_radius();
    let r_inst = s.smooth_instance_radius();
    assert!(r_true < r_inst && r_inst < s.radius, "{r_true} < {r_inst} < {}", s.radius);
    let mut expanded = FluidMesh::default();
    ba_fluid_gpu::mesher::append_ballistic_spheres(&mut expanded, &[s], &DomainTransform::identity())
        .unwrap();
    let vol_42 = expanded.signed_volume();
    let vol_inst = tpl.unit_volume * f64::from(r_inst).powi(3);
    assert!(
        ((vol_inst - vol_42) / vol_42).abs() < 1e-5,
        "volume mismatch: inst={vol_inst} vs 42v={vol_42}"
    );
}

#[test]
fn cull_interior_cavities_drops_only_closed_negative_shells_bit_exact() {
    let push_tet = |mesh: &mut FluidMesh, origin: [f32; 3], scale: f32, inward: bool, tag: f32| {
        let base = mesh.positions.len() as u32;
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        for (k, p) in pts.into_iter().enumerate() {
            mesh.positions.push([
                origin[0] + p[0] * scale,
                origin[1] + p[1] * scale,
                origin[2] + p[2] * scale,
            ]);
            // Distinct non-unit-aligned bit patterns to verify normals/velocities are untouched.
            mesh.normals.push([tag + k as f32 * 0.125, -0.375, 0.8125]);
            mesh.velocities.push([tag * 2.0, k as f32 * -0.5, 1.333_333_4]);
        }
        // Outward-wound unit tetrahedron faces (positive signed volume = 1/6).
        let faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        for [a, b, c] in faces {
            if inward {
                mesh.indices.extend([base + a, base + c, base + b]);
            } else {
                mesh.indices.extend([base + a, base + b, base + c]);
            }
        }
    };

    let mut mesh = FluidMesh::default();
    // 0: exterior shell (keep)
    push_tet(&mut mesh, [-2.0, -2.0, -2.0], 10.0, false, 1.0);
    // 1: closed inward cavity inside shell (cull)
    push_tet(&mut mesh, [0.5, 0.5, 0.5], 0.25, true, 2.0);
    // 2: tiny outward tendril/droplet (keep)
    push_tet(&mut mesh, [12.0, 0.0, 0.0], 0.01, false, 3.0);
    // 3: tiny closed inward cavity far from origin (cull; tests origin-shifted volume)
    push_tet(&mut mesh, [10_000.0, -5_000.0, 2_500.0], 0.005, true, 4.0);
    // 4: open 4-triangle shell with negative signed volume (keep: has boundary edges)
    let open_base = mesh.positions.len() as u32;
    for (k, p) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ]
    .into_iter()
    .enumerate()
    {
        mesh.positions.push([50.0 + p[0], p[1], p[2]]);
        mesh.normals.push([5.0, k as f32, -0.25]);
        mesh.velocities.push([-5.0, 0.25, k as f32]);
    }
    for [a, b, c] in [[0, 1, 2], [0, 3, 1], [1, 3, 2], [1, 4, 2]] {
        mesh.indices.extend([open_base + a, open_base + b, open_base + c]);
    }
    // 5: non-manifold inward tet with a duplicate face (keep: edge count != 2)
    let nm_base = mesh.positions.len() as u32;
    push_tet(&mut mesh, [-50.0, 0.0, 0.0], 1.0, true, 6.0);
    mesh.indices.extend([nm_base, nm_base + 1, nm_base + 2]);

    // Build expected surviving mesh directly (components 0, 2, 4, 5) with exact bits.
    let mut expected = FluidMesh::default();
    push_tet(&mut expected, [-2.0, -2.0, -2.0], 10.0, false, 1.0);
    push_tet(&mut expected, [12.0, 0.0, 0.0], 0.01, false, 3.0);
    let eo = expected.positions.len() as u32;
    for (k, p) in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ]
    .into_iter()
    .enumerate()
    {
        expected.positions.push([50.0 + p[0], p[1], p[2]]);
        expected.normals.push([5.0, k as f32, -0.25]);
        expected.velocities.push([-5.0, 0.25, k as f32]);
    }
    for [a, b, c] in [[0, 1, 2], [0, 3, 1], [1, 3, 2], [1, 4, 2]] {
        expected.indices.extend([eo + a, eo + b, eo + c]);
    }
    let enm = expected.positions.len() as u32;
    push_tet(&mut expected, [-50.0, 0.0, 0.0], 1.0, true, 6.0);
    expected.indices.extend([enm, enm + 1, enm + 2]);

    assert_eq!(mesh.cull_interior_cavities(), 2);
    let bits = |v: &[[f32; 3]]| -> Vec<[u32; 3]> { v.iter().map(|a| a.map(f32::to_bits)).collect() };
    assert_eq!(bits(&mesh.positions), bits(&expected.positions));
    assert_eq!(bits(&mesh.normals), bits(&expected.normals));
    assert_eq!(bits(&mesh.velocities), bits(&expected.velocities));
    assert_eq!(mesh.indices, expected.indices);
    // Idempotent.
    assert_eq!(mesh.cull_interior_cavities(), 0);
}

// 10. GPU capture / spray tessellation skip / decoupled closing and QEM
// ---------------------------------------------------------------------------

const GPU_H: f32 = 1.0 / 64.0;

fn gpu_ball_domain(closing_iters: Option<u32>, simplify_error_voxels: f32) -> DomainConfig {
    let mut domain = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [32, 32, 32],
        domain_min: [0.0; 3],
        domain_max: [32.0 * 2.0 * GPU_H; 3],
        ..Default::default()
    };
    domain.liquid.v6 = true;
    domain.liquid.max_particles = 100_000;
    domain.liquid.narrow_band = Some(true);
    domain.liquid.whitewater.enabled = false;
    domain.liquid.foam.enabled = false;
    domain.meshing.sdf_smoothing_iters = 0;
    domain.meshing.closing_iters = closing_iters;
    domain.meshing.taubin_iters = 0;
    domain.meshing.simplify_error_voxels = simplify_error_voxels;
    domain.meshing.max_vertices = 200_000;
    domain.meshing.max_triangles = 400_000;
    domain.memory_budget.max_vram_bytes = 16 << 30;
    domain
}

fn gpu_ball_particles() -> Vec<GpuParticle> {
    let centre = 32.0_f32;
    let radius = 14i32;
    let volume = GPU_H * GPU_H * GPU_H;
    let mut out = Vec::new();
    for z in -radius..=radius {
        for y in -radius..=radius {
            for x in -radius..=radius {
                if x * x + y * y + z * z <= radius * radius {
                    let p = [centre + x as f32, centre + y as f32, centre + z as f32];
                    out.push(GpuParticle {
                        pos_mass: [p[0] * GPU_H, p[1] * GPU_H, p[2] * GPU_H, 1000.0 * volume],
                        vel_vol: [0.0, 0.0, 0.0, volume],
                        c2_flags: [0.0, 0.0, 0.0, f32::from_bits(1)],
                        ..Default::default()
                    });
                }
            }
        }
    }
    out
}

fn assert_clean_mesh(mesh: &FluidMesh) {
    assert!(!mesh.is_empty(), "mesh must contain triangles");
    assert!(!mesh.vertex_overflow && !mesh.triangle_overflow);
    assert_eq!(mesh.positions.len(), mesh.normals.len());
    assert_eq!(mesh.positions.len(), mesh.velocities.len());
    assert!(mesh.indices.len().is_multiple_of(3));
    for p in &mesh.positions {
        assert!(p.iter().all(|v| v.is_finite()), "non-finite position {p:?}");
    }
    for v in &mesh.velocities {
        assert!(
            v.iter().all(|value| value.is_finite()),
            "non-finite velocity {v:?}"
        );
    }
    for &index in &mesh.indices {
        assert!(
            (index as usize) < mesh.vertex_count(),
            "index {index} out of bounds"
        );
    }
    for normal in &mesh.normals {
        assert!(
            normal.iter().all(|v| v.is_finite()),
            "non-finite normal {normal:?}"
        );
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!(
            (length - 1.0).abs() < 1e-2,
            "non-unit normal length {length}"
        );
    }
}

fn splash_config() -> DomainConfig {
    let mut liquid = LiquidConfig::from_preset(LiquidPreset::Water);
    liquid.v6 = true;
    liquid.max_particles = 4096;
    liquid.narrow_band = Some(true);
    liquid.pressure_iters = 8;
    liquid.surface_particles_per_cell = 4;
    liquid.whitewater = WhitewaterConfig {
        enabled: true,
        max_particles: 24_000,
        velocity_threshold: 0.8,
        crest_threshold: 0.1,
        lifetime_s: 5.0,
        radius_min_m: 0.0002,
        radius_max_m: 0.003,
        ..WhitewaterConfig::default()
    };
    liquid.foam = FoamConfig {
        enabled: true,
        nucleation_rate: 32.0,
        trapped_air_rate: 64.0,
        bubble_radius_mm: 2.0,
        crest_threshold: 0.1,
        ..FoamConfig::default()
    };
    DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [24, 24, 24],
        domain_min: [0.0; 3],
        domain_max: [0.24; 3],
        fps: 120.0,
        liquid,
        meshing: MeshingConfig {
            sdf_smoothing_iters: 1,
            taubin_iters: 1,
            max_vertices: 200_000,
            max_triangles: 400_000,
            ..MeshingConfig::default()
        },
        ..DomainConfig::default()
    }
}

#[test]
fn gpu_capture_without_spray_tessellation_and_decoupled_closing_and_qem() {
    let Some(ctx) =
        acquire_gpu("gpu_capture_without_spray_tessellation_and_decoupled_closing_and_qem")
    else {
        return;
    };

    let mut session = FluidSession::new();
    session.init_domain(splash_config()).unwrap();
    session
        .add_emitter(LiquidEmitter {
            id: "splash".to_string(),
            shape: LiquidEmitterShape::Box {
                min: [0.08, 0.08, 0.10],
                max: [0.16, 0.16, 0.18],
            },
            initial_velocity: [0.8, -1.5, -4.5],
            continuous: false,
            particles_per_cell: 4,
            start_frame: 0,
            end_frame: Some(0),
            jitter: 0.5,
            enabled: true,
            keyframes: Vec::new(),
            phase: None,
        })
        .unwrap();
    let mut drops_seen = 0usize;
    for _ in 0..12 {
        session.step_frame().unwrap();
        drops_seen = session.read_whitewater().unwrap().len();
        if drops_seen > 0 {
            break;
        }
    }
    assert!(drops_seen > 0, "splash produced no whitewater drops");

    let dir = tempdir().unwrap();
    let mut seq = Sequence::new(
        &session,
        1,
        1,
        Output {
            layers: Some(vec![Layer::Liquid, Layer::Spray]),
            ..Output::default()
        },
    )
    .unwrap();
    let liquid_surface = seq
        .capture(&mut session, Layer::Liquid, 1, Some(dir.path()))
        .unwrap()
        .unwrap();
    assert!(!liquid_surface.mesh.is_empty());
    let spray_surface = seq
        .capture_with_options(&mut session, Layer::Spray, 1, Some(dir.path()), false)
        .unwrap()
        .unwrap();
    assert_eq!(spray_surface.mesh.triangle_count(), 0);
    let drop_count = spray_surface.mesh.vertex_count();
    assert!(drop_count > 0);

    seq.seal(dir.path()).unwrap();
    let seq = Sequence::open(dir.path()).unwrap();
    seq.verify(dir.path(), None).unwrap();

    let spray_scalar_bytes = fs::read(dir.path().join("spray_0001.scalars")).unwrap();
    assert_eq!(
        read_scalars_header(&spray_scalar_bytes).unwrap(),
        (SCALAR_VERSION_V2, 1, drop_count, 3)
    );
    let frame_bytes = fs::read(dir.path().join("frame_0001.bfluid")).unwrap();
    assert_eq!(
        read_bfluid_header(&frame_bytes).unwrap().version,
        BFLUID_VERSION_V2
    );
    let loaded = seq.load(dir.path(), Layer::Spray, 1).unwrap();
    assert_eq!(
        loaded.mesh.vertex_count(),
        drop_count * Surface::DROPLET_VERTICES
    );
    assert_eq!(
        loaded.mesh.triangle_count(),
        drop_count * Surface::DROPLET_TRIANGLES
    );
    let cloud = seq.load_spray_points(dir.path(), 1).unwrap();
    assert_eq!(cloud.mesh.vertex_count(), drop_count);
    assert_eq!(cloud.mesh.triangle_count(), 0);

    // Decoupled morphological closing with sdf_smoothing_iters = 0.
    let particles = gpu_ball_particles();
    let buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cache-v2-ball"),
            contents: bytemuck::cast_slice(&particles),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let extract = |closing: Option<u32>, simplify: f32| -> FluidMesh {
        let domain = gpu_ball_domain(closing, simplify);
        let mut mesher = GpuMesher::new(ctx.clone(), domain).unwrap();
        mesher.extract(&buffer, particles.len() as u32).unwrap()
    };

    let mesh0 = extract(Some(0), 0.0);
    let mesh1 = extract(Some(1), 0.0);
    let mesh2 = extract(Some(2), 0.0);
    for mesh in [&mesh0, &mesh1, &mesh2] {
        assert_clean_mesh(mesh);
        assert_eq!(mesh.open_boundary_stats(), (0, 0));
    }
    assert!(
        mesh2.positions != mesh0.positions
            || mesh2.indices != mesh0.indices
            || mesh2.vertex_count() != mesh0.vertex_count()
            || mesh2.triangle_count() != mesh0.triangle_count(),
        "Some(2) closing must modify the extracted mesh"
    );

    let plain = extract(Some(0), 0.0);
    let simplified = extract(Some(0), 0.5);
    assert_clean_mesh(&simplified);
    assert!(
        simplified.triangle_count() < plain.triangle_count(),
        "simplify_error_voxels=0.5 must reduce triangles: {} vs {}",
        simplified.triangle_count(),
        plain.triangle_count()
    );
}

// ---------------------------------------------------------------------------
// 11. Regression tests from independent review
// ---------------------------------------------------------------------------

#[test]
fn review_regressions_normals_underflow_overflow_and_repack() {
    // H3: Quantized sliver triangle must never flip shading normals 180 deg.
    let sliver = BfluidFrame {
        frame: 1,
        mesh: FluidMesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.5],
                [0.0, 2051.0 / 4096.0, 4103.0 / 16384.0],
            ],
            normals: vec![[1.0, 0.0, 0.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            ..FluidMesh::default()
        },
        whitewater: vec![],
    };
    let sliver_bytes = write_bfluid_v2_bytes(
        &sliver,
        &[],
        &BfluidWriteOptions {
            compression: CacheCompression::VisuallyLossless,
            pos_step: Some(1.0 / 1024.0),
            ..Default::default()
        },
    )
    .unwrap();
    let sliver_dec = read_bfluid_bytes(&sliver_bytes).unwrap();
    for n in &sliver_dec.mesh.normals {
        assert!(n[0] > 0.9999, "sliver normal flipped: {n:?}");
    }

    // H3 sparse override path: mostly well-shaped mesh + one flipped sliver.
    let mut mixed_mesh = {
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        for y in 0..8u32 {
            for x in 0..8u32 {
                positions.push([2.0 + x as f32 * 0.1, y as f32 * 0.1, 0.0]);
            }
        }
        for y in 0..7u32 {
            for x in 0..7u32 {
                let i = y * 8 + x;
                indices.extend([i, i + 1, i + 9, i, i + 9, i + 8]);
            }
        }
        let n = positions.len();
        FluidMesh {
            positions,
            normals: vec![[0.0, 0.0, 1.0]; n],
            velocities: vec![[0.0; 3]; n],
            indices,
            ..FluidMesh::default()
        }
    };
    let base_v = mixed_mesh.positions.len() as u32;
    mixed_mesh.positions.extend([
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.5],
        [0.0, 2051.0 / 4096.0, 4103.0 / 16384.0],
    ]);
    mixed_mesh.normals.extend([[1.0, 0.0, 0.0]; 3]);
    mixed_mesh.velocities.extend([[0.0; 3]; 3]);
    mixed_mesh.indices.extend([base_v, base_v + 1, base_v + 2]);
    let mixed_bytes = write_bfluid_v2_bytes(
        &BfluidFrame {
            frame: 2,
            mesh: mixed_mesh,
            whitewater: vec![],
        },
        &[],
        &BfluidWriteOptions {
            compression: CacheCompression::VisuallyLossless,
            pos_step: Some(1.0 / 1024.0),
            ..Default::default()
        },
    )
    .unwrap();
    let mixed_hdr = read_bfluid_header(&mixed_bytes).unwrap();
    assert_ne!(mixed_hdr.flags & BFLUID_V2_FLAG_RECOMPUTE_NORMALS, 0);
    assert_ne!(mixed_hdr.flags & BFLUID_V2_FLAG_NORMAL_OVERRIDES, 0);
    let mixed_dec = read_bfluid_bytes(&mixed_bytes).unwrap();
    for n in &mixed_dec.mesh.normals[base_v as usize..] {
        assert!(n[0] > 0.9999, "sparse override normal flipped: {n:?}");
    }

    // M2: Tiny positive film_radius must never underflow to 0.0 (which would
    // make droplets_with_limits fall back to the full whitewater radius).
    let film = vec![2.0e-16_f32, 5.3e-4_f32];
    let enc_film = encode_scalars_v2_bytes(
        1,
        2,
        &[("film_radius", film.clone())],
        CacheCompression::VisuallyLossless,
    )
    .unwrap();
    let dec_film = decode_scalars_bytes(&enc_film, 1, 2).unwrap();
    assert_eq!(dec_film[0].1[0].to_bits(), film[0].to_bits());
    assert!(dec_film[0].1[0] > 0.0);

    // M3: Sphere near f32::MAX must not overflow to Inf on quantized expansion,
    // and append_ballistic_spheres must reject non-finite expansion cleanly.
    let huge_sphere = BallisticSphere {
        centre: [f32::from_bits(0x7f20_01a3), 0.0, 0.0],
        radius: f32::from_bits(0x7ebf_f972),
        velocity: [0.0; 3],
    };
    let mut probe = FluidMesh::default();
    append_ballistic_spheres(&mut probe, &[huge_sphere], &DomainTransform::identity()).unwrap();
    assert!(probe.positions.iter().flatten().all(|v| v.is_finite()));
    let huge_bytes = write_bfluid_v2_bytes(
        &BfluidFrame::default(),
        &[huge_sphere],
        &BfluidWriteOptions {
            compression: CacheCompression::VisuallyLossless,
            pos_step: Some(1.0),
            ..Default::default()
        },
    )
    .unwrap();
    let huge_hdr = read_bfluid_header(&huge_bytes).unwrap();
    assert_eq!(huge_hdr.flags & BFLUID_V2_FLAG_SPHERES_QUANTIZED, 0);
    let huge_dec = read_bfluid_bytes(&huge_bytes).unwrap();
    assert!(huge_dec.mesh.positions.iter().flatten().all(|v| v.is_finite()));

    let mut untouched = FluidMesh::default();
    let overflowing = BallisticSphere {
        centre: [f32::MAX, 0.0, 0.0],
        radius: f32::MAX,
        velocity: [0.0; 3],
    };
    assert!(matches!(
        append_ballistic_spheres(&mut untouched, &[overflowing], &DomainTransform::identity()),
        Err(FluidError::InvalidGeometry(_))
    ));
    assert!(untouched.positions.is_empty() && untouched.indices.is_empty());

    // L1: |v| = 65505.0 (> 65504) must fall back to f32 in BNST compact mode.
    let snap = CoarseSnapshot {
        frame: 1,
        time_s: 0.0,
        dt: 1.0 / 24.0,
        dx: 0.1,
        dims: [4, 4, 4],
        local_min: [0.0; 3],
        transform: DomainTransform::identity(),
        cells: vec![CoarseCell {
            ijk: [1, 1, 1],
            vel_world: [65505.0, 0.0, 0.0],
            occupancy: 0.5,
        }],
    };
    let bnst = write_bnst_v2_bytes(&snap, BnstCompression::Compact).unwrap();
    let bnst_flags = u32::from_le_bytes(bnst[8..12].try_into().unwrap());
    assert_eq!(bnst_flags & (1 << 2), 0);
    assert_eq!(read_bnst_bytes(&bnst).unwrap().cells[0].vel_world[0], 65505.0);

    // L2: Subnormal whitewater radius must not silently clamp to 65535.
    let sub_r = f32::from_bits(98_000);
    let ww_frame = BfluidFrame {
        frame: 1,
        mesh: FluidMesh::default(),
        whitewater: vec![GpuWhitewater {
            pos_life: [0.0, 0.0, 0.0, 0.5],
            vel_kind: [0.0, 0.0, 0.0, 0.0],
            meta: [sub_r, 1.0, 0.0, 0.0],
        }],
    };
    let ww_bytes = write_bfluid_v2_bytes(&ww_frame, &[], &BfluidWriteOptions::default()).unwrap();
    assert_eq!(
        read_bfluid_header(&ww_bytes).unwrap().flags & BFLUID_V2_FLAG_WW_RADIUS_U16,
        0
    );
    assert_eq!(
        read_bfluid_bytes(&ww_bytes).unwrap().whitewater[0].meta[0].to_bits(),
        sub_r.to_bits()
    );

    // M5: Visual repack idempotence on [0.01, 0.02, 0.01] (midpoint drift case).
    let idem_dir = tempdir().unwrap();
    let tri_v1 = write_bfluid_v1_bytes(&BfluidFrame {
        frame: 1,
        mesh: FluidMesh {
            positions: vec![[0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [0.01, 0.01, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            ..FluidMesh::default()
        },
        whitewater: vec![],
    })
    .unwrap();
    fs::write(idem_dir.path().join("frame_0001.bfluid"), &tri_v1).unwrap();
    let seq_val = serde_json::json!({
        "version": 9,
        "recipe": "idem-recipe",
        "frame_start": 1,
        "frame_end": 1,
        "output": {
            "layers": ["liquid"],
            "preroll": 0,
            "stride": 1,
            "include_velocity": true,
            "no_mesh": false,
            "sidecar": null
        },
        "fps": 24.0,
        "resolution": [64, 64, 64],
        "domain_min": [0.0, 0.0, 0.0],
        "domain_max": [1.0, 1.0, 1.0],
        "thin_film": null,
        "shallow_water": null,
        "layers": {
            "liquid": [{
                "frame": 1,
                "vertices": 3,
                "triangles": 1,
                "bytes": tri_v1.len(),
                "blake3": blake3::hash(&tri_v1).to_hex().to_string()
            }]
        }
    });
    serde_json::from_value::<Sequence>(seq_val)
        .unwrap()
        .seal(idem_dir.path())
        .unwrap();
    let r1 = repack_sequence_dir(idem_dir.path(), &RepackOptions::default()).unwrap();
    assert_eq!(r1.frames_repacked, 1);
    let b1 = fs::read(idem_dir.path().join("frame_0001.bfluid")).unwrap();
    let m1 = fs::read(idem_dir.path().join(MANIFEST)).unwrap();
    let r2 = repack_sequence_dir(idem_dir.path(), &RepackOptions::default()).unwrap();
    assert_eq!(r2.frames_repacked, 0);
    assert_eq!(fs::read(idem_dir.path().join("frame_0001.bfluid")).unwrap(), b1);
    assert_eq!(fs::read(idem_dir.path().join(MANIFEST)).unwrap(), m1);
    // Reject falsely labeling an already-quantized v2 sequence as Lossless.
    assert!(
        repack_sequence_dir(
            idem_dir.path(),
            &RepackOptions {
                compression: CacheCompression::Lossless,
                ..Default::default()
            }
        )
        .is_err()
    );

    // M4 + M6: Lossless v2 sequence with rotated sphere repacked to
    // VisuallyLossless with transform: Some(identity) preserves the stored v2
    // transform, updates output.compression, and invalidates the recipe hash.
    let rot_dir = tempdir().unwrap();
    let rot = DomainTransform::from_euler_xyz([0.0; 3], [0.0, 0.0, std::f32::consts::FRAC_PI_2])
        .unwrap();
    let sph = BallisticSphere {
        centre: [0.2, 0.3, 0.4],
        radius: 0.05,
        velocity: [1.0, 0.0, 0.0],
    };
    let v2_ll = write_bfluid_v2_bytes(
        &BfluidFrame {
            frame: 1,
            ..Default::default()
        },
        &[sph],
        &BfluidWriteOptions {
            compression: CacheCompression::Lossless,
            transform: rot,
            ..Default::default()
        },
    )
    .unwrap();
    fs::write(rot_dir.path().join("frame_0001.bfluid"), &v2_ll).unwrap();
    let rot_seq = serde_json::json!({
        "version": 9,
        "recipe": "lossless-recipe",
        "frame_start": 1,
        "frame_end": 1,
        "output": {
            "layers": ["liquid"],
            "preroll": 0,
            "stride": 1,
            "include_velocity": true,
            "no_mesh": false,
            "sidecar": null,
            "compression": "lossless"
        },
        "fps": 24.0,
        "resolution": [32, 32, 32],
        "domain_min": [0.0, 0.0, 0.0],
        "domain_max": [1.0, 1.0, 1.0],
        "thin_film": null,
        "shallow_water": null,
        "layers": {
            "liquid": [{
                "frame": 1,
                "vertices": BALLISTIC_SPHERE_VERTICES,
                "triangles": BALLISTIC_SPHERE_TRIANGLES,
                "bytes": v2_ll.len(),
                "blake3": blake3::hash(&v2_ll).to_hex().to_string()
            }]
        }
    });
    serde_json::from_value::<Sequence>(rot_seq)
        .unwrap()
        .seal(rot_dir.path())
        .unwrap();
    repack_sequence_dir(
        rot_dir.path(),
        &RepackOptions {
            compression: CacheCompression::VisuallyLossless,
            transform: Some(DomainTransform::identity()),
            ..Default::default()
        },
    )
    .unwrap();
    let after_rot = Sequence::open(rot_dir.path()).unwrap();
    assert_eq!(after_rot.output.compression, CacheCompression::VisuallyLossless);
    assert_ne!(after_rot.recipe, "lossless-recipe");
    let after_hdr =
        read_bfluid_header(&fs::read(rot_dir.path().join("frame_0001.bfluid")).unwrap()).unwrap();
    assert_eq!(after_hdr.transform, rot);

    // M1: Repack preserves vertex order when an indexed OBJ sidecar is present.
    let sc_dir = tempdir().unwrap();
    let orig_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let sc_mesh = FluidMesh {
        positions: orig_pos.clone(),
        normals: vec![[0.0, 0.0, 1.0]; 3],
        velocities: vec![[0.0; 3]; 3],
        indices: vec![2, 0, 1],
        ..FluidMesh::default()
    };
    let sc_b = write_bfluid_v1_bytes(&BfluidFrame {
        frame: 1,
        mesh: sc_mesh.clone(),
        whitewater: vec![],
    })
    .unwrap();
    fs::write(sc_dir.path().join("frame_0001.bfluid"), &sc_b).unwrap();
    let obj_path = sc_dir.path().join("frame_0001.obj");
    let obj_len = ba_fluid_gpu::export::write_obj_file(&obj_path, &sc_mesh).unwrap();
    let obj_hash = blake3::hash(&fs::read(&obj_path).unwrap())
        .to_hex()
        .to_string();
    let sc_seq = serde_json::json!({
        "version": 9,
        "recipe": "sidecar-recipe",
        "frame_start": 1,
        "frame_end": 1,
        "output": {
            "layers": ["liquid"],
            "preroll": 0,
            "stride": 1,
            "include_velocity": true,
            "no_mesh": false,
            "sidecar": "obj"
        },
        "fps": 24.0,
        "resolution": [16, 16, 16],
        "domain_min": [0.0, 0.0, 0.0],
        "domain_max": [1.0, 1.0, 1.0],
        "thin_film": null,
        "shallow_water": null,
        "layers": {
            "liquid": [{
                "frame": 1,
                "vertices": 3,
                "triangles": 1,
                "bytes": sc_b.len(),
                "blake3": blake3::hash(&sc_b).to_hex().to_string(),
                "sidecar": [obj_len, obj_hash]
            }]
        }
    });
    serde_json::from_value::<Sequence>(sc_seq)
        .unwrap()
        .seal(sc_dir.path())
        .unwrap();
    repack_sequence_dir(
        sc_dir.path(),
        &RepackOptions {
            compression: CacheCompression::Lossless,
            reorder_mesh: true,
            ..Default::default()
        },
    )
    .unwrap();
    let sc_after = Sequence::open(sc_dir.path()).unwrap();
    sc_after.verify(sc_dir.path(), None).unwrap();
    assert_eq!(
        sc_after.load(sc_dir.path(), Layer::Liquid, 1).unwrap().mesh.positions,
        orig_pos
    );

    // H1: Failure on frame 2 leaves frame 1 and sequence.json untouched.
    let fail_dir = tempdir().unwrap();
    let f1 = write_bfluid_v1_bytes(&BfluidFrame {
        frame: 1,
        mesh: sc_mesh.clone(),
        whitewater: vec![],
    })
    .unwrap();
    // Frame 2 has a valid checksum in manifest and valid header, but a NaN
    // payload float so decoding fails mid-repack after frame 1 is encoded.
    let mut f2 = write_bfluid_v1_bytes(&BfluidFrame {
        frame: 2,
        mesh: sc_mesh,
        whitewater: vec![],
    })
    .unwrap();
    f2[BFLUID_HEADER_LEN..BFLUID_HEADER_LEN + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(fail_dir.path().join("frame_0001.bfluid"), &f1).unwrap();
    fs::write(fail_dir.path().join("frame_0002.bfluid"), &f2).unwrap();
    let fail_seq = serde_json::json!({
        "version": 9,
        "recipe": "atomic-recipe",
        "frame_start": 1,
        "frame_end": 2,
        "output": {
            "layers": ["liquid"],
            "preroll": 0,
            "stride": 1,
            "include_velocity": true,
            "no_mesh": false,
            "sidecar": null
        },
        "fps": 24.0,
        "resolution": [16, 16, 16],
        "domain_min": [0.0, 0.0, 0.0],
        "domain_max": [1.0, 1.0, 1.0],
        "thin_film": null,
        "shallow_water": null,
        "layers": {
            "liquid": [
                {
                    "frame": 1,
                    "vertices": 3,
                    "triangles": 1,
                    "bytes": f1.len(),
                    "blake3": blake3::hash(&f1).to_hex().to_string()
                },
                {
                    "frame": 2,
                    "vertices": 3,
                    "triangles": 1,
                    "bytes": f2.len(),
                    "blake3": blake3::hash(&f2).to_hex().to_string()
                }
            ]
        }
    });
    serde_json::from_value::<Sequence>(fail_seq)
        .unwrap()
        .seal(fail_dir.path())
        .unwrap();
    let orig_manifest = fs::read(fail_dir.path().join(MANIFEST)).unwrap();
    assert!(repack_sequence_dir(fail_dir.path(), &RepackOptions::default()).is_err());
    assert_eq!(fs::read(fail_dir.path().join("frame_0001.bfluid")).unwrap(), f1);
    assert_eq!(fs::read(fail_dir.path().join("frame_0002.bfluid")).unwrap(), f2);
    assert_eq!(fs::read(fail_dir.path().join(MANIFEST)).unwrap(), orig_manifest);
    assert_eq!(fs::read_dir(fail_dir.path()).unwrap().count(), 3);
    // Follow-up M4: slightly non-unit normal [0.1, 0, 1] (len^2 = 1.01, 5.71 deg
    // off +Z) must not bypass the ~0.81 deg normal-omission threshold.
    let tilted_n = BfluidFrame {
        frame: 3,
        mesh: FluidMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.1, 0.0, 1.0]; 3],
            velocities: vec![[0.0; 3]; 3],
            indices: vec![0, 1, 2],
            ..FluidMesh::default()
        },
        whitewater: vec![],
    };
    let tilted_b = write_bfluid_v2_bytes(&tilted_n, &[], &BfluidWriteOptions::default()).unwrap();
    let tilted_dec = read_bfluid_bytes(&tilted_b).unwrap();
    for n in &tilted_dec.mesh.normals {
        let len = (0.1f32 * 0.1 + 1.0).sqrt();
        let dot = (n[0] * 0.1 + n[2]) / len;
        assert!(dot > 0.9999, "slightly non-unit normal lost tilt: {n:?}");
    }

    // Follow-up M5: lossless v2 writer rejects spheres whose expanded shell
    // overflows f32.
    assert!(matches!(
        write_bfluid_v2_bytes(
            &BfluidFrame::default(),
            &[overflowing],
            &BfluidWriteOptions::lossless(),
        ),
        Err(FluidError::InvalidGeometry(_))
    ));
}
