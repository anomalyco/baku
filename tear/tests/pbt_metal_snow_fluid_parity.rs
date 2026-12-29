//! Cross-backend GPU parity and binary-cache invariants for the snow and
//! liquid solvers. The same tests run on Metal (macOS) and Vulkan (Linux) and
//! print adapter, particle, bounding-box and centre-of-mass statistics so runs
//! on different machines can be compared directly.

use std::collections::HashMap;
use std::fs;
use std::sync::Arc;
use std::time::Instant;

use ba_ffi::{
    BFLUID01_MAGIC,
    test_hooks::{
        BfluidSurface, decode_bfluid01, encode_bfluid01, read_bfluid_frame, write_bfluid_frame,
    },
};
use ba_fluid_gpu::{
    collider::{Collider, ColliderShape},
    config::{DomainConfig, LiquidConfig, LiquidPreset, MeshingConfig, SolverMode},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    gpu_context::{GpuContext, gpu_available},
    mesher::FluidMesh,
    session::FluidSession,
    types::GpuParticle,
};
use ba_snow_gpu::{
    Cover, SnowCollider, SnowConfig, SnowFrame, SnowMaterial, SnowMesh, SnowParticle,
    SnowSceneConfig, SnowSession, SnowSolver, Surface, cache, cover::CoverConfig,
};
use glam::Quat;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn hardware_gpu() -> Arc<GpuContext> {
    assert!(
        gpu_available(),
        "a hardware wgpu adapter is required for the GPU parity tests"
    );
    let ctx = GpuContext::acquire().expect("hardware wgpu context must acquire");
    let summary = &ctx.summary;
    eprintln!(
        "[GPU] adapter={:?} backend={} device_type={} vram_bytes={} max_buffer={}",
        summary.name,
        summary.backend,
        summary.device_type,
        summary.device_local_vram_bytes,
        summary.max_buffer_size
    );
    assert_ne!(
        summary.device_type, "Cpu",
        "GPU parity tests require a hardware adapter, got {}",
        summary.device_type
    );
    let lower = summary.name.to_ascii_lowercase();
    assert!(
        !lower.contains("swiftshader")
            && !lower.contains("llvmpipe")
            && !lower.contains("software"),
        "software rasterizer is not a hardware GPU: {}",
        summary.name
    );
    let backend = summary.backend.to_ascii_lowercase();
    if cfg!(target_os = "macos") {
        assert_eq!(backend, "metal", "macOS must use the Metal backend");
    } else if cfg!(target_os = "linux") {
        assert_eq!(backend, "vulkan", "Linux must use the Vulkan backend");
    }
    ctx
}

fn decode_hex(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    assert!(
        bytes.len().is_multiple_of(2),
        "hex fixture must have even length"
    );
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).expect("hex digit");
            let lo = (pair[1] as char).to_digit(16).expect("hex digit");
            ((hi << 4) | lo) as u8
        })
        .collect()
}

fn f32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn vec3_bits(values: &[[f32; 3]]) -> Vec<[u32; 3]> {
    values.iter().map(|v| v.map(f32::to_bits)).collect()
}

fn vec4_bits(values: &[[f32; 4]]) -> Vec<[u32; 4]> {
    values.iter().map(|v| v.map(f32::to_bits)).collect()
}

fn assert_snow_frames_bit_equal(a: &SnowFrame, b: &SnowFrame, label: &str) {
    assert_eq!(a.frame, b.frame, "{label}: frame");
    assert_eq!(
        vec3_bits(&a.mesh.positions),
        vec3_bits(&b.mesh.positions),
        "{label}: positions"
    );
    assert_eq!(
        vec3_bits(&a.mesh.normals),
        vec3_bits(&b.mesh.normals),
        "{label}: normals"
    );
    assert_eq!(a.mesh.indices, b.mesh.indices, "{label}: indices");
    assert_eq!(
        vec4_bits(&a.mesh.surface),
        vec4_bits(&b.mesh.surface),
        "{label}: surface"
    );
    assert_eq!(
        vec3_bits(&a.mesh.velocities),
        vec3_bits(&b.mesh.velocities),
        "{label}: velocities"
    );
    assert_eq!(
        vec4_bits(&a.mesh.stain),
        vec4_bits(&b.mesh.stain),
        "{label}: stain"
    );
    assert_eq!(
        f32_bits(&a.mesh.glaze),
        f32_bits(&b.mesh.glaze),
        "{label}: glaze"
    );
    assert_eq!(a.air.len(), b.air.len(), "{label}: air count");
    for (index, (left, right)) in a.air.iter().zip(&b.air).enumerate() {
        assert_eq!(
            left.position.map(f32::to_bits),
            right.position.map(f32::to_bits),
            "{label}: air[{index}].position"
        );
        assert_eq!(
            left.radius.to_bits(),
            right.radius.to_bits(),
            "{label}: air[{index}].radius"
        );
        assert_eq!(
            left.velocity.map(f32::to_bits),
            right.velocity.map(f32::to_bits),
            "{label}: air[{index}].velocity"
        );
        assert_eq!(left.kind, right.kind, "{label}: air[{index}].kind");
        assert_eq!(
            left.rotation.map(f32::to_bits),
            right.rotation.map(f32::to_bits),
            "{label}: air[{index}].rotation"
        );
        assert_eq!(
            left.mass.to_bits(),
            right.mass.to_bits(),
            "{label}: air[{index}].mass"
        );
        assert_eq!(
            left.age.to_bits(),
            right.age.to_bits(),
            "{label}: air[{index}].age"
        );
        assert_eq!(left.id, right.id, "{label}: air[{index}].id");
        assert_eq!(left.seed, right.seed, "{label}: air[{index}].seed");
    }
}

fn assert_fluid_meshes_bit_equal(a: &FluidMesh, b: &FluidMesh, label: &str) {
    assert_eq!(
        vec3_bits(&a.positions),
        vec3_bits(&b.positions),
        "{label}: positions"
    );
    assert_eq!(
        vec3_bits(&a.normals),
        vec3_bits(&b.normals),
        "{label}: normals"
    );
    assert_eq!(
        vec3_bits(&a.velocities),
        vec3_bits(&b.velocities),
        "{label}: velocities"
    );
    assert_eq!(a.indices, b.indices, "{label}: indices");
    assert_eq!(a.active_cells, b.active_cells, "{label}: active_cells");
    assert_eq!(
        a.vertex_overflow, b.vertex_overflow,
        "{label}: vertex_overflow"
    );
    assert_eq!(
        a.triangle_overflow, b.triangle_overflow,
        "{label}: triangle_overflow"
    );
    assert_eq!(
        a.extract_ms.to_bits(),
        b.extract_ms.to_bits(),
        "{label}: extract_ms"
    );
}

fn assert_fluid_surfaces_bit_equal(a: &BfluidSurface, b: &BfluidSurface, label: &str) {
    assert_fluid_meshes_bit_equal(a.liquid(), b.liquid(), &format!("{label}.liquid"));
    match (a.spray(), b.spray()) {
        (Some(left), Some(right)) => {
            assert_fluid_meshes_bit_equal(left, right, &format!("{label}.spray"));
        }
        (None, None) => {}
        _ => panic!("{label}: spray presence differs"),
    }
    match (a.wetting(), b.wetting()) {
        (Some((left_mesh, left_mask)), Some((right_mesh, right_mask))) => {
            assert_fluid_meshes_bit_equal(left_mesh, right_mesh, &format!("{label}.wetting"));
            assert_eq!(
                left_mask.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                right_mask.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: wetting mask"
            );
        }
        (None, None) => {}
        _ => panic!("{label}: wetting presence differs"),
    }
}

// ---------------------------------------------------------------------------
// BSnow002 / BFLUID01 cross-platform cache parity
// ---------------------------------------------------------------------------

fn synthetic_snow_frame() -> SnowFrame {
    let channel = |value: u8| f32::from(value) / 255.0;
    SnowFrame {
        frame: 7,
        mesh: SnowMesh {
            positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![0, 1, 2],
            surface: vec![
                [channel(255), channel(128), channel(1), channel(64)],
                [channel(0), channel(255), channel(127), channel(10)],
                [channel(77), channel(0), channel(255), channel(200)],
            ],
            velocities: vec![[0.5, -1.0, 0.0], [0.0, 0.25, 1.0], [-0.5, 0.0, 2.0]],
            stain: vec![
                [channel(200), channel(10), channel(20), channel(255)],
                [0.0; 4],
                [channel(255), channel(128), channel(64), channel(32)],
            ],
            glaze: vec![channel(0), channel(128), channel(255)],
        },
        air: vec![ba_snow_gpu::AirborneSnow {
            position: [-1.0, 0.5, 0.25],
            radius: 0.5,
            velocity: [0.25, -0.5, 1.0],
            kind: 3,
            rotation: [0.0, 0.0, 0.0, 1.0],
            mass: 0.125,
            age: 0.5,
            id: 0x1234_5678,
            seed: 0x9abc_def0,
        }],
        ..Default::default()
    }
}

/// Deterministic `BSNOW002` inline fixture (raw chunks, no external state)
/// encoding `synthetic_snow_frame()`. Every field is exact-representable so a
/// decoder must reproduce the original frame bit-for-bit on any OS/GPU.
const BSNOW002_FIXTURE_HEX: &str = concat!(
    "42534e4f5730303202000000000000000700000008000000430100000000000042534e4f57303031010000000700000007000000030000000300000001000000",
    "0100000007000000000080bf000080bf000000000000803f0000803f000000008000000000000000b000000000000000c000000000000000d000000000000000",
    "f000000000000000000100000000000060d7c837e383fd35f9a0cf18dcbfbcac300000003000000000000000000080bf000080bf000000000000803f0000803f",
    "00000000000000000000ffff000000000000ffff0000a5a5a5a5a5a510000000100000000000000000000000ff7f00000000ff7fa5a5a5a51000000010000000",
    "00000000ff80014000ff7f0a4d00ffc8a5a5a5a5200000002000000000000000003800bc000000000034003c00b800000040a5a5a5a5a5a5a5a5a5a5a5a5a5a5",
    "10000000100000000000000000000000000001000200a5a5a5a5a5a5300000003000000000000000000080bf0000003f0000803e0038003400b8003c000208e0",
    "030000003e003878563412f0debc9aa5a5a5a5a5a5a5a5a5100000001000000000000000c80a14ff00000000ff804020a5a5a5a5030000000300000000000000",
    "0080ff",
);

fn u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("4 bytes"))
}

fn u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("8 bytes"))
}

fn put_u32_le(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn bsnow002_cross_platform_fixture_cache_roundtrip_and_rejection() {
    let fixture = decode_hex(BSNOW002_FIXTURE_HEX);
    assert_eq!(fixture.len(), 451);
    assert_eq!(
        blake3::hash(&fixture).to_hex().as_str(),
        "178fdbe0ca68450c663c0a2244f0fd8d80549b36ed349e3831de3dff5e7c8cb9"
    );
    assert_eq!(&fixture[..8], cache::MAGIC_V2.as_slice());
    assert_eq!(cache::MAGIC_V2, *b"BSNOW002");
    assert_eq!(u32_le(&fixture, 8), 2, "little-endian version");
    assert_eq!(u32_le(&fixture, 12), 0, "inline frame has flags=0");
    assert_eq!(u32_le(&fixture, 16), 7, "frame field");
    let chunk_count = u32_le(&fixture, 20) as usize;
    assert_eq!(chunk_count, 8);
    let raw_len = u64_le(&fixture, 24) as usize;
    assert_eq!(raw_len, 323);
    assert_eq!(&fixture[32..40], b"BSNOW001", "embedded v1 magic");
    assert_eq!(u32_le(&fixture, 40), 1, "embedded v1 version");
    assert_eq!(u32_le(&fixture, 48), 7, "embedded v1 frame");
    let mut offset = 32 + cache::HEADER_SIZE;
    let mut total_raw = cache::HEADER_SIZE;
    for index in 0..chunk_count {
        let chunk_raw = u32_le(&fixture, offset) as usize;
        let stored = u32_le(&fixture, offset + 4) as usize;
        let codec = u32_le(&fixture, offset + 8);
        assert!(
            codec == u32::from(cache::V2_CODEC_RAW) || codec == u32::from(cache::V2_CODEC_ZSTD),
            "chunk {index} codec {codec} is not recognised"
        );
        assert!(offset + 12 + stored <= fixture.len());
        total_raw += chunk_raw;
        offset += 12 + stored;
    }
    assert_eq!(offset, fixture.len(), "inline chunk table covers the file");
    assert_eq!(total_raw, raw_len, "chunk raw lengths sum to raw_len");

    let synthetic = synthetic_snow_frame();
    let encoded = cache::encode_v2(&synthetic).expect("encode synthetic frame");
    assert_eq!(
        encoded, fixture,
        "canonical BSNOW002 encoding must match the cross-platform fixture byte-for-byte"
    );
    let decoded = cache::decode(&fixture).expect("decode fixture");
    assert_snow_frames_bit_equal(&decoded, &synthetic, "fixture decode");
    assert_eq!(
        cache::encode_v2(&decoded).expect("re-encode decoded"),
        fixture,
        "re-encoding the decoded fixture must be byte-identical"
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let dir_a = tmp.path().join("snow_a");
    let dir_b = tmp.path().join("snow_b");
    let path_a = cache::write_frame(&dir_a, &synthetic).expect("write frame");
    let path_b = cache::write_frame(&dir_b, &synthetic).expect("write second copy");
    let disk_a = fs::read(&path_a).expect("read frame file");
    let disk_b = fs::read(&path_b).expect("read second frame file");
    assert_eq!(
        disk_a, disk_b,
        "deduplicated frame files must be deterministic"
    );
    assert_eq!(&disk_a[..8], cache::MAGIC_V2.as_slice());
    assert_eq!(u32_le(&disk_a, 8), 2);
    assert_eq!(u32_le(&disk_a, 12), 1, "disk frame must use dedup flag");
    assert_eq!(u32_le(&disk_a, 16), 7);
    assert_eq!(
        &disk_a[32..32 + cache::HEADER_SIZE],
        &fixture[32..32 + cache::HEADER_SIZE]
    );
    let refs = cache::referenced_chunks(&disk_a).expect("dedup refs");
    assert_eq!(refs.len(), u32_le(&disk_a, 20) as usize);
    assert_eq!(32 + cache::HEADER_SIZE + refs.len() * 36, disk_a.len());
    for hash in &refs {
        let name = cache::chunk_file_name(hash);
        let blob_a = fs::read(dir_a.join(cache::CHUNK_DIR).join(&name)).expect("chunk a");
        let blob_b = fs::read(dir_b.join(cache::CHUNK_DIR).join(&name)).expect("chunk b");
        assert_eq!(blob_a, blob_b, "chunk blobs must be deterministic");
        assert!(
            cache::is_valid_chunk_codec(blob_a[0]),
            "chunk blob must start with a known codec"
        );
    }
    assert!(cache::has_frame(&dir_a, 7));
    assert!(!cache::has_frame(&dir_a, 8));
    let read = cache::read_frame(&dir_a, 7).expect("read frame from disk");
    assert_snow_frames_bit_equal(&read, &synthetic, "disk round-trip");
    assert_eq!(
        cache::encode_v2(&read).expect("re-encode disk frame"),
        fixture,
        "disk round-trip must preserve the canonical inline bytes"
    );
    assert!(cache::read_frame(&dir_a, 8).is_err());
    assert!(
        cache::decode(&disk_a).is_err(),
        "deduplicated BSNOW002 requires a cache directory"
    );

    // Truncation, header corruption, checksum corruption and chunk corruption
    // must all be rejected without panicking.
    for cut in [0usize, 4, 8, 31, 32, 64, 159, 160, 161, 450] {
        assert!(
            cache::decode(&fixture[..cut]).is_err(),
            "truncated fixture at {cut} bytes must be rejected"
        );
    }
    let mut corrupt_cases: Vec<(&'static str, Vec<u8>)> = Vec::new();
    let mut push = |name: &'static str, mutate: &dyn Fn(&mut Vec<u8>)| {
        let mut bytes = fixture.clone();
        mutate(&mut bytes);
        corrupt_cases.push((name, bytes));
    };
    push("magic", &|b| b[0] ^= 0xff);
    push("version", &|b| put_u32_le(b, 8, 3));
    push("flags", &|b| put_u32_le(b, 12, 2));
    push("frame mismatch", &|b| put_u32_le(b, 16, 8));
    push("chunk count", &|b| put_u32_le(b, 20, 9));
    push("raw length", &|b| {
        let len = u64_le(b, 24) + 1;
        b[24..32].copy_from_slice(&len.to_le_bytes());
    });
    push("embedded magic", &|b| b[32] ^= 0xff);
    push("embedded checksum", &|b| b[32 + 112] ^= 0xff);
    push("payload bit", &|b| b[170] ^= 0x55);
    for (name, bytes) in &corrupt_cases {
        assert!(
            cache::decode(bytes).is_err(),
            "corrupt BSNOW002 ({name}) must be rejected"
        );
    }
    let inner_v1 = &fixture[32..32 + cache::HEADER_SIZE];
    assert_eq!(&inner_v1[..8], b"BSNOW001");
    assert!(
        cache::decode(inner_v1).is_err(),
        "standalone BSNOW001 must be rejected"
    );
    assert!(cache::referenced_chunks(inner_v1).is_err());

    // Corrupt a deduplicated frame file and a chunk blob on disk.
    let bad_dir = tmp.path().join("bad_snow");
    fs::create_dir_all(&bad_dir).expect("bad dir");
    let truncated = &disk_a[..disk_a.len() - 1];
    fs::write(bad_dir.join(cache::frame_name(7)), truncated).expect("write truncated frame");
    assert!(cache::read_frame(&bad_dir, 7).is_err());
    fs::write(bad_dir.join(cache::frame_name(9)), &disk_a).expect("write frame without chunks");
    assert!(cache::read_frame(&bad_dir, 9).is_err());
    let broken_chunk_dir = tmp.path().join("broken_chunk");
    fs::create_dir_all(&broken_chunk_dir).expect("broken dir");
    let frame_path = cache::write_frame(&broken_chunk_dir, &synthetic).expect("write broken frame");
    assert!(frame_path.is_file());
    let first_hash = refs[0];
    let first_blob = broken_chunk_dir
        .join(cache::CHUNK_DIR)
        .join(cache::chunk_file_name(&first_hash));
    let mut blob = fs::read(&first_blob).expect("read chunk blob");
    let last = blob.len() - 1;
    blob[last] ^= 0x5a;
    fs::write(&first_blob, blob).expect("write broken chunk blob");
    assert!(cache::read_frame(&broken_chunk_dir, 7).is_err());

    // Invalid frames must not be written and must not leave temp files behind.
    let mut invalid = synthetic.clone();
    invalid.mesh.positions[0][0] = f32::NAN;
    assert!(cache::encode_v2(&invalid).is_err());
    eprintln!(
        "[BSNOW002] fixture_bytes={} inline_chunks={} raw_len={} dedup_chunks={} disk_frame_bytes={} hash={}",
        fixture.len(),
        chunk_count,
        raw_len,
        refs.len(),
        disk_a.len(),
        blake3::hash(&fixture).to_hex()
    );
    let leftovers = fs::read_dir(&dir_a)
        .expect("list dir")
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
        .count();
    assert_eq!(leftovers, 0, "no temporary files may remain");
}

fn synthetic_fluid_mesh(shift: f32) -> FluidMesh {
    let positions = vec![
        [-1.0 + shift, -1.0, 0.0],
        [1.0 - shift, -1.0, 0.0],
        [-1.0 + shift, 1.0, 0.0],
    ];
    let normals = vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let velocities = vec![[0.5, -0.25, 1.0]; 3];
    FluidMesh {
        positions,
        normals,
        velocities,
        indices: vec![0, 1, 2],
        active_cells: 17,
        vertex_overflow: false,
        triangle_overflow: false,
        extract_ms: 0.75,
    }
}

fn synthetic_fluid_surface() -> BfluidSurface {
    let wet_mask = vec![0.0, 1.0, 0.0];
    BfluidSurface::new(
        synthetic_fluid_mesh(0.0),
        Some(synthetic_fluid_mesh(0.125)),
        Some((synthetic_fluid_mesh(0.25), wet_mask)),
    )
}

#[test]
fn bfluid01_cross_platform_cache_roundtrip_and_rejection() {
    let surface = synthetic_fluid_surface();
    let frame = 42u32;
    let bytes = encode_bfluid01(frame, &surface).expect("encode BFLUID01");
    assert!(bytes.len() >= 48);
    assert_eq!(&bytes[..8], BFLUID01_MAGIC.as_slice());
    assert_eq!(BFLUID01_MAGIC, *b"BFLUID01");
    assert_eq!(u32_le(&bytes, 8), 1, "little-endian version");
    let flags = u32_le(&bytes, 12);
    assert_eq!(flags & 1, 1, "quantized flag must be set");
    assert_eq!(flags & !3, 0, "no unknown flag bits");
    assert_eq!(u32_le(&bytes, 16), frame);
    assert_eq!(u32_le(&bytes, 20), 0, "reserved field must be zero");
    let raw_len = u64_le(&bytes, 24) as usize;
    assert!(raw_len > 0);
    let payload = &bytes[48..];
    let digest = blake3::hash(payload);
    assert_eq!(&bytes[32..48], &digest.as_bytes()[..16]);
    if flags & 2 == 0 {
        assert_eq!(payload.len(), raw_len);
    }
    let decoded = decode_bfluid01(&bytes, frame).expect("decode BFLUID01");
    assert_fluid_surfaces_bit_equal(&decoded, &surface, "memory round-trip");
    let reencoded = encode_bfluid01(frame, &decoded).expect("re-encode BFLUID01");
    assert_eq!(
        reencoded, bytes,
        "canonical BFLUID01 re-encode must be byte-identical"
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let cache_dir = tmp.path().join("liquid");
    let hash = [0x5au8; 32];
    let path = write_bfluid_frame(&cache_dir, hash, frame, &surface).expect("write BFLUID01");
    let disk = fs::read(&path).expect("read BFLUID01 file");
    assert_eq!(
        disk, bytes,
        "disk write must be byte-identical to in-memory encode"
    );
    let second = write_bfluid_frame(&cache_dir, hash, frame, &surface).expect("rewrite BFLUID01");
    assert_eq!(second, path);
    assert_eq!(fs::read(&path).expect("read second"), bytes);
    let from_disk = read_bfluid_frame(&cache_dir, hash, frame)
        .expect("read frame")
        .expect("frame present");
    assert_fluid_surfaces_bit_equal(&from_disk, &surface, "disk round-trip");
    assert!(
        read_bfluid_frame(&cache_dir, hash, frame + 1)
            .expect("missing frame")
            .is_none()
    );

    // Frame mismatch and malformed headers must be rejected.
    assert!(decode_bfluid01(&bytes, frame + 1).is_err());
    for cut in [0usize, 1, 8, 12, 20, 47, 48, 49, bytes.len() / 2] {
        assert!(
            decode_bfluid01(&bytes[..cut], frame).is_err(),
            "truncated BFLUID01 at {cut} bytes must be rejected"
        );
    }
    let mut cases: Vec<(&'static str, Vec<u8>)> = Vec::new();
    let mut push = |name: &'static str, mutate: &dyn Fn(&mut Vec<u8>)| {
        let mut data = bytes.clone();
        mutate(&mut data);
        cases.push((name, data));
    };
    push("magic", &|b| b[0] ^= 0xff);
    push("version", &|b| put_u32_le(b, 8, 2));
    push("missing quantized flag", &|b| put_u32_le(b, 12, 0));
    push("unknown flag", &|b| put_u32_le(b, 12, 1 | 4));
    push("frame mismatch", &|b| put_u32_le(b, 16, frame + 1));
    push("checksum", &|b| b[32] ^= 0xff);
    push("payload bit", &|b| {
        let last = b.len() - 1;
        b[last] ^= 0x80;
    });
    for (name, data) in &cases {
        assert!(
            decode_bfluid01(data, frame).is_err(),
            "corrupt BFLUID01 ({name}) must be rejected"
        );
    }
    // Corrupt the payload and recompute the checksum so decompression/payload
    // validation itself has to catch it.
    let mut bad_payload = bytes.clone();
    let keep = 48 + (bytes.len() - 48) / 2;
    bad_payload.truncate(keep);
    let digest = blake3::hash(&bad_payload[48..]);
    bad_payload[32..48].copy_from_slice(&digest.as_bytes()[..16]);
    assert!(
        decode_bfluid01(&bad_payload, frame).is_err(),
        "truncated payload with a matching checksum must still be rejected"
    );
    let mut bad_len = bytes.clone();
    bad_len[24..32].copy_from_slice(&((raw_len as u64) + 1).to_le_bytes());
    assert!(decode_bfluid01(&bad_len, frame).is_err());

    // Truncated cache files on disk must fail cleanly.
    let tpath = write_bfluid_frame(&cache_dir, [0x11; 32], 5, &surface).expect("write temp frame");
    fs::write(&tpath, &bytes[..20]).expect("truncate file");
    assert!(read_bfluid_frame(&cache_dir, [0x11; 32], 5).is_err());
    eprintln!(
        "[BFLUID01] frame={} bytes={} flags={} raw_len={} zstd={} liquid_verts={} spray_verts={} wetting_verts={}",
        frame,
        bytes.len(),
        flags,
        raw_len,
        flags & 2 != 0,
        surface.liquid().positions.len(),
        surface.spray().map_or(0, |m| m.positions.len()),
        surface.wetting().map_or(0, |(m, _)| m.positions.len()),
    );
}

// ---------------------------------------------------------------------------
// GPU snow parity: settle, sloped cover feather and collider indentation
// ---------------------------------------------------------------------------

fn sloped_plane(half: f32, angle_deg: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let t = angle_deg.to_radians().tan();
    (
        vec![
            [-half, -half, -half * t],
            [half, -half, half * t],
            [half, half, half * t],
            [-half, half, -half * t],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
}

struct SnowStatsSummary {
    count: usize,
    mass: f64,
    com: [f64; 3],
    min: [f32; 3],
    max: [f32; 3],
}

fn snow_summary(solver: &SnowSolver, points: &[SnowParticle]) -> SnowStatsSummary {
    let mut mass = 0.0f64;
    let mut com = [0.0f64; 3];
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for point in points {
        let weight = f64::from(solver.particle_mass(point));
        mass += weight;
        for axis in 0..3 {
            com[axis] += weight * f64::from(point.position[axis]);
            min[axis] = min[axis].min(point.position[axis]);
            max[axis] = max[axis].max(point.position[axis]);
        }
    }
    if mass > 0.0 {
        for value in &mut com {
            *value /= mass;
        }
    }
    SnowStatsSummary {
        count: points.len(),
        mass,
        com,
        min,
        max,
    }
}

fn assert_snow_particles_finite(points: &[SnowParticle], label: &str) {
    for (index, point) in points.iter().enumerate() {
        assert!(
            point.position.iter().all(|v| v.is_finite()),
            "{label}: non-finite particle position at {index}: {:?}",
            point.position
        );
        assert!(
            point.velocity.iter().all(|v| v.is_finite()),
            "{label}: non-finite particle velocity at {index}: {:?}",
            point.velocity
        );
        assert!(
            point.fill.is_finite() && point.fill > 0.0 && point.fill <= 1.0,
            "{label}: invalid fill at {index}: {}",
            point.fill
        );
        assert!(
            point.compaction.is_finite() && point.damage.is_finite(),
            "{label}: non-finite strain at {index}"
        );
    }
}

fn assert_snow_mesh_valid(mesh: &SnowMesh, label: &str) -> usize {
    assert!(!mesh.positions.is_empty(), "{label}: empty snow mesh");
    assert_eq!(
        mesh.normals.len(),
        mesh.positions.len(),
        "{label}: normals len"
    );
    assert_eq!(
        mesh.surface.len(),
        mesh.positions.len(),
        "{label}: surface len"
    );
    assert_eq!(
        mesh.velocities.len(),
        mesh.positions.len(),
        "{label}: velocities len"
    );
    assert!(
        mesh.indices.len().is_multiple_of(3),
        "{label}: indices not a triangle list"
    );
    assert!(!mesh.indices.is_empty(), "{label}: no triangles");
    for (index, position) in mesh.positions.iter().enumerate() {
        assert!(
            position.iter().all(|v| v.is_finite()),
            "{label}: non-finite mesh position at {index}: {position:?}"
        );
    }
    for (index, normal) in mesh.normals.iter().enumerate() {
        assert!(
            normal.iter().all(|v| v.is_finite()),
            "{label}: non-finite mesh normal at {index}: {normal:?}"
        );
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!(
            (length - 1.0).abs() < 1.0e-2,
            "{label}: non-unit mesh normal at {index}: {normal:?} len={length}"
        );
    }
    for (index, velocity) in mesh.velocities.iter().enumerate() {
        assert!(
            velocity.iter().all(|v| v.is_finite()),
            "{label}: non-finite mesh velocity at {index}: {velocity:?}"
        );
    }
    let mut degenerate = 0usize;
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        for index in [i0, i1, i2] {
            assert!(
                (index as usize) < mesh.positions.len(),
                "{label}: mesh index {index} out of range"
            );
        }
        let a = glam::DVec3::from(mesh.positions[i0 as usize].map(f64::from));
        let b = glam::DVec3::from(mesh.positions[i1 as usize].map(f64::from));
        let c = glam::DVec3::from(mesh.positions[i2 as usize].map(f64::from));
        if (b - a).cross(c - a).length_squared() <= 0.0 {
            degenerate += 1;
        }
    }
    assert_eq!(degenerate, 0, "{label}: {degenerate} degenerate triangles");
    mesh.indices.len() / 3
}

fn assert_closed_snow_mesh(mesh: &SnowMesh, label: &str) {
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
            *edges.entry((u, v)).or_insert(0) += 1;
            *edges.entry((v, u)).or_insert(0) -= 1;
        }
    }
    let unpaired = edges.values().filter(|&&count| count != 0).count();
    assert_eq!(unpaired, 0, "{label}: {unpaired} unpaired half-edges");
}

fn check_feathered_rim(
    mesh: &SnowMesh,
    angle_deg: f32,
    half: f32,
    depth: f32,
    cell: f32,
    check_interior_depth: bool,
    label: &str,
) {
    let rad = angle_deg.to_radians();
    let tan_a = rad.tan();
    let exact_n = [-rad.sin(), 0.0, rad.cos()];
    let mut max_dz = 0.0f32;
    let mut max_above_any = 0.0f32;
    let mut max_nerr = 0.0f32;
    let mut rim_count = 0usize;
    const SECTORS: usize = 24;
    let mut sector_hit = [false; SECTORS];
    let mut center_h = 0.0f32;
    let mut center_cnt = 0usize;
    for (position, normal) in mesh.positions.iter().zip(&mesh.normals) {
        let terrain_z = position[0] * tan_a;
        let edge = (half - position[0].abs()).min(half - position[1].abs());
        if edge <= 0.5 * cell {
            max_above_any = max_above_any.max(position[2] - terrain_z);
            let dot = (normal[0] * exact_n[0] + normal[1] * exact_n[1] + normal[2] * exact_n[2])
                .clamp(-1.0, 1.0);
            if dot > 0.2 {
                max_dz = max_dz.max((position[2] - terrain_z).abs());
                max_nerr = max_nerr.max(dot.acos().to_degrees());
                rim_count += 1;
                let u =
                    (position[1].atan2(position[0]) + std::f32::consts::PI) / std::f32::consts::TAU;
                let sector = ((u * SECTORS as f32).floor() as usize).min(SECTORS - 1);
                sector_hit[sector] = true;
            }
        } else if position[0].abs() < 0.12
            && position[1].abs() < 0.12
            && normal[2] > 0.5
            && position[2] > terrain_z + depth * 0.5
        {
            center_h += position[2] - terrain_z;
            center_cnt += 1;
        }
    }
    let covered = sector_hit.iter().filter(|&&hit| hit).count();
    let mean_center = center_h / center_cnt.max(1) as f32;
    eprintln!(
        "[SNOW-FEATHER] {label} rim_vertices={rim_count} sectors={covered}/{SECTORS} max_dz_mm={:.4} max_above_any_mm={:.4} max_normal_err_deg={:.3} center_h={:.4}",
        max_dz * 1000.0,
        max_above_any * 1000.0,
        max_nerr,
        mean_center
    );
    assert!(
        rim_count > 32,
        "{label}: too few feathered rim vertices ({rim_count})"
    );
    assert_eq!(covered, SECTORS, "{label}: feather rim leaves gaps");
    assert!(
        max_dz < 0.001,
        "{label}: rim height error {:.4} mm >= 1 mm",
        max_dz * 1000.0
    );
    assert!(
        max_above_any < 0.001,
        "{label}: rim/skirt poked {:.4} mm above terrain",
        max_above_any * 1000.0
    );
    assert!(
        max_nerr < 2.0,
        "{label}: rim normal error {max_nerr:.3} deg >= 2 deg"
    );
    if check_interior_depth && center_cnt > 0 {
        assert!(
            (mean_center - depth).abs() < 0.005,
            "{label}: interior snow depth {mean_center:.4} differs from {depth:.4}"
        );
    }
}

fn top_height_relative_terrain(
    points: &[SnowParticle],
    tan_a: f32,
    predicate: impl Fn(&SnowParticle) -> bool,
) -> Option<f32> {
    points
        .iter()
        .filter(|point| predicate(point))
        .map(|point| point.position[2] - point.position[0] * tan_a)
        .fold(None, |acc, value| {
            Some(acc.map_or(value, |old: f32| old.max(value)))
        })
}

#[test]
fn snow_gpu_hardware_settle_feather_and_collider_indentation() {
    let ctx = hardware_gpu();
    let cell = 0.025f32;
    let angle_deg = 10.0f32;
    let rad = angle_deg.to_radians();
    let tan_a = rad.tan();
    let half = 0.35f32;
    let depth = 0.08f32;
    let feather = 0.07f32;
    let (vertices, triangles) = sloped_plane(0.7, angle_deg);
    let plane_normal = [-rad.sin(), 0.0, rad.cos()];

    let key = |frame: i32, z: f32| ba_fluid_gpu::collider::ColliderKeyframe {
        frame,
        translation: [0.0, 0.0, z],
        rotation: Quat::IDENTITY.to_array(),
    };
    let stamp = SnowCollider::new(
        "stamp",
        ColliderShape::Box {
            center: [0.0, 0.0, 0.05],
            half_extents: [0.06, 0.06, 0.05],
        },
    )
    .keys(vec![
        key(0, 0.20),
        key(6, 0.01),
        key(10, 0.01),
        key(16, 0.20),
    ])
    .grip(0.6, 0.0);
    let terrain = SnowCollider::new(
        "terrain",
        ColliderShape::Plane {
            normal: plane_normal,
            offset: 0.0,
        },
    )
    .grip(0.7, 20.0);

    let scene = SnowSceneConfig {
        solver: SnowConfig {
            cell,
            fps: 24.0,
            min: [-0.95, -0.95, -0.5],
            max: [0.95, 0.95, 0.75],
            colliders: vec![terrain, stamp],
            materials: vec![SnowMaterial::packed()],
            rest_frames: 3,
            tile_vram_target: u64::MAX,
            ..Default::default()
        },
        covers: vec![Cover {
            surfaces: vec![Surface {
                vertices,
                triangles,
                holds_snow: true,
            }],
            config: CoverConfig {
                depth_m: depth,
                min: [-half, -half],
                max: [half, half],
                undulation: 0.0,
                feather_m: feather,
                ..Default::default()
            },
        }],
        ..Default::default()
    };
    let started = Instant::now();
    let mut session = SnowSession::with_context(Arc::clone(&ctx), scene).expect("snow session");
    let initial_frame = session.frame().expect("initial snow frame");
    let initial_mesh_tris = assert_snow_mesh_valid(&initial_frame.mesh, "initial");
    assert_closed_snow_mesh(&initial_frame.mesh, "initial");
    check_feathered_rim(
        &initial_frame.mesh,
        angle_deg,
        half,
        depth,
        cell,
        true,
        "initial",
    );
    let initial_particles = session
        .solver()
        .read_particles()
        .expect("initial particles");
    assert_snow_particles_finite(&initial_particles, "initial");
    let initial_summary = snow_summary(session.solver(), &initial_particles);
    let initial_center_top = top_height_relative_terrain(&initial_particles, tan_a, |p| {
        p.position[0].abs() <= 0.035 && p.position[1].abs() <= 0.035
    })
    .expect("initial center particles");
    let initial_far_top = top_height_relative_terrain(&initial_particles, tan_a, |p| {
        p.position[0].abs() >= 0.16
            && p.position[0].abs() <= 0.29
            && p.position[1].abs() >= 0.16
            && p.position[1].abs() <= 0.29
    })
    .expect("initial far particles");
    let initial_mesh_center = initial_frame
        .mesh
        .positions
        .iter()
        .zip(&initial_frame.mesh.normals)
        .filter(|(p, n)| p[0].abs() <= 0.035 && p[1].abs() <= 0.035 && n[2] > 0.3)
        .map(|(p, _)| p[2] - p[0] * tan_a)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        initial_mesh_center.is_finite(),
        "initial mesh center missing"
    );

    let mut step_ms = Vec::new();
    let frames = 18u32;
    for frame in 0..frames {
        let t0 = Instant::now();
        let stats = session.step().expect("snow step");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        step_ms.push(elapsed_ms);
        assert_eq!(stats.frame, frame + 1, "snow frame counter");
        assert_eq!(
            stats.escaped,
            0,
            "snow escaped bounds at frame {}",
            frame + 1
        );
        assert_eq!(
            stats.particles as usize,
            initial_summary.count,
            "snow particle telemetry drifted at frame {}",
            frame + 1
        );
        assert!(
            stats.max_speed.is_finite() && stats.max_speed >= 0.0,
            "non-finite snow speed at frame {}",
            frame + 1
        );
        if frame % 3 == 0 || frame + 1 == frames {
            eprintln!(
                "[SNOW-STEP] frame={} active={} max_speed={:.3} substeps={} sorts={} escaped={} wall_ms={:.2}",
                stats.frame,
                stats.active,
                stats.max_speed,
                stats.substeps,
                stats.sorts,
                stats.escaped,
                elapsed_ms
            );
        }
    }
    let mesh_started = Instant::now();
    let final_frame = session.frame().expect("final snow frame");
    let mesh_ms = mesh_started.elapsed().as_secs_f64() * 1000.0;
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let final_mesh_tris = assert_snow_mesh_valid(&final_frame.mesh, "final");
    check_feathered_rim(
        &final_frame.mesh,
        angle_deg,
        half,
        depth,
        cell,
        false,
        "final",
    );
    let final_particles = session.solver().read_particles().expect("final particles");
    assert_snow_particles_finite(&final_particles, "final");
    assert_eq!(
        final_particles.len(),
        initial_particles.len(),
        "snow particle count must be conserved"
    );
    assert_eq!(
        session.solver().stats().escaped,
        0,
        "no snow may leave the domain"
    );
    let final_summary = snow_summary(session.solver(), &final_particles);
    assert_eq!(
        final_summary.mass.to_bits(),
        initial_summary.mass.to_bits(),
        "snow mass must be exactly conserved: {} -> {}",
        initial_summary.mass,
        final_summary.mass
    );
    let final_center_top = top_height_relative_terrain(&final_particles, tan_a, |p| {
        p.position[0].abs() <= 0.035 && p.position[1].abs() <= 0.035
    })
    .expect("final center particles");
    let final_far_top = top_height_relative_terrain(&final_particles, tan_a, |p| {
        p.position[0].abs() >= 0.16
            && p.position[0].abs() <= 0.29
            && p.position[1].abs() >= 0.16
            && p.position[1].abs() <= 0.29
    })
    .expect("final far particles");
    let final_mesh_center = final_frame
        .mesh
        .positions
        .iter()
        .zip(&final_frame.mesh.normals)
        .filter(|(p, n)| p[0].abs() <= 0.035 && p[1].abs() <= 0.035 && n[2] > 0.3)
        .map(|(p, _)| p[2] - p[0] * tan_a)
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(final_mesh_center.is_finite(), "final mesh center missing");
    assert!(
        final_center_top < initial_center_top - 0.02,
        "collider did not indent snow: center top {:.4} -> {:.4} m",
        initial_center_top,
        final_center_top
    );
    assert!(
        final_mesh_center < initial_mesh_center - 0.015,
        "mesh does not show collider indentation: {:.4} -> {:.4} m",
        initial_mesh_center,
        final_mesh_center
    );
    assert!(
        (final_far_top - initial_far_top).abs() < 0.02,
        "far snow drifted too much: {:.4} -> {:.4} m",
        initial_far_top,
        final_far_top
    );
    let vram = session.vram_stats();
    eprintln!(
        "[SNOW] particles={} mass_kg={:.9} com=[{:.4},{:.4},{:.4}] bbox_min=[{:.4},{:.4},{:.4}] bbox_max=[{:.4},{:.4},{:.4}] mesh_verts={} mesh_tris={} initial_tris={} center_top={:.4}->{:.4} mesh_center={:.4}->{:.4} far_top={:.4}->{:.4} total_ms={:.2} mesh_ms={:.2} avg_step_ms={:.2} peak_vram={} resident={}",
        final_summary.count,
        final_summary.mass,
        final_summary.com[0],
        final_summary.com[1],
        final_summary.com[2],
        final_summary.min[0],
        final_summary.min[1],
        final_summary.min[2],
        final_summary.max[0],
        final_summary.max[1],
        final_summary.max[2],
        final_frame.mesh.positions.len(),
        final_mesh_tris,
        initial_mesh_tris,
        initial_center_top,
        final_center_top,
        initial_mesh_center,
        final_mesh_center,
        initial_far_top,
        final_far_top,
        total_ms,
        mesh_ms,
        step_ms.iter().sum::<f64>() / step_ms.len() as f64,
        vram.peak,
        vram.resident_particles,
    );
    eprintln!(
        "[SNOW-INITIAL] particles={} bbox_min=[{:.4},{:.4},{:.4}] bbox_max=[{:.4},{:.4},{:.4}] mesh_verts={} mesh_tris={}",
        initial_summary.count,
        initial_summary.min[0],
        initial_summary.min[1],
        initial_summary.min[2],
        initial_summary.max[0],
        initial_summary.max[1],
        initial_summary.max[2],
        initial_frame.mesh.positions.len(),
        initial_mesh_tris,
    );
    session.release_scratch();
}

// ---------------------------------------------------------------------------
// GPU liquid parity: dam-break drop, collider obstacle, surface extraction
// ---------------------------------------------------------------------------

struct FluidSummary {
    active: usize,
    mass: f64,
    com: [f64; 3],
    min: [f32; 3],
    max: [f32; 3],
    max_speed: f32,
}

fn fluid_summary(particles: &[GpuParticle]) -> FluidSummary {
    let mut active = 0usize;
    let mut mass = 0.0f64;
    let mut com = [0.0f64; 3];
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut max_speed = 0.0f32;
    for particle in particles {
        if particle.c2_flags[3].to_bits() & 1 == 0 {
            continue;
        }
        active += 1;
        let weight = f64::from(particle.pos_mass[3]);
        mass += weight;
        let speed = (particle.vel_vol[0] * particle.vel_vol[0]
            + particle.vel_vol[1] * particle.vel_vol[1]
            + particle.vel_vol[2] * particle.vel_vol[2])
            .sqrt();
        max_speed = max_speed.max(speed);
        for axis in 0..3 {
            com[axis] += weight * f64::from(particle.pos_mass[axis]);
            min[axis] = min[axis].min(particle.pos_mass[axis]);
            max[axis] = max[axis].max(particle.pos_mass[axis]);
        }
    }
    if mass > 0.0 {
        for value in &mut com {
            *value /= mass;
        }
    }
    FluidSummary {
        active,
        mass,
        com,
        min,
        max,
        max_speed,
    }
}

fn assert_fluid_mesh_valid(
    mesh: &FluidMesh,
    domain: &DomainConfig,
    label: &str,
) -> (f64, [f32; 3], [f32; 3]) {
    assert_eq!(
        mesh.positions.len(),
        mesh.normals.len(),
        "{label}: normal count"
    );
    assert_eq!(
        mesh.positions.len(),
        mesh.velocities.len(),
        "{label}: velocity count"
    );
    assert!(mesh.indices.len().is_multiple_of(3), "{label}: index list");
    assert!(mesh.positions.len() <= domain.meshing.max_vertices as usize);
    assert!(mesh.triangle_count() <= domain.meshing.max_triangles as usize);
    let slack = 3.0 * domain.voxel_size();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for position in &mesh.positions {
        assert!(
            position.iter().all(|v| v.is_finite()),
            "{label}: non-finite mesh position {position:?}"
        );
        for axis in 0..3 {
            assert!(
                position[axis] >= domain.domain_min[axis] - slack
                    && position[axis] <= domain.domain_max[axis] + slack,
                "{label}: mesh position {position:?} outside domain on axis {axis}"
            );
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    for normal in &mesh.normals {
        assert!(
            normal.iter().all(|v| v.is_finite()),
            "{label}: non-finite mesh normal {normal:?}"
        );
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        assert!(
            (length - 1.0).abs() < 1.0e-2,
            "{label}: mesh normal {normal:?} is not unit length ({length})"
        );
    }
    for velocity in &mesh.velocities {
        assert!(
            velocity.iter().all(|v| v.is_finite()),
            "{label}: non-finite mesh velocity {velocity:?}"
        );
    }
    for &index in &mesh.indices {
        assert!(
            (index as usize) < mesh.positions.len(),
            "{label}: mesh index {index} out of range"
        );
    }
    let mut alignment = 0.0f64;
    let mut triangles = 0usize;
    for &[i0, i1, i2] in mesh.indices.as_chunks::<3>().0 {
        let a = glam::DVec3::from(mesh.positions[i0 as usize].map(f64::from));
        let b = glam::DVec3::from(mesh.positions[i1 as usize].map(f64::from));
        let c = glam::DVec3::from(mesh.positions[i2 as usize].map(f64::from));
        let face = (b - a).cross(c - a);
        let area = face.length();
        if area <= 0.0 {
            continue;
        }
        let normal = face / area;
        let vertex_normal = glam::DVec3::from(mesh.normals[i0 as usize].map(f64::from));
        alignment += normal.dot(vertex_normal);
        triangles += 1;
    }
    assert!(triangles > 0, "{label}: no non-degenerate triangles");
    assert!(
        alignment / triangles as f64 > 0.0,
        "{label}: mesh normals disagree with face winding ({:.3})",
        alignment / triangles as f64
    );
    (alignment / triangles as f64, min, max)
}

#[test]
fn fluid_gpu_hardware_dam_break_drop_collider_and_surface() {
    let _ctx = hardware_gpu();
    let domain = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: [24, 24, 24],
        domain_min: [-0.45, -0.45, 0.0],
        domain_max: [0.45, 0.45, 0.45],
        fps: 24.0,
        max_speed: 15.0,
        liquid: LiquidConfig {
            max_particles: 12_000,
            pressure_iters: 12,
            viscosity_iters: 2,
            ..LiquidConfig::from_preset(LiquidPreset::Water)
        },
        meshing: MeshingConfig {
            surface_scale: 1,
            max_vertices: 200_000,
            max_triangles: 200_000,
            ..MeshingConfig::default()
        },
        ..DomainConfig::default()
    };
    domain.validate().expect("fluid domain must validate");
    let dx = domain.voxel_size();

    let dam = LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "dam".into(),
        shape: LiquidEmitterShape::Box {
            min: [-0.42, -0.25, 0.02],
            max: [-0.14, 0.25, 0.34],
        },
        initial_velocity: [0.0; 3],
        continuous: false,
        particles_per_cell: 1,
        start_frame: 0,
        end_frame: Some(0),
        jitter: 0.1,
        enabled: true,
    };
    let drop = LiquidEmitter {
        keyframes: Vec::new(),
        phase: None,
        id: "drop".into(),
        shape: LiquidEmitterShape::Sphere {
            center: [-0.05, 0.0, 0.36],
            radius: 0.07,
        },
        initial_velocity: [0.5, 0.0, -1.0],
        continuous: false,
        particles_per_cell: 1,
        start_frame: 0,
        end_frame: Some(0),
        jitter: 0.15,
        enabled: true,
    };
    let obstacle = Collider {
        id: "baffle".into(),
        shape: ColliderShape::Box {
            center: [0.14, 0.0, 0.09],
            half_extents: [0.06, 0.16, 0.09],
        },
        linear_velocity: [0.0; 3],
        angular_velocity: [0.0; 3],
        keyframes: Vec::new(),
        pivot: None,
        sticky: false,
        friction_override: Some(0.4),
        adhesion_override: None,
        enabled: true,
    };

    let started = Instant::now();
    let mut session = FluidSession::new();
    session
        .init_domain(domain.clone())
        .expect("init fluid domain");
    session.add_emitter(dam).expect("add dam emitter");
    session.add_emitter(drop).expect("add drop emitter");
    session
        .add_obstacle(obstacle.clone())
        .expect("add obstacle");
    let frames = 12u32;
    let mut initial: Option<FluidSummary> = None;
    let mut step_ms = Vec::new();
    let mut last_telemetry = None;
    for index in 0..frames {
        let t0 = Instant::now();
        let telemetry = session.step_frame().expect("fluid step");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        step_ms.push(elapsed_ms);
        assert_eq!(telemetry.frame, index + 1);
        assert!(telemetry.time_s.is_finite() && telemetry.time_s >= 0.0);
        let liquid = telemetry.liquid.as_ref().expect("liquid telemetry");
        assert!(liquid.step_ms.is_finite() && liquid.step_ms >= 0.0);
        assert!(
            liquid.max_speed.is_finite() && liquid.max_speed >= 0.0,
            "non-finite max_speed at frame {}",
            telemetry.frame
        );
        assert!(
            liquid.max_speed <= domain.max_speed * 1.05 + 0.05,
            "fluid exploded at frame {}: max_speed={} above {}",
            telemetry.frame,
            liquid.max_speed,
            domain.max_speed
        );
        assert!(liquid.particle_count <= domain.liquid.max_particles);
        eprintln!(
            "[FLUID-STEP] frame={} particles={} telemetry_max_speed={:.3} substeps={} step_ms={:.2} wall_ms={:.2}",
            telemetry.frame,
            liquid.particle_count,
            liquid.max_speed,
            liquid.substeps,
            liquid.step_ms,
            elapsed_ms
        );
        if index == 0 {
            let particles = session.read_particles().expect("initial particles");
            let summary = fluid_summary(&particles);
            assert!(summary.active > 0, "emitters must seed fluid");
            assert_fluid_particles_finite(&particles, &domain, "initial");
            initial = Some(summary);
        }
        last_telemetry = Some(telemetry);
    }
    let telemetry = last_telemetry.expect("at least one frame");
    let final_particles = session.read_particles().expect("final particles");
    assert_fluid_particles_finite(&final_particles, &domain, "final");
    let final_summary = fluid_summary(&final_particles);
    let initial = initial.expect("initial summary");
    assert_eq!(
        final_summary.active, initial.active,
        "closed domain must conserve active particle count"
    );
    assert!(
        final_summary.mass > 0.0
            && (final_summary.mass - initial.mass).abs() <= initial.mass * 1.0e-5,
        "closed domain must conserve fluid mass: {:.9} -> {:.9}",
        initial.mass,
        final_summary.mass
    );
    assert!(
        final_summary.max_speed.is_finite()
            && final_summary.max_speed <= domain.max_speed * 1.05 + 0.05,
        "particle speed exploded: {}",
        final_summary.max_speed
    );
    assert!(
        final_summary.com[0] > initial.com[0] + 0.005,
        "dam-break must advance downrange: COM x {:.4} -> {:.4}",
        initial.com[0],
        final_summary.com[0]
    );
    assert!(
        final_summary.com[2] < initial.com[2] - 0.005,
        "liquid must fall under gravity: COM z {:.4} -> {:.4}",
        initial.com[2],
        final_summary.com[2]
    );

    let mut near_obstacle = 0usize;
    let mut contact_obstacle = 0usize;
    let mut min_sdf = f32::INFINITY;
    let mut rms_speed = 0.0f64;
    for particle in &final_particles {
        if particle.c2_flags[3].to_bits() & 1 == 0 {
            continue;
        }
        let position = [
            particle.pos_mass[0],
            particle.pos_mass[1],
            particle.pos_mass[2],
        ];
        let (normal, distance) = obstacle.evaluate_sdf(position);
        assert!(
            normal.iter().all(|v| v.is_finite()),
            "non-finite obstacle SDF normal {normal:?}"
        );
        min_sdf = min_sdf.min(distance);
        assert!(
            distance >= -0.75 * dx,
            "particle penetrated obstacle by {} m ({} voxels) at {position:?}",
            -distance,
            -distance / dx
        );
        if distance < 2.5 * dx {
            near_obstacle += 1;
        }
        if distance < 0.5 * dx {
            contact_obstacle += 1;
        }
        let speed = (particle.vel_vol[0] * particle.vel_vol[0]
            + particle.vel_vol[1] * particle.vel_vol[1]
            + particle.vel_vol[2] * particle.vel_vol[2])
            .sqrt();
        rms_speed += f64::from(speed * speed);
    }
    rms_speed = (rms_speed / final_summary.active.max(1) as f64).sqrt();
    assert!(
        near_obstacle > 0,
        "dam-break never reached the obstacle collider"
    );
    assert!(
        contact_obstacle > 0,
        "no particle came within half a voxel of the obstacle surface"
    );

    let mesh_started = Instant::now();
    let mesh = session.extract_mesh().expect("extract liquid mesh");
    let extract_ms = mesh_started.elapsed().as_secs_f64() * 1000.0;
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let (alignment, mesh_min, mesh_max) = assert_fluid_mesh_valid(&mesh, &domain, "fluid");
    assert!(
        mesh.triangle_count() > 0 && !mesh.positions.is_empty(),
        "surface extraction produced no mesh"
    );
    let surface_slack = 4.0 * dx;
    for axis in 0..3 {
        assert!(
            mesh_min[axis] >= final_summary.min[axis] - surface_slack
                && mesh_max[axis] <= final_summary.max[axis] + surface_slack,
            "mesh bbox on axis {axis} [{}, {}] does not track particle bbox [{}, {}]",
            mesh_min[axis],
            mesh_max[axis],
            final_summary.min[axis],
            final_summary.max[axis]
        );
    }
    eprintln!(
        "[FLUID] active={} mass_kg={:.9} com=[{:.4},{:.4},{:.4}] bbox_min=[{:.4},{:.4},{:.4}] bbox_max=[{:.4},{:.4},{:.4}] max_speed={:.3} rms_speed={:.3} near_obstacle={} contact_obstacle={} min_sdf={:.4}dx mesh_verts={} mesh_tris={} mesh_min=[{:.4},{:.4},{:.4}] mesh_max=[{:.4},{:.4},{:.4}] face_normal_align={:.3} telemetry_particles={} total_ms={:.2} extract_ms={:.2} avg_step_ms={:.2}",
        final_summary.active,
        final_summary.mass,
        final_summary.com[0],
        final_summary.com[1],
        final_summary.com[2],
        final_summary.min[0],
        final_summary.min[1],
        final_summary.min[2],
        final_summary.max[0],
        final_summary.max[1],
        final_summary.max[2],
        final_summary.max_speed,
        rms_speed,
        near_obstacle,
        contact_obstacle,
        min_sdf / dx,
        mesh.positions.len(),
        mesh.triangle_count(),
        mesh_min[0],
        mesh_min[1],
        mesh_min[2],
        mesh_max[0],
        mesh_max[1],
        mesh_max[2],
        alignment,
        telemetry.liquid.map_or(0, |liquid| liquid.particle_count),
        total_ms,
        extract_ms,
        step_ms.iter().sum::<f64>() / step_ms.len() as f64,
    );
}

fn assert_fluid_particles_finite(particles: &[GpuParticle], domain: &DomainConfig, label: &str) {
    let dx = domain.voxel_size();
    let max_speed = domain.max_speed * 1.05 + 0.05;
    for (index, particle) in particles.iter().enumerate() {
        let active = particle.c2_flags[3].to_bits() & 1 != 0;
        let position = [
            particle.pos_mass[0],
            particle.pos_mass[1],
            particle.pos_mass[2],
        ];
        let velocity = [
            particle.vel_vol[0],
            particle.vel_vol[1],
            particle.vel_vol[2],
        ];
        assert!(
            position.iter().all(|v| v.is_finite()),
            "{label}: non-finite position at particle {index}: {position:?}"
        );
        assert!(
            velocity.iter().all(|v| v.is_finite()),
            "{label}: non-finite velocity at particle {index}: {velocity:?}"
        );
        assert!(
            particle.pos_mass.iter().all(|v| v.is_finite())
                && particle.vel_vol.iter().all(|v| v.is_finite())
                && particle.c0_wet.iter().all(|v| v.is_finite())
                && particle.c1_age.iter().all(|v| v.is_finite())
                && particle.c2_flags.iter().all(|v| v.is_finite()),
            "{label}: non-finite lane at particle {index}"
        );
        if active {
            assert!(
                particle.pos_mass[3] > 0.0,
                "{label}: active particle {index} has non-positive mass {}",
                particle.pos_mass[3]
            );
            for axis in 0..3 {
                assert!(
                    position[axis] >= domain.domain_min[axis] - 2.0 * dx
                        && position[axis] <= domain.domain_max[axis] + 2.0 * dx,
                    "{label}: particle {index} escaped axis {axis}: {position:?}"
                );
            }
            let speed =
                (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2])
                    .sqrt();
            assert!(
                speed <= max_speed,
                "{label}: particle {index} speed {speed} exceeds clamp {max_speed}"
            );
        }
    }
}
