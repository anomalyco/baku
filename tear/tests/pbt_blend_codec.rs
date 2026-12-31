//! Keep Tear's isolated workspace and the codec's dependency graph independent.
//! Launch the real integration test executable once per shrinkable input. A
//! panic, abort or failed oracle in the child fails that exact property case.
use std::{path::PathBuf, process::Command, sync::OnceLock};
use tear_pbt::prelude::*;

fn run(case: &str, seed: u32) -> bool {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    let exe = EXE.get_or_init(|| {
        let out = Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-blend",
                "--test",
                "properties",
                "--no-run",
                "--message-format=json-render-diagnostics",
            ])
            .stderr(std::process::Stdio::inherit())
            .output()
            .expect("build ba-blend oracle");
        assert!(out.status.success());
        out.stdout
            .split(|&b| b == b'\n')
            .find_map(|line| {
                let msg: serde_json::Value = serde_json::from_slice(line).ok()?;
                (msg["target"]["name"] == "properties")
                    .then(|| msg["executable"].as_str().map(PathBuf::from))?
            })
            .expect("ba-blend properties executable")
    });
    static BA: OnceLock<PathBuf> = OnceLock::new();
    let ba = BA.get_or_init(|| {
        if let Some(p) = std::env::var_os("BA_BLEND_ORACLE") {
            return PathBuf::from(p);
        }
        let root = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let suffix = std::env::consts::EXE_SUFFIX;
        let out_dir = std::env::var_os("CARGO_TARGET_DIR")
            .filter(|v| !v.is_empty())
            .map(|td| PathBuf::from(td).join("blood-host"))
            .unwrap_or_else(|| root.join("target/blood-host"));
        let mut dirs = Vec::new();
        if let Some(dir) = std::env::var_os("BA_TEAR_BIN_DIR").filter(|v| !v.is_empty()) {
            dirs.push(PathBuf::from(dir));
        }
        dirs.push(out_dir.join("bin"));
        dirs.push(root.join("target/blood-host/bin"));
        dirs.push(root.join("dist/blood-host/bin"));
        for dir in dirs {
            let cand = dir.join(format!("ba{suffix}"));
            if cand.is_file() {
                return cand;
            }
        }
        let status = Command::new(root.join("tools/build-blood-host.sh"))
            .current_dir(&root)
            .env("CARGO_LOCKED", "true")
            .arg("--out")
            .arg(&out_dir)
            .status()
            .expect("build pure-Blood host for blend oracle");
        assert!(status.success());
        out_dir.join("bin").join(format!("ba{suffix}"))
    });
    let out = Command::new(exe)
        .args(["--exact", case, "--include-ignored"])
        .env("BLEND_CASE", seed.to_string())
        .env("BA_BLEND_ORACLE", ba)
        .output()
        .expect("run codec property");
    if !out.status.success() {
        eprintln!(
            "case {seed}: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed")
}

/// P-BL-1: corrupt container and SDNA boundaries, lengths and counts.
#[tear_pbt::test]
fn malformed() {
    property(r#gen::u32_range(0..=u32::MAX), |_, seed| {
        prop_assert!(run("malformed", seed));
    })
    .property_id("P-BL-1")
    .seed(0xBA_4A_01)
    .check();
}

/// P-BL-2: deterministic structural and opaque byte preservation.
#[tear_pbt::test]
fn preservation() {
    property(r#gen::u32_range(0..=u32::MAX), |_, seed| {
        prop_assert!(run("preservation", seed));
    })
    .property_id("P-BL-2")
    .seed(0xBA_4A_02)
    .check();
}

/// P-BL-3: Blender itself opens, queries, renders, saves and reopens each case.
#[tear_pbt::test]
fn blender() {
    property(r#gen::u32_range(0..=u32::MAX), |_, seed| {
        prop_assert!(run("blender", seed));
    })
    .property_id("P-BL-3")
    .seed(0xBA_4A_03)
    .runs(3)
    .check();
}

fn simple_scene_blend() -> Vec<u8> {
    use ba_data_abi::blend::{
        Compression,
        writer::{Geometry, MeshObject, Scene, Shader, Transform},
    };
    let scene = Scene {
        materials: vec![
            Shader {
                name: "Red".into(),
                base_color: [1.0, 0.0, 0.0, 1.0],
                roughness: 0.25,
                metallic: 0.5,
                ..Default::default()
            },
            Shader {
                name: "Blue".into(),
                base_color: [0.0, 0.0, 1.0, 1.0],
                roughness: 0.75,
                metallic: 0.1,
                ..Default::default()
            },
        ],
        meshes: vec![MeshObject {
            name: "Patch".into(),
            transform: Transform {
                location: [0.5, 0.25, 0.125],
                rotation: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            geometry: Geometry {
                positions: vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                face_offsets: vec![0, 3, 6],
                corner_verts: vec![0, 1, 2, 0, 3, 1],
                uvs: vec![
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [0.0, 1.0],
                ],
                material_indices: vec![0, 1],
                ..Default::default()
            },
        }],
        ..Default::default()
    };
    scene.encode(Compression::Raw).unwrap()
}

fn dense_grid(side: u32) -> ba_data_abi::blend::writer::Geometry {
    use ba_data_abi::blend::writer::Geometry;
    let w = side + 1;
    let cells = (side * side) as usize;
    let mut positions = Vec::with_capacity((w * w) as usize);
    for y in 0..w {
        for x in 0..w {
            positions.push([
                x as f32 * 0.03125 - 3.5,
                y as f32 * 0.03125,
                ((x * 7 + y * 13) % 97) as f32 * 0.001,
            ]);
        }
    }
    let mut face_offsets = Vec::with_capacity(cells * 2 + 1);
    let mut corner_verts = Vec::with_capacity(cells * 6);
    let mut uvs = Vec::with_capacity(cells * 6);
    let mut material_indices = Vec::with_capacity(cells * 2);
    face_offsets.push(0);
    let mut material = 0;
    for y in 0..side {
        for x in 0..side {
            let i = y * w + x;
            let quad = [i, i + 1, i + w, i + w + 1];
            let uv = [
                [x as f32 / side as f32, y as f32 / side as f32],
                [(x + 1) as f32 / side as f32, y as f32 / side as f32],
                [x as f32 / side as f32, (y + 1) as f32 / side as f32],
                [(x + 1) as f32 / side as f32, (y + 1) as f32 / side as f32],
            ];
            for tri in [[0, 1, 2], [2, 1, 3]] {
                for &corner in &tri {
                    corner_verts.push(quad[corner] as i32);
                    uvs.push(uv[corner]);
                }
                face_offsets.push(corner_verts.len() as i32);
                material_indices.push(material % 3);
                material += 1;
            }
        }
    }
    Geometry {
        positions,
        edges: Vec::new(),
        face_offsets,
        corner_verts,
        uvs,
        material_indices,
    }
}

#[cfg(unix)]
struct FileMapping {
    ptr: *mut libc::c_void,
    len: usize,
}

#[cfg(unix)]
impl AsRef<[u8]> for FileMapping {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: ptr/len describe the live read-only mapping owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
    }
}

#[cfg(unix)]
impl Drop for FileMapping {
    fn drop(&mut self) {
        // SAFETY: self owns the mapping returned by mmap with the same length.
        let _ = unsafe { libc::munmap(self.ptr, self.len) };
    }
}

// SAFETY: the mapping is immutable and unmapped only when FileMapping drops.
#[cfg(unix)]
unsafe impl Send for FileMapping {}
// SAFETY: concurrent reads of the read-only mapping are sound.
#[cfg(unix)]
unsafe impl Sync for FileMapping {}

#[cfg(unix)]
fn mmap_read(path: &std::path::Path) -> std::sync::Arc<dyn AsRef<[u8]> + Send + Sync> {
    use std::os::unix::io::AsRawFd;
    let file = std::fs::File::open(path).unwrap();
    let len = usize::try_from(file.metadata().unwrap().len()).unwrap();
    assert!(len > 0);
    // SAFETY: read-only private mapping of an immutable fixture file; the fd
    // only needs to remain open until mmap returns.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    assert_ne!(
        ptr,
        libc::MAP_FAILED,
        "mmap failed: {}",
        std::io::Error::last_os_error()
    );
    assert!((ptr as usize).is_multiple_of(64));
    std::sync::Arc::new(FileMapping { ptr, len })
}

#[cfg(not(unix))]
fn mmap_read(path: &std::path::Path) -> std::sync::Arc<dyn AsRef<[u8]> + Send + Sync> {
    std::sync::Arc::new(std::fs::read(path).unwrap())
}

#[test]
fn large_blend_mmap_roundtrip_fidelity() {
    use ba_data_abi::blend::{
        Blend, Compression,
        writer::{MeshObject, Scene, Shader, Transform},
    };

    let side = 320u32;
    let dense = dense_grid(side);
    let expected_verts = (side as usize + 1) * (side as usize + 1);
    let expected_tris = side as usize * side as usize * 2;
    assert_eq!(dense.positions.len(), expected_verts);
    assert!(dense.positions.len() > 100_000);
    assert_eq!(dense.material_indices.len(), expected_tris);
    assert!(dense.material_indices.len() > 100_000);
    let accent = dense_grid(16);
    let material_specs = [
        ("Slate", [0.125f32, 0.25, 0.5, 1.0], 0.33f32, 0.75f32),
        ("Ivy", [0.05, 0.65, 0.2, 1.0], 0.6, 0.0),
        ("Amber", [0.9, 0.45, 0.05, 1.0], 0.2, 0.4),
    ];
    let scene = Scene {
        materials: material_specs
            .iter()
            .map(|(name, base_color, roughness, metallic)| Shader {
                name: (*name).into(),
                base_color: *base_color,
                roughness: *roughness,
                metallic: *metallic,
                emission_color: [0.25, 0.5, 0.75],
                emission_strength: 1.5,
                transmission: 0.1,
                bump_strength: 0.8,
                noise_scale: 7.5,
            })
            .collect(),
        meshes: vec![
            MeshObject {
                name: "DenseGrid".into(),
                transform: Transform {
                    location: [1.5, -2.25, 3.75],
                    rotation: [0.1, 0.2, 0.3],
                    scale: [0.9, 1.1, 1.2],
                },
                geometry: dense.clone(),
            },
            MeshObject {
                name: "Accent".into(),
                transform: Transform {
                    location: [-4.0, 5.5, 6.5],
                    rotation: [0.4, -0.5, 0.6],
                    scale: [2.0, 0.5, 1.5],
                },
                geometry: accent.clone(),
            },
        ],
        camera: Transform {
            location: [9.0, -8.0, 7.0],
            rotation: [0.7, 0.8, 0.9],
            scale: [1.0, 1.0, 1.0],
        },
        lens: 42.5,
        light: Transform {
            location: [2.5, -3.5, 4.5],
            rotation: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        energy: 777.5,
        light_color: [0.9, 0.8, 0.7],
        world_color: [0.02, 0.03, 0.04],
    };
    let raw = scene.encode(Compression::Raw).unwrap();
    assert!(
        raw.len() > 8 * 1024 * 1024,
        "raw blend is {} bytes",
        raw.len()
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large.blend");
    std::fs::write(&path, &raw).unwrap();

    let backing = mmap_read(&path);
    let mapped_ptr = backing.as_ref().as_ref().as_ptr();
    assert!((mapped_ptr as usize).is_multiple_of(64));
    let file = Blend::from_shared_bytes(backing.clone(), usize::MAX).unwrap();
    assert_eq!(
        file.as_bytes().as_ptr(),
        mapped_ptr,
        "mmap read copied bytes"
    );
    assert_eq!(file.as_bytes().len(), raw.len());
    assert!(!file.has_materialized_bytes());
    assert_eq!(file.serialized_len(), raw.len());
    assert!(file.bytes_eq(&raw));
    assert_eq!(file.header().version, 503);

    let header = file.header();
    let mut cursor = header.len_bytes();
    for block in file.blocks() {
        assert_eq!(block.start, cursor + header.block_size());
        let payload = file.payload(block);
        assert_eq!(payload.len(), block.len);
        assert_eq!(payload, &raw[block.start..block.start + block.len]);
        cursor = block.start + block.len;
    }
    assert_eq!(cursor, raw.len());
    assert_eq!(file.to_bytes(Compression::Raw).unwrap(), raw);

    let meshes: Vec<_> = file.meshes().map(|mesh| mesh.unwrap()).collect();
    assert_eq!(meshes.len(), 2);
    let dense_mesh = meshes.iter().find(|mesh| mesh.name == "DenseGrid").unwrap();
    assert_eq!(dense_mesh.positions.len(), dense.positions.len());
    for (index, (got, expected)) in dense_mesh
        .positions
        .iter()
        .zip(&dense.positions)
        .enumerate()
    {
        for (axis, (g, e)) in got.iter().zip(expected).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "position {index} axis {axis}");
        }
    }
    assert_eq!(dense_mesh.corner_verts, dense.corner_verts);
    assert_eq!(dense_mesh.face_offsets, dense.face_offsets);
    assert_eq!(dense_mesh.material_indices, dense.material_indices);
    assert_eq!(dense_mesh.uvs.len(), dense.uvs.len());
    for (index, (got, expected)) in dense_mesh.uvs.iter().zip(&dense.uvs).enumerate() {
        assert_eq!(got[0].to_bits(), expected[0].to_bits(), "uv {index} u");
        assert_eq!(got[1].to_bits(), expected[1].to_bits(), "uv {index} v");
    }
    assert!(dense_mesh.uv_map("UVMap").is_some());
    assert_eq!(dense_mesh.corner_edges.len(), dense_mesh.corner_verts.len());
    assert_eq!(
        dense_mesh.edges.len(),
        3 * side as usize * side as usize + 2 * side as usize
    );
    for (face_index, offsets) in dense_mesh.face_offsets.windows(2).enumerate() {
        let start = offsets[0] as usize;
        let end = offsets[1] as usize;
        assert!(end > start);
        for corner in start..end {
            let a = dense_mesh.corner_verts[corner];
            let b = dense_mesh.corner_verts[if corner + 1 == end { start } else { corner + 1 }];
            let edge_index = dense_mesh.corner_edges[corner] as usize;
            let edge = dense_mesh.edges[edge_index];
            let mut got = [edge[0], edge[1]];
            got.sort_unstable();
            let mut want = [a, b];
            want.sort_unstable();
            assert_eq!(got, want, "face {face_index} corner {corner}");
        }
    }
    let accent_mesh = meshes.iter().find(|mesh| mesh.name == "Accent").unwrap();
    assert_eq!(accent_mesh.positions.len(), accent.positions.len());
    assert_eq!(accent_mesh.corner_verts, accent.corner_verts);

    let objects: Vec<_> = file.objects().collect();
    assert_eq!(objects.len(), 4);
    for (name, location, rotation, scale) in [
        (
            "DenseGrid",
            [1.5f32, -2.25, 3.75],
            [0.1f32, 0.2, 0.3],
            [0.9f32, 1.1, 1.2],
        ),
        (
            "Accent",
            [-4.0, 5.5, 6.5],
            [0.4, -0.5, 0.6],
            [2.0, 0.5, 1.5],
        ),
    ] {
        let object = objects.iter().find(|object| object.name == name).unwrap();
        for (a, b) in object.loc.iter().zip(location) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in object.rot.iter().zip(rotation) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in object.scale.iter().zip(scale) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let slots: Vec<_> = object
            .material_slots
            .iter()
            .map(|slot| slot.name.as_str())
            .collect();
        assert_eq!(slots, ["Slate", "Ivy", "Amber"]);
    }

    let materials: Vec<_> = file.materials().collect();
    assert_eq!(materials.len(), material_specs.len());
    for (name, color, roughness, metallic) in material_specs {
        let material = materials
            .iter()
            .find(|material| material.name == name)
            .unwrap();
        for (got, expected) in material.base_color.iter().zip(color) {
            assert_eq!(got.to_bits(), expected.to_bits(), "material {name} color");
        }
        let bsdf = material.bsdf().expect("principled bsdf");
        assert!(
            (bsdf.roughness - roughness).abs() < 1.0e-6,
            "{name} roughness"
        );
        assert!((bsdf.metallic - metallic).abs() < 1.0e-6, "{name} metallic");
    }
}

fn basim_trailer(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 12);
    out.extend_from_slice(body);
    out.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
    out.extend_from_slice(b"BASIM001");
    out
}

fn make_basim_index(
    blend_len: usize,
    fluid_span: Option<std::ops::Range<usize>>,
    actor_span: Option<std::ops::Range<usize>>,
) -> ba_commands::farm_abi::sim_bundle::SimIndex {
    use ba_commands::farm_abi::sim_bundle::{
        ActorTrack, FluidLayer, FluidSample, FluidTrack, SimIndex,
    };
    use std::collections::BTreeMap;
    let mut fluid_tracks = Vec::new();
    if let Some(span) = fluid_span {
        let mut frames = BTreeMap::new();
        frames.insert(
            1,
            FluidSample {
                number: 1,
                data: Some(span),
                scalars: None,
            },
        );
        fluid_tracks.push(FluidTrack {
            name: "Liquid".into(),
            layer: FluidLayer::Liquid,
            index: None,
            frames,
        });
    }
    let mut actor_tracks = Vec::new();
    if let Some(span) = actor_span {
        let mut frames = BTreeMap::new();
        frames.insert(1, Some(span));
        frames.insert(2, None);
        actor_tracks.push(ActorTrack {
            entity: "Actor.1".into(),
            frames,
        });
    }
    SimIndex {
        blend: blend_len,
        fluid_tracks,
        snow_chunks: Vec::new(),
        snow_tracks: Vec::new(),
        liquid01_tracks: Vec::new(),
        actor_tracks,
    }
}

#[test]
fn basim001_v1_v2_trailers_roundtrip_and_strip() {
    use ba_data_abi::blend::{Blend, Error};
    use ba_core::dom::NativeEngine;
    use ba_commands::farm_abi::sim_bundle::SimIndex;

    let blend = simple_scene_blend();
    let fluid_payload = b"FLUID_SAMPLE_PAYLOAD_NOT_MAGIC";
    let actor_payload = b"ACTOR_EVAL_V3_PAYLOAD_NOT_MAGIC";
    let fluid_span = blend.len()..blend.len() + fluid_payload.len();
    let actor_span = fluid_span.end..fluid_span.end + actor_payload.len();

    let v1_index = make_basim_index(blend.len(), Some(fluid_span.clone()), None);
    let v1_body = v1_index.encode().unwrap();
    assert_eq!(u32::from_le_bytes(v1_body[..4].try_into().unwrap()), 1);
    let v1_trailer = v1_index.encode_trailer().unwrap();
    let mut v1 = blend.clone();
    v1.extend_from_slice(fluid_payload);
    v1.extend_from_slice(&v1_trailer);

    let v2_index = make_basim_index(
        blend.len(),
        Some(fluid_span.clone()),
        Some(actor_span.clone()),
    );
    let v2_body = v2_index.encode().unwrap();
    assert_eq!(u32::from_le_bytes(v2_body[..4].try_into().unwrap()), 2);
    let v2_trailer = v2_index.encode_trailer().unwrap();
    let mut v2 = blend.clone();
    v2.extend_from_slice(fluid_payload);
    v2.extend_from_slice(actor_payload);
    v2.extend_from_slice(&v2_trailer);

    for (bytes, index, payload_end) in [
        (&v1, &v1_index, fluid_span.end),
        (&v2, &v2_index, actor_span.end),
    ] {
        let (parsed, end) = SimIndex::parse_from_scene(bytes).unwrap().unwrap();
        assert_eq!(end, payload_end);
        assert_eq!(&parsed, index);
        parsed.validate_extents(payload_end, true).unwrap();
    }
    assert!(Blend::parse(&blend).is_ok());
    assert!(matches!(Blend::parse(&v1), Err(Error::Invalid(_))));
    assert!(matches!(Blend::parse(&v2), Err(Error::Invalid(_))));

    let dir = tempfile::tempdir().unwrap();
    let mut roots = Vec::new();
    for (name, bytes) in [
        ("plain.blend", blend.clone()),
        ("v1.blend", v1.clone()),
        ("v2.blend", v2.clone()),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, &bytes).unwrap();
        let mut engine = NativeEngine::init_default(false).unwrap();
        let objects = engine.file_open_copy(&path).unwrap();
        assert_eq!(objects, 3, "{name} object count");
        assert_eq!(engine.document().serialized_len(), blend.len(), "{name}");
        assert_eq!(engine.document().as_bytes(), blend.as_slice(), "{name}");
        roots.push(engine.snapshot().root());
        if name == "v2.blend" {
            let saved = dir.path().join("v2-saved.blend");
            engine.file_save(&saved, false, false).unwrap();
            assert_eq!(std::fs::read(saved).unwrap(), blend);
        }
    }
    assert!(roots.iter().all(|root| *root == roots[0]));
}

#[test]
fn basim001_malformed_and_truncated_trailers_rejected() {
    use ba_core::dom::NativeEngine;

    let blend = simple_scene_blend();
    let fluid_payload = b"FLUID_SAMPLE_PAYLOAD_NOT_MAGIC";
    let actor_payload = b"ACTOR_EVAL_V3_PAYLOAD_NOT_MAGIC";
    let fluid_span = blend.len()..blend.len() + fluid_payload.len();
    let actor_span = fluid_span.end..fluid_span.end + actor_payload.len();
    let valid_index = make_basim_index(blend.len(), Some(fluid_span), Some(actor_span.clone()));
    let valid_trailer = valid_index.encode_trailer().unwrap();
    let index_len = valid_trailer.len() - 12;
    let mut valid = blend.clone();
    valid.extend_from_slice(fluid_payload);
    valid.extend_from_slice(actor_payload);
    valid.extend_from_slice(&valid_trailer);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("case.blend");
    let mut engine = NativeEngine::init_default(false).unwrap();
    let baseline_root = engine.snapshot().root();

    let mut cases: Vec<(String, Vec<u8>)> = Vec::new();
    let footer_len_at = |bytes: &[u8]| bytes.len() - 12;
    for (name, value) in [
        ("len-zero", 0u32),
        ("len-11", 11),
        ("len-max", u32::MAX),
        (
            "len-greater-than-buffer",
            u32::try_from(valid.len()).unwrap(),
        ),
    ] {
        let mut bytes = valid.clone();
        let at = footer_len_at(&bytes);
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        cases.push((name.into(), bytes));
    }
    {
        let mut bytes = valid.clone();
        let at = footer_len_at(&bytes);
        bytes[at..at + 4].copy_from_slice(&(index_len as u32 - 1).to_le_bytes());
        cases.push(("len-short-by-one".into(), bytes));
    }
    {
        let mut bytes = valid.clone();
        let at = footer_len_at(&bytes);
        bytes[at..at + 4].copy_from_slice(&(index_len as u32 + 1).to_le_bytes());
        cases.push(("len-long-by-one".into(), bytes));
    }
    for version in [0u32, 3, u32::MAX] {
        let mut body = valid_trailer[..valid_trailer.len() - 12].to_vec();
        body[..4].copy_from_slice(&version.to_le_bytes());
        let mut bytes = blend.clone();
        bytes.extend_from_slice(fluid_payload);
        bytes.extend_from_slice(actor_payload);
        bytes.extend_from_slice(&basim_trailer(&body));
        cases.push((format!("version-{version}"), bytes));
    }
    for (name, declared) in [
        ("blend-zero", 0u64),
        ("blend-past-end", (actor_span.end + 1) as u64),
        ("blend-u64-max", u64::MAX),
        ("blend-into-payload", (blend.len() + 1) as u64),
    ] {
        let mut body = valid_trailer[..valid_trailer.len() - 12].to_vec();
        body[4..12].copy_from_slice(&declared.to_le_bytes());
        let mut bytes = blend.clone();
        bytes.extend_from_slice(fluid_payload);
        bytes.extend_from_slice(actor_payload);
        bytes.extend_from_slice(&basim_trailer(&body));
        cases.push((name.into(), bytes));
    }
    {
        let mut bytes = valid.clone();
        let last = bytes.len() - 1;
        bytes[last] = b'2';
        cases.push(("corrupt-magic".into(), bytes));
    }
    {
        let mut bytes = valid.clone();
        bytes.extend_from_slice(b"trailing");
        cases.push(("trailing-after-footer".into(), bytes));
    }
    {
        // Footer claims only 8 body bytes (< 12, the minimum BASIM001 header).
        let mut bytes = blend.clone();
        bytes.extend_from_slice(fluid_payload);
        bytes.extend_from_slice(&[0u8; 16]);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(b"BASIM001");
        cases.push(("len-below-minimum".into(), bytes));
    }
    let mut truncation_cuts = vec![
        blend.len() + 1,
        blend.len() + fluid_payload.len(),
        blend.len() + fluid_payload.len() + actor_payload.len() + 1,
        valid.len() - 16,
        valid.len() - 12,
        valid.len() - 11,
        valid.len() - 8,
        valid.len() - 4,
        valid.len() - 1,
    ];
    truncation_cuts.retain(|cut| *cut > blend.len() && *cut < valid.len());
    truncation_cuts.sort_unstable();
    truncation_cuts.dedup();
    for cut in truncation_cuts {
        cases.push((format!("truncated-at-{cut}"), valid[..cut].to_vec()));
    }

    for (name, bytes) in cases {
        std::fs::write(&path, &bytes).unwrap();
        let result = engine.file_open_copy(&path);
        assert!(result.is_err(), "{name}: malformed trailer was accepted");
        assert_eq!(
            engine.snapshot().root(),
            baseline_root,
            "{name}: state changed"
        );
    }
    // Sanity: the untampered wrapped file opens and strips cleanly.
    std::fs::write(&path, &valid).unwrap();
    assert!(engine.file_open_copy(&path).unwrap() > 0);
}

#[test]
fn truncated_and_corrupt_blends_rejected_cleanly() {
    use ba_data_abi::blend::{Blend, Error};

    fn assert_invalid(bytes: &[u8], what: &str) {
        match Blend::parse(bytes) {
            Err(Error::Invalid(_) | Error::Io(_)) => {}
            Ok(_) => panic!("{what}: corrupt blend unexpectedly parsed"),
        }
    }

    let raw = simple_scene_blend();
    let file = Blend::parse(&raw).unwrap();
    let header = file.header();
    let dna_block = *file
        .blocks()
        .iter()
        .find(|block| block.code == *b"DNA1")
        .expect("DNA1 block");
    let endb = *file
        .blocks()
        .iter()
        .find(|block| block.code == *b"ENDB")
        .expect("ENDB block");
    assert_eq!(endb.start, raw.len());
    assert_eq!(
        endb.start - header.block_size(),
        raw.len() - header.block_size()
    );

    let mut cuts = Vec::new();
    for cut in 0..=header.len_bytes() + header.block_size() {
        cuts.push(cut);
    }
    for block in file.blocks() {
        let header_offset = block.start - header.block_size();
        for delta in 0..=header.block_size() {
            cuts.push(header_offset + delta);
        }
        cuts.push(block.start);
        cuts.push(block.start + block.len / 2);
        cuts.push(block.start + block.len.saturating_sub(1));
        cuts.push(block.start + block.len);
    }
    for delta in [1, 4, 8, 16, 32, 64, 256, 1024] {
        if delta < dna_block.len {
            cuts.push(dna_block.start + delta);
            cuts.push(dna_block.start + dna_block.len - delta);
        }
    }
    for step in 1..=24u64 {
        cuts.push(dna_block.start + (dna_block.len as u64 * step / 25) as usize);
    }
    for delta in 0..=header.block_size() + 4 {
        cuts.push(raw.len().saturating_sub(delta));
    }
    cuts.retain(|cut| *cut < raw.len());
    cuts.sort_unstable();
    cuts.dedup();
    for cut in cuts {
        assert_invalid(&raw[..cut], &format!("truncated at byte {cut}"));
    }

    let mut bytes = raw.clone();
    bytes[0] = b'X';
    assert_invalid(&bytes, "bad magic");
    let mut bytes = raw.clone();
    bytes[..7].copy_from_slice(b"BLENDEQ");
    assert_invalid(&bytes, "bad magic prefix");
    for legacy in [
        b"BLENDER-v503".as_slice(),
        b"BLENDER_v503".as_slice(),
        b"BLENDER-V503".as_slice(),
        b"BLENDER_B503".as_slice(),
    ] {
        let mut bytes = raw.clone();
        bytes[..12].copy_from_slice(legacy);
        assert_invalid(&bytes, "legacy or invalid header");
    }
    let mut bytes = raw.clone();
    bytes[..17].copy_from_slice(b"BLENDER17-02v0503");
    assert_invalid(&bytes, "bogus header format/pointer width");
    let mut bytes = raw.clone();
    bytes[12] = b'>';
    assert_invalid(&bytes, "big-endian header");
    let mut bytes = raw.clone();
    bytes[..17].copy_from_slice(b"BLENDER17-01v0499");
    assert_invalid(&bytes, "legacy version number");
    let mut bytes = raw.clone();
    bytes[13] = b'x';
    assert_invalid(&bytes, "non-numeric version");

    let first_header = header.len_bytes();
    for (name, field, value) in [
        ("negative sdna", 4usize, u64::from(u32::MAX)),
        ("negative len", 16usize, u64::MAX),
        ("absurd len", 16usize, i64::MAX as u64),
        ("negative count", 24usize, u64::MAX),
        ("absurd count", 24usize, i64::MAX as u64),
    ] {
        let mut bytes = raw.clone();
        bytes[first_header + field..first_header + field + 8].copy_from_slice(&value.to_le_bytes());
        assert_invalid(&bytes, name);
    }
    let mut bytes = raw.clone();
    bytes[dna_block.start - header.block_size() + 4..dna_block.start - header.block_size() + 8]
        .copy_from_slice(&i32::MAX.to_le_bytes());
    assert_invalid(&bytes, "out-of-range SDNA index");
    let mut bytes = raw.clone();
    bytes[first_header + 24..first_header + 32].copy_from_slice(&0i64.to_le_bytes());
    assert_invalid(&bytes, "zero typed block count");

    let mut bytes = raw.clone();
    let endb_len = endb.start - header.block_size() + 16;
    bytes[endb_len..endb_len + 8].copy_from_slice(&1i64.to_le_bytes());
    bytes.push(0);
    assert_invalid(&bytes, "non-empty ENDB payload");
    let mut bytes = raw.clone();
    bytes.push(0);
    assert_invalid(&bytes, "trailing bytes after ENDB");
    assert_invalid(&raw[..raw.len() - header.block_size()], "missing ENDB");

    let dna_header = dna_block.start - header.block_size();
    let mut missing_dna = Vec::with_capacity(raw.len() - (header.block_size() + dna_block.len));
    missing_dna.extend_from_slice(&raw[..dna_header]);
    missing_dna.extend_from_slice(&raw[dna_block.start + dna_block.len..]);
    assert_invalid(&missing_dna, "missing DNA1");

    let dna = &raw[dna_block.start..dna_block.start + dna_block.len];
    let find_tag = |tag: &[u8; 4]| {
        dna.windows(4)
            .position(|window| window == tag)
            .unwrap_or_else(|| panic!("missing SDNA tag {tag:?}"))
    };
    let structures = file.dna().structures();
    let strc = find_tag(b"STRC");
    let tlen = find_tag(b"TLEN");
    let name_tag = find_tag(b"NAME");
    let type_tag = find_tag(b"TYPE");
    let first_struct = strc + 8;
    let (struct_type_index_offset, struct_count_offset) = (first_struct, strc + 4);
    for (name, offset) in [
        ("SDNA magic", dna_block.start),
        ("NAME tag", dna_block.start + name_tag),
        ("TYPE tag", dna_block.start + type_tag),
        ("TLEN tag", dna_block.start + tlen),
        ("STRC tag", dna_block.start + strc),
    ] {
        let mut bytes = raw.clone();
        bytes[offset] ^= 0x01;
        assert_invalid(&bytes, name);
    }
    for (name, value, offset) in [
        ("struct count max", u32::MAX, struct_count_offset),
        ("struct count zero", 0, struct_count_offset),
    ] {
        let mut bytes = raw.clone();
        bytes[dna_block.start + offset..dna_block.start + offset + 4]
            .copy_from_slice(&value.to_le_bytes());
        assert_invalid(&bytes, name);
    }
    let mut bytes = raw.clone();
    bytes[dna_block.start + struct_type_index_offset
        ..dna_block.start + struct_type_index_offset + 2]
        .copy_from_slice(&u16::MAX.to_le_bytes());
    assert_invalid(&bytes, "invalid struct type index");
    let first_with_fields = structures
        .iter()
        .enumerate()
        .find(|(_, structure)| !structure.fields.is_empty())
        .expect("a structure with fields");
    let mut struct_offset = first_struct;
    for (index, structure) in structures.iter().enumerate() {
        if index == first_with_fields.0 {
            break;
        }
        struct_offset += 4 + structure.fields.len() * 4;
    }
    let field_offset = struct_offset + 4;
    let mut bytes = raw.clone();
    bytes[dna_block.start + field_offset..dna_block.start + field_offset + 2]
        .copy_from_slice(&u16::MAX.to_le_bytes());
    assert_invalid(&bytes, "invalid field type index");
    let mut bytes = raw.clone();
    bytes[dna_block.start + field_offset + 2..dna_block.start + field_offset + 4]
        .copy_from_slice(&u16::MAX.to_le_bytes());
    assert_invalid(&bytes, "invalid field name index");

    let first_non_pointer = structures
        .iter()
        .find(|structure| !structure.fields.is_empty())
        .and_then(|structure| structure.fields.iter().find(|field| !field.pointer));
    if let Some(field) = first_non_pointer {
        let mut bytes = raw.clone();
        let type_size_offset = tlen + 4 + field.ty * 2;
        let current = u16::from_le_bytes(
            bytes[dna_block.start + type_size_offset..dna_block.start + type_size_offset + 2]
                .try_into()
                .unwrap(),
        );
        let mutated = if current == u16::MAX {
            current - 1
        } else {
            current + 1
        };
        bytes[dna_block.start + type_size_offset..dna_block.start + type_size_offset + 2]
            .copy_from_slice(&mutated.to_le_bytes());
        assert_invalid(&bytes, "mutated TLEN field size");
    }

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let offset = dna_block.start + (state as usize % dna_block.len);
        let mut bytes = raw.clone();
        bytes[offset] ^= 1u8 << ((state >> 32) % 8);
        let _ = Blend::parse(&bytes);
    }
}
