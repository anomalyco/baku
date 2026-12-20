//! P-PB-6. Bound output growth independently of machine speed. On Linux also
//! measure the large case's actual process high water mark in isolation.
use ba_blend::{
    Blend, Compression,
    writer::{Geometry, MeshObject, Scene},
};
use serde_json::Value;

fn grid(cols: usize, rows: usize, amplitude: f32) -> usize {
    let triangles = 2 * cols * rows;
    let mut geo = Geometry {
        positions: (0..=rows)
            .flat_map(|y| {
                (0..=cols).map(move |x| [x as f32, y as f32, amplitude * ((x + y) % 3) as f32])
            })
            .collect(),
        face_offsets: (0..=triangles).map(|t| 3 * t as i32).collect(),
        corner_verts: Vec::with_capacity(3 * triangles),
        ..Default::default()
    };
    for y in 0..rows {
        for x in 0..cols {
            let a = (y * (cols + 1) + x) as i32;
            let c = a + cols as i32 + 1;
            geo.corner_verts.extend([a, a + 1, c + 1, a, c + 1, c]);
        }
    }
    let scene = Scene {
        meshes: vec![MeshObject {
            name: "Grid".into(),
            geometry: geo,
            ..Default::default()
        }],
        ..Default::default()
    };
    let raw = scene.encode(Compression::Raw).unwrap();
    drop(scene);
    let start = std::time::Instant::now();
    let file = Blend::parse(&raw).unwrap();
    let bytes = ba_blend::glb::export(&file, None).unwrap();
    if triangles >= 100_000 {
        eprintln!(
            "{triangles} triangles: {:?}, {} bytes",
            start.elapsed(),
            bytes.len()
        );
    }
    assert!(bytes.len() <= 65536 + triangles * 128);
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json: Value = serde_json::from_slice(&bytes[20..20 + len]).unwrap();
    let prim = &json["meshes"][0]["primitives"][0];
    let idx = prim["indices"].as_u64().unwrap() as usize;
    assert_eq!(json["accessors"][idx]["count"], 3 * triangles);
    bytes.len()
}

#[test]
fn stress() {
    let seed = std::env::var("BLEND_CASE")
        .unwrap_or_default()
        .parse::<u32>()
        .unwrap_or(42);
    let cols = 4 + (seed as usize & 31);
    let rows = 4 + ((seed as usize >> 5) & 31);
    let amplitude = (seed >> 10) as f32 / (1 << 22) as f32;
    let small = grid(cols, rows, amplitude);
    let large = grid(cols * 2, rows * 2, amplitude);
    assert!(
        large > small && large <= small * 5,
        "{small} -> {large} bytes"
    );
}

#[test]
fn large_mesh() {
    grid(256, 200, 0.375);
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let peak = status
            .lines()
            .find(|s| s.starts_with("VmHWM:"))
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<usize>()
            .unwrap();
        eprintln!("peak: {peak} KiB");
        assert!(peak < 256 * 1024, "exceeded 256 MiB: {peak} KiB");
    }
}
