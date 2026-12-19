use ba_blend::{
    Blend, Compression,
    writer::{Geometry, MeshObject, Scene},
};
use flate2::{Compression as Level, write::GzEncoder};
use std::io::Write;

/// Blender serializes Attribute and AttributeArray via temporary buffers,
/// whose addresses can be reused by the next ME group. Simulate the actual
/// pattern from two 5.3 meshes of different sizes.
#[test]
fn scoped_data_addresses() {
    let objects = ["Small", "Large"]
        .into_iter()
        .enumerate()
        .map(|(i, name)| MeshObject {
            name: name.into(),
            geometry: Geometry {
                positions: vec![[1., 2., 3.]; i + 1],
                ..Default::default()
            },
            ..Default::default()
        })
        .collect();
    let mut raw = Scene {
        meshes: objects,
        ..Default::default()
    }
    .encode(Compression::Raw)
    .unwrap();
    let file = Blend::parse(&raw).unwrap();
    let mut ids = file.ids("ME");
    let field = "attribute_storage.dna_attributes";
    let first = ids.next().unwrap().ptr(field);
    let second = ids.next().unwrap();
    let from = file.block(second.old()).unwrap().start + second.field(field).unwrap().offset();
    let to = file.block(second.ptr(field)).unwrap().start - file.header().block_size() + 8;
    drop(ids);
    raw[from..from + 8].copy_from_slice(&first.to_le_bytes());
    raw[to..to + 8].copy_from_slice(&first.to_le_bytes());
    let file = Blend::parse(&raw).unwrap();
    assert!(file.block(first).is_none());
    let sizes: Vec<_> = file
        .ids("ME")
        .map(|me| {
            me.array(field)
                .next()
                .unwrap()
                .follow("data")
                .unwrap()
                .int("size")
        })
        .collect();
    assert_eq!(sizes, [1, 2]);
    assert_eq!(
        file.meshes()
            .map(|m| m.unwrap().positions.len())
            .collect::<Vec<_>>(),
        [1, 2]
    );
}

#[test]
fn streaming_and_seek_table() {
    let raw = Scene::default().encode(Compression::Raw).unwrap();
    let mut gz = GzEncoder::new(Vec::new(), Level::fast());
    gz.write_all(&raw).unwrap();
    let gzip = gz.finish().unwrap();
    let mut frames = Vec::new();
    for part in raw.chunks(60000) {
        frames.extend(ruzstd::encoding::compress_to_vec(
            part,
            ruzstd::encoding::CompressionLevel::Fastest,
        ));
    }
    frames.extend_from_slice(&[0x5e, 0x2a, 0x4d, 0x18, 3, 0, 0, 0, 1, 2, 3]);
    for input in [&raw, &gzip, &frames] {
        assert_eq!(
            Blend::from_reader(input.as_slice(), raw.len())
                .unwrap()
                .as_bytes(),
            raw
        );
        assert!(Blend::from_reader(input.as_slice(), raw.len() - 1).is_err());
        assert_eq!(Blend::parse(input).unwrap().as_bytes(), raw);
    }
    frames.pop();
    assert!(Blend::parse(&frames).is_err());
}
