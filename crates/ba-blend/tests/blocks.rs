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
#[test]
fn attribute_single_buffers_and_meshes_agree() {
    let raw = Scene {
        materials: vec![
            ba_blend::writer::Shader {
                name: "M0".into(),
                ..Default::default()
            },
            ba_blend::writer::Shader {
                name: "M1".into(),
                ..Default::default()
            },
        ],
        meshes: vec![MeshObject {
            name: "Quad".into(),
            geometry: Geometry {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                face_offsets: vec![0, 3, 6],
                corner_verts: vec![0, 1, 2, 0, 2, 3],
                uvs: vec![[0.25, 0.75]; 6],
                material_indices: vec![1, 1],
                ..Default::default()
            },
            ..Default::default()
        }],
        ..Default::default()
    }
    .encode(Compression::Raw)
    .unwrap();

    // Rewrite `UVMap` and `material_index` from `AttributeArray` (storage_type 0)
    // to `AttributeSingle` (storage_type 1, 1-element payload), matching Blender 5.3.
    let mut patched = raw;
    let file = Blend::parse(&patched).unwrap();
    let header = file.header();
    let single_sdna = file.dna().find("AttributeSingle").unwrap();
    for (target_name, elem_len) in [("UVMap", 8usize), ("material_index", 4usize)] {
        let (storage_off, array_old, data_start, data_old) = {
            let file_now = Blend::parse(&patched).unwrap();
            let me = file_now.ids("ME").next().unwrap();
            let attrs_b = file_now
                .block(me.ptr("attribute_storage.dna_attributes"))
                .unwrap();
            let attr = me
                .array("attribute_storage.dna_attributes")
                .find(|a| a.string("name") == target_name)
                .unwrap();
            let storage_off = attrs_b.start + attr.field("storage_type").unwrap().offset();
            let array_val = attr.follow("data").unwrap();
            let data_b = file_now.block(array_val.ptr("data")).unwrap();
            (storage_off, array_val.old(), data_b.start, data_b.old)
        };
        patched[storage_off] = 1;
        let mut new_data_bhead = ba_blend::Block {
            code: *b"DATA",
            old: data_old,
            sdna: 0,
            count: 1,
            len: elem_len,
            start: 0,
        }
        .encode(header)
        .unwrap();
        new_data_bhead.extend_from_slice(&patched[data_start..data_start + elem_len]);

        let data_b = *Blend::parse(&patched)
            .unwrap()
            .blocks()
            .iter()
            .find(|b| b.old == data_old)
            .unwrap();
        let data_hdr = data_b.start - header.block_size();
        patched.splice(data_hdr..data_b.start + data_b.len, new_data_bhead);

        let (arr_b, single_struct_size) = {
            let file_now = Blend::parse(&patched).unwrap();
            let arr_b = *file_now
                .blocks()
                .iter()
                .find(|b| b.old == array_old)
                .unwrap();
            (arr_b, file_now.dna().structure(single_sdna).unwrap().size)
        };
        let arr_hdr = arr_b.start - header.block_size();
        let mut single_bytes = vec![0u8; single_struct_size];
        single_bytes[..8].copy_from_slice(&data_old.to_le_bytes());
        let mut new_single_block = ba_blend::Block {
            code: *b"DATA",
            old: array_old,
            sdna: single_sdna,
            count: 1,
            len: single_struct_size,
            start: 0,
        }
        .encode(header)
        .unwrap();
        new_single_block.extend_from_slice(&single_bytes);
        patched.splice(arr_hdr..arr_b.start + arr_b.len, new_single_block);
    }

    let file = Blend::parse(&patched).unwrap();
    let owned = file.meshes().next().unwrap().unwrap();
    assert_eq!(owned.material_indices, [1, 1]);
    assert_eq!(owned.uvs.as_ref(), &[[0.25, 0.75]; 6]);

    let buf = file.mesh_buffers().next().unwrap().unwrap();
    let mats = buf
        .material_indices
        .expect("AttributeSingle material_index");
    assert_eq!(mats.items.len(), 1);
    assert_eq!(mats.len, 2);
    assert_eq!(i32::from_le_bytes(*mats.get(0).unwrap()), 1);
    assert_eq!(i32::from_le_bytes(*mats.get(1).unwrap()), 1);
    assert!(mats.get(2).is_none());

    let uvs = buf.uvs.expect("AttributeSingle UVMap");
    assert_eq!(uvs.items.len(), 1);
    assert_eq!(uvs.len, 6);
    let item = uvs.get(5).unwrap();
    assert_eq!(
        [
            f32::from_le_bytes(item[..4].try_into().unwrap()),
            f32::from_le_bytes(item[4..].try_into().unwrap()),
        ],
        [0.25, 0.75]
    );
}

#[test]
fn wrong_domain_attributes_and_empty_meshes() {
    let mut raw = Scene {
        materials: vec![ba_blend::writer::Shader::default()],
        meshes: vec![
            MeshObject {
                name: "Quad".into(),
                geometry: Geometry {
                    positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                    face_offsets: vec![0, 3, 6],
                    corner_verts: vec![0, 1, 2, 0, 2, 3],
                    material_indices: vec![0, 0],
                    ..Default::default()
                },
                ..Default::default()
            },
            MeshObject {
                name: "Empty".into(),
                geometry: Geometry::default(),
                ..Default::default()
            },
        ],
        ..Default::default()
    }
    .encode(Compression::Raw)
    .unwrap();

    // Move Quad's `material_index` (2 elements) onto Point domain (0, 4 vertices)
    // and mark Empty's 0-element `position` AttributeArray as `is_single = 1`.
    let (domain_off, single_off, empty_old) = {
        let file = Blend::parse(&raw).unwrap();
        let mut meshes = file.ids("ME");
        let quad = meshes.next().unwrap();
        let quad_attrs = file
            .block(quad.ptr("attribute_storage.dna_attributes"))
            .unwrap();
        let domain_off = quad
            .array("attribute_storage.dna_attributes")
            .find(|attr| attr.string("name") == "material_index")
            .map(|attr| quad_attrs.start + attr.field("domain").unwrap().offset())
            .unwrap();
        let empty = meshes.next().unwrap();
        let single_off = empty
            .array("attribute_storage.dna_attributes")
            .find(|attr| attr.string("name") == "position")
            .map(|attr| {
                let arr = attr.follow("data").unwrap();
                let arr_block = file.block(arr.old()).unwrap();
                arr_block.start + arr.field("is_single").unwrap().offset()
            })
            .unwrap();
        (domain_off, single_off, empty.old())
    };
    raw[domain_off] = 0; // Point domain (4 verts != 2 faces)
    raw[single_off] = 1;

    let mut file = Blend::parse(&raw).unwrap();
    let extracted: Vec<_> = file.meshes().map(|m| m.unwrap()).collect();
    assert_eq!(extracted.len(), 2);
    assert_eq!(extracted[0].material_indices, [0, 0]);
    assert!(extracted[1].positions.is_empty());

    let buffers: Vec<_> = file.mesh_buffers().map(|m| m.unwrap()).collect();
    assert!(buffers[0].material_indices.is_none());
    assert_eq!(buffers[1].positions.len, 0);

    file.set_positions(empty_old, &[]).unwrap();
    assert!(file.set_positions(empty_old, &[[0., 0., 0.]]).is_err());
}

#[test]
fn zstd_stream_window_and_checksum() {
    let raw = Scene::default().encode(Compression::Raw).unwrap();
    // Standard stream with no pledged size and a two MiB window. Raw
    // blocks keep this fixture independent of any encoder's heuristics.
    let mut framed = vec![0x28, 0xb5, 0x2f, 0xfd, 0, 0x58];
    let mut chunks = raw.chunks(65536).peekable();
    while let Some(chunk) = chunks.next() {
        let header = (chunk.len() as u32) << 3 | u32::from(chunks.peek().is_none());
        framed.extend(&header.to_le_bytes()[..3]);
        framed.extend(chunk);
    }
    assert_eq!(
        Blend::from_reader(framed.as_slice(), raw.len())
            .unwrap()
            .as_bytes(),
        raw
    );
    assert!(Blend::parse_with_limit(&framed, raw.len() - 1).is_err());
    let mut z = Blend::parse(&raw)
        .unwrap()
        .to_bytes(Compression::Zstd)
        .unwrap();
    assert_ne!(z[4] & 4, 0);
    *z.last_mut().unwrap() ^= 1;
    assert!(Blend::parse(&z).is_err());
}

#[test]
fn scoped_packed_payloads_and_global_ids() {
    use ba_blend::Block;
    let mut raw = Scene::default().encode(Compression::Raw).unwrap();
    let f = Blend::parse(&raw).unwrap();
    let header = f.header();
    let dna = f.dna();
    let end = f
        .blocks()
        .iter()
        .find(|b| b.code == *b"DNA1")
        .unwrap()
        .start
        - header.block_size();
    let global = f.ids("GLOB").next().unwrap().old();
    let object = f.ids("OB").next().unwrap().old();
    let mut group = Vec::new();
    let mut block = |code, old, sdna, data: &[u8]| {
        group.extend(
            Block {
                code,
                old,
                sdna,
                len: data.len(),
                count: 1,
                start: 0,
            }
            .encode(header)
            .unwrap(),
        );
        group.extend(data);
    };
    // The REND sentinel collides with GLOB in factory-startup saves.
    block(*b"REND", global, 0, &[0; 4]);
    for i in 0..3u64 {
        let image = dna.find("Image").unwrap();
        let mut bytes = vec![0; dna.structure(image).unwrap().size];
        let offset = dna.field(image, "packedfile").unwrap().offset;
        bytes[offset..offset + 8].copy_from_slice(&42u64.to_le_bytes());
        block(*b"IM\0\0", 100 + i, image, &bytes);
        let packed = dna.find("PackedFile").unwrap();
        let mut bytes = vec![0; dna.structure(packed).unwrap().size];
        let offset = dna.field(packed, "data").unwrap().offset;
        bytes[offset..offset + 8].copy_from_slice(&object.to_le_bytes());
        bytes[..4].copy_from_slice(&(if i == 2 { -1i32 } else { 1 }).to_le_bytes());
        block(*b"DATA", 42, packed, &bytes);
        block(*b"DATA", object, 0, &[i as u8]);
    }
    raw.splice(end..end, group);
    let mut f = Blend::parse(&raw).unwrap();
    assert_eq!(f.get(global).unwrap().ty(), "FileGlobal");
    assert_eq!(f.get(object).unwrap().ty(), "Object");
    assert!(f.block(42).is_none());
    assert!(f.data_mut_in(999, object).is_err());
    assert!(f.data_mut_in(global, object).is_err());
    f.data_mut_in(100, object).unwrap()[0] = 88;
    let images = f.images().collect::<Vec<_>>();
    assert_eq!(images[0].packed_bytes(&f), Some(&[88][..]));
    assert_eq!(images[1].packed_bytes(&f), Some(&[1][..]));
    assert!(images[2].packed.is_none());
}

#[test]
fn emitted_shader_defaults_and_world() {
    let scene = Scene {
        materials: vec![Default::default()],
        world_color: [0.5, 0.2, 0.7],
        ..Default::default()
    };
    let raw = scene.encode(Compression::Raw).unwrap();
    let file = Blend::parse(&raw).unwrap();
    let m = file.materials().next().unwrap();
    let bsdf = m.bsdf().unwrap();
    assert_eq!(
        (bsdf.alpha, bsdf.ior, bsdf.specular_ior_level),
        (1., 1.5, 0.5)
    );
    let t = m.node_tree().unwrap();
    let noise = t.node("Noise Texture").unwrap().noise().unwrap();
    assert_eq!((noise.detail, noise.lacunarity), (2., 2.));
    assert_eq!(t.node("Bump").unwrap().bump().unwrap().distance, 0.001);
    let world = file.ids("WO").next().unwrap().follow("nodetree").unwrap();
    let tree = ba_blend::material::NodeTree::from_value(world);
    assert_eq!(
        tree.input("Background", "Color").unwrap().color(),
        [0.5, 0.2, 0.7, 1.]
    );
    assert_eq!(tree.links.len(), 1);
}

#[test]
fn long_strings_unsigned_char_and_pointer_types() {
    let raw = Scene {
        materials: vec![Default::default()],
        ..Default::default()
    }
    .encode(Compression::Raw)
    .unwrap();
    let mut file = Blend::parse(&raw).unwrap();
    let object = file.ids("OB").next().unwrap();
    assert_ne!(object.ptr("data"), 0);
    assert_eq!(object.int("data"), 0);
    assert_eq!(object.float("data"), 0.);
    let id = object.old();
    let offset = object.field("duplicator_visibility_flag").unwrap().offset();
    file.data_mut(id).unwrap()[offset] = 0x81;
    assert_eq!(file.get(id).unwrap().int("duplicator_visibility_flag"), 129);
    let tree = file.ids("MA").next().unwrap().follow("nodetree").unwrap();
    let offset = tree.field("description").unwrap().offset();
    let tree_id = tree.old();
    let old = 12345u64;
    let dna = file.blocks().iter().find(|b| b.code == *b"DNA1").unwrap();
    let at = dna.start - file.header().block_size();
    let mut extra = ba_blend::Block {
        code: *b"DATA",
        old,
        sdna: 0,
        count: 1,
        len: 8192,
        start: 0,
    }
    .encode(file.header())
    .unwrap();
    extra.extend([b'A'; 8191]);
    extra.push(0);
    file.data_mut(tree_id).unwrap()[offset..offset + 8].copy_from_slice(&old.to_le_bytes());
    let mut bytes = file.to_bytes(Compression::Raw).unwrap();
    bytes.splice(at..at, extra);
    let f = Blend::parse(&bytes).unwrap();
    let tree = f.get(tree_id).unwrap();
    assert_eq!(tree.data("description").unwrap().len(), 8192);
    assert_eq!(tree.string("description"), "A".repeat(8191));
}
