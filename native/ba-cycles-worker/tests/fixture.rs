use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

type Hash = [u8; 32];
type Id = [u8; 16];

struct Slab {
    kind: u16,
    format: u16,
    stride: u32,
    count: u64,
    data: Vec<u8>,
}

struct Store {
    schema: Hash,
    slabs: BTreeMap<Hash, Slab>,
}

impl Store {
    fn new() -> Self {
        // ba_scene_graph::wire::SCHEMA at 88041346. Keep Tear independent
        // of a workspace dependency on the native graph crate.
        let schema = blake3::Hash::from_hex(
            "ad6a2330d40d50ae7cc03d1aed12ea804522791d3bf0f8983d04660e2a270e1f",
        )
        .unwrap();
        Self {
            schema: *schema.as_bytes(),
            slabs: BTreeMap::new(),
        }
    }

    fn add(&mut self, kind: u16, format: u16, stride: u32, data: Vec<u8>) -> Hash {
        assert!(stride != 0 && data.len().is_multiple_of(stride as usize));
        let count = (data.len() / stride as usize) as u64;
        let byte_len = data.len() as u64;
        let mut identity = Vec::with_capacity(24);
        identity.extend_from_slice(&kind.to_le_bytes());
        identity.extend_from_slice(&format.to_le_bytes());
        identity.extend_from_slice(&stride.to_le_bytes());
        identity.extend_from_slice(&count.to_le_bytes());
        identity.extend_from_slice(&byte_len.to_le_bytes());
        let mut h = blake3::Hasher::new();
        h.update(b"BSG1/slab");
        h.update(&self.schema);
        h.update(&identity);
        h.update(&data);
        let hash = *h.finalize().as_bytes();
        self.slabs.insert(
            hash,
            Slab {
                kind,
                format,
                stride,
                count,
                data,
            },
        );
        hash
    }

    fn record(&mut self, kind: u16, data: Vec<u8>) -> Hash {
        self.add(kind, 1, 1, data)
    }

    fn stream(&mut self, format: u16, stride: u32, data: Vec<u8>) -> Hash {
        self.add(13, format, stride, data)
    }
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    let v = if v == 0.0 { 0.0 } else { v };
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_id(out: &mut Vec<u8>, id: &Id) {
    out.extend_from_slice(id);
}

fn push_hash(out: &mut Vec<u8>, hash: &Hash) {
    out.extend_from_slice(hash);
}

fn make_id(tag: u8) -> Id {
    let mut id = [0u8; 16];
    id[0] = tag;
    id[1..6].copy_from_slice(b"BSG3B");
    for (i, b) in id[6..].iter_mut().enumerate() {
        *b = i as u8 + 1;
    }
    id
}

fn affine(tx: f32, ty: f32, tz: f32) -> [f32; 12] {
    [1., 0., 0., tx, 0., 1., 0., ty, 0., 0., 1., tz]
}

fn directory(store: &mut Store, mut entries: Vec<(Id, Hash)>) -> Hash {
    entries.sort_by_key(|entry| entry.0);
    let mut data = Vec::with_capacity(entries.len() * 48);
    let mut previous = Id::default();
    for (i, (id, hash)) in entries.into_iter().enumerate() {
        assert!(id != Id::default() && (i == 0 || id > previous));
        push_id(&mut data, &id);
        push_hash(&mut data, &hash);
        previous = id;
    }
    store.add(2, 1, 48, data)
}

fn entity(id: Id, geometry: Id, transform: [f32; 12], visibility: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(232);
    push_id(&mut out, &id);
    push_id(&mut out, &Id::default());
    push_id(&mut out, &geometry);
    out.extend_from_slice(&[0u8; 32]);
    push_u32(&mut out, visibility);
    push_u32(&mut out, 0);
    for value in transform {
        push_f32(&mut out, value);
    }
    out.extend_from_slice(&[0u8; 96]);
    assert_eq!(out.len(), 232);
    out
}

fn entity_pages(store: &mut Store, records: Vec<(Id, Vec<u8>)>) -> Hash {
    let mut pages = [[0u8; 32]; 256];
    for (id, record) in records {
        let hash = store.record(3, record);
        let page = &mut pages[id[0] as usize];
        assert_eq!(*page, [0; 32]);
        *page = directory(store, vec![(id, hash)]);
    }
    store.record(17, pages.concat())
}

fn geometry_record(store: &mut Store, fixture: &str, material: Id) -> Hash {
    let (xyz, triangles, uv) = super::mesh(fixture);
    assert_eq!(xyz.len() % 3, 0);
    assert_eq!(triangles.len() % 3, 0);
    let vertices = (xyz.len() / 3) as u32;
    let tris = (triangles.len() / 3) as u32;
    assert!(vertices != 0 && tris != 0);

    let mut p = Vec::with_capacity(xyz.len() * 4);
    for value in xyz {
        push_f32(&mut p, value);
    }
    let p = store.stream(7, 12, p);

    let mut indices = Vec::with_capacity(triangles.len() * 4);
    for index in triangles {
        push_u32(&mut indices, index as u32);
    }
    let i = store.stream(9, 12, indices);

    let uv = if uv.is_empty() {
        [0u8; 32]
    } else {
        assert_eq!(uv.len(), tris as usize * 6);
        let mut data = Vec::with_capacity(uv.len() * 4);
        for value in uv {
            push_f32(&mut data, value);
        }
        store.stream(6, 8, data)
    };

    let tri_material = store.stream(3, 4, vec![0u8; tris as usize * 4]);
    let tri_flags = store.stream(1, 1, vec![0u8; tris as usize]);
    let slots = store.add(13, 1, 1, material.to_vec());

    let mut out = Vec::with_capacity(336);
    push_u32(&mut out, 1);
    push_u32(&mut out, 0);
    push_u32(&mut out, vertices);
    push_u32(&mut out, tris);
    for hash in [
        p,
        i,
        [0u8; 32],
        uv,
        tri_material,
        tri_flags,
        [0u8; 32],
        slots,
        [0u8; 32],
        [0u8; 32],
    ] {
        push_hash(&mut out, &hash);
    }
    assert_eq!(out.len(), 336);
    store.record(4, out)
}

enum Value {
    Bool(bool),
    Float(f32),
    Float3([f32; 3]),
    Enum(&'static str),
    Asset(Hash),
    Array(Hash),
}

struct Node {
    id: u32,
    ty: &'static str,
    params: Vec<(&'static str, Value)>,
}

struct Link {
    src: u32,
    output: &'static str,
    dst: u32,
    input: &'static str,
}

fn shader_graph(store: &mut Store, registry: Hash, mut nodes: Vec<Node>, links: Vec<Link>) -> Hash {
    let mut strings = BTreeSet::new();
    for node in &nodes {
        strings.insert(node.ty.to_string());
        for (name, value) in &node.params {
            strings.insert((*name).to_string());
            if let Value::Enum(s) = value {
                strings.insert((*s).to_string());
            }
        }
    }
    for link in &links {
        strings.insert(link.output.to_string());
        strings.insert(link.input.to_string());
    }
    let strings: Vec<String> = strings.into_iter().collect();
    let sid = |name: &str| {
        strings
            .binary_search(&name.to_string())
            .expect("string table entry") as u32
    };

    let mut table = Vec::new();
    push_u32(&mut table, strings.len() as u32);
    for string in &strings {
        push_u32(&mut table, string.len() as u32);
        table.extend_from_slice(string.as_bytes());
    }
    let strings_hash = store.add(14, 1, 1, table);

    nodes.sort_by_key(|node| node.id);
    assert!(!nodes.is_empty() && nodes[0].id > 0);
    assert!(nodes.windows(2).all(|pair| pair[1].id > pair[0].id));

    let mut out = Vec::new();
    push_hash(&mut out, &registry);
    push_hash(&mut out, &strings_hash);
    push_u32(&mut out, nodes.len() as u32);
    push_u32(&mut out, links.len() as u32);
    out.extend_from_slice(&[0u8; 32]);

    for node in &nodes {
        push_u32(&mut out, node.id);
        push_u32(&mut out, sid(node.ty));
        let mut params: Vec<(u32, &Value)> = node
            .params
            .iter()
            .map(|(name, value)| (sid(name), value))
            .collect();
        params.sort_by_key(|param| param.0);
        assert!(params.windows(2).all(|pair| pair[1].0 > pair[0].0));
        push_u32(&mut out, params.len() as u32);
        for (socket, value) in params {
            push_u32(&mut out, socket);
            let mut bytes = Vec::new();
            let tag = match value {
                Value::Bool(v) => {
                    bytes.push(u8::from(*v));
                    1
                }
                Value::Float(v) => {
                    push_f32(&mut bytes, *v);
                    4
                }
                Value::Float3(v) => {
                    for component in v {
                        push_f32(&mut bytes, *component);
                    }
                    6
                }
                Value::Enum(name) => {
                    push_u32(&mut bytes, sid(name));
                    7
                }
                Value::Asset(hash) | Value::Array(hash) => {
                    push_hash(&mut bytes, hash);
                    if matches!(value, Value::Asset(_)) {
                        10
                    } else {
                        11
                    }
                }
            };
            push_u16(&mut out, tag);
            push_u16(&mut out, 0);
            push_u32(&mut out, bytes.len() as u32);
            out.extend_from_slice(&bytes);
        }
    }

    let mut encoded_links: Vec<(u32, u32, u32, u32)> = links
        .iter()
        .map(|link| (link.src, sid(link.output), link.dst, sid(link.input)))
        .collect();
    encoded_links.sort_by_key(|link| (link.2, link.3));
    assert!(
        encoded_links
            .windows(2)
            .all(|pair| { (pair[1].2, pair[1].3) > (pair[0].2, pair[0].3) })
    );
    for (src, output, dst, input) in encoded_links {
        push_u32(&mut out, src);
        push_u32(&mut out, output);
        push_u32(&mut out, dst);
        push_u32(&mut out, input);
    }
    store.add(6, 1, 1, out)
}

fn main_material(
    store: &mut Store,
    registry: Hash,
    fixture: &str,
    asset: Option<Hash>,
    bad_node: bool,
) -> Hash {
    let nodes = if fixture == "moon" {
        let mut data = Vec::with_capacity(257 * 16);
        for i in 0..=256 {
            let v = i as f32 / 256.;
            for sample in [v, v, v, 1.] {
                push_f32(&mut data, sample);
            }
        }
        let color_lut = store.stream(8, 16, data);
        vec![
            Node {
                id: 1,
                ty: "noise_texture",
                params: vec![
                    ("dimensions", Value::Enum("3D")),
                    ("scale", Value::Float(4.)),
                    ("detail", Value::Float(2.)),
                ],
            },
            Node {
                id: 2,
                ty: "rgb_ramp",
                params: vec![
                    ("color_ramp", Value::Array(color_lut)),
                    ("interpolate", Value::Bool(true)),
                ],
            },
            Node {
                id: 3,
                ty: "bump",
                params: vec![("strength", Value::Float(0.2))],
            },
            Node {
                id: 4,
                ty: "principled_bsdf",
                params: vec![("roughness", Value::Float(0.5))],
            },
        ]
    } else if fixture == "plane" {
        vec![
            Node {
                id: 1,
                ty: "image_texture",
                params: vec![
                    ("filename", Value::Asset(asset.expect("plane asset"))),
                    ("colorspace", Value::Enum("sRGB")),
                    ("alpha_type", Value::Enum("auto")),
                ],
            },
            Node {
                id: 2,
                ty: "principled_bsdf",
                params: vec![("roughness", Value::Float(0.5))],
            },
        ]
    } else {
        vec![Node {
            id: 1,
            ty: "principled_bsdf",
            params: vec![
                ("base_color", Value::Float3([0.8, 0.8, 0.8])),
                ("roughness", Value::Float(0.5)),
            ],
        }]
    };
    let mut nodes = nodes;
    let bsdf = nodes.last_mut().unwrap();
    bsdf.params.extend([
        ("metallic", Value::Float(0.)),
        ("alpha", Value::Float(1.)),
        ("coat", Value::Float(0.)),
        ("transmission", Value::Float(0.)),
        ("ior", Value::Float(1.5)),
        ("emission_strength", Value::Float(0.)),
        ("emission_color", Value::Float3([0.; 3])),
    ]);
    if bad_node {
        nodes.push(Node {
            id: 100,
            ty: "unknown_material_node",
            params: vec![],
        });
    }
    let links = if fixture == "moon" {
        vec![
            Link {
                src: 4,
                output: "BSDF",
                dst: 0,
                input: "surface",
            },
            Link {
                src: 1,
                output: "fac",
                dst: 2,
                input: "fac",
            },
            Link {
                src: 1,
                output: "fac",
                dst: 3,
                input: "height",
            },
            Link {
                src: 2,
                output: "color",
                dst: 4,
                input: "base_color",
            },
            Link {
                src: 3,
                output: "normal",
                dst: 4,
                input: "normal",
            },
        ]
    } else if fixture == "plane" {
        vec![
            Link {
                src: 2,
                output: "BSDF",
                dst: 0,
                input: "surface",
            },
            Link {
                src: 1,
                output: "color",
                dst: 2,
                input: "base_color",
            },
        ]
    } else {
        vec![Link {
            src: 1,
            output: "BSDF",
            dst: 0,
            input: "surface",
        }]
    };
    shader_graph(store, registry, nodes, links)
}

fn world_graph(store: &mut Store, registry: Hash) -> Hash {
    shader_graph(
        store,
        registry,
        vec![Node {
            id: 1,
            ty: "background_shader",
            params: vec![
                ("color", Value::Float3([0.05, 0.05, 0.05])),
                ("strength", Value::Float(1.)),
            ],
        }],
        vec![Link {
            src: 1,
            output: "background",
            dst: 0,
            input: "surface",
        }],
    )
}

pub fn write(dir: &Path, fixture: &str, registry: [u8; 32], bad_node: bool) -> [u8; 32] {
    assert!(matches!(fixture, "cube" | "grid" | "moon" | "plane"));
    let mut store = Store::new();

    let document_id = make_id(0xd0);
    let scene_id = make_id(0xd1);
    let mesh_entity = make_id(0x11);
    let geometry_id = make_id(0x44);
    let material_id = make_id(0x55);
    let camera_entity = make_id(0x22);
    let light_entity = make_id(0x33);
    let asset_id = make_id(0x66);

    let mut asset_bytes = Vec::new();
    let asset = if fixture == "plane" {
        let png = fs::read(dir.join("texture.png")).expect("read texture.png");
        let hash = store.record(13, png);
        asset_bytes.extend(asset_id);
        asset_bytes.extend(hash);
        Some(hash)
    } else {
        None
    };

    let assets = store.record(11, asset_bytes);
    let material = main_material(&mut store, registry, fixture, asset, bad_node);
    let materials = directory(&mut store, vec![(material_id, material)]);
    let geometry = geometry_record(&mut store, fixture, material_id);
    let geometries = directory(&mut store, vec![(geometry_id, geometry)]);

    let camera_pose = affine(0., 0., 6.);
    let camera_entity_record = entity(camera_entity, Id::default(), camera_pose, 63);
    let camera = {
        let mut out = Vec::with_capacity(108);
        push_id(&mut out, &camera_entity);
        push_u32(&mut out, 1);
        push_u32(&mut out, 0);
        for value in [50., 36., 24., 0., 0., 6., 0.1, 1000., 0., 0., 1., 0.] {
            push_f32(&mut out, value);
        }
        push_u32(&mut out, 0);
        out.extend_from_slice(&[0u8; 32]);
        assert_eq!(out.len(), 108);
        store.record(7, out)
    };
    let cameras = directory(&mut store, vec![(camera_entity, camera)]);

    let light_pose = if fixture == "moon" {
        affine(0., 0., 0.)
    } else {
        affine(4., 1., 6.)
    };
    let light_entity_record = entity(light_entity, Id::default(), light_pose, 63);
    let light = {
        let mut out = Vec::with_capacity(128);
        push_id(&mut out, &light_entity);
        push_u32(&mut out, if fixture == "moon" { 2 } else { 1 });
        push_u32(&mut out, 0);
        for value in [1., 1., 1.] {
            push_f32(&mut out, value);
        }
        push_f32(&mut out, if fixture == "moon" { 3. } else { 1000. });
        for value in [0., 0., 0., 0., 0., 0.] {
            push_f32(&mut out, value);
        }
        out.extend_from_slice(&[0u8; 64]);
        assert_eq!(out.len(), 128);
        store.record(8, out)
    };
    let lights = directory(&mut store, vec![(light_entity, light)]);

    let mesh_entity_record = entity(mesh_entity, geometry_id, affine(0., 0., 0.), 63);
    let entities = entity_pages(
        &mut store,
        vec![
            (mesh_entity, mesh_entity_record),
            (camera_entity, camera_entity_record),
            (light_entity, light_entity_record),
        ],
    );

    let world_shader = world_graph(&mut store, registry);
    let world = {
        let mut out = Vec::with_capacity(152);
        push_hash(&mut out, &world_shader);
        out.extend_from_slice(&[0u8; 32]);
        for value in affine(0., 0., 0.) {
            push_f32(&mut out, value);
        }
        push_f32(&mut out, 1.);
        push_u32(&mut out, 63);
        out.extend_from_slice(&[0u8; 32]);
        assert_eq!(out.len(), 152);
        store.record(9, out)
    };

    let render = {
        let mut out = Vec::new();
        push_u32(&mut out, 512);
        push_u32(&mut out, 512);
        for v in [1., 1., 0., 0., 1., 1., 0., 0.] {
            push_f32(&mut out, v);
        }
        push_u32(&mut out, 4);
        push_u32(&mut out, 0);
        out.extend(camera_entity);
        out.extend([0; 32]);
        store.record(10, out)
    };
    let color = {
        let mut out = vec![0; 32];
        for name in ["scene_linear", "sRGB", "AgX"] {
            let mut bytes = vec![1, 0, 0, 0];
            push_u32(&mut bytes, name.len() as u32);
            bytes.extend(name.as_bytes());
            out.extend(store.record(14, bytes));
        }
        out.extend([0; 32]);
        push_f32(&mut out, 0.);
        push_f32(&mut out, 1.);
        store.record(16, out)
    };
    let provenance = store.record(15, b"\x04\x00\x00\x00tear".to_vec());

    let mut root_payload = Vec::with_capacity(376);
    push_id(&mut root_payload, &document_id);
    push_id(&mut root_payload, &scene_id);
    push_u32(&mut root_payload, 1);
    push_f32(&mut root_payload, 0.);
    push_u32(&mut root_payload, 24);
    push_u32(&mut root_payload, 1);
    root_payload.extend_from_slice(&0u64.to_le_bytes());
    for hash in [
        entities, geometries, materials, cameras, lights, world, render, color, assets, provenance,
    ] {
        push_hash(&mut root_payload, &hash);
    }
    assert_eq!(root_payload.len(), 376);
    let root = store.record(1, root_payload);

    let mut header = Vec::with_capacity(128 + store.slabs.len() * 64);
    header.extend_from_slice(b"BSG1");
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    header.extend_from_slice(&1u64.to_le_bytes());
    header.extend_from_slice(&(store.slabs.len() as u32).to_le_bytes());
    header.extend_from_slice(&64u32.to_le_bytes());
    header.extend_from_slice(&root);
    header.extend_from_slice(&store.schema);
    assert_eq!(header.len(), 96);

    let mut entries = Vec::with_capacity(store.slabs.len() * 64);
    let mut arena = Vec::new();
    for (hash, slab) in &store.slabs {
        assert_eq!(slab.data.len() as u64, slab.count * slab.stride as u64);
        entries.extend_from_slice(hash);
        entries.extend_from_slice(&slab.kind.to_le_bytes());
        entries.extend_from_slice(&slab.format.to_le_bytes());
        entries.extend_from_slice(&slab.stride.to_le_bytes());
        entries.extend_from_slice(&slab.count.to_le_bytes());
        entries.extend_from_slice(&(slab.data.len() as u64).to_le_bytes());
        entries.extend_from_slice(&0u64.to_le_bytes());
        let end = arena.len() + slab.data.len().max(1).next_multiple_of(64);
        arena.extend_from_slice(&slab.data);
        arena.resize(end, 0);
    }
    let mut table = blake3::Hasher::new();
    table.update(b"BSG1/table");
    table.update(&header);
    table.update(&entries);
    let table_hash = *table.finalize().as_bytes();
    let mut descriptor = header;
    descriptor.extend_from_slice(&table_hash);
    descriptor.extend_from_slice(&entries);

    fs::write(dir.join("scene.bsg"), descriptor).expect("write scene.bsg");
    fs::write(dir.join("scene.bin"), arena).expect("write scene.bin");
    root
}
