#![allow(dead_code)]

pub mod bake {
    use super::*;
    use ba_commands::NativeEngine;
    use ba_commands::native_physics_bake_ops::{DirectHost, GpuHooks, Host, NativeContext, dispatch};
    use ba_protocol::CommandError;
    use serde_json::json;
    use std::path::PathBuf;

    struct BakeHost {
        gpu: bool,
    }

    impl Host for BakeHost {
        fn resolve(&self, path: &Path, write: bool) -> Result<PathBuf, CommandError> {
            DirectHost::default().resolve(path, write)
        }

        fn gpu_enabled(&self) -> bool {
            self.gpu
        }
    }

    pub fn render(eng: &mut NativeEngine, dir: &Path, device: &str) {
        fs::create_dir_all(dir).expect("create bake oracle directory");
        let exr = dir.join("oracle.exr");
        if exr.exists() {
            fs::remove_file(&exr).unwrap();
        }
        let mut host = BakeHost {
            gpu: !device.eq_ignore_ascii_case("CPU"),
        };
        let mut hooks = GpuHooks::default();
        let mut ctx = NativeContext {
            engine: eng,
            host: &mut host,
            hooks: &mut hooks,
        };
        dispatch(
            &mut ctx,
            "bake",
            &json!({
                "object": "Cube",
                "path": exr,
                "type": "COMBINED",
                "resolution": 512,
                "samples": 4,
                "margin": 0,
                "device": device,
            }),
        )
        .unwrap_or_else(|e| panic!("oracle bake failed: {e:?}"));
        assert!(
            exr.is_file() && fs::metadata(&exr).unwrap().len() > 0,
            "oracle bake did not write {}",
            exr.display()
        );
    }
}

#[path = "../../../native/ba-cycles-worker/tests/prod_hair.rs"]
pub mod hair;
#[path = "../../../native/ba-cycles-worker/tests/prod_motion.rs"]
pub mod motion;
#[path = "../../../native/ba-cycles-worker/tests/prod_volume.rs"]
pub mod volume;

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
    let mut grouped: BTreeMap<u8, Vec<(Id, Hash)>> = BTreeMap::new();
    for (id, record) in records {
        let hash = store.record(3, record);
        grouped.entry(id[0]).or_default().push((id, hash));
    }
    let mut pages = [[0u8; 32]; 256];
    for (page, entries) in grouped {
        pages[page as usize] = directory(store, entries);
    }
    store.record(17, pages.concat())
}

fn geometry_data(
    store: &mut Store,
    xyz: &[f32],
    triangles: &[i32],
    uv: &[f32],
    material: Id,
    corner_normals: bool,
    smooth: bool,
) -> Hash {
    assert_eq!(xyz.len() % 3, 0);
    assert_eq!(triangles.len() % 3, 0);
    let vertices = (xyz.len() / 3) as u32;
    let tris = (triangles.len() / 3) as u32;
    assert!(vertices != 0 && tris != 0);

    let mut p = Vec::with_capacity(xyz.len() * 4);
    for value in xyz {
        push_f32(&mut p, *value);
    }
    let p = store.stream(7, 12, p);

    let mut indices = Vec::with_capacity(triangles.len() * 4);
    for index in triangles {
        push_u32(&mut indices, *index as u32);
    }
    let i = store.stream(9, 12, indices);

    let uv = if uv.is_empty() {
        [0u8; 32]
    } else {
        assert_eq!(uv.len(), tris as usize * 6);
        let mut data = Vec::with_capacity(uv.len() * 4);
        for value in uv {
            push_f32(&mut data, *value);
        }
        store.stream(6, 8, data)
    };

    let normals = if corner_normals {
        let mut data = Vec::with_capacity(triangles.len() * 12);
        for _ in 0..triangles.len() {
            for component in [0.0, 0.0, 1.0] {
                push_f32(&mut data, component);
            }
        }
        store.stream(7, 12, data)
    } else {
        [0u8; 32]
    };
    let tri_material = store.stream(3, 4, vec![0u8; tris as usize * 4]);
    let tri_flags = store.stream(1, 1, vec![u8::from(smooth); tris as usize]);
    let slots = store.add(13, 1, 1, material.to_vec());

    let mut out = Vec::with_capacity(336);
    push_u32(&mut out, 1);
    push_u32(&mut out, u32::from(corner_normals));
    push_u32(&mut out, vertices);
    push_u32(&mut out, tris);
    for hash in [
        p,
        i,
        normals,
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

pub(super) enum Value {
    Bool(bool),
    Float(f32),
    Float3([f32; 3]),
    Enum(&'static str),
    Asset(Hash),
    Array(Hash),
}

pub(super) struct Node {
    pub(super) id: u32,
    pub(super) ty: &'static str,
    pub(super) params: Vec<(&'static str, Value)>,
}

pub(super) struct Link {
    pub(super) src: u32,
    pub(super) output: &'static str,
    pub(super) dst: u32,
    pub(super) input: &'static str,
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
    base_color: [f32; 3],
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
                ("base_color", Value::Float3(base_color)),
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

fn world_graph(store: &mut Store, registry: Hash, rgb: [f32; 3], strength: f32) -> Hash {
    shader_graph(
        store,
        registry,
        vec![Node {
            id: 1,
            ty: "background_shader",
            params: vec![
                ("color", Value::Float3(rgb)),
                ("strength", Value::Float(strength)),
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

const SPACING: f32 = 2.5;

pub(super) struct Extended {
    pub nodes: Vec<Node>,
    pub links: Vec<Link>,
    pub dimensions: [u32; 2],
    pub asset: Option<Vec<u8>>,
    pub volume_padding: usize,
    pub revision: u64,
    pub samples: u32,
}

#[allow(dead_code)]
pub(super) fn extended(dir: &Path, scene: Extended) {
    let registry =
        *blake3::Hash::from_hex("48b687296218cec2c29d3feadd7148124a2d439c710e73d31186fdc1f872add9")
            .unwrap()
            .as_bytes();
    let kind = if scene.volume_padding == 0 {
        "triangle"
    } else {
        "volume"
    };
    build(
        dir,
        kind,
        registry,
        false,
        scene.revision,
        scene.samples,
        Live {
            extended: Some(scene),
            ..Live::default()
        },
    );
}

#[derive(Default)]
struct Live {
    extended: Option<Extended>,
    orbit: f32,
    shift: f32,
    deformation: f32,
    tint: f32,
    count: usize,
    distinct: bool,
    null_material: bool,
    corner_normals: bool,
    smooth: bool,
    extra_material: bool,
    use_extra_material: bool,
    world: Option<([f32; 3], f32)>,
}

fn array_cols(count: usize) -> usize {
    (count as f64).sqrt().ceil().max(1.) as usize
}

fn orbit_pose(distance: f32, angle: f32) -> [f32; 12] {
    let (s, c) = angle.sin_cos();
    [
        c,
        0.,
        s,
        distance * s,
        0.,
        1.,
        0.,
        0.,
        -s,
        0.,
        c,
        distance * c,
    ]
}

fn tint_color(tint: f32) -> [f32; 3] {
    let tint = tint.clamp(0., 1.);
    [0.8, 0.8 * (1. - tint), 0.8 * (1. - tint)]
}

fn wavy_grid(phase: f32, deformation: f32) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    const COLS: usize = 25;
    const ROWS: usize = 10;
    let mut xyz = Vec::with_capacity((COLS + 1) * (ROWS + 1) * 3);
    let mut triangles = Vec::with_capacity(COLS * ROWS * 6);
    for y in 0..=ROWS {
        for x in 0..=COLS {
            let a = y * (COLS + 1) + x;
            if x < COLS && y < ROWS {
                let b = a + COLS + 1;
                triangles.extend([
                    a as i32,
                    (a + 1) as i32,
                    (b + 1) as i32,
                    a as i32,
                    (b + 1) as i32,
                    b as i32,
                ]);
            }
            let fx = 2. * x as f32 / COLS as f32 - 1.;
            let fy = 2. * y as f32 / ROWS as f32 - 1.;
            let wave = 0.18 * (7. * fx + phase).cos() * (5. * fy - phase).sin();
            let warp = deformation * (0.5 * (fx * fx - fy * fy) + 0.3 * (3. * fx).sin());
            xyz.extend([fx, fy, wave + warp]);
        }
    }
    assert_eq!(triangles.len() / 3, 500);
    (xyz, triangles, Vec::new())
}

fn live_entity_id(index: usize) -> Id {
    let mut id = make_id(0x80 + (index % 128) as u8);
    id[6..10].copy_from_slice(&(index as u32 + 1).to_le_bytes());
    id
}

#[allow(dead_code)]
pub fn lease_frame(dir: &Path, kind: &str, registry: Hash, revision: u64) {
    build(dir, kind, registry, false, revision, 1, Live::default());
}

pub fn write(dir: &Path, fixture: &str, registry: [u8; 32], bad_node: bool) -> [u8; 32] {
    build(dir, fixture, registry, bad_node, 1, 4, Live::default())
}

/// A shared texture and mesh; only the object transform and revision change.
#[allow(dead_code)]
pub fn farm_frame(dir: &Path, revision: u64, shift: f32) {
    let registry =
        *blake3::Hash::from_hex("d51791ef8508e3a4a45f4014baea6a4d97f95c0067e5331d6b3ac9853d3ad5b8")
            .unwrap()
            .as_bytes();
    build(
        dir,
        "plane",
        registry,
        false,
        revision,
        64,
        Live {
            shift,
            ..Live::default()
        },
    );
}

#[allow(dead_code)]
pub fn live(
    dir: &Path,
    revision: u64,
    orbit: f32,
    shift: f32,
    deformation: f32,
    tint: f32,
    count: usize,
) -> [u8; 32] {
    live_scene(
        dir,
        revision,
        Live {
            orbit,
            shift,
            deformation,
            tint,
            count,
            ..Live::default()
        },
    )
}

#[allow(dead_code)]
pub fn stress(dir: &Path, revision: u64, orbit: f32, shift: f32, deformation: f32) {
    live_scene(
        dir,
        revision,
        Live {
            orbit,
            shift,
            deformation,
            tint: 0.5,
            count: 1000,
            distinct: true,
            ..Live::default()
        },
    );
}

#[allow(dead_code)]
pub fn null_material(dir: &Path) {
    live_scene(
        dir,
        1,
        Live {
            null_material: true,
            ..Live::default()
        },
    );
}

#[allow(dead_code)]
pub fn transition(
    dir: &Path,
    revision: u64,
    corner_normals: bool,
    world_strength: f32,
    extra_material: bool,
    use_extra_material: bool,
) {
    live_scene(
        dir,
        revision,
        Live {
            count: 2,
            distinct: true,
            corner_normals,
            smooth: true,
            extra_material,
            use_extra_material,
            world: Some((
                if world_strength == 0. {
                    [0.; 3]
                } else {
                    [0.6, 0.7, 0.85]
                },
                world_strength,
            )),
            ..Live::default()
        },
    );
}

fn live_scene(dir: &Path, revision: u64, live: Live) -> Hash {
    let registry =
        *blake3::Hash::from_hex("d51791ef8508e3a4a45f4014baea6a4d97f95c0067e5331d6b3ac9853d3ad5b8")
            .unwrap()
            .as_bytes();
    build(
        dir,
        if live.count == 0 { "cube" } else { "live" },
        registry,
        false,
        revision,
        64,
        live,
    )
}

fn build(
    dir: &Path,
    fixture: &str,
    registry: Hash,
    bad_node: bool,
    revision: u64,
    spp: u32,
    live: Live,
) -> Hash {
    assert!(matches!(
        fixture,
        "cube"
            | "grid"
            | "moon"
            | "plane"
            | "live"
            | "hair"
            | "volume"
            | "motion"
            | "bake"
            | "collapsed"
            | "outside"
            | "subpixel"
            | "lease"
            | "proxy"
            | "triangle"
    ));
    let array_live = live.count > 0;
    let mut store = Store::new();

    let mut dimensions = [512, 512];
    let mut padding = 0;
    if let Some(ext) = &live.extended {
        store.schema = *blake3::Hash::from_hex(
            "13505b81a9dacc0fb6c5aa8ba2f2480b111f99ff02afe3b054bc61d61ee837a8",
        )
        .unwrap()
        .as_bytes();
        dimensions = ext.dimensions;
        padding = ext.volume_padding;
    }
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

    let extended_material = live.extended.map(|mut ext| {
        if let Some(bytes) = ext.asset {
            let hash = store.record(13, bytes);
            asset_bytes.extend(asset_id);
            asset_bytes.extend(hash);
            for node in &mut ext.nodes {
                for (_, value) in &mut node.params {
                    if let Value::Asset(h) = value {
                        *h = hash;
                    }
                }
            }
        }
        shader_graph(&mut store, registry, ext.nodes, ext.links)
    });
    let assets = store.record(11, asset_bytes);
    let material = if let Some(h) = extended_material {
        h
    } else if live.null_material {
        [0; 32]
    } else {
        main_material(
            &mut store,
            registry,
            fixture,
            asset,
            bad_node,
            tint_color(live.tint),
        )
    };
    let extra_id = make_id(0x56);
    let mut material_entries = vec![(material_id, material)];
    if live.extra_material {
        material_entries.push((
            extra_id,
            main_material(&mut store, registry, "cube", None, false, [0.1, 0.9, 0.2]),
        ));
    }
    let materials = directory(&mut store, material_entries);
    let mut records = Vec::new();
    let mut shapes = Vec::new();
    let camera_pose = if array_live {
        let cols = array_cols(live.count);
        let rows = live.count.div_ceil(cols);
        let half_w = (cols - 1) as f32 * 0.5 * SPACING;
        let half_h = (rows - 1) as f32 * 0.5 * SPACING;
        // Keep a stable central edit target, even across insertion/removal.
        let special = (rows / 2 * cols + cols / 2).min(live.count - 1);
        for i in 0..live.count {
            let selected = i == special;
            let mut geometry = geometry_id;
            if selected || live.distinct {
                geometry[6..10].copy_from_slice(&(i as u32 + 1).to_le_bytes());
            }
            if live.distinct || selected || i == usize::from(special == 0) {
                let (xyz, triangles, uv) = wavy_grid(
                    i as f32 * 0.013,
                    if selected { live.deformation } else { 0. },
                );
                let chosen = if selected && live.use_extra_material {
                    extra_id
                } else {
                    material_id
                };
                shapes.push((
                    geometry,
                    geometry_data(
                        &mut store,
                        &xyz,
                        &triangles,
                        &uv,
                        chosen,
                        selected && live.corner_normals,
                        live.smooth,
                    ),
                ));
            }
            let x = (i % cols) as f32 * SPACING - half_w + if selected { live.shift } else { 0. };
            let y = (i / cols) as f32 * SPACING - half_h;
            let id = live_entity_id(i);
            records.push((id, entity(id, geometry, affine(x, y, 0.), 63)));
        }
        let radius = (half_w + 1.).hypot(half_h + 1.);
        orbit_pose(radius / (18. / 50.) * 1.15, live.orbit)
    } else {
        let mut actor = entity(mesh_entity, geometry_id, affine(live.shift, 0., 0.), 63);
        let shape = match fixture {
            "motion" => motion::geometry(&mut store, material_id, &mut actor, dir),
            "hair" => hair::geometry(&mut store, material_id, &mut actor, dir),
            "volume" => volume::geometry(&mut store, dir, padding),
            _ => {
                let (xyz, triangles, uv) = super::mesh(fixture);
                geometry_data(&mut store, &xyz, &triangles, &uv, material_id, false, false)
            }
        };
        shapes.push((geometry_id, shape));
        records.push((mesh_entity, actor));
        orbit_pose(6., live.orbit)
    };
    let geometries = directory(&mut store, shapes);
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

    let light_pose = if fixture == "moon" || array_live {
        affine(0., 0., 0.)
    } else {
        affine(4., 1., 6.)
    };
    let light_entity_record = entity(light_entity, Id::default(), light_pose, 63);
    let light = {
        let mut out = Vec::with_capacity(128);
        push_id(&mut out, &light_entity);
        push_u32(
            &mut out,
            if fixture == "moon" || array_live {
                2
            } else {
                1
            },
        );
        push_u32(&mut out, 0);
        for value in [1., 1., 1.] {
            push_f32(&mut out, value);
        }
        push_f32(
            &mut out,
            if fixture == "moon" || array_live {
                3.
            } else {
                1000.
            },
        );
        for value in [0., 0., 0., 0., 0., 0.] {
            push_f32(&mut out, value);
        }
        out.extend_from_slice(&[0u8; 64]);
        assert_eq!(out.len(), 128);
        store.record(8, out)
    };
    let lights = directory(&mut store, vec![(light_entity, light)]);

    records.push((camera_entity, camera_entity_record));
    records.push((light_entity, light_entity_record));
    let entities = entity_pages(&mut store, records);

    let (world_rgb, world_strength) = live.world.unwrap_or(([0.05, 0.05, 0.05], 1.));
    let world_shader = world_graph(&mut store, registry, world_rgb, world_strength);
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
        push_u32(&mut out, dimensions[0]);
        push_u32(&mut out, dimensions[1]);
        let shutter = if fixture == "motion" { 1. } else { 0. };
        for v in [1., 1., 0., 0., 1., 1., -shutter, shutter] {
            push_f32(&mut out, v);
        }
        push_u32(&mut out, spp);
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
    header.extend_from_slice(&revision.to_le_bytes());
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