use ba_blend::mesh::Mesh;
use ba_blend::{Blend, Block, Endian, Header};
use std::collections::HashMap;
use std::env;

const PTR_SIZE: usize = 8;

const POSITIONS: [[f32; 3]; 5] = [
    [0.125, -1.5, 2.25],
    [1.0, 0.0, 0.5],
    [2.5, 1.75, -0.25],
    [-0.5, 3.0, 1.0],
    [0.75, -2.25, 4.0],
];

const NEW_POSITIONS: [[f32; 3]; 5] = [
    [10.5, -20.25, 30.75],
    [-11.0, 21.5, -31.25],
    [12.75, 22.0, 32.5],
    [-13.5, 23.25, -33.0],
    [14.0, -24.5, 34.125],
];

const EDGES: [[i32; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 2]];

// Six edges with distinct endpoints; face 1 uses edges 2, 5, 4, 3.
const CORNER_VERTS: [i32; 7] = [0, 1, 2, 0, 2, 4, 3];
const CORNER_EDGES: [i32; 7] = [0, 1, 2, 2, 5, 4, 3];
const FACE_OFFSETS: [i32; 3] = [0, 3, 7];
const MATERIALS: [i32; 2] = [2, 5];
const UVS: [[f32; 2]; 7] = [
    [0.0, 0.0],
    [1.0, 0.0],
    [0.5, 1.0],
    [0.25, 0.75],
    [0.75, 0.25],
    [0.125, 0.875],
    [0.875, 0.125],
];

fn header(large: bool) -> Header {
    Header {
        endian: Endian::Little,
        pointer_size: PTR_SIZE,
        version: if large { 503 } else { 293 },
        large,
    }
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u32) -> Self {
        Self {
            state: u64::from(seed)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0xA076_1D64_78BD_642F),
        }
    }

    fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state ^ (self.state >> 29)
    }

    fn below(&mut self, upper: usize) -> usize {
        let upper = u64::try_from(upper).expect("upper bound");
        usize::try_from(self.next() % upper).expect("bounded value")
    }
}

#[derive(Clone)]
struct LayoutField {
    ty: String,
    member: String,
    offset: usize,
}

#[derive(Clone)]
struct LayoutStruct {
    name: String,
    size: usize,
    fields: Vec<LayoutField>,
}

impl LayoutStruct {
    fn field(&self, name: &str) -> &LayoutField {
        self.fields
            .iter()
            .find(|field| bare_name(&field.member) == name)
            .unwrap_or_else(|| panic!("missing field {name} on {}", self.name))
    }

    fn offset(&self, name: &str) -> usize {
        self.field(name).offset
    }
}

fn bare_name(member: &str) -> &str {
    let rest = member.trim_start_matches('*');
    rest.split('[').next().unwrap_or(rest)
}

struct DnaBuilder {
    pointer_size: usize,
    sizes: HashMap<String, usize>,
    structs: Vec<LayoutStruct>,
}

impl DnaBuilder {
    fn new(pointer_size: usize) -> Self {
        let mut sizes = HashMap::new();
        for (name, size) in [
            ("char", 1),
            ("uchar", 1),
            ("short", 2),
            ("ushort", 2),
            ("int", 4),
            ("uint", 4),
            ("float", 4),
            ("double", 8),
            ("int8_t", 1),
            ("int64_t", 8),
            ("void", 0),
        ] {
            sizes.insert(name.to_string(), size);
        }
        Self {
            pointer_size,
            sizes,
            structs: Vec::new(),
        }
    }

    fn field_size(&self, ty: &str, member: &str) -> usize {
        let pointer = member.starts_with('*') || member.starts_with("(*");
        let unit = if pointer {
            self.pointer_size
        } else {
            *self
                .sizes
                .get(ty)
                .unwrap_or_else(|| panic!("unknown SDNA type {ty}"))
        };
        let mut count = 1usize;
        for part in member.split('[').skip(1) {
            let digits = part.split(']').next().expect("array bracket");
            count *= digits.parse::<usize>().expect("array dimension");
        }
        unit * count
    }

    fn add_struct(&mut self, name: &str, fields: &[(String, String)]) -> usize {
        let mut offset = 0usize;
        let mut layout_fields = Vec::with_capacity(fields.len());
        for (ty, member) in fields {
            let size = self.field_size(ty, member);
            layout_fields.push(LayoutField {
                ty: ty.clone(),
                member: member.clone(),
                offset,
            });
            offset += size;
        }
        let index = self.structs.len();
        self.sizes.insert(name.to_string(), offset);
        self.structs.push(LayoutStruct {
            name: name.to_string(),
            size: offset,
            fields: layout_fields,
        });
        index
    }

    fn structure(&self, name: &str) -> &LayoutStruct {
        self.structs
            .iter()
            .find(|structure| structure.name == name)
            .unwrap_or_else(|| panic!("missing SDNA structure {name}"))
    }

    fn index(&self, name: &str) -> usize {
        self.structs
            .iter()
            .position(|structure| structure.name == name)
            .unwrap_or_else(|| panic!("missing SDNA structure {name}"))
    }

    fn encode(&self) -> Vec<u8> {
        let primitive_types = [
            "char", "uchar", "short", "ushort", "int", "uint", "float", "double", "int8_t",
            "int64_t", "void",
        ];
        let mut types: Vec<String> = primitive_types
            .iter()
            .map(|name| (*name).to_string())
            .collect();
        for structure in &self.structs {
            types.push(structure.name.clone());
        }
        let mut type_index = HashMap::new();
        for (index, name) in types.iter().enumerate() {
            type_index.insert(name.clone(), index);
        }

        let mut names: Vec<String> = Vec::new();
        let mut name_index = HashMap::new();
        for structure in &self.structs {
            for field in &structure.fields {
                if !name_index.contains_key(&field.member) {
                    name_index.insert(field.member.clone(), names.len());
                    names.push(field.member.clone());
                }
            }
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"SDNA");
        encode_strings(&mut out, b"NAME", &names);
        encode_strings(&mut out, b"TYPE", &types);
        out.extend_from_slice(b"TLEN");
        for name in &types {
            let size = *self
                .sizes
                .get(name)
                .unwrap_or_else(|| panic!("missing size for {name}"));
            out.extend_from_slice(&u16::try_from(size).expect("SDNA size").to_le_bytes());
        }
        pad4(&mut out);
        out.extend_from_slice(b"STRC");
        out.extend_from_slice(
            &u32::try_from(self.structs.len())
                .expect("struct count")
                .to_le_bytes(),
        );
        for structure in &self.structs {
            let ty = type_index[&structure.name];
            out.extend_from_slice(&u16::try_from(ty).expect("type index").to_le_bytes());
            out.extend_from_slice(
                &u16::try_from(structure.fields.len())
                    .expect("field count")
                    .to_le_bytes(),
            );
            for field in &structure.fields {
                let field_ty = type_index[&field.ty];
                let field_name = name_index[&field.member];
                out.extend_from_slice(
                    &u16::try_from(field_ty)
                        .expect("field type index")
                        .to_le_bytes(),
                );
                out.extend_from_slice(
                    &u16::try_from(field_name)
                        .expect("field name index")
                        .to_le_bytes(),
                );
            }
        }
        out
    }
}

fn encode_strings(out: &mut Vec<u8>, tag: &[u8; 4], values: &[String]) {
    out.extend_from_slice(tag);
    out.extend_from_slice(
        &u32::try_from(values.len())
            .expect("string count")
            .to_le_bytes(),
    );
    for value in values {
        out.extend_from_slice(value.as_bytes());
        out.push(0);
    }
    pad4(out);
}

fn pad4(out: &mut Vec<u8>) {
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

fn fields(items: &[(&str, &str)]) -> Vec<(String, String)> {
    items
        .iter()
        .map(|(ty, member)| ((*ty).to_string(), (*member).to_string()))
        .collect()
}

fn shuffled_layout(rng: &mut Rng, semantic: &[(&str, &str)]) -> Vec<(String, String)> {
    let mut order: Vec<usize> = (0..semantic.len()).collect();
    for index in (1..order.len()).rev() {
        let swap = rng.below(index + 1);
        order.swap(index, swap);
    }
    if order.len() > 1 && order.iter().enumerate().all(|(i, &value)| i == value) {
        order.rotate_left(1);
    }
    let mut layout = Vec::new();
    let mut pad_id = 0usize;
    for &index in &order {
        let padding = 1 + rng.below(7);
        let member = if padding == 1 {
            format!("_pad{pad_id}")
        } else {
            format!("_pad{pad_id}[{padding}]")
        };
        layout.push(("char".to_string(), member));
        pad_id += 1;
        let (ty, member) = semantic[index];
        layout.push((ty.to_string(), member.to_string()));
    }
    let tail = rng.below(8);
    if tail > 0 {
        let member = if tail == 1 {
            format!("_pad{pad_id}")
        } else {
            format!("_pad{pad_id}[{tail}]")
        };
        layout.push(("char".to_string(), member));
    }
    layout
}

fn build_dna(seed: u32) -> DnaBuilder {
    let mut rng = Rng::new(seed);
    let mut dna = DnaBuilder::new(PTR_SIZE);
    // SDNA index zero denotes untyped DATA blocks.
    dna.add_struct("Link", &fields(&[("void", "*next"), ("void", "*prev")]));
    dna.add_struct(
        "CustomDataLayer",
        &shuffled_layout(
            &mut rng,
            &[
                ("int", "type"),
                ("int", "offset"),
                ("int", "flag"),
                ("int", "active"),
                ("int", "active_rnd"),
                ("int", "uid"),
                ("char", "name[68]"),
                ("char", "_pad1[4]"),
                ("void", "*data"),
                ("void", "*sharing_info"),
            ],
        ),
    );
    dna.add_struct(
        "CustomData",
        &shuffled_layout(
            &mut rng,
            &[
                ("CustomDataLayer", "*layers"),
                ("int", "typemap[53]"),
                ("int", "totlayer"),
                ("int", "maxlayer"),
                ("int", "totsize"),
                ("void", "*pool"),
                ("void", "*external"),
            ],
        ),
    );
    dna.add_struct(
        "AttributeArray",
        &shuffled_layout(
            &mut rng,
            &[
                ("void", "*data"),
                ("void", "*sharing_info"),
                ("int64_t", "size"),
                ("int8_t", "is_single"),
                ("char", "_pad[7]"),
            ],
        ),
    );
    dna.add_struct(
        "Attribute",
        &shuffled_layout(
            &mut rng,
            &[
                ("char", "*name"),
                ("short", "data_type"),
                ("int8_t", "domain"),
                ("int8_t", "storage_type"),
                ("char", "_pad[4]"),
                ("void", "*data"),
            ],
        ),
    );
    dna.add_struct(
        "AttributeStorage",
        &shuffled_layout(
            &mut rng,
            &[
                ("Attribute", "*dna_attributes"),
                ("int", "dna_attributes_num"),
                ("char", "_pad[4]"),
                ("void", "*runtime"),
            ],
        ),
    );
    dna.add_struct("ID", &fields(&[("char", "name[258]")]));

    let mvert = shuffled_layout(
        &mut rng,
        &[("float", "co[3]"), ("char", "flag"), ("char", "bweight")],
    );
    dna.add_struct("MVert", &mvert);
    let medge = shuffled_layout(
        &mut rng,
        &[
            ("int", "v1"),
            ("int", "v2"),
            ("char", "crease"),
            ("char", "bweight"),
            ("short", "flag"),
        ],
    );
    dna.add_struct("MEdge", &medge);
    let mpoly = shuffled_layout(
        &mut rng,
        &[
            ("int", "loopstart"),
            ("int", "totloop"),
            ("short", "mat_nr"),
            ("char", "flag"),
        ],
    );
    dna.add_struct("MPoly", &mpoly);
    let mloop = shuffled_layout(&mut rng, &[("int", "v"), ("int", "e")]);
    dna.add_struct("MLoop", &mloop);
    let mloopuv = shuffled_layout(&mut rng, &[("float", "uv[2]"), ("int", "flag")]);
    dna.add_struct("MLoopUV", &mloopuv);

    dna.add_struct(
        "Mesh",
        &shuffled_layout(
            &mut rng,
            &[
                ("ID", "id"),
                ("int", "totvert"),
                ("int", "totedge"),
                ("int", "totpoly"),
                ("int", "totloop"),
                ("int", "*poly_offset_indices"),
                ("AttributeStorage", "attribute_storage"),
                ("CustomData", "vdata"),
                ("CustomData", "edata"),
                ("CustomData", "pdata"),
                ("CustomData", "ldata"),
                ("char", "*active_uv_map_attribute"),
                ("short", "totcol"),
                ("MPoly", "*mpoly"),
                ("MLoop", "*mloop"),
                ("MVert", "*mvert"),
                ("MEdge", "*medge"),
            ],
        ),
    );
    dna
}

struct Pending {
    old: u64,
    sdna: usize,
    count: usize,
    bytes: Vec<u8>,
}

struct FileBuilder {
    header: Header,
    blocks: Vec<u8>,
    next_old: u64,
}

impl FileBuilder {
    fn new(header: Header) -> Self {
        Self {
            header,
            blocks: Vec::new(),
            next_old: 1000,
        }
    }

    fn alloc(&mut self) -> u64 {
        let old = self.next_old;
        self.next_old += 1;
        old
    }

    fn push(&mut self, code: [u8; 4], old: u64, sdna: usize, count: usize, bytes: &[u8]) {
        let block = Block {
            code,
            old,
            sdna,
            count,
            len: bytes.len(),
            start: 0,
        };
        self.blocks
            .extend(block.encode(self.header).expect("block header"));
        self.blocks.extend_from_slice(bytes);
    }

    fn finish(mut self, dna: &DnaBuilder) -> Vec<u8> {
        let dna_old = self.alloc();
        self.push(*b"DNA1", dna_old, 0, 1, &dna.encode());
        self.push(*b"ENDB", 0, 0, 0, &[]);
        let mut out = self.header.encode().expect("file header");
        out.extend_from_slice(&self.blocks);
        out
    }
}

struct SceneBuilder {
    file: FileBuilder,
    pending: Vec<Pending>,
}

impl SceneBuilder {
    fn new(header: Header) -> Self {
        Self {
            file: FileBuilder::new(header),
            pending: Vec::new(),
        }
    }

    fn alloc(&mut self) -> u64 {
        self.file.alloc()
    }

    fn raw(&mut self, bytes: Vec<u8>) -> u64 {
        let old = self.file.alloc();
        self.pending.push(Pending {
            old,
            sdna: 0,
            count: 1,
            bytes,
        });
        old
    }

    fn typed(&mut self, sdna: usize, count: usize, bytes: Vec<u8>) -> u64 {
        let old = self.file.alloc();
        self.pending.push(Pending {
            old,
            sdna,
            count,
            bytes,
        });
        old
    }

    fn finish(mut self, dna: &DnaBuilder, mesh_old: u64, mesh_bytes: &[u8]) -> Vec<u8> {
        self.file
            .push(*b"ME\0\0", mesh_old, dna.index("Mesh"), 1, mesh_bytes);
        for pending in self.pending {
            self.file.push(
                *b"DATA",
                pending.old,
                pending.sdna,
                pending.count,
                &pending.bytes,
            );
        }
        self.file.finish(dna)
    }
}

struct Built {
    raw: Vec<u8>,
    mesh_old: u64,
    positions_old: u64,
}

fn put_i16(buf: &mut [u8], offset: usize, value: i16) {
    buf[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_i32(buf: &mut [u8], offset: usize, value: i32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_i64(buf: &mut [u8], offset: usize, value: i64) {
    buf[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(buf: &mut [u8], offset: usize, value: f32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_ptr(buf: &mut [u8], offset: usize, value: u64) {
    buf[offset..offset + PTR_SIZE].copy_from_slice(&value.to_le_bytes());
}

fn put_cstr(buf: &mut [u8], offset: usize, capacity: usize, text: &str) {
    let bytes = text.as_bytes();
    let len = bytes.len().min(capacity.saturating_sub(1));
    buf[offset..offset + len].copy_from_slice(&bytes[..len]);
    if capacity > 0 {
        buf[offset + len] = 0;
    }
}

fn set_id_name(dna: &DnaBuilder, mesh: &mut [u8], name: &str) {
    let mesh_struct = dna.structure("Mesh");
    let id_struct = dna.structure("ID");
    let name_field = id_struct.field("name");
    let base = mesh_struct.offset("id") + name_field.offset;
    put_cstr(mesh, base, 258, name);
}

fn mvert_bytes(dna: &DnaBuilder, positions: &[[f32; 3]]) -> Vec<u8> {
    let structure = dna.structure("MVert");
    let co = structure.offset("co");
    let flag = structure.offset("flag");
    let bweight = structure.offset("bweight");
    let mut out = vec![0xA5u8; positions.len() * structure.size];
    for (index, position) in positions.iter().enumerate() {
        let base = index * structure.size;
        for (axis, value) in position.iter().enumerate() {
            put_f32(&mut out, base + co + axis * 4, *value);
        }
        out[base + flag] = 0x5A;
        out[base + bweight] = u8::try_from(index + 3).expect("bweight");
    }
    out
}

fn medge_bytes(dna: &DnaBuilder, edges: &[[i32; 2]]) -> Vec<u8> {
    let structure = dna.structure("MEdge");
    let v1 = structure.offset("v1");
    let v2 = structure.offset("v2");
    let crease = structure.offset("crease");
    let bweight = structure.offset("bweight");
    let flag = structure.offset("flag");
    let mut out = vec![0xA5u8; edges.len() * structure.size];
    for (index, edge) in edges.iter().enumerate() {
        let base = index * structure.size;
        put_i32(&mut out, base + v1, edge[0]);
        put_i32(&mut out, base + v2, edge[1]);
        out[base + crease] = 0x40;
        out[base + bweight] = 0x20;
        put_i16(&mut out, base + flag, 0);
    }
    out
}

fn mpoly_bytes(dna: &DnaBuilder) -> Vec<u8> {
    let structure = dna.structure("MPoly");
    let loopstart = structure.offset("loopstart");
    let totloop = structure.offset("totloop");
    let mat_nr = structure.offset("mat_nr");
    let flag = structure.offset("flag");
    let faces = MATERIALS.len();
    let mut out = vec![0xA5u8; faces * structure.size];
    for index in 0..faces {
        let base = index * structure.size;
        let start = FACE_OFFSETS[index];
        let count = FACE_OFFSETS[index + 1] - start;
        put_i32(&mut out, base + loopstart, start);
        put_i32(&mut out, base + totloop, count);
        put_i16(
            &mut out,
            base + mat_nr,
            i16::try_from(MATERIALS[index]).expect("material index"),
        );
        out[base + flag] = 1;
    }
    out
}

fn mloop_bytes(dna: &DnaBuilder) -> Vec<u8> {
    let structure = dna.structure("MLoop");
    let v = structure.offset("v");
    let e = structure.offset("e");
    let mut out = vec![0xA5u8; CORNER_VERTS.len() * structure.size];
    for index in 0..CORNER_VERTS.len() {
        let base = index * structure.size;
        put_i32(&mut out, base + v, CORNER_VERTS[index]);
        put_i32(&mut out, base + e, CORNER_EDGES[index]);
    }
    out
}

fn mloopuv_bytes(dna: &DnaBuilder) -> Vec<u8> {
    let structure = dna.structure("MLoopUV");
    let uv = structure.offset("uv");
    let flag = structure.offset("flag");
    let mut out = vec![0xA5u8; UVS.len() * structure.size];
    for (index, coord) in UVS.iter().enumerate() {
        let base = index * structure.size;
        put_f32(&mut out, base + uv, coord[0]);
        put_f32(&mut out, base + uv + 4, coord[1]);
        put_i32(
            &mut out,
            base + flag,
            i32::try_from(index).expect("UV flag"),
        );
    }
    out
}

fn layer_block(dna: &DnaBuilder, layers: &[(&str, i32, u64)]) -> Vec<u8> {
    let structure = dna.structure("CustomDataLayer");
    let type_offset = structure.offset("type");
    let name = structure.field("name");
    let name_offset = name.offset;
    let name_capacity = 68usize;
    let data_offset = structure.offset("data");
    let mut out = vec![0u8; structure.size * layers.len()];
    for (index, (layer_name, layer_type, data_old)) in layers.iter().enumerate() {
        let base = index * structure.size;
        put_i32(&mut out, base + type_offset, *layer_type);
        put_cstr(&mut out, base + name_offset, name_capacity, layer_name);
        put_ptr(&mut out, base + data_offset, *data_old);
    }
    out
}

fn set_custom_data(dna: &DnaBuilder, mesh: &mut [u8], field: &str, layers_old: u64, count: usize) {
    let mesh_struct = dna.structure("Mesh");
    let custom = dna.structure("CustomData");
    let base = mesh_struct.offset(field);
    put_ptr(mesh, base + custom.offset("layers"), layers_old);
    put_i32(
        mesh,
        base + custom.offset("totlayer"),
        i32::try_from(count).expect("layer count"),
    );
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn i32_pairs_bytes(values: &[[i32; 2]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for pair in values {
        out.extend_from_slice(&pair[0].to_le_bytes());
        out.extend_from_slice(&pair[1].to_le_bytes());
    }
    out
}

fn float2_bytes(values: &[[f32; 2]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for pair in values {
        out.extend_from_slice(&pair[0].to_le_bytes());
        out.extend_from_slice(&pair[1].to_le_bytes());
    }
    out
}

fn float3_bytes(values: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 12);
    for triple in values {
        out.extend_from_slice(&triple[0].to_le_bytes());
        out.extend_from_slice(&triple[1].to_le_bytes());
        out.extend_from_slice(&triple[2].to_le_bytes());
    }
    out
}

fn write_counts(dna: &DnaBuilder, mesh: &mut [u8]) {
    put_i16(mesh, dna.structure("Mesh").offset("totcol"), 6);
    let structure = dna.structure("Mesh");
    put_i32(
        mesh,
        structure.offset("totvert"),
        i32::try_from(POSITIONS.len()).expect("vert count"),
    );
    put_i32(
        mesh,
        structure.offset("totedge"),
        i32::try_from(EDGES.len()).expect("edge count"),
    );
    put_i32(
        mesh,
        structure.offset("totpoly"),
        i32::try_from(MATERIALS.len()).expect("face count"),
    );
    put_i32(
        mesh,
        structure.offset("totloop"),
        i32::try_from(CORNER_VERTS.len()).expect("corner count"),
    );
}

fn build_legacy(dna: &DnaBuilder, header: Header) -> Built {
    let mut builder = SceneBuilder::new(header);
    let mesh_old = builder.alloc();
    let mvert_old = builder.raw(mvert_bytes(dna, &POSITIONS));
    let medge_old = builder.raw(medge_bytes(dna, &EDGES));
    // Blender permits polygon records out of order with respect to loops.
    let mut polygons = mpoly_bytes(dna);
    polygons.rotate_left(dna.structure("MPoly").size);
    let mpoly_old = builder.raw(polygons);
    let mloop_old = builder.raw(mloop_bytes(dna));
    let uv_old = builder.raw(mloopuv_bytes(dna));
    let ldata_old = builder.typed(
        dna.index("CustomDataLayer"),
        1,
        layer_block(dna, &[("UVMap", 16, uv_old)]),
    );
    let mesh_struct = dna.structure("Mesh");
    let mut mesh = vec![0u8; mesh_struct.size];
    set_id_name(dna, &mut mesh, "MELegacy");
    write_counts(dna, &mut mesh);
    put_ptr(&mut mesh, mesh_struct.offset("mvert"), mvert_old);
    put_ptr(&mut mesh, mesh_struct.offset("medge"), medge_old);
    put_ptr(&mut mesh, mesh_struct.offset("mpoly"), mpoly_old);
    put_ptr(&mut mesh, mesh_struct.offset("mloop"), mloop_old);
    set_custom_data(dna, &mut mesh, "ldata", ldata_old, 1);
    let raw = builder.finish(dna, mesh_old, &mesh);
    Built {
        raw,
        mesh_old,
        positions_old: mvert_old,
    }
}

fn build_custom_data(dna: &DnaBuilder, header: Header) -> Built {
    let mut builder = SceneBuilder::new(header);
    let mesh_old = builder.alloc();
    let mvert_old = builder.raw(mvert_bytes(dna, &POSITIONS));
    let medge_old = builder.raw(medge_bytes(dna, &EDGES));
    let mpoly_old = builder.raw(mpoly_bytes(dna));
    let mloop_old = builder.raw(mloop_bytes(dna));
    let uv_old = builder.raw(mloopuv_bytes(dna));
    let layer_sdna = dna.index("CustomDataLayer");
    let vdata_old = builder.typed(
        layer_sdna,
        1,
        layer_block(dna, &[("position", 0, mvert_old)]),
    );
    let edata_old = builder.typed(layer_sdna, 1, layer_block(dna, &[("edge", 3, medge_old)]));
    let pdata_old = builder.typed(layer_sdna, 1, layer_block(dna, &[("face", 25, mpoly_old)]));
    let ldata_old = builder.typed(
        layer_sdna,
        2,
        layer_block(dna, &[("UVMap", 16, uv_old), ("corner", 26, mloop_old)]),
    );
    let mesh_struct = dna.structure("Mesh");
    let mut mesh = vec![0u8; mesh_struct.size];
    set_id_name(dna, &mut mesh, "MECustom");
    write_counts(dna, &mut mesh);
    set_custom_data(dna, &mut mesh, "vdata", vdata_old, 1);
    set_custom_data(dna, &mut mesh, "edata", edata_old, 1);
    set_custom_data(dna, &mut mesh, "pdata", pdata_old, 1);
    set_custom_data(dna, &mut mesh, "ldata", ldata_old, 2);
    let raw = builder.finish(dna, mesh_old, &mesh);
    Built {
        raw,
        mesh_old,
        positions_old: mvert_old,
    }
}

struct AttrData {
    name: &'static str,
    data_type: i16,
    domain: u8,
    data: Vec<u8>,
    count: usize,
}

fn build_attributes(dna: &DnaBuilder, header: Header) -> Built {
    let mut builder = SceneBuilder::new(header);
    let mesh_old = builder.alloc();
    let attrs = vec![
        AttrData {
            name: "position",
            data_type: 7,
            domain: 0,
            data: float3_bytes(&POSITIONS),
            count: POSITIONS.len(),
        },
        AttrData {
            name: ".edge_verts",
            data_type: 4,
            domain: 1,
            data: i32_pairs_bytes(&EDGES),
            count: EDGES.len(),
        },
        AttrData {
            name: ".corner_vert",
            data_type: 3,
            domain: 3,
            data: i32_bytes(&CORNER_VERTS),
            count: CORNER_VERTS.len(),
        },
        AttrData {
            name: ".corner_edge",
            data_type: 3,
            domain: 3,
            data: i32_bytes(&CORNER_EDGES),
            count: CORNER_EDGES.len(),
        },
        AttrData {
            name: "UVMap",
            data_type: 6,
            domain: 3,
            data: float2_bytes(&UVS),
            count: UVS.len(),
        },
        AttrData {
            name: "material_index",
            data_type: 3,
            domain: 2,
            data: i32_bytes(&MATERIALS),
            count: MATERIALS.len(),
        },
    ];
    let array_struct = dna.structure("AttributeArray");
    let array_sdna = dna.index("AttributeArray");
    let mut rows: Vec<(u64, i16, u8, u64)> = Vec::new();
    let mut positions_old = 0u64;
    for attr in attrs {
        let name = attr.name;
        let data_type = attr.data_type;
        let domain = attr.domain;
        let count = attr.count;
        let data_old = builder.raw(attr.data);
        if name == "position" {
            positions_old = data_old;
        }
        let mut array = vec![0u8; array_struct.size];
        put_ptr(&mut array, array_struct.offset("data"), data_old);
        put_i64(
            &mut array,
            array_struct.offset("size"),
            i64::try_from(count).expect("attribute size"),
        );
        array[array_struct.offset("is_single")] = 0;
        let array_old = builder.typed(array_sdna, 1, array);
        let mut name_bytes = name.as_bytes().to_vec();
        name_bytes.push(0);
        let name_old = builder.raw(name_bytes);
        rows.push((name_old, data_type, domain, array_old));
    }
    let attr_struct = dna.structure("Attribute");
    let mut attr_bytes = vec![0u8; attr_struct.size * rows.len()];
    for (index, (name_old, data_type, domain, array_old)) in rows.iter().enumerate() {
        let base = index * attr_struct.size;
        put_ptr(
            &mut attr_bytes,
            base + attr_struct.offset("name"),
            *name_old,
        );
        put_i16(
            &mut attr_bytes,
            base + attr_struct.offset("data_type"),
            *data_type,
        );
        attr_bytes[base + attr_struct.offset("domain")] = *domain;
        attr_bytes[base + attr_struct.offset("storage_type")] = 0;
        put_ptr(
            &mut attr_bytes,
            base + attr_struct.offset("data"),
            *array_old,
        );
    }
    let attributes_old = builder.typed(dna.index("Attribute"), rows.len(), attr_bytes);
    let offsets_old = builder.raw(i32_bytes(&FACE_OFFSETS));
    let active_uv_old = builder.raw(b"UVMap\0".to_vec());
    let mesh_struct = dna.structure("Mesh");
    let storage_struct = dna.structure("AttributeStorage");
    let mut mesh = vec![0u8; mesh_struct.size];
    set_id_name(dna, &mut mesh, "MEAttrs");
    write_counts(dna, &mut mesh);
    put_ptr(
        &mut mesh,
        mesh_struct.offset("poly_offset_indices"),
        offsets_old,
    );
    let storage_base = mesh_struct.offset("attribute_storage");
    put_ptr(
        &mut mesh,
        storage_base + storage_struct.offset("dna_attributes"),
        attributes_old,
    );
    put_i32(
        &mut mesh,
        storage_base + storage_struct.offset("dna_attributes_num"),
        i32::try_from(rows.len()).expect("attribute count"),
    );
    put_ptr(
        &mut mesh,
        mesh_struct.offset("active_uv_map_attribute"),
        active_uv_old,
    );
    let raw = builder.finish(dna, mesh_old, &mesh);
    Built {
        raw,
        mesh_old,
        positions_old,
    }
}

fn extract(raw: &[u8]) -> Mesh {
    let file = Blend::parse(raw).expect("parse blend");
    let mut meshes = file.meshes();
    let mesh = meshes.next().expect("mesh").expect("extract mesh");
    assert!(meshes.next().is_none(), "unexpected extra mesh");
    mesh
}

fn assert_mesh(actual: &Mesh, expected: &Mesh) {
    assert_eq!(actual.positions, expected.positions);
    assert_eq!(actual.normals, expected.normals);
    assert_eq!(actual.sharp_edge, expected.sharp_edge);
    assert_eq!(actual.sharp_face, expected.sharp_face);
    assert_eq!(actual.edges, expected.edges);
    assert_eq!(actual.corner_verts, expected.corner_verts);
    assert_eq!(actual.corner_edges, expected.corner_edges);
    assert_eq!(actual.face_offsets, expected.face_offsets);
    assert_eq!(actual.uvs.as_ref(), expected.uvs.as_ref());
    assert_eq!(actual.material_indices, expected.material_indices);
}

fn assert_padded_positions(dna: &DnaBuilder, fixture: &Built) {
    let original = Blend::parse(&fixture.raw)
        .expect("parse original")
        .data(fixture.positions_old)
        .expect("position data")
        .to_vec();
    let mut file = Blend::parse(&fixture.raw).expect("parse mutable");
    file.set_positions(fixture.mesh_old, &NEW_POSITIONS)
        .expect("set positions");
    let edited = file
        .data(fixture.positions_old)
        .expect("edited position data")
        .to_vec();
    let structure = dna.structure("MVert");
    let co = structure.offset("co");
    let stride = structure.size;
    assert_eq!(edited.len(), original.len());
    for (index, expected) in NEW_POSITIONS.iter().enumerate() {
        let base = index * stride;
        assert_eq!(&edited[base..base + co], &original[base..base + co]);
        for (axis, value) in expected.iter().enumerate() {
            let offset = base + co + axis * 4;
            assert_eq!(edited[offset..offset + 4], value.to_le_bytes());
        }
        assert_eq!(
            &edited[base + co + 12..base + stride],
            &original[base + co + 12..base + stride]
        );
    }
    let mesh = file.mesh(fixture.mesh_old).expect("edited mesh");
    assert_eq!(mesh.positions, NEW_POSITIONS);
}

#[test]
fn layouts() {
    let seed = env::var("BLEND_CASE")
        .unwrap_or_default()
        .parse::<u32>()
        .unwrap_or(42);
    let dna = build_dna(seed);
    let attributes = build_attributes(&dna, header(true));
    let legacy = build_legacy(&dna, header(false));
    let custom = build_custom_data(
        &dna,
        Header {
            version: 306,
            ..header(false)
        },
    );

    let expected = extract(&attributes.raw);
    assert_mesh(&extract(&build_named(&dna).raw), &expected);
    assert_eq!(expected.positions.as_slice(), &POSITIONS[..]);
    assert_eq!(expected.edges.as_slice(), &EDGES[..]);
    assert_eq!(expected.corner_verts.as_slice(), &CORNER_VERTS[..]);
    assert_eq!(expected.corner_edges.as_slice(), &CORNER_EDGES[..]);
    assert_eq!(expected.face_offsets.as_slice(), &FACE_OFFSETS[..]);
    assert_eq!(expected.uvs.as_ref(), &UVS[..]);
    assert_eq!(expected.material_indices.as_slice(), &MATERIALS[..]);

    let legacy_mesh = extract(&legacy.raw);
    assert_mesh(&legacy_mesh, &expected);
    let custom_mesh = extract(&custom.raw);
    assert_mesh(&custom_mesh, &expected);

    assert_padded_positions(&dna, &legacy);
    assert_padded_positions(&dna, &custom);
}

fn build_named(dna: &DnaBuilder) -> Built {
    let mut h = header(false);
    h.version = 402;
    let mut builder = SceneBuilder::new(h);
    let mesh_old = builder.alloc();
    let s = dna.structure("Mesh");
    let mut mesh = vec![0; s.size];
    set_id_name(dna, &mut mesh, "MENamed");
    write_counts(dna, &mut mesh);
    let positions_old = builder.raw(float3_bytes(&POSITIONS));
    let edges = builder.raw(i32_pairs_bytes(&EDGES));
    let corners = builder.raw(i32_bytes(&CORNER_VERTS));
    let corner_edges = builder.raw(i32_bytes(&CORNER_EDGES));
    let uv = builder.raw(float2_bytes(&UVS));
    let mat = builder.raw(i32_bytes(&MATERIALS));
    for (domain, layers) in [
        ("vdata", vec![("position", 48, positions_old)]),
        ("edata", vec![(".edge_verts", 46, edges)]),
        (
            "ldata",
            vec![
                (".corner_vert", 11, corners),
                (".corner_edge", 11, corner_edges),
                ("UVMap", 49, uv),
            ],
        ),
        ("pdata", vec![("material_index", 11, mat)]),
    ] {
        let old = builder.typed(
            dna.index("CustomDataLayer"),
            layers.len(),
            layer_block(dna, &layers),
        );
        set_custom_data(dna, &mut mesh, domain, old, layers.len());
    }
    put_ptr(
        &mut mesh,
        s.offset("poly_offset_indices"),
        builder.raw(i32_bytes(&FACE_OFFSETS)),
    );
    Built {
        raw: builder.finish(dna, mesh_old, &mesh),
        mesh_old,
        positions_old,
    }
}
