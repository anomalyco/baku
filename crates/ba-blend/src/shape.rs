//! Shape-key container (`Key`) and block (`KeyBlock`) extraction for meshes.
//!
//! Blender stores mesh shape keys in a separate `KE` ID owned by the mesh
//! through `Mesh.key`. The key's `block` list holds one `KeyBlock` per shape,
//! each pointing at a raw float3 array. This module snapshots the container and
//! its blocks with owned positions, bounding block traversal, copied data and
//! allocations so a malformed file cannot allocate without limit.

use crate::{Error, Result, Value};

const MAX_BLOCKS: usize = 65_536;
const MAX_COPY_BYTES: usize = 512 << 20;
const KEY_RELATIVE: i64 = 1;
const KEYBLOCK_MUTE: i64 = 1;
const FLOAT3_SIZE: i64 = 12;

/// Shape-key data attached to a mesh (`Key` with its `KeyBlock` list).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShapeKeys {
    /// Address of the `Key` ID block.
    pub old: u64,
    /// ID name without the `KE` prefix.
    pub name: String,
    /// True for relative shape keys (`Key.type == KEY_RELATIVE`).
    pub relative: bool,
    /// Absolute shape-key time (`Key.ctime`).
    pub time: f32,
    /// Index of the reference/basis block in [`Self::blocks`], or 0 when unset.
    pub basis: usize,
    /// Key blocks in linked-list order.
    pub blocks: Vec<KeyBlock>,
}

/// One shape-key block with its positions and UI/evaluation metadata.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KeyBlock {
    /// User-assigned block name.
    pub name: String,
    /// Float3 positions for this block, decoded with the file byte order.
    pub positions: Vec<[f32; 3]>,
    /// Index of the reference block in [`ShapeKeys::blocks`] (`relative`).
    pub relative: usize,
    /// Current influence (`curval`).
    pub value: f32,
    /// UI slider lower bound (`slidermin`).
    pub slider_min: f32,
    /// UI slider upper bound (`slidermax`).
    pub slider_max: f32,
    /// Absolute shape-key position (`pos`).
    pub position: f32,
    /// Interpolation type for absolute shape keys (`type`).
    pub interpolation: i32,
    /// True when the block is muted (`KEYBLOCK_MUTE`).
    pub muted: bool,
    /// Optional vertex group mask name (`vgroup`).
    pub vertex_group: String,
}

/// Read the shape keys attached to a mesh, if it has a `Mesh.key` pointer.
///
/// Returns `Ok(None)` when the mesh has no shape-key container. A non-null
/// `key` pointer that cannot be resolved to a `Key` block is an error, as are
/// malformed block lists, unsupported element sizes and truncated data arrays.
pub fn shape_keys(mesh: Value<'_>) -> Result<Option<ShapeKeys>> {
    let key = if mesh.ty() == "Key" {
        mesh
    } else {
        if mesh.ptr("key") == 0 {
            return Ok(None);
        }
        mesh.follow("key")
            .ok_or(Error::Invalid("missing shape key data"))?
    };
    if key.ty() != "Key" {
        return Err(Error::Invalid("invalid shape key data"));
    }

    let relative = field_int(key, &["type", "relative"]) == KEY_RELATIVE;
    let time = field_float(key, &["ctime", "time"]);
    if !time.is_finite() {
        return Err(Error::Invalid("invalid shape time"));
    }
    let elemsize = field_int(key, &["elemsize", "elem_size"]);
    if elemsize != 0 && elemsize != FLOAT3_SIZE {
        return Err(Error::Invalid("unsupported shape key element size"));
    }

    let declared = match first_non_pointer(key, &["totkey"]) {
        Some(field) => {
            let value = field.int("");
            if value < 0 {
                return Err(Error::Invalid("invalid shape key block count"));
            }
            let value = usize::try_from(value)
                .map_err(|_| Error::Invalid("shape key block count too large"))?;
            if value > MAX_BLOCKS {
                return Err(Error::Invalid("too many shape key blocks"));
            }
            Some(value)
        }
        None => None,
    };
    let limit = declared.unwrap_or(MAX_BLOCKS);
    let refkey = key.ptr("refkey");

    let mut blocks = Vec::new();
    let mut olds = Vec::new();
    let mut budget = MAX_COPY_BYTES;
    for item in key.list("block").take(limit.saturating_add(1)) {
        if blocks.len() >= limit {
            return Err(Error::Invalid("shape key block count mismatch"));
        }
        if item.ty() != "KeyBlock" {
            return Err(Error::Invalid("invalid shape key block"));
        }
        let block = parse_block(item, elemsize, &mut budget)?;
        olds.push(item.old());
        blocks.push(block);
    }
    if declared.is_some_and(|count| blocks.len() != count) {
        return Err(Error::Invalid("shape key block count mismatch"));
    }

    let basis = if blocks.is_empty() {
        0
    } else {
        olds.iter().position(|&old| old == refkey).unwrap_or(0)
    };

    Ok(Some(ShapeKeys {
        old: key.old(),
        name: key.id_name().to_owned(),
        relative,
        time,
        basis,
        blocks,
    }))
}

fn parse_block(block: Value<'_>, elemsize: i64, budget: &mut usize) -> Result<KeyBlock> {
    let relative = match first_non_pointer(block, &["relative"]) {
        Some(field) => {
            let value = field.int("");
            usize::try_from(value)
                .map_err(|_| Error::Invalid("negative shape key relative index"))?
        }
        None => 0,
    };
    let totelem = match first_non_pointer(block, &["totelem"]) {
        Some(field) => {
            let value = field.int("");
            if value < 0 {
                return Err(Error::Invalid("negative shape key element count"));
            }
            usize::try_from(value)
                .map_err(|_| Error::Invalid("shape key element count too large"))?
        }
        None => 0,
    };
    let positions = read_positions(block, totelem, elemsize, budget)?;
    let interpolation = i32::try_from(field_int(block, &["type", "interpolation"])).unwrap_or(0);
    let flag = field_int(block, &["flag"]);
    Ok(KeyBlock {
        name: field_string(block, &["name"]),
        positions,
        relative,
        value: field_float(block, &["curval", "value"]),
        slider_min: field_float(block, &["slidermin", "slider_min"]),
        slider_max: field_float(block, &["slidermax", "slider_max"]),
        position: field_float(block, &["pos", "position"]),
        interpolation,
        muted: flag & KEYBLOCK_MUTE != 0,
        vertex_group: field_string(block, &["vgroup", "vertex_group"]),
    })
}

fn read_positions(
    block: Value<'_>,
    count: usize,
    elemsize: i64,
    budget: &mut usize,
) -> Result<Vec<[f32; 3]>> {
    let mut positions = Vec::new();
    if count == 0 {
        return Ok(positions);
    }
    if elemsize != FLOAT3_SIZE {
        return Err(Error::Invalid("unsupported shape key element size"));
    }
    let needed = count
        .checked_mul(12)
        .ok_or(Error::Invalid("shape key data too large"))?;
    let remaining = budget
        .checked_sub(needed)
        .ok_or(Error::Invalid("shape key data too large"))?;
    if block.ptr("data") == 0 {
        return Err(Error::Invalid("missing shape key data"));
    }
    let bytes = block
        .data("data")
        .ok_or(Error::Invalid("missing shape key data"))?;
    let bytes = bytes
        .get(..needed)
        .ok_or(Error::Invalid("truncated shape key data"))?;
    positions
        .try_reserve_exact(count)
        .map_err(|_| Error::Invalid("shape key data too large"))?;
    let endian = block.header().endian;
    for chunk in bytes.as_chunks::<12>().0 {
        positions.push([
            endian.f32([chunk[0], chunk[1], chunk[2], chunk[3]]),
            endian.f32([chunk[4], chunk[5], chunk[6], chunk[7]]),
            endian.f32([chunk[8], chunk[9], chunk[10], chunk[11]]),
        ]);
    }
    if !positions.iter().flatten().all(|x| x.is_finite()) {
        return Err(Error::Invalid("invalid shape position"));
    }
    *budget = remaining;
    Ok(positions)
}

fn first_non_pointer<'a>(value: Value<'a>, names: &[&str]) -> Option<Value<'a>> {
    names
        .iter()
        .find_map(|name| value.field(name).filter(|field| !field.is_pointer()))
}

fn field_int(value: Value<'_>, names: &[&str]) -> i64 {
    first_non_pointer(value, names).map_or(0, |field| field.int(""))
}

fn field_float(value: Value<'_>, names: &[&str]) -> f32 {
    first_non_pointer(value, names).map_or(0.0, |field| field.floats::<1>("")[0])
}

fn field_string(value: Value<'_>, names: &[&str]) -> String {
    for name in names {
        if value.field(name).is_some_and(|field| !field.is_pointer()) {
            return value.string(name).to_owned();
        }
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Blend, Block, Compression, Dna, Endian,
        writer::{Geometry, MeshObject, Scene},
    };
    use std::collections::HashSet;

    struct BlockSpec<'a> {
        name: &'a str,
        positions: &'a [[f32; 3]],
        relative: i16,
        value: f32,
        slider_min: f32,
        slider_max: f32,
        position: f32,
        interpolation: i16,
        muted: bool,
        vertex_group: &'a str,
    }

    impl<'a> BlockSpec<'a> {
        fn new(name: &'a str, positions: &'a [[f32; 3]]) -> Self {
            Self {
                name,
                positions,
                relative: 0,
                value: 0.0,
                slider_min: 0.0,
                slider_max: 1.0,
                position: 0.0,
                interpolation: 0,
                muted: false,
                vertex_group: "",
            }
        }
    }

    struct Built {
        raw: Vec<u8>,
        mesh_old: u64,
        key_old: u64,
        block_olds: Vec<u64>,
    }

    fn baseline() -> Vec<u8> {
        Scene {
            meshes: vec![MeshObject {
                name: "ShapeMesh".into(),
                geometry: Geometry {
                    positions: vec![[0.0; 3]; 3],
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..Default::default()
        }
        .encode(Compression::Raw)
        .unwrap()
    }

    fn struct_field(dna: &Dna, sty: &str, path: &str) -> (usize, usize) {
        let mut index = dna.find(sty).expect("struct");
        let mut offset = 0usize;
        let parts: Vec<_> = path.split('.').collect();
        for (i, part) in parts.iter().enumerate() {
            let field = dna.field(index, part).expect("field");
            offset += field.offset;
            if i + 1 == parts.len() {
                return (offset, field.size);
            }
            index = dna.find(dna.type_name(field.ty)).expect("nested struct");
        }
        unreachable!()
    }

    fn put_uint(buf: &mut [u8], at: usize, size: usize, value: u64) {
        let bytes = value.to_le_bytes();
        buf[at..at + size].copy_from_slice(&bytes[..size]);
    }

    fn set_ptr(buf: &mut [u8], dna: &Dna, sty: &str, field: &str, value: u64) {
        let (offset, size) = struct_field(dna, sty, field);
        assert_eq!(size, 8);
        put_uint(buf, offset, size, value);
    }

    fn set_int(buf: &mut [u8], dna: &Dna, sty: &str, field: &str, value: i64) {
        let (offset, size) = struct_field(dna, sty, field);
        assert!((1..=8).contains(&size));
        let bytes = value.to_le_bytes();
        buf[offset..offset + size].copy_from_slice(&bytes[..size]);
    }

    fn set_float(buf: &mut [u8], dna: &Dna, sty: &str, field: &str, value: f32) {
        let (offset, size) = struct_field(dna, sty, field);
        assert_eq!(size, 4);
        buf[offset..offset + size].copy_from_slice(&value.to_le_bytes());
    }

    fn set_str(buf: &mut [u8], dna: &Dna, sty: &str, field: &str, value: &str) {
        let (offset, size) = struct_field(dna, sty, field);
        buf[offset..offset + size].fill(0);
        let bytes = value.as_bytes();
        let len = bytes.len().min(size.saturating_sub(1));
        buf[offset..offset + len].copy_from_slice(&bytes[..len]);
    }

    fn build(relative: bool, time: f32, specs: &[BlockSpec<'_>], refkey: Option<usize>) -> Built {
        let mut raw = baseline();
        let (dna, header, mesh_old, insert_at) = {
            let file = Blend::parse(&raw).unwrap();
            let mesh = file.ids("ME").next().unwrap();
            let end = file.blocks().last().unwrap();
            assert_eq!(end.code, *b"ENDB");
            (
                file.dna().clone(),
                file.header(),
                mesh.old(),
                end.start - file.header().block_size(),
            )
        };
        assert_eq!(header.pointer_size, 8);
        assert_eq!(header.endian, Endian::Little);

        let mut used: HashSet<u64> = {
            let file = Blend::parse(&raw).unwrap();
            file.blocks().iter().map(|block| block.old).collect()
        };
        let mut next_old = 0x4000_0000_0000u64;
        let mut alloc = || loop {
            let old = next_old;
            next_old = next_old.wrapping_add(0x1000);
            if used.insert(old) {
                return old;
            }
        };
        let key_old = alloc();
        let block_olds: Vec<u64> = specs.iter().map(|_| alloc()).collect();
        let data_olds: Vec<u64> = specs
            .iter()
            .map(|spec| {
                if spec.positions.is_empty() {
                    0
                } else {
                    alloc()
                }
            })
            .collect();

        let key_index = dna.find("Key").unwrap();
        let mut key = vec![0u8; dna.structure(key_index).unwrap().size];
        set_str(&mut key, &dna, "Key", "id.name", "KEShapeKeys");
        set_int(&mut key, &dna, "Key", "elemsize", FLOAT3_SIZE);
        set_int(&mut key, &dna, "Key", "totkey", specs.len() as i64);
        set_int(&mut key, &dna, "Key", "type", i64::from(relative));
        set_float(&mut key, &dna, "Key", "ctime", time);
        set_ptr(
            &mut key,
            &dna,
            "Key",
            "refkey",
            refkey.map(|i| block_olds[i]).unwrap_or(0),
        );
        set_ptr(
            &mut key,
            &dna,
            "Key",
            "block.first",
            block_olds.first().copied().unwrap_or(0),
        );
        set_ptr(
            &mut key,
            &dna,
            "Key",
            "block.last",
            block_olds.last().copied().unwrap_or(0),
        );

        let kb_index = dna.find("KeyBlock").unwrap();
        let mut chunk = Vec::new();
        let mut push_block =
            |code: [u8; 4], old: u64, sdna: usize, count: usize, payload: &[u8]| {
                let block = Block {
                    code,
                    old,
                    sdna,
                    count,
                    len: payload.len(),
                    start: 0,
                };
                chunk.extend_from_slice(&block.encode(header).unwrap());
                chunk.extend_from_slice(payload);
            };
        push_block([b'K', b'E', 0, 0], key_old, key_index, 1, &key);
        for (i, spec) in specs.iter().enumerate() {
            let mut kb = vec![0u8; dna.structure(kb_index).unwrap().size];
            set_ptr(
                &mut kb,
                &dna,
                "KeyBlock",
                "next",
                block_olds.get(i + 1).copied().unwrap_or(0),
            );
            set_ptr(
                &mut kb,
                &dna,
                "KeyBlock",
                "prev",
                if i > 0 { block_olds[i - 1] } else { 0 },
            );
            set_float(&mut kb, &dna, "KeyBlock", "pos", spec.position);
            set_float(&mut kb, &dna, "KeyBlock", "curval", spec.value);
            set_int(
                &mut kb,
                &dna,
                "KeyBlock",
                "type",
                i64::from(spec.interpolation),
            );
            set_int(
                &mut kb,
                &dna,
                "KeyBlock",
                "relative",
                i64::from(spec.relative),
            );
            set_int(
                &mut kb,
                &dna,
                "KeyBlock",
                "flag",
                if spec.muted { 1 } else { 0 },
            );
            set_int(
                &mut kb,
                &dna,
                "KeyBlock",
                "totelem",
                spec.positions.len() as i64,
            );
            set_int(&mut kb, &dna, "KeyBlock", "uid", (i + 1) as i64);
            set_ptr(&mut kb, &dna, "KeyBlock", "data", data_olds[i]);
            set_str(&mut kb, &dna, "KeyBlock", "name", spec.name);
            set_str(&mut kb, &dna, "KeyBlock", "vgroup", spec.vertex_group);
            set_float(&mut kb, &dna, "KeyBlock", "slidermin", spec.slider_min);
            set_float(&mut kb, &dna, "KeyBlock", "slidermax", spec.slider_max);
            push_block(*b"DATA", block_olds[i], kb_index, 1, &kb);
            if !spec.positions.is_empty() {
                let mut data = Vec::with_capacity(spec.positions.len() * 12);
                for position in spec.positions {
                    for value in *position {
                        data.extend_from_slice(&value.to_le_bytes());
                    }
                }
                push_block(*b"DATA", data_olds[i], 0, 1, &data);
            }
        }
        raw.splice(insert_at..insert_at, chunk);

        let (key_at, key_size) = {
            let file = Blend::parse(&raw).unwrap();
            let mesh = file.ids("ME").next().unwrap();
            let field = mesh.field("key").unwrap();
            let block = file.block(mesh.old()).unwrap();
            (block.start + field.offset(), field.bytes().len())
        };
        assert_eq!(key_size, 8);
        put_uint(&mut raw, key_at, key_size, key_old);
        Built {
            raw,
            mesh_old,
            key_old,
            block_olds,
        }
    }

    fn field_location(raw: &[u8], old: u64, sty: &str, field: &str) -> (usize, usize) {
        let file = Blend::parse(raw).unwrap();
        let dna = file.dna();
        let index = dna.find(sty).expect("struct");
        let f = dna.field(index, field).expect("field");
        let block = file.block(old).expect("block");
        (block.start + f.offset, f.size)
    }

    fn patch_field(raw: &mut [u8], old: u64, sty: &str, field: &str, bytes: &[u8]) {
        let (at, size) = field_location(raw, old, sty, field);
        assert_eq!(bytes.len(), size, "field {field}");
        raw[at..at + size].copy_from_slice(bytes);
    }

    fn shape_error(raw: &[u8]) -> bool {
        let file = Blend::parse(raw).unwrap();
        let mesh = file.ids("ME").next().unwrap();
        matches!(shape_keys(mesh), Err(Error::Invalid(_)))
    }

    #[test]
    fn missing_key_pointer_is_none() {
        let raw = baseline();
        let file = Blend::parse(&raw).unwrap();
        let mesh = file.ids("ME").next().unwrap();
        assert!(shape_keys(mesh).unwrap().is_none());
    }

    #[test]
    fn reads_relative_shape_keys() {
        let basis = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let smile = [[0.0f32, 0.0, 0.0], [1.0, 0.5, -0.25], [0.0, 1.0, 2.0]];
        let mut first = BlockSpec::new("Basis", &basis);
        first.slider_max = 1.5;
        let mut second = BlockSpec::new("Smile", &smile);
        second.relative = 0;
        second.value = 0.75;
        second.slider_min = -1.0;
        second.slider_max = 2.5;
        second.position = 0.5;
        second.interpolation = 3;
        second.muted = true;
        second.vertex_group = "Mouth";
        let built = build(true, 1.25, &[first, second], Some(0));

        let file = Blend::parse(&built.raw).unwrap();
        let mesh = file.ids("ME").next().unwrap();
        let keys = shape_keys(mesh).unwrap().unwrap();
        assert_eq!(keys.old, built.key_old);
        assert_eq!(keys.name, "ShapeKeys");
        assert!(keys.relative);
        assert_eq!(keys.time, 1.25);
        assert_eq!(keys.basis, 0);
        assert_eq!(keys.blocks.len(), 2);

        assert_eq!(keys.blocks[0].name, "Basis");
        assert_eq!(keys.blocks[0].positions.as_slice(), &basis);
        assert_eq!(keys.blocks[0].slider_max, 1.5);
        assert!(!keys.blocks[0].muted);

        let block = &keys.blocks[1];
        assert_eq!(block.name, "Smile");
        assert_eq!(block.positions.as_slice(), &smile);
        assert_eq!(block.relative, 0);
        assert_eq!(block.value, 0.75);
        assert_eq!(block.slider_min, -1.0);
        assert_eq!(block.slider_max, 2.5);
        assert_eq!(block.position, 0.5);
        assert_eq!(block.interpolation, 3);
        assert!(block.muted);
        assert_eq!(block.vertex_group, "Mouth");
    }

    #[test]
    fn absolute_key_and_second_basis() {
        let empty: [[f32; 3]; 0] = [];
        let only = [[1.0f32, 2.0, 3.0]];
        let mut first = BlockSpec::new("Empty", &empty);
        first.position = 1.0;
        let mut second = BlockSpec::new("Only", &only);
        second.position = 2.0;
        let built = build(false, 0.5, &[first, second], Some(1));

        let file = Blend::parse(&built.raw).unwrap();
        let mesh = file.ids("ME").next().unwrap();
        let keys = shape_keys(mesh).unwrap().unwrap();
        assert!(!keys.relative);
        assert_eq!(keys.time, 0.5);
        assert_eq!(keys.basis, 1);
        assert!(keys.blocks[0].positions.is_empty());
        assert_eq!(keys.blocks[1].positions.as_slice(), &only);
        assert_eq!(keys.blocks[1].position, 2.0);
    }

    #[test]
    fn rejects_malformed_shape_keys() {
        let positions = [[1.0f32, 2.0, 3.0]];
        let spec = BlockSpec::new("Basis", &positions);
        let built = build(true, 0.0, &[spec], Some(0));

        let mut raw = built.raw.clone();
        patch_field(
            &mut raw,
            built.key_old,
            "Key",
            "totkey",
            &0i32.to_le_bytes(),
        );
        assert!(shape_error(&raw));

        let mut raw = built.raw.clone();
        patch_field(
            &mut raw,
            built.key_old,
            "Key",
            "totkey",
            &2i32.to_le_bytes(),
        );
        assert!(shape_error(&raw));

        let mut raw = built.raw.clone();
        patch_field(
            &mut raw,
            built.key_old,
            "Key",
            "totkey",
            &(-1i32).to_le_bytes(),
        );
        assert!(shape_error(&raw));

        let mut raw = built.raw.clone();
        patch_field(
            &mut raw,
            built.block_olds[0],
            "KeyBlock",
            "totelem",
            &2i32.to_le_bytes(),
        );
        assert!(shape_error(&raw));

        let mut raw = built.raw.clone();
        patch_field(
            &mut raw,
            built.block_olds[0],
            "KeyBlock",
            "data",
            &0u64.to_le_bytes(),
        );
        assert!(shape_error(&raw));

        let mut raw = built.raw.clone();
        patch_field(
            &mut raw,
            built.key_old,
            "Key",
            "elemsize",
            &16i32.to_le_bytes(),
        );
        assert!(shape_error(&raw));

        let mut raw = built.raw.clone();
        patch_field(
            &mut raw,
            built.mesh_old,
            "Mesh",
            "key",
            &0xdead_beef_u64.to_le_bytes(),
        );
        assert!(shape_error(&raw));
    }
}
