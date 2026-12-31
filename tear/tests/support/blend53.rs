//! Minimal, lossless Blender 5.3 `.blend` SDNA block patcher for Tear parity tests.
//!
//! Starts from a real `NativeEngine::exact_save()` document (preserving its exact
//! Blender 5.3 `DNA1` table, `GLOB`, `Scene`, `ViewLayer`, and `ENDB`) and lets tests
//! patch fields or append authentic SDNA ID/DATA blocks (such as `GreasePencil`,
//! `ParticleSettings`, `Lattice`, `CacheFile`, `NodeShaderScript`, `FModifier`, etc.)
//! without requiring a Blender runtime or exposing test-only hooks in production crates.
#![allow(dead_code)]

use ba_data_abi::blend::{Blend, Block, Dna, Header};
use ba_core::dom::mesh::MeshGeometry;
use ba_data_abi::scene_graph::Snapshot;

#[derive(Clone)]
pub struct RawBlock {
    pub code: [u8; 4],
    pub old: u64,
    pub sdna: usize,
    pub count: usize,
    pub data: Vec<u8>,
}

pub struct BlendPatch {
    pub header: Header,
    pub dna: Dna,
    dna_block: RawBlock,
    pub blocks: Vec<RawBlock>,
    next_old: u64,
}

impl BlendPatch {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let blend = Blend::parse(bytes).expect("parse base .blend");
        let header = blend.header();
        let mut blocks = Vec::new();
        let mut dna_block = None;
        let mut max_old = 0x1000_0000u64;
        for b in blend.blocks() {
            let payload = blend.payload(b).to_vec();
            let raw = RawBlock {
                code: b.code,
                old: b.old,
                sdna: b.sdna,
                count: b.count,
                data: payload,
            };
            if b.code == *b"DNA1" {
                dna_block = Some(raw);
            } else if b.code == *b"ENDB" {
                continue;
            } else {
                if b.old < 0x7000_0000_0000_0000 {
                    max_old = max_old.max(b.old);
                }
                blocks.push(raw);
            }
        }
        let dna_block = dna_block.expect("DNA1 block in base .blend");
        let dna = Dna::parse(&dna_block.data, header).expect("parse DNA1");
        Self {
            header,
            dna,
            dna_block,
            blocks,
            next_old: (max_old & !0xff) + 0x1000,
        }
    }

    pub fn alloc_old(&mut self) -> u64 {
        let old = self.next_old;
        self.next_old += 0x100;
        old
    }

    pub fn find_old(&self, old: u64) -> usize {
        self.blocks
            .iter()
            .position(|b| b.old == old)
            .unwrap_or_else(|| panic!("block old=0x{old:x} not found"))
    }

    pub fn find_id(&self, code: &[u8; 4], name: &str) -> (usize, u64) {
        let prefix = std::str::from_utf8(&code[..2]).unwrap();
        let wanted = format!("{prefix}{name}");
        for (i, b) in self.blocks.iter().enumerate() {
            if &b.code != code {
                continue;
            }
            let st = self.dna.structure(b.sdna).unwrap();
            let (off, sz) = self.resolve_field(&st.name, "id.name");
            let slice = &b.data[off..off + sz];
            let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
            if &slice[..end] == wanted.as_bytes() {
                return (i, b.old);
            }
        }
        panic!("ID {wanted:?} not found");
    }

    pub fn find_struct(&self, ty: &str) -> Option<(usize, u64)> {
        let sdna = self.dna.find(ty)?;
        self.blocks
            .iter()
            .enumerate()
            .find(|(_, b)| b.sdna == sdna)
            .map(|(i, b)| (i, b.old))
    }

    /// Append a new ID block at the end (before DNA1).
    pub fn add_id(&mut self, code: [u8; 4], ty: &str, name: &str) -> (usize, u64) {
        let old = self.alloc_old();
        let sdna = self
            .dna
            .find(ty)
            .unwrap_or_else(|| panic!("unknown SDNA struct {ty}"));
        let size = self.dna.structure(sdna).unwrap().size;
        let idx = self.blocks.len();
        self.blocks.push(RawBlock {
            code,
            old,
            sdna,
            count: 1,
            data: vec![0u8; size],
        });
        let prefix = std::str::from_utf8(&code[..2]).unwrap();
        self.set_str(old, 0, ty, "id.name", &format!("{prefix}{name}"));
        (idx, old)
    }

    /// Insert a `DATA` struct block immediately after `owner_old` (and its existing DATA blocks)
    /// so owner-scoped DATA lookup in `ba-blend` / `ba-core` associates it with `owner_old`.
    pub fn add_data_struct(&mut self, owner_old: u64, ty: &str, count: usize) -> u64 {
        let old = self.alloc_old();
        let sdna = self
            .dna
            .find(ty)
            .unwrap_or_else(|| panic!("unknown SDNA struct {ty}"));
        let size = self.dna.structure(sdna).unwrap().size;
        let pos = self.data_insert_pos(owner_old);
        self.blocks.insert(
            pos,
            RawBlock {
                code: *b"DATA",
                old,
                sdna,
                count,
                data: vec![0u8; size * count],
            },
        );
        old
    }

    pub fn add_data_raw(&mut self, owner_old: u64, bytes: Vec<u8>) -> u64 {
        let old = self.alloc_old();
        let pos = self.data_insert_pos(owner_old);
        self.blocks.insert(
            pos,
            RawBlock {
                code: *b"DATA",
                old,
                sdna: 0,
                count: 1,
                data: bytes,
            },
        );
        old
    }

    pub fn add_cstr(&mut self, owner_old: u64, s: &str) -> u64 {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        self.add_data_raw(owner_old, bytes)
    }

    fn data_insert_pos(&self, owner_old: u64) -> usize {
        let mut pos = self.find_old(owner_old) + 1;
        while pos < self.blocks.len() && self.blocks[pos].code == *b"DATA" {
            pos += 1;
        }
        pos
    }

    pub fn resolve_field(&self, ty: &str, path: &str) -> (usize, usize) {
        let mut sdna = self
            .dna
            .find(ty)
            .unwrap_or_else(|| panic!("unknown SDNA struct {ty}"));
        let mut offset = 0usize;
        let parts: Vec<&str> = path.split('.').collect();
        for (i, part) in parts.iter().enumerate() {
            let field = self
                .dna
                .field(sdna, part)
                .unwrap_or_else(|| panic!("unknown SDNA field {ty}.{path} (at {part})"));
            offset += field.offset;
            if i + 1 == parts.len() {
                return (offset, field.size);
            }
            let next_ty = self.dna.type_name(field.ty);
            sdna = self
                .dna
                .find(next_ty)
                .unwrap_or_else(|| panic!("non-struct intermediate {next_ty} in {ty}.{path}"));
        }
        unreachable!()
    }

    fn elem_slice_mut(&mut self, old: u64, elem: usize, ty: &str, path: &str) -> &mut [u8] {
        let sdna = self.dna.find(ty).unwrap();
        let stride = self.dna.structure(sdna).unwrap().size;
        let (off, sz) = self.resolve_field(ty, path);
        let idx = self.find_old(old);
        let start = elem * stride + off;
        &mut self.blocks[idx].data[start..start + sz]
    }

    pub fn set_u64(&mut self, old: u64, elem: usize, ty: &str, path: &str, val: u64) {
        let dst = self.elem_slice_mut(old, elem, ty, path);
        let len = dst.len();
        dst.copy_from_slice(&val.to_le_bytes()[..len]);
    }

    pub fn set_i64(&mut self, old: u64, elem: usize, ty: &str, path: &str, val: i64) {
        let dst = self.elem_slice_mut(old, elem, ty, path);
        let len = dst.len();
        dst.copy_from_slice(&val.to_le_bytes()[..len]);
    }

    pub fn set_f32(&mut self, old: u64, elem: usize, ty: &str, path: &str, val: f32) {
        let dst = self.elem_slice_mut(old, elem, ty, path);
        assert_eq!(dst.len(), 4, "{ty}.{path} is not a 4-byte float");
        dst.copy_from_slice(&val.to_le_bytes());
    }

    pub fn set_f32s(&mut self, old: u64, elem: usize, ty: &str, path: &str, vals: &[f32]) {
        let dst = self.elem_slice_mut(old, elem, ty, path);
        assert!(
            vals.len() * 4 <= dst.len(),
            "{ty}.{path}: {} floats exceed {} bytes",
            vals.len(),
            dst.len()
        );
        for (i, &v) in vals.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    pub fn set_i16s(&mut self, old: u64, elem: usize, ty: &str, path: &str, vals: &[i16]) {
        let dst = self.elem_slice_mut(old, elem, ty, path);
        assert!(vals.len() * 2 <= dst.len());
        for (i, &v) in vals.iter().enumerate() {
            dst[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    pub fn set_str(&mut self, old: u64, elem: usize, ty: &str, path: &str, s: &str) {
        let dst = self.elem_slice_mut(old, elem, ty, path);
        assert!(s.len() < dst.len(), "{ty}.{path}: string {s:?} too long");
        dst.fill(0);
        dst[..s.len()].copy_from_slice(s.as_bytes());
    }

    pub fn get_u64(&self, old: u64, elem: usize, ty: &str, path: &str) -> u64 {
        let sdna = self.dna.find(ty).unwrap();
        let stride = self.dna.structure(sdna).unwrap().size;
        let (off, sz) = self.resolve_field(ty, path);
        let idx = self.find_old(old);
        let mut buf = [0u8; 8];
        buf[..sz].copy_from_slice(&self.blocks[idx].data[elem * stride + off..elem * stride + off + sz]);
        u64::from_le_bytes(buf)
    }

    /// Push a `Link`-headed DATA node onto a `ListBase` field (`first`/`last`).
    #[allow(clippy::too_many_arguments)]
    pub fn list_push(
        &mut self,
        parent_old: u64,
        parent_ty: &str,
        list_path: &str,
        item_old: u64,
        item_ty: &str,
        next_path: &str,
        prev_path: &str,
    ) {
        let first_path = format!("{list_path}.first");
        let last_path = format!("{list_path}.last");
        let last = self.get_u64(parent_old, 0, parent_ty, &last_path);
        if last == 0 {
            self.set_u64(parent_old, 0, parent_ty, &first_path, item_old);
        } else {
            self.set_u64(last, 0, item_ty, next_path, item_old);
            self.set_u64(item_old, 0, item_ty, prev_path, last);
        }
        self.set_u64(parent_old, 0, parent_ty, &last_path, item_old);
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut out = self.header.encode().expect("encode header");
        for b in self.blocks.iter().chain(std::iter::once(&self.dna_block)) {
            let blk = Block {
                code: b.code,
                old: b.old,
                sdna: b.sdna,
                count: b.count,
                len: b.data.len(),
                start: 0,
            };
            out.extend(blk.encode(self.header).expect("encode block"));
            out.extend_from_slice(&b.data);
        }
        let end = Block {
            code: *b"ENDB",
            old: 0,
            sdna: 0,
            count: 0,
            len: 0,
            start: 0,
        };
        out.extend(end.encode(self.header).expect("encode ENDB"));
        out
    }
}

pub fn cube_mesh(half: f32) -> MeshGeometry {
    let s = half;
    let positions = vec![
        [-s, -s, -s],
        [s, -s, -s],
        [s, s, -s],
        [-s, s, -s],
        [-s, -s, s],
        [s, -s, s],
        [s, s, s],
        [-s, s, s],
    ];
    let faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    MeshGeometry {
        positions,
        edges: Vec::new(),
        face_offsets: (0..=6).map(|i| i * 4).collect(),
        corner_verts: faces.into_iter().flatten().collect(),
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

pub fn plane_mesh(half: f32) -> MeshGeometry {
    let s = half;
    MeshGeometry {
        positions: vec![[-s, -s, 0.0], [s, -s, 0.0], [s, s, 0.0], [-s, s, 0.0]],
        edges: Vec::new(),
        face_offsets: vec![0, 4],
        corner_verts: vec![0, 1, 2, 3],
        uvs: Vec::new(),
        material_indices: Vec::new(),
        sharp_face: Vec::new(),
        sharp_edge: Vec::new(),
    }
}

pub fn snapshot_assets_with_prefix<'a>(snap: &'a Snapshot, prefix: &[u8]) -> Vec<&'a [u8]> {
    let root = snap.root_record();
    let dir = snap.directory_hashes(root.assets).expect("assets dir");
    dir.keys()
        .filter_map(|&id| snap.asset(id))
        .filter(|b| b.starts_with(prefix))
        .collect()
}

pub fn signed_volume(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> f64 {
    let mut six = 0.0_f64;
    for &[a, b, c] in triangles {
        let pa = glam::DVec3::from(positions[a as usize].map(f64::from));
        let pb = glam::DVec3::from(positions[b as usize].map(f64::from));
        let pc = glam::DVec3::from(positions[c as usize].map(f64::from));
        six += pa.dot(pb.cross(pc));
    }
    six / 6.0
}
