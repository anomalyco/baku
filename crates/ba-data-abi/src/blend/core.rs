//! Thin binary RPC client over the pure-Blood `ba_blend` implementation:
//! document handles, SDNA schema cache, values, block views, buffers,
//! triangulation and noise all execute in `blood/ba-blend` via `hook`.

use crate::blend::scene::InstanceMode;
use crate::hook;
use crate::wire::{R, W};
use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

pub type Result<T> = std::result::Result<T, Error>;

/// Blend decoding and editing errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid blend: {0}")]
    Invalid(String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

pub(crate) fn decode_err(rc: i32, out: &[u8]) -> Error {
    let (tag, msg) = hook::split_err(rc, out);
    if tag == 1 {
        Error::Io(io::Error::other(msg))
    } else {
        Error::Invalid(msg)
    }
}

// Opcode values matching blood/ba-data/blend_core_ops.blood.
const OP_BLEND_PARSE: u32 = 0x0100;
const OP_BLEND_DROP: u32 = 0x0101;
const OP_BLEND_CLONE: u32 = 0x0102;
const OP_BLEND_SET_META: u32 = 0x0103;
const OP_BLEND_BLOCKS: u32 = 0x0105;
const OP_BLEND_HAS_OVERLAY: u32 = 0x0107;
#[allow(dead_code)]
const OP_BLEND_RAW_START_OF_REAL: u32 = 0x0109;
#[allow(dead_code)]
const OP_BLEND_REAL_START: u32 = 0x010A;
const OP_BLEND_RESOLVE: u32 = 0x010B;
#[allow(dead_code)]
const OP_BLEND_LOCAL_DATA_REAL: u32 = 0x010C;
const OP_BLEND_BLOCK_META: u32 = 0x010D;
const OP_BLEND_ID_BLOCK_META: u32 = 0x010E;
const OP_BLEND_LOCAL_BLOCK_META: u32 = 0x010F;
const OP_BLEND_LOCAL_BLOCK_META_FROM: u32 = 0x0110;
const OP_BLEND_ID_OLDS: u32 = 0x0111;
const OP_BLEND_OWNED_DATA_OLDS: u32 = 0x0112;
const OP_BLEND_WRITE_TO: u32 = 0x0113;
const OP_BLEND_TO_RAW_BYTES: u32 = 0x0114;
const OP_BLEND_TO_BYTES: u32 = 0x0115;
const OP_BLEND_BYTES_EQ: u32 = 0x0116;
const OP_BLEND_PAYLOAD_PTR: u32 = 0x0117;
const OP_BLEND_APPLY_DELTA_IN_PLACE: u32 = 0x0119;
const OP_BLEND_APPLY_OVERRIDES_IN_PLACE: u32 = 0x011A;
const OP_BLEND_FLATTEN_TO_EXT: u32 = 0x011B;
const OP_BLEND_ADOPT_BYTES: u32 = 0x011C;
const OP_BLEND_FROM_EDIT_BYTES: u32 = 0x011D;
const OP_BLEND_DNA_PARSE: u32 = 0x011F;
const OP_BLEND_DNA_ENCODE: u32 = 0x0120;
const OP_BLEND_DNA_GET: u32 = 0x0121;
const OP_BLEND_DNA_DROP: u32 = 0x0137;
const OP_BLEND_HEADER_PARSE: u32 = 0x0122;
const OP_BLEND_HEADER_ENCODE: u32 = 0x0123;
#[allow(dead_code)]
const OP_BLEND_HEADER_VALIDATE: u32 = 0x0124;
const OP_BLEND_BLOCK_PARSE: u32 = 0x0125;
const OP_BLEND_BLOCK_ENCODE: u32 = 0x0126;
const OP_BLEND_BLOCK_VALIDATE: u32 = 0x0127;
const OP_BLEND_HAS_ID_NAME: u32 = 0x0128;
const OP_BLEND_UNIQUE_NAME: u32 = 0x0129;
const OP_BLEND_RESET_INDEXES: u32 = 0x012A;
const OP_BLEND_NOTE_ID_ADDED: u32 = 0x012B;
const OP_BLEND_NOTE_ID_REMOVED: u32 = 0x012C;
const OP_BLEND_NOTE_ID_RENAMED: u32 = 0x012D;
const OP_BLEND_MESH_BUFFERS: u32 = 0x012E;
const OP_BLEND_NOISE_TABLES: u32 = 0x012F;
const OP_BLEND_NOISE_SIGNED: u32 = 0x0130;
const OP_BLEND_NOISE_UNSIGNED: u32 = 0x0131;
const OP_BLEND_NOISE_TURBULENCE: u32 = 0x0132;
const OP_BLEND_NOISE_NEAREST: u32 = 0x0133;
const OP_BLEND_NOISE_BLI: u32 = 0x0134;
const OP_BLEND_TRI_TRIANGLES: u32 = 0x0135;
const OP_BLEND_TRI_CONVEX_EARS: u32 = 0x0136;

fn to_usize(value: u64) -> std::result::Result<usize, String> {
    usize::try_from(value).map_err(|_| "ba_data length exceeds usize".to_owned())
}

// ---------------------------------------------------------------------------
// Wire codec helpers shared by sibling blend modules.
// ---------------------------------------------------------------------------

pub(crate) fn write_header(w: &mut W, h: Header) {
    w.u8(match h.endian {
        Endian::Little => 0,
        Endian::Big => 1,
    });
    w.u64(h.pointer_size as u64);
    w.u16(h.version);
    w.bool(h.large);
}

pub(crate) fn read_header(r: &mut R<'_>) -> std::result::Result<Header, String> {
    let endian = match r.u8()? {
        0 => Endian::Little,
        1 => Endian::Big,
        _ => return Err("invalid blend endian".to_owned()),
    };
    let pointer_size = to_usize(r.u64()?)?;
    let version = r.u16()?;
    let large = r.bool()?;
    Ok(Header {
        endian,
        pointer_size,
        version,
        large,
    })
}

pub(crate) fn write_block(w: &mut W, b: &Block) {
    w.b4(b.code);
    w.u64(b.old);
    w.u64(b.sdna as u64);
    w.u64(b.count as u64);
    w.u64(b.len as u64);
    w.u64(b.start as u64);
}

pub(crate) fn read_block(r: &mut R<'_>) -> std::result::Result<Block, String> {
    Ok(Block {
        code: r.b4()?,
        old: r.u64()?,
        sdna: to_usize(r.u64()?)?,
        count: to_usize(r.u64()?)?,
        len: to_usize(r.u64()?)?,
        start: to_usize(r.u64()?)?,
    })
}

pub(crate) const fn mode_to_u8(mode: InstanceMode) -> u8 {
    match mode {
        InstanceMode::Render => 0,
        InstanceMode::Viewport => 1,
    }
}

pub(crate) fn mode_from_u8(v: u8) -> std::result::Result<InstanceMode, String> {
    match v {
        0 => Ok(InstanceMode::Render),
        1 => Ok(InstanceMode::Viewport),
        _ => Err(format!("invalid evaluation mode {v}")),
    }
}

fn read_block_meta(r: &mut R<'_>) -> std::result::Result<BlockMeta, String> {
    Ok(BlockMeta {
        code: r.b4()?,
        old: r.u64()?,
        sdna: to_usize(r.u64()?)?,
        count: to_usize(r.u64()?)?,
        len: to_usize(r.u64()?)?,
    })
}

struct DocMeta {
    handle: u64,
    header: Header,
    is_ext: bool,
    base_ptr: u64,
    base_len: usize,
    overlay_id: u64,
    is_structural: bool,
    serialized_len: usize,
    dna_id: u64,
    evaluation: InstanceMode,
    root_bound: Option<String>,
}

fn read_doc_meta(r: &mut R<'_>) -> std::result::Result<DocMeta, String> {
    let handle = r.u64()?;
    let header = read_header(r)?;
    let is_ext = r.bool()?;
    let base_ptr = r.u64()?;
    let base_len = to_usize(r.u64()?)?;
    let _backing_id = r.u64()?;
    let overlay_id = r.u64()?;
    let is_structural = r.bool()?;
    let serialized_len = to_usize(r.u64()?)?;
    let dna_id = r.u64()?;
    let evaluation = mode_from_u8(r.u8()?)?;
    let root_bound = r.opt_str()?;
    Ok(DocMeta {
        handle,
        header,
        is_ext,
        base_ptr,
        base_len,
        overlay_id,
        is_structural,
        serialized_len,
        dna_id,
        evaluation,
        root_bound,
    })
}

fn write_delta(w: &mut W, d: &BlockDelta) {
    w.u64(d.added.len() as u64);
    for spec in &d.added {
        w.opt_u64(spec.owner);
        w.b4(spec.code);
        w.u64(spec.old);
        w.u64(spec.sdna as u64);
        w.u64(spec.count as u64);
        w.bytes(&spec.payload);
    }
    w.u64s(&d.deleted_ids);
    w.u64(d.deleted_data.len() as u64);
    for &(a, b) in &d.deleted_data {
        w.u64(a);
        w.u64(b);
    }
    w.u64(d.changed_ids.len() as u64);
    for (old, payload) in &d.changed_ids {
        w.u64(*old);
        w.bytes(payload);
    }
    w.u64(d.changed_data.len() as u64);
    for (owner, old, payload) in &d.changed_data {
        w.u64(*owner);
        w.u64(*old);
        w.bytes(payload);
    }
}

fn write_overrides(w: &mut W, patches: &[(usize, Vec<u8>)]) {
    w.u64(patches.len() as u64);
    for (start, data) in patches {
        w.u64(*start as u64);
        w.bytes(data);
    }
}

// ---------------------------------------------------------------------------
// DNA schema cache and module.
// ---------------------------------------------------------------------------

type DnaCache = OnceLock<Mutex<HashMap<u64, Weak<Dna>>>>;
static DNA_CACHE: DnaCache = OnceLock::new();

#[derive(Debug)]
pub(crate) struct DnaLease(u64);

impl Drop for DnaLease {
    fn drop(&mut self) {
        if self.0 != 0 && hook::is_installed() {
            let mut w = W::new();
            w.u64(self.0);
            let _ = hook::call(OP_BLEND_DNA_DROP, &w.buf, &[], &[]);
        }
        if let Some(cache) = DNA_CACHE.get()
            && let Ok(mut guard) = cache.try_lock()
        {
            guard.retain(|_, weak| weak.strong_count() > 0);
        }
    }
}

pub(crate) fn dna_by_id(id: u64) -> std::result::Result<Arc<Dna>, String> {
    let cache = DNA_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(dna) = guard.get(&id).and_then(Weak::upgrade) {
            return Ok(dna);
        }
    }
    let mut w = W::new();
    w.u64(id);
    let (rc, out) = hook::call(OP_BLEND_DNA_GET, &w.buf, &[], &[]);
    if rc != 0 {
        return Err(String::from_utf8_lossy(&out).into_owned());
    }
    let lease = Arc::new(DnaLease(id));
    let mut r = R::new(&out);
    let dna = Dna::from_wire(&mut r, id, lease)?;
    let arc = Arc::new(dna);
    {
        let mut guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|_, weak| weak.strong_count() > 0);
        guard.insert(id, Arc::downgrade(&arc));
    }
    Ok(arc)
}

pub mod dna {
    use super::*;

    /// Parsed SDNA schema.
    #[derive(Debug, Clone)]
    pub struct Dna {
        pub(crate) dna_id: u64,
        #[allow(dead_code)]
        _lease: Arc<DnaLease>,
        names: Vec<String>,
        types: Vec<String>,
        type_sizes: Vec<usize>,
        structures: Vec<Structure>,
        by_name: HashMap<String, usize>,
    }

    /// One structure layout in the schema.
    #[derive(Debug, Clone)]
    pub struct Structure {
        pub name: String,
        pub size: usize,
        pub ty: usize,
        pub fields: Vec<Field>,
    }

    /// One member of a [`Structure`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Field {
        pub name: usize,
        pub offset: usize,
        pub size: usize,
        pub count: usize,
        pub pointer: bool,
        pub ty: usize,
    }

    fn bare_name(full: &str) -> &str {
        let bytes = full.as_bytes();
        let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let Some(start) = bytes.iter().position(|&b| is_id(b)) else {
            return "";
        };
        let rest = &full[start..];
        let end = rest.bytes().position(|b| !is_id(b)).unwrap_or(rest.len());
        &rest[..end]
    }

    impl Dna {
        pub(crate) fn from_wire(
            r: &mut R<'_>,
            dna_id: u64,
            lease: Arc<DnaLease>,
        ) -> std::result::Result<Self, String> {
            let names = r.strs()?;
            let types = r.strs()?;
            let sizes64 = r.u64s()?;
            let mut type_sizes = Vec::with_capacity(sizes64.len());
            for size in sizes64 {
                type_sizes.push(to_usize(size)?);
            }
            let struct_count = to_usize(r.u64()?)?;
            let mut structures = Vec::with_capacity(struct_count.min(r.rem()));
            for _ in 0..struct_count {
                let name = r.str()?;
                let size = to_usize(r.u64()?)?;
                let ty = to_usize(r.u64()?)?;
                let field_count = to_usize(r.u64()?)?;
                let mut fields = Vec::with_capacity(field_count.min(r.rem() / 33 + 1));
                for _ in 0..field_count {
                    fields.push(Field {
                        name: to_usize(r.u64()?)?,
                        offset: to_usize(r.u64()?)?,
                        size: to_usize(r.u64()?)?,
                        count: to_usize(r.u64()?)?,
                        pointer: r.bool()?,
                        ty: to_usize(r.u64()?)?,
                    });
                }
                structures.push(Structure {
                    name,
                    size,
                    ty,
                    fields,
                });
            }
            let mut by_name = HashMap::with_capacity(structures.len());
            for (index, structure) in structures.iter().enumerate() {
                by_name.entry(structure.name.clone()).or_insert(index);
            }
            Ok(Self {
                dna_id,
                _lease: lease,
                names,
                types,
                type_sizes,
                structures,
                by_name,
            })
        }

        /// Parse a Blender 5.0+ DNA1 payload (starting with `SDNA`).
        pub fn parse(bytes: &[u8], header: Header) -> Result<Self> {
            let mut w = W::new();
            write_header(&mut w, header);
            let (rc, out) = hook::call(OP_BLEND_DNA_PARSE, &w.buf, bytes, &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            let mut r = R::new(&out);
            let id = r.u64().map_err(Error::Invalid)?;
            let _lease = DnaLease(id);
            let arc = dna_by_id(id).map_err(Error::Invalid)?;
            Ok((*arc).clone())
        }

        /// Encode the schema back to a canonical little-endian DNA1 payload.
        pub fn encode(&self) -> Result<Vec<u8>> {
            let mut w = W::new();
            w.u64(self.dna_id);
            let (rc, out) = hook::call(OP_BLEND_DNA_ENCODE, &w.buf, &[], &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            Ok(out)
        }

        /// Structure at SDNA index `sdna`.
        #[must_use]
        pub fn structure(&self, sdna: usize) -> Option<&Structure> {
            self.structures.get(sdna)
        }

        /// SDNA index of the structure with the exact type name `name`.
        #[must_use]
        pub fn find(&self, name: &str) -> Option<usize> {
            self.by_name.get(name).copied()
        }

        /// Field of structure `sdna` named `name`.
        #[must_use]
        pub fn field(&self, sdna: usize, name: &str) -> Option<&Field> {
            if name.is_empty() {
                return None;
            }
            let structure = self.structure(sdna)?;
            structure.fields.iter().find(|field| {
                let full = self.member_name(field.name);
                full == name || bare_name(full) == name
            })
        }

        /// Name of type index `ty`, or the empty string when out of range.
        #[must_use]
        pub fn type_name(&self, ty: usize) -> &str {
            self.types.get(ty).map_or("", String::as_str)
        }

        /// Declared TLEN size of type index `ty`, or 0 when out of range.
        #[must_use]
        pub fn type_size(&self, ty: usize) -> usize {
            self.type_sizes.get(ty).copied().unwrap_or(0)
        }

        /// Full interned member spelling for a member-name index.
        #[must_use]
        pub fn member_name(&self, index: usize) -> &str {
            self.names.get(index).map_or("", String::as_str)
        }

        /// Full interned member spelling of `field`.
        #[must_use]
        pub fn field_name(&self, field: &Field) -> &str {
            self.member_name(field.name)
        }

        /// All structures in SDNA order.
        #[must_use]
        pub fn structures(&self) -> &[Structure] {
            &self.structures
        }

        /// Pointer width (always 8 for Blender 5.0+).
        #[must_use]
        pub fn pointer_size(&self) -> usize {
            8
        }

        /// Byte order (always little-endian for Blender 5.0+).
        #[must_use]
        pub fn endian(&self) -> Endian {
            Endian::Little
        }
    }

    impl Field {
        /// Full interned member spelling of this field.
        #[must_use]
        pub fn name<'a>(&self, dna: &'a Dna) -> &'a str {
            dna.field_name(self)
        }
    }
}

pub use dna::Dna;

// ---------------------------------------------------------------------------
// Header module.
// ---------------------------------------------------------------------------

pub mod header {
    use super::*;

    /// User-facing error returned for pre-Blender 5.0 `.blend` files.
    pub const LEGACY_BLEND_UNSUPPORTED: &str =
        "Blender < 5.0 .blend files are unsupported; please re-save in Blender 5.0+";

    /// Byte order of multi-byte values in a blend file.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Endian {
        Little,
        Big,
    }

    impl Endian {
        #[must_use]
        pub fn u16(self, bytes: [u8; 2]) -> u16 {
            match self {
                Self::Little => u16::from_le_bytes(bytes),
                Self::Big => u16::from_be_bytes(bytes),
            }
        }
        #[must_use]
        pub fn u32(self, bytes: [u8; 4]) -> u32 {
            match self {
                Self::Little => u32::from_le_bytes(bytes),
                Self::Big => u32::from_be_bytes(bytes),
            }
        }
        #[must_use]
        pub fn u64(self, bytes: [u8; 8]) -> u64 {
            match self {
                Self::Little => u64::from_le_bytes(bytes),
                Self::Big => u64::from_be_bytes(bytes),
            }
        }
        #[must_use]
        pub fn f32(self, bytes: [u8; 4]) -> f32 {
            f32::from_bits(self.u32(bytes))
        }
    }

    /// Parsed Blender 5.0+ `.blend` file header.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Header {
        pub endian: Endian,
        pub pointer_size: usize,
        pub version: u16,
        pub large: bool,
    }

    impl Header {
        /// Parse the Blender 5.0+ v1 header at the start of `bytes`.
        pub fn parse(bytes: &[u8]) -> Result<Self> {
            let (rc, out) = hook::call(OP_BLEND_HEADER_PARSE, bytes, &[], &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            let mut r = R::new(&out);
            read_header(&mut r).map_err(Error::Invalid)
        }

        /// Encode this header in canonical 17-byte v1 form.
        pub fn encode(self) -> Result<Vec<u8>> {
            let mut w = W::new();
            write_header(&mut w, self);
            let (rc, out) = hook::call(OP_BLEND_HEADER_ENCODE, &w.buf, &[], &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            Ok(out)
        }

        #[allow(dead_code)]
        pub(crate) fn validate(self) -> Result<()> {
            let mut w = W::new();
            write_header(&mut w, self);
            let (rc, out) = hook::call(OP_BLEND_HEADER_VALIDATE, &w.buf, &[], &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            Ok(())
        }

        /// Length of this encoded file header in bytes (always 17 for v1).
        #[must_use]
        pub fn len_bytes(self) -> usize {
            17
        }

        /// Size in bytes of one `LargeBHead8` following this header (always 32).
        #[must_use]
        pub fn block_size(self) -> usize {
            32
        }
    }
}

pub use header::{Endian, Header};

// ---------------------------------------------------------------------------
// Block module.
// ---------------------------------------------------------------------------

pub mod block {
    use super::*;

    /// One 32-byte `LargeBHead8` block header and the location of its payload.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Block {
        pub code: [u8; 4],
        pub old: u64,
        pub sdna: usize,
        pub count: usize,
        pub len: usize,
        pub start: usize,
    }

    impl Block {
        /// Parse the 32-byte block header at `offset` in `bytes`.
        pub fn parse(bytes: &[u8], offset: usize, header: Header) -> Result<Self> {
            let mut w = W::new();
            w.u64(offset as u64);
            write_header(&mut w, header);
            let (rc, out) = hook::call(OP_BLEND_BLOCK_PARSE, &w.buf, bytes, &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            let mut r = R::new(&out);
            read_block(&mut r).map_err(Error::Invalid)
        }

        /// Validate that this block's header fields fit in `LargeBHead8`.
        pub fn validate_header(&self, header: Header) -> Result<()> {
            let mut w = W::new();
            write_block(&mut w, self);
            write_header(&mut w, header);
            let (rc, out) = hook::call(OP_BLEND_BLOCK_VALIDATE, &w.buf, &[], &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            Ok(())
        }

        /// Append this block's 32-byte header bytes into `out`.
        pub fn encode_into(&self, header: Header, out: &mut Vec<u8>) -> Result<()> {
            let bytes = self.encode(header)?;
            out.extend_from_slice(&bytes);
            Ok(())
        }

        /// Encode just this block's 32-byte header bytes.
        pub fn encode(&self, header: Header) -> Result<Vec<u8>> {
            let mut w = W::new();
            write_block(&mut w, self);
            write_header(&mut w, header);
            let (rc, out) = hook::call(OP_BLEND_BLOCK_ENCODE, &w.buf, &[], &[]);
            if rc != 0 {
                return Err(decode_err(rc, &out));
            }
            Ok(out)
        }
    }
}

pub use block::Block;

// ---------------------------------------------------------------------------
// Root codec and value types.
// ---------------------------------------------------------------------------

/// Compression mode for `Blend::to_bytes` / `Blend::write`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Raw,
    Zstd,
}

/// Block header metadata without its serialized file offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMeta {
    pub code: [u8; 4],
    pub old: u64,
    pub sdna: usize,
    pub count: usize,
    pub len: usize,
}

impl From<&Block> for BlockMeta {
    fn from(b: &Block) -> Self {
        Self {
            code: b.code,
            old: b.old,
            sdna: b.sdna,
            count: b.count,
            len: b.len,
        }
    }
}

impl BlockMeta {
    #[must_use]
    pub fn from_block(b: &Block) -> Self {
        Self::from(b)
    }
}

/// One newly added block in a [`BlockDelta`].
#[derive(Debug, Clone, Default)]
pub struct AddedBlockSpec {
    pub owner: Option<u64>,
    pub code: [u8; 4],
    pub old: u64,
    pub sdna: usize,
    pub count: usize,
    pub payload: Vec<u8>,
}

/// Incremental structural and payload edit applied to a [`Blend`].
#[derive(Debug, Clone, Default)]
pub struct BlockDelta {
    pub added: Vec<AddedBlockSpec>,
    pub deleted_ids: Vec<u64>,
    pub deleted_data: Vec<(u64, u64)>,
    pub changed_ids: Vec<(u64, Vec<u8>)>,
    pub changed_data: Vec<(u64, u64, Vec<u8>)>,
}

impl BlockDelta {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty()
            && self.deleted_ids.is_empty()
            && self.deleted_data.is_empty()
            && self.changed_ids.is_empty()
            && self.changed_data.is_empty()
    }

    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }
}

/// Checked, borrowed SDNA field views (64-bit little-endian Blender 5.0+).
#[derive(Clone, Copy)]
pub struct Value<'a> {
    file: &'a Blend<'a>,
    old: u64,
    start: usize,
    offset: usize,
    data: &'a [u8],
    ty: &'a str,
    count: usize,
    pointer: bool,
}

impl<'a> Value<'a> {
    #[allow(dead_code)]
    pub(crate) fn new(file: &'a Blend<'a>, b: &Block, i: usize) -> Option<Self> {
        let raw_start = file.raw_start_of_real(b.start)?;
        Self::new_with_raw_start(file, b, raw_start, i)
    }

    #[allow(dead_code)]
    pub(crate) fn from_raw(file: &'a Blend<'a>, b: &Block, i: usize) -> Option<Self> {
        Self::new_with_raw_start(file, b, b.start, i)
    }

    #[allow(dead_code)]
    fn new_with_raw_start(file: &'a Blend<'a>, b: &Block, raw_start: usize, i: usize) -> Option<Self> {
        let payload = file.payload_raw_start(raw_start, b.len);
        Self::from_payload(file, b, raw_start, i, payload)
    }

    pub(crate) fn from_payload(
        file: &'a Blend<'a>,
        b: &Block,
        raw_start: usize,
        i: usize,
        payload: &'a [u8],
    ) -> Option<Self> {
        if b.sdna == 0 {
            return None;
        }
        let st = file.dna().structure(b.sdna)?;
        let offset = i.checked_mul(st.size)?;
        let data = payload.get(offset..)?.get(..st.size)?;
        Some(Self {
            file,
            old: b.old,
            start: raw_start,
            offset,
            data,
            ty: &st.name,
            count: 1,
            pointer: false,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn write_ref(&self, w: &mut W) {
        w.u64(self.start as u64);
        w.u64(self.old);
        w.u64(self.offset as u64);
        w.u64(self.data.len() as u64);
        w.str(self.ty);
        w.u64(self.count as u64);
        w.bool(self.pointer);
    }

    #[allow(dead_code)]
    pub(crate) fn raw_start(self) -> usize {
        self.start
    }

    #[must_use]
    pub fn block_start(self) -> usize {
        self.file.real_start(self.start)
    }

    #[must_use]
    pub fn file(self) -> &'a Blend<'a> {
        self.file
    }

    #[allow(dead_code)]
    pub(crate) fn is_pointer(self) -> bool {
        self.pointer
    }

    #[must_use]
    pub fn old(self) -> u64 {
        self.old
    }

    #[must_use]
    pub fn offset(self) -> usize {
        self.offset
    }

    #[must_use]
    pub fn ty(self) -> &'a str {
        self.ty
    }

    #[must_use]
    pub fn bytes(self) -> &'a [u8] {
        self.data
    }

    #[must_use]
    pub fn header(self) -> Header {
        self.file.header()
    }

    #[must_use]
    pub fn field(mut self, name: &str) -> Option<Self> {
        if name.is_empty() {
            return Some(self);
        }
        let dna = self.file.dna();
        for segment in name.split('.') {
            if self.pointer {
                return None;
            }
            let sdna = dna.find(self.ty)?;
            let f = dna.field(sdna, segment)?;
            self.data = self.data.get(f.offset..)?.get(..f.size)?;
            self.offset = self.offset.checked_add(f.offset)?;
            self.count = f.count;
            self.ty = dna.type_name(f.ty);
            self.pointer = f.pointer;
        }
        Some(self)
    }

    #[must_use]
    pub fn at(self, index: usize) -> Option<Self> {
        if index >= self.count {
            return None;
        }
        let size = self.data.len() / self.count;
        let start = size.checked_mul(index)?;
        let end = start.checked_add(size)?;
        Some(Self {
            offset: self.offset.checked_add(start)?,
            data: self.data.get(start..end)?,
            count: 1,
            ..self
        })
    }

    fn address(bytes: &[u8]) -> Option<u64> {
        let arr: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
        Some(u64::from_le_bytes(arr))
    }

    #[must_use]
    pub fn ptr(self, name: &str) -> u64 {
        self.field(name)
            .filter(|v| v.pointer)
            .and_then(|v| Self::address(v.data))
            .unwrap_or_default()
    }

    #[must_use]
    pub fn int(self, name: &str) -> i64 {
        let Some(v) = self.field(name).filter(|v| !v.pointer).and_then(|v| v.at(0)) else {
            return 0;
        };
        let unsigned = v.ty.starts_with('u') || matches!(v.ty, "bool" | "char");
        match v.data.len() {
            1 if unsigned => i64::from(v.data[0]),
            1 => i64::from(v.data[0] as i8),
            2 => {
                let Ok(arr): std::result::Result<[u8; 2], _> = v.data.try_into() else {
                    return 0;
                };
                let x = u16::from_le_bytes(arr);
                if unsigned { i64::from(x) } else { i64::from(x as i16) }
            }
            4 => {
                let Ok(arr): std::result::Result<[u8; 4], _> = v.data.try_into() else {
                    return 0;
                };
                let x = u32::from_le_bytes(arr);
                if unsigned { i64::from(x) } else { i64::from(x as i32) }
            }
            8 => {
                let Ok(arr): std::result::Result<[u8; 8], _> = v.data.try_into() else {
                    return 0;
                };
                u64::from_le_bytes(arr) as i64
            }
            _ => 0,
        }
    }

    #[must_use]
    pub fn float(self, name: &str) -> f32 {
        self.floats::<1>(name)[0]
    }

    #[must_use]
    pub fn floats<const N: usize>(self, name: &str) -> [f32; N] {
        let mut out = [0.0f32; N];
        if let Some(v) = self.field(name).filter(|v| !v.pointer) {
            for (slot, chunk) in out.iter_mut().zip(v.data.as_chunks::<4>().0.iter()) {
                *slot = f32::from_le_bytes(*chunk);
            }
        }
        out
    }

    /// Read a C string within its owning field or pointed-to block.
    #[must_use]
    pub fn string(self, name: &str) -> &'a str {
        let Some(v) = self.field(name) else {
            return "";
        };
        let data: &'a [u8] = if v.pointer {
            v.data("").unwrap_or_default()
        } else {
            v.data
        };
        let len = data.iter().position(|&x| x == 0).unwrap_or(data.len());
        std::str::from_utf8(&data[..len]).unwrap_or_default()
    }

    #[must_use]
    pub fn id_name(self) -> &'a str {
        self.string(if self.ty == "ID" { "name" } else { "id.name" })
            .get(2..)
            .unwrap_or_default()
    }

    /// Resolve a DATA block in this ID's namespace to its serialized-file block.
    #[must_use]
    pub fn block(self, old: u64) -> Option<&'a Block> {
        let (_, raw_start, _) = self.file.resolve_raw_parts(1, self.start as u64, old)?;
        let real = self.file.real_start(raw_start);
        self.file.block_by_start(real)
    }

    #[must_use]
    pub fn local_block_meta(self, old: u64) -> Option<BlockMeta> {
        self.file.local_block_meta_from(self.start as u64, old)
    }

    #[must_use]
    pub fn has_local_block(self, old: u64) -> bool {
        self.local_block_meta(old).is_some()
    }

    #[must_use]
    pub fn local_get(self, old: u64) -> Option<Self> {
        self.file.value_at(1, self.start as u64, old)
    }

    #[must_use]
    pub fn get(self, old: u64) -> Option<Self> {
        self.file.value_at(0, self.start as u64, old)
    }

    #[must_use]
    pub fn follow(self, name: &str) -> Option<Self> {
        let field = self.field(name)?;
        let old = field.ptr("");
        if let Some(target) = self.file.value_at(3, 0, old)
            && (target.ty() == field.ty || field.ty == "ID" || target.ty() == "ID")
        {
            return Some(target);
        }
        self.get(old)
    }

    #[must_use]
    pub fn data(self, name: &str) -> Option<&'a [u8]> {
        let old = self.ptr(name);
        let (_, _, payload) = self.file.resolve_raw_parts(1, self.start as u64, old)?;
        Some(payload)
    }

    pub fn array(self, name: &str) -> impl Iterator<Item = Self> {
        let mut out = Vec::new();
        let old = self.ptr(name);
        if let Some((b, raw_start, payload)) = self.file.resolve_raw_parts(1, self.start as u64, old)
            && b.sdna != 0
        {
            for i in 0..b.count {
                if let Some(v) = Self::from_payload(self.file, &b, raw_start, i, payload) {
                    out.push(v);
                }
            }
        }
        out.into_iter()
    }

    pub fn pointers(self, name: &str) -> impl Iterator<Item = u64> {
        let mut out = Vec::new();
        if let Some(data) = self.data(name) {
            for chunk in data.as_chunks::<8>().0 {
                out.push(u64::from_le_bytes(*chunk));
            }
        }
        out.into_iter()
    }

    pub fn list(self, name: &str) -> impl Iterator<Item = Self> {
        let mut out = Vec::new();
        let mut next = self.field(name).and_then(|v| v.follow("first"));
        let mut seen = HashSet::new();
        while let Some(item) = next {
            if !seen.insert(item.old) {
                break;
            }
            let next_old = Self::address(item.data);
            next = next_old.and_then(|old| item.get(old));
            out.push(item);
        }
        out.into_iter()
    }
}

// ---------------------------------------------------------------------------
// Blend document handle.
// ---------------------------------------------------------------------------

enum BlendBacking<'a> {
    Borrowed(&'a [u8]),
    Shared(Arc<Vec<u8>>),
    External(Arc<dyn AsRef<[u8]> + Send + Sync>),
    BloodOwned { ptr: *const u8, len: usize },
}

unsafe impl Send for BlendBacking<'_> {}
unsafe impl Sync for BlendBacking<'_> {}

impl<'a> BlendBacking<'a> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(b) => b,
            Self::Shared(v) => v.as_slice(),
            Self::External(e) => e.as_ref().as_ref(),
            Self::BloodOwned { ptr, len } => {
                if *len == 0 || ptr.is_null() {
                    &[]
                } else {
                    // SAFETY: pinned immutable Blood or backing allocation alive for the handle.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
        }
    }
}

/// Borrowed or owned Blender 5.0+ `.blend` document over the pure-Blood core.
struct BlendHandle(u64);

impl Drop for BlendHandle {
    fn drop(&mut self) {
        if self.0 != 0 && hook::is_installed() {
            let mut w = W::new();
            w.u64(self.0);
            let _ = hook::call(OP_BLEND_DROP, &w.buf, &[], &[]);
        }
    }
}

#[derive(Default)]
struct BlocksCache {
    blocks: Vec<Block>,
    payload_ptrs: Vec<usize>,
    raw_starts: Vec<usize>,
    by_real_start: HashMap<usize, usize>,
    by_raw_start: HashMap<usize, usize>,
    by_id: HashMap<u64, usize>,
    by_unique_data: HashMap<u64, usize>,
}

pub struct Blend<'a> {
    header: Header,
    backing: BlendBacking<'a>,
    handle: BlendHandle,
    dna: Arc<Dna>,
    evaluation: InstanceMode,
    root_bound: Option<PathBuf>,
    blocks_cache: OnceLock<BlocksCache>,
    materialized_bytes: OnceLock<Vec<u8>>,
    overlay_id: u64,
    serialized_len: usize,
    is_structural: bool,
}


fn build_blend<'x>(meta: DocMeta, backing: BlendBacking<'x>) -> std::result::Result<Blend<'x>, String> {
    let dna = dna_by_id(meta.dna_id)?;
    Ok(Blend {
        header: meta.header,
        backing,
        handle: BlendHandle(meta.handle),
        dna,
        evaluation: meta.evaluation,
        root_bound: meta.root_bound.map(PathBuf::from),
        blocks_cache: OnceLock::new(),
        materialized_bytes: OnceLock::new(),
        overlay_id: meta.overlay_id,
        serialized_len: meta.serialized_len,
        is_structural: meta.is_structural,
    })
}

impl<'a> Blend<'a> {
    fn update_from_meta(&mut self, meta: &DocMeta) -> std::result::Result<(), String> {
        if self.dna.dna_id != meta.dna_id {
            self.dna = dna_by_id(meta.dna_id)?;
        }
        self.header = meta.header;
        if self.handle.0 != meta.handle { self.handle = BlendHandle(meta.handle); }
        self.evaluation = meta.evaluation;
        self.root_bound = meta.root_bound.clone().map(PathBuf::from);
        self.overlay_id = meta.overlay_id;
        self.serialized_len = meta.serialized_len;
        self.is_structural = meta.is_structural;
        self.blocks_cache = OnceLock::new();
        self.materialized_bytes = OnceLock::new();
        Ok(())
    }

    fn call_parse(raw: &[u8], limit: usize, mode: u8, prev_dna_id: u64) -> Result<DocMeta> {
        let mut w = W::new();
        w.u64(limit as u64);
        w.u64(prev_dna_id);
        w.u8(mode);
        let (rc, out) = hook::call(OP_BLEND_PARSE, &w.buf, raw, &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        read_doc_meta(&mut r).map_err(Error::Invalid)
    }

    /// Parse without a caller-imposed decompression limit.
    pub fn parse(input: &'a [u8]) -> Result<Self> {
        Self::parse_with_limit(input, usize::MAX)
    }

    pub fn parse_with_limit(input: &'a [u8], max_inflated: usize) -> Result<Self> {
        let meta = Self::call_parse(input, max_inflated, 0, 0)?;
        let backing = if meta.is_ext {
            BlendBacking::Borrowed(input)
        } else {
            BlendBacking::BloodOwned {
                ptr: meta.base_ptr as usize as *const u8,
                len: meta.base_len,
            }
        };
        build_blend(meta, backing).map_err(Error::Invalid)
    }

    /// Parse owned raw bytes while reusing `dna` when the DNA1 payload is unchanged.
    pub fn from_bytes_with_dna(bytes: Vec<u8>, dna: Arc<Dna>) -> Result<Self> {
        let meta = Self::call_parse(&bytes, usize::MAX, 2, dna.dna_id)?;
        let same_dna = meta.dna_id == dna.dna_id;
        let backing = if meta.is_ext {
            BlendBacking::Shared(Arc::new(bytes))
        } else {
            BlendBacking::BloodOwned {
                ptr: meta.base_ptr as usize as *const u8,
                len: meta.base_len,
            }
        };
        let mut blend = build_blend(meta, backing).map_err(Error::Invalid)?;
        if same_dna {
            blend.dna = dna;
        }
        Ok(blend)
    }

    /// O(1) shallow clone sharing backing storage and copy-on-write overlay.
    #[must_use]
    pub fn clone_shared(&self) -> Blend<'static> {
        let mut w = W::new();
        w.u64(self.handle.0);
        let (rc, out) = hook::call(OP_BLEND_CLONE, &w.buf, &[], &[]);
        if rc != 0 {
            let e = decode_err(rc, &out);
            panic!("blend clone failed: {e}");
        }
        let mut r = R::new(&out);
        let meta = read_doc_meta(&mut r).unwrap_or_else(|e| panic!("blend clone meta: {e}"));
        let backing: BlendBacking<'static> = match &self.backing {
            BlendBacking::Borrowed(b) => BlendBacking::Shared(Arc::new(b.to_vec())),
            BlendBacking::Shared(v) => BlendBacking::Shared(Arc::clone(v)),
            BlendBacking::External(e) => BlendBacking::External(Arc::clone(e)),
            BlendBacking::BloodOwned { .. } => BlendBacking::BloodOwned {
                ptr: meta.base_ptr as usize as *const u8,
                len: meta.base_len,
            },
        };
        build_blend(meta, backing).unwrap_or_else(|e| panic!("blend clone dna: {e}"))
    }

    /// Construct an owned document from in-place edits of identical length.
    pub fn with_in_place_bytes(&self, bytes: Vec<u8>) -> Result<Blend<'static>> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u64(bytes.len() as u64);
        let (rc, out) = hook::call(OP_BLEND_ADOPT_BYTES, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let meta = read_doc_meta(&mut r).map_err(Error::Invalid)?;
        build_blend(meta, BlendBacking::Shared(Arc::new(bytes))).map_err(Error::Invalid)
    }

    /// Apply same-length block overrides keyed by serialized block start.
    pub fn with_block_overrides(
        &self,
        patches: impl IntoIterator<Item = (usize, Vec<u8>)>,
    ) -> Result<Blend<'static>> {
        let patches: Vec<(usize, Vec<u8>)> = patches.into_iter().collect();
        if patches.is_empty() {
            return Ok(self.clone_shared());
        }
        let mut next = self.clone_shared();
        next.apply_overrides_in_place(patches)?;
        Ok(next)
    }

    fn apply_overrides_in_place(&mut self, patches: Vec<(usize, Vec<u8>)>) -> Result<()> {
        let mut w = W::new();
        w.u64(self.handle.0);
        write_overrides(&mut w, &patches);
        let (rc, out) = hook::call(OP_BLEND_APPLY_OVERRIDES_IN_PLACE, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let meta = read_doc_meta(&mut r).map_err(Error::Invalid)?;
        self.update_from_meta(&meta).map_err(Error::Invalid)
    }

    /// Return a new document with `delta` applied via copy-on-write.
    pub fn with_delta(&self, delta: BlockDelta) -> Result<Blend<'static>> {
        let mut next = self.clone_shared();
        next.apply_delta_in_place(delta)?;
        Ok(next)
    }

    /// Apply `delta` in place via copy-on-write.
    pub fn apply_delta_in_place(&mut self, delta: BlockDelta) -> Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        let mut w = W::new();
        w.u64(self.handle.0);
        write_delta(&mut w, &delta);
        let (rc, out) = hook::call(OP_BLEND_APPLY_DELTA_IN_PLACE, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let meta = read_doc_meta(&mut r).map_err(Error::Invalid)?;
        self.update_from_meta(&meta).map_err(Error::Invalid)
    }

    /// Parse owned raw bytes of an edit, sharing indexes with the previous revision.
    pub fn from_edit_bytes(bytes: Vec<u8>, previous: &Blend<'_>) -> Result<Self> {
        let mut w = W::new();
        w.u64(previous.handle.0);
        let (rc, out) = hook::call(OP_BLEND_FROM_EDIT_BYTES, &w.buf, &bytes, &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let meta = read_doc_meta(&mut r).map_err(Error::Invalid)?;
        build_blend(meta, BlendBacking::Shared(Arc::new(bytes))).map_err(Error::Invalid)
    }

    /// Rebuild a blend from an edit's encoded block directory and byte stream.
    pub fn from_edit_parts(
        previous: &Blend<'_>,
        bytes: Vec<u8>,
        _blocks: Vec<Block>,
        _owners: Vec<usize>,
        _old_to_new: Vec<Option<usize>>,
        _added: Vec<(u64, usize)>,
    ) -> Result<Self> {
        let mut out = Self::from_edit_bytes(bytes, previous)?;
        if out.evaluation != previous.evaluation || out.root_bound != previous.root_bound {
            out.evaluation = previous.evaluation;
            out.root_bound = previous.root_bound.clone();
            out.sync_meta()?;
        }
        Ok(out)
    }

    /// Select the dependency graph evaluation mode.
    #[must_use]
    pub fn with_evaluation(mut self, mode: InstanceMode) -> Self {
        self.evaluation = mode;
        let _ = self.sync_meta();
        self
    }

    fn sync_meta(&mut self) -> Result<()> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u8(mode_to_u8(self.evaluation));
        let rb = match &self.root_bound {
            Some(p) => {
                let s = p.to_str().ok_or_else(|| {
                    Error::Invalid(format!("path is not valid UTF-8: {}", p.display()))
                })?;
                Some(s.to_owned())
            }
            None => None,
        };
        w.opt_str(rb.as_deref());
        let (rc, out) = hook::call(OP_BLEND_SET_META, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let meta = read_doc_meta(&mut r).map_err(Error::Invalid)?;
        self.update_from_meta(&meta).map_err(Error::Invalid)
    }

    /// Selected instance evaluation mode.
    #[must_use]
    pub fn evaluation(&self) -> InstanceMode {
        self.evaluation
    }

    /// Canonical directory confining relative paths that traverse `..`.
    #[must_use]
    pub fn root_bound(&self) -> Option<&Path> {
        self.root_bound.as_deref()
    }

    #[must_use]
    pub fn with_root_bound(mut self, root: Option<PathBuf>) -> Self {
        self.root_bound = root;
        let _ = self.sync_meta();
        self
    }

    #[must_use]
    pub fn header(&self) -> Header {
        self.header
    }

    #[must_use]
    pub fn dna(&self) -> &Dna {
        &self.dna
    }

    #[must_use]
    pub fn dna_arc(&self) -> Arc<Dna> {
        Arc::clone(&self.dna)
    }

    #[allow(dead_code)]
    pub(crate) fn handle(&self) -> u64 {
        self.handle.0
    }

    pub(crate) fn aux(&self) -> &[u8] {
        match &self.backing {
            BlendBacking::BloodOwned { .. } => &[],
            _ => self.backing.as_slice(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn call(&self, op: u32, input: &[u8]) -> (i32, Vec<u8>) {
        hook::call(op, input, self.aux(), &[])
    }

    #[must_use]
    pub fn has_id_name(&self, code: &str, name: &str) -> bool {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.str(code);
        w.str(name);
        let (rc, out) = hook::call(OP_BLEND_HAS_ID_NAME, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return false;
        }
        let mut r = R::new(&out);
        r.bool().unwrap_or(false)
    }

    #[must_use]
    pub fn unique_name(&self, code: &str, name: &str, max: usize) -> Option<String> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.str(code);
        w.str(name);
        w.u64(max as u64);
        let (rc, out) = hook::call(OP_BLEND_UNIQUE_NAME, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        r.opt_str().ok().flatten()
    }

    pub fn reset_indexes(&self) {
        let mut w = W::new();
        w.u64(self.handle.0);
        let _ = hook::call(OP_BLEND_RESET_INDEXES, &w.buf, &[], &[]);
    }

    pub fn note_id_added(&self, code: [u8; 4], old: u64, name: &str) {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.b4(code);
        w.u64(old);
        w.str(name);
        let _ = hook::call(OP_BLEND_NOTE_ID_ADDED, &w.buf, &[], &[]);
    }

    pub fn note_id_removed(&self, code: [u8; 4], old: u64, name: &str) {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.b4(code);
        w.u64(old);
        w.str(name);
        let _ = hook::call(OP_BLEND_NOTE_ID_REMOVED, &w.buf, &[], &[]);
    }

    pub fn note_id_renamed(&self, code: [u8; 4], old_name: &str, new_name: &str) {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.b4(code);
        w.u64(0);
        w.str(old_name);
        w.str(new_name);
        let _ = hook::call(OP_BLEND_NOTE_ID_RENAMED, &w.buf, &[], &[]);
    }

    fn blocks_data(&self) -> &BlocksCache {
        self.blocks_cache.get_or_init(|| self.fetch_blocks())
    }

    fn fetch_blocks(&self) -> BlocksCache {
        let mut w = W::new();
        w.u64(self.handle.0);
        let (rc, out) = hook::call(OP_BLEND_BLOCKS, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return BlocksCache::default();
        }
        let mut r = R::new(&out);
        let mut cache = BlocksCache::default();
        let (Ok(count), Ok(structural)) = (r.usize(), r.bool()) else {
            return cache;
        };
        let per_block = if structural { 60 } else { 52 };
        let cap = count.min(r.rem() / per_block + 1);
        cache.blocks.reserve(cap);
        cache.payload_ptrs.reserve(cap);
        cache.raw_starts.reserve(cap);
        for _ in 0..count {
            let Ok(b) = read_block(&mut r) else {
                return BlocksCache::default();
            };
            let raw_start = if structural {
                let Ok(v) = r.usize() else {
                    return BlocksCache::default();
                };
                v
            } else {
                b.start
            };
            let Ok(ptr) = r.u64() else {
                return BlocksCache::default();
            };
            let ptr = ptr as usize;
            cache.blocks.push(b);
            cache.raw_starts.push(raw_start);
            cache.payload_ptrs.push(ptr);
        }
        for (i, b) in cache.blocks.iter().enumerate() {
            cache.by_real_start.insert(b.start, i);
            cache.by_raw_start.insert(cache.raw_starts[i], i);
        }
        if structural {
            let Ok(index_count) = r.usize() else {
                return BlocksCache::default();
            };
            if index_count > r.rem() / 16 {
                return BlocksCache::default();
            }
            cache.by_id.reserve(index_count);
            for _ in 0..index_count {
                let (Ok(old), Ok(idx)) = (r.u64(), r.u64()) else {
                    return BlocksCache::default();
                };
                let Ok(idx) = usize::try_from(idx) else {
                    return BlocksCache::default();
                };
                cache.by_id.insert(old, idx);
            }
            let Ok(unique_count) = r.usize() else {
                return BlocksCache::default();
            };
            if unique_count > r.rem() / 16 {
                return BlocksCache::default();
            }
            cache.by_unique_data.reserve(unique_count);
            for _ in 0..unique_count {
                let (Ok(old), Ok(idx)) = (r.u64(), r.u64()) else {
                    return BlocksCache::default();
                };
                let Ok(idx) = usize::try_from(idx) else {
                    return BlocksCache::default();
                };
                cache.by_unique_data.insert(old, idx);
            }
        }
        cache
    }

    /// Live block directory in materialized file order.
    #[must_use]
    pub fn blocks(&self) -> &[Block] {
        &self.blocks_data().blocks
    }

    fn block_by_start(&self, start: usize) -> Option<&Block> {
        let c = self.blocks_data();
        c.by_real_start.get(&start).and_then(|&i| c.blocks.get(i))
    }

    /// Block with global ID or unique DATA address `old`, with its serialized start.
    #[must_use]
    pub fn block(&self, old: u64) -> Option<&Block> {
        if self.is_structural {
            let c = self.blocks_data();
            return c
                .by_id
                .get(&old)
                .or_else(|| c.by_unique_data.get(&old))
                .and_then(|&i| c.blocks.get(i));
        }
        let (b, _, _) = self.resolve_raw_parts(5, 0, old)?;
        self.block_by_start(b.start)
    }

    fn payload_raw_start(&self, raw_start: usize, len: usize) -> &[u8] {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u64(raw_start as u64);
        w.u64(len as u64);
        let (rc, out) = hook::call(OP_BLEND_PAYLOAD_PTR, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return &[];
        }
        let mut r = R::new(&out);
        let Ok(actual_len) = r.u64() else {
            return &[];
        };
        let Ok(ptr) = r.u64() else {
            return &[];
        };
        if actual_len == 0 || ptr == 0 {
            return &[];
        }
        let Ok(actual_len) = usize::try_from(actual_len) else {
            return &[];
        };
        // SAFETY: Blood returns a stable pinned slice pointer for the handle lifetime.
        unsafe { std::slice::from_raw_parts(ptr as usize as *const u8, actual_len) }
    }

    /// Payload bytes of a materialized `Block`.
    #[must_use]
    pub fn payload(&self, block: &Block) -> &[u8] {
        if self.is_structural {
            let c = self.blocks_data();
            let Some(&i) = c.by_real_start.get(&block.start) else {
                return &[];
            };
            let Some(cached) = c.blocks.get(i) else {
                return &[];
            };
            if cached.len == block.len {
                let ptr = c.payload_ptrs[i];
                if block.len == 0 || ptr == 0 {
                    return &[];
                }
                // SAFETY: Blood returns a stable pinned slice pointer for the handle lifetime.
                return unsafe { std::slice::from_raw_parts(ptr as *const u8, block.len) };
            }
            return self.payload_raw_start(c.raw_starts[i], block.len);
        }
        if let Some(c) = self.blocks_cache.get()
            && let Some(&i) = c.by_real_start.get(&block.start)
            && let Some(cached) = c.blocks.get(i)
            && cached.len == block.len
        {
            let ptr = c.payload_ptrs[i];
            if block.len == 0 || ptr == 0 {
                return &[];
            }
            // SAFETY: Blood returns a stable pinned slice pointer for the handle lifetime.
            return unsafe { std::slice::from_raw_parts(ptr as *const u8, block.len) };
        }
        self.payload_raw_start(block.start, block.len)
    }

    fn resolve_raw_parts(
        &self,
        mode: u8,
        from_raw: u64,
        old: u64,
    ) -> Option<(Block, usize, &[u8])> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u8(mode);
        w.u64(from_raw);
        w.u64(old);
        let (rc, out) = hook::call(OP_BLEND_RESOLVE, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        let code = r.b4().ok()?;
        let b_old = r.u64().ok()?;
        let sdna = to_usize(r.u64().ok()?).ok()?;
        let count = to_usize(r.u64().ok()?).ok()?;
        let len = to_usize(r.u64().ok()?).ok()?;
        let raw_start = to_usize(r.u64().ok()?).ok()?;
        let ptr = r.u64().ok()?;
        let block = Block {
            code,
            old: b_old,
            sdna,
            count,
            len,
            start: raw_start,
        };
        let payload: &[u8] = if len == 0 || ptr == 0 {
            &[]
        } else {
            // SAFETY: stable pinned slice pointer for the handle lifetime.
            unsafe { std::slice::from_raw_parts(ptr as usize as *const u8, len) }
        };
        Some((block, raw_start, payload))
    }

    fn value_at(&self, mode: u8, from_raw: u64, old: u64) -> Option<Value<'_>> {
        let (b, raw_start, payload) = self.resolve_raw_parts(mode, from_raw, old)?;
        Value::from_payload(self, &b, raw_start, 0, payload)
    }

    /// O(1) metadata lookup (global IDs first, then unique DATA).
    #[must_use]
    pub fn block_meta(&self, old: u64) -> Option<BlockMeta> {
        self.meta_op(OP_BLEND_BLOCK_META, old)
    }

    /// O(1) metadata lookup for a tracked top-level ID block.
    #[must_use]
    pub fn id_block_meta(&self, old: u64) -> Option<BlockMeta> {
        self.meta_op(OP_BLEND_ID_BLOCK_META, old)
    }

    fn meta_op(&self, op: u32, old: u64) -> Option<BlockMeta> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u64(old);
        let (rc, out) = hook::call(op, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        read_block_meta(&mut r).ok()
    }

    /// O(1) metadata lookup for a DATA block owned by `owner`.
    #[must_use]
    pub fn local_block_meta(&self, owner: u64, old: u64) -> Option<BlockMeta> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u64(owner);
        w.u64(old);
        let (rc, out) = hook::call(OP_BLEND_LOCAL_BLOCK_META, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        read_block_meta(&mut r).ok()
    }

    fn local_block_meta_from(&self, from_raw: u64, old: u64) -> Option<BlockMeta> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u64(from_raw);
        w.u64(old);
        let (rc, out) = hook::call(OP_BLEND_LOCAL_BLOCK_META_FROM, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        read_block_meta(&mut r).ok()
    }

    /// O(1) payload lookup for a tracked top-level ID block.
    #[must_use]
    pub fn id_payload(&self, old: u64) -> Option<&[u8]> {
        self.resolve_raw_parts(3, 0, old)
            .map(|(_, _, payload)| payload)
    }

    /// O(1) payload lookup for a DATA block owned by `owner`.
    #[must_use]
    pub fn local_payload(&self, owner: u64, old: u64) -> Option<&[u8]> {
        self.resolve_raw_parts(4, owner, old)
            .map(|(_, _, payload)| payload)
    }

    /// Collect all live DATA block addresses owned by `owner`.
    #[must_use]
    pub fn owned_data_olds(&self, owner: u64) -> Vec<u64> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u64(owner);
        let (rc, out) = hook::call(OP_BLEND_OWNED_DATA_OLDS, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return Vec::new();
        }
        let mut r = R::new(&out);
        r.u64s().unwrap_or_default()
    }

    /// O(1) payload lookup for a global ID or unique DATA block.
    #[must_use]
    pub fn data(&self, old: u64) -> Option<&[u8]> {
        self.resolve_raw_parts(2, 0, old).map(|(_, _, payload)| payload)
    }

    fn make_backing_mut(&mut self) -> &mut Vec<u8> {
        let needs_copy = !matches!(self.backing, BlendBacking::Shared(_));
        if needs_copy {
            let owned: Vec<u8> = match &self.backing {
                BlendBacking::Borrowed(b) => b.to_vec(),
                BlendBacking::External(e) => e.as_ref().as_ref().to_vec(),
                BlendBacking::BloodOwned { ptr, len } => {
                    if *len == 0 || ptr.is_null() {
                        Vec::new()
                    } else {
                        // SAFETY: pinned Blood backing alive for the handle lifetime.
                        unsafe { std::slice::from_raw_parts(*ptr, *len).to_vec() }
                    }
                }
                BlendBacking::Shared(_) => Vec::new(),
            };
            self.backing = BlendBacking::Shared(Arc::new(owned));
        }
        match &mut self.backing {
            BlendBacking::Shared(v) => Arc::make_mut(v),
            _ => unreachable!(),
        }
    }

    /// Fixed-length edits keep BHeads, relocation addresses and file offsets stable.
    pub fn data_mut(&mut self, old: u64) -> Result<&mut [u8]> {
        self.data_mut_in(0, old)
    }

    /// Edit a DATA payload in the specified owning ID.
    pub fn data_mut_in(&mut self, owner: u64, old: u64) -> Result<&mut [u8]> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u64(owner);
        w.u64(old);
        let aux = self.aux().to_vec();
        let (rc, out) = hook::call(OP_BLEND_FLATTEN_TO_EXT, &w.buf, &aux, &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let meta = read_doc_meta(&mut r).map_err(Error::Invalid)?;
        let has_new = r.bool().map_err(Error::Invalid)?;
        let start = to_usize(r.u64().map_err(Error::Invalid)?).map_err(Error::Invalid)?;
        let len = to_usize(r.u64().map_err(Error::Invalid)?).map_err(Error::Invalid)?;
        if has_new {
            let bytes = r.bytes().map_err(Error::Invalid)?;
            self.backing = BlendBacking::Shared(Arc::new(bytes));
        }
        self.update_from_meta(&meta).map_err(Error::Invalid)?;
        let buf = self.make_backing_mut();
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error::Invalid("edit outside block".to_owned()))?;
        buf.get_mut(start..end)
            .ok_or_else(|| Error::Invalid("edit outside block".to_owned()))
    }

    pub fn patch_f32(&mut self, old: u64, offset: usize, values: &[f32]) -> Result<()> {
        self.patch_in(0, old, offset, values)
    }

    pub fn patch_in(&mut self, owner: u64, old: u64, offset: usize, values: &[f32]) -> Result<()> {
        let byte_len = values
            .len()
            .checked_mul(4)
            .ok_or_else(|| Error::Invalid("edit outside block".to_owned()))?;
        let dest = self.data_mut_in(owner, old)?;
        let slice = dest
            .get_mut(offset..)
            .and_then(|s| s.get_mut(..byte_len))
            .ok_or_else(|| Error::Invalid("edit outside block".to_owned()))?;
        for (chunk, &v) in slice.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    fn id_olds(&self, code: &str) -> Vec<u64> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.str(code);
        let (rc, out) = hook::call(OP_BLEND_ID_OLDS, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return Vec::new();
        }
        let mut r = R::new(&out);
        r.u64s().unwrap_or_default()
    }

    /// Iterate ID blocks, e.g. `ids("OB")`.
    pub fn ids(&self, code: &str) -> impl Iterator<Item = Value<'_>> {
        let mut out = Vec::new();
        for old in self.id_olds(code) {
            if let Some(v) = self.get(old) {
                out.push(v);
            }
        }
        out.into_iter()
    }

    #[must_use]
    pub fn get(&self, old: u64) -> Option<Value<'_>> {
        self.value_at(2, 0, old)
    }

    pub fn array(&self, old: u64) -> impl Iterator<Item = Value<'_>> {
        let mut out = Vec::new();
        if let Some((b, raw_start, payload)) = self.resolve_raw_parts(2, 0, old)
            && b.sdna != 0
        {
            for i in 0..b.count {
                if let Some(v) = Value::from_payload(self, &b, raw_start, i, payload) {
                    out.push(v);
                }
            }
        }
        out.into_iter()
    }

    /// Exact uncompressed serialized byte length.
    #[must_use]
    pub fn serialized_len(&self) -> usize {
        self.serialized_len
    }

    /// Whether `self` and `other` share the exact same base buffer and overlay.
    #[must_use]
    pub fn same_backing(&self, other: &Blend<'_>) -> bool {
        let a = self.backing.as_slice();
        let b = other.backing.as_slice();
        if !std::ptr::eq(a.as_ptr(), b.as_ptr()) || a.len() != b.len() {
            return false;
        }
        if self.overlay_id == other.overlay_id {
            return true;
        }
        !self.has_overlay() && !other.has_overlay()
    }

    /// Whether the contiguous `materialized_bytes` cache has been populated.
    #[must_use]
    pub fn has_materialized_bytes(&self) -> bool {
        self.materialized_bytes.get().is_some()
    }

    fn has_overlay(&self) -> bool {
        let mut w = W::new();
        w.u64(self.handle.0);
        let (rc, out) = hook::call(OP_BLEND_HAS_OVERLAY, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return false;
        }
        let mut r = R::new(&out);
        r.bool().unwrap_or(false)
    }

    /// Stream the exact uncompressed `.blend` byte sequence into `writer`.
    pub fn write_to(&self, writer: &mut impl Write) -> Result<()> {
        let mut w = W::new();
        w.u64(self.handle.0);
        let rc = hook::call_stream(OP_BLEND_WRITE_TO, &w.buf, self.aux(), writer).map_err(Error::Io)?;
        if rc == 0 {
            Ok(())
        } else {
            Err(Error::Invalid("blend write failed".to_owned()))
        }
    }

    /// Compare the serialized uncompressed byte stream against `other`.
    #[must_use]
    pub fn bytes_eq(&self, other: &[u8]) -> bool {
        let mut w = W::new();
        w.u64(self.handle.0);
        let (rc, out) = hook::call(OP_BLEND_BYTES_EQ, &w.buf, self.aux(), other);
        if rc != 0 {
            return false;
        }
        let mut r = R::new(&out);
        r.bool().unwrap_or(false)
    }

    /// Materialized bytes view (caches only when an overlay is present).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        if let Some(v) = self.materialized_bytes.get() {
            return v.as_slice();
        }
        if !self.has_overlay() {
            return self.backing.as_slice();
        }
        if let Ok(bytes) = self.to_raw_bytes() {
            let _ = self.materialized_bytes.set(bytes);
        }
        self.materialized_bytes
            .get()
            .map_or(&[], Vec::as_slice)
    }

    /// Compress the exact uncompressed byte stream with `mode`.
    pub fn to_bytes(&self, mode: Compression) -> Result<Vec<u8>> {
        let mut w = W::new();
        w.u64(self.handle.0);
        w.u8(match mode {
            Compression::Raw => 0,
            Compression::Zstd => 1,
        });
        let (rc, out) = hook::call(OP_BLEND_TO_BYTES, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        Ok(out)
    }

    /// Write the uncompressed byte stream in the requested compression mode.
    pub fn write(&self, mut out: impl Write, mode: Compression) -> Result<()> {
        match mode {
            Compression::Raw => self.write_to(&mut out)?,
            Compression::Zstd => out
                .write_all(&self.to_bytes(mode)?)
                .map_err(Error::Io)?,
        }
        Ok(())
    }

    pub(crate) fn to_raw_bytes(&self) -> Result<Vec<u8>> {
        let mut w = W::new();
        w.u64(self.handle.0);
        let (rc, out) = hook::call(OP_BLEND_TO_RAW_BYTES, &w.buf, self.aux(), &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        Ok(out)
    }

    pub(crate) fn real_start(&self, raw_start: usize) -> usize {
        if !self.is_structural {
            return raw_start;
        }
        let c = self.blocks_data();
        match c.by_raw_start.get(&raw_start) {
            Some(&i) => c.blocks.get(i).map_or(raw_start, |b| b.start),
            None => raw_start,
        }
    }

    pub(crate) fn raw_start_of_real(&self, real_start: usize) -> Option<usize> {
        if !self.is_structural {
            return Some(real_start);
        }
        let c = self.blocks_data();
        let i = *c.by_real_start.get(&real_start)?;
        c.raw_starts.get(i).copied()
    }

    /// Parse owned raw bytes while taking ownership directly.
    pub fn from_owned_bytes(bytes: Vec<u8>, limit: usize) -> Result<Self> {
        let meta = Self::call_parse(&bytes, limit, 1, 0)?;
        if meta.is_ext {
            build_blend(meta, BlendBacking::Shared(Arc::new(bytes))).map_err(Error::Invalid)
        } else {
            let ptr = meta.base_ptr as usize as *const u8;
            let len = meta.base_len;
            build_blend(meta, BlendBacking::BloodOwned { ptr, len }).map_err(Error::Invalid)
        }
    }

    /// Parse from a caller-owned shared byte backing with zero-copy when raw.
    pub fn from_shared_bytes(
        backing: Arc<dyn AsRef<[u8]> + Send + Sync>,
        limit: usize,
    ) -> Result<Self> {
        let raw = backing.as_ref().as_ref();
        let meta = Self::call_parse(raw, limit, 1, 0)?;
        if meta.is_ext {
            build_blend(meta, BlendBacking::External(backing)).map_err(Error::Invalid)
        } else {
            drop(backing);
            let ptr = meta.base_ptr as usize as *const u8;
            let len = meta.base_len;
            build_blend(meta, BlendBacking::BloodOwned { ptr, len }).map_err(Error::Invalid)
        }
    }

    /// Stream from a buffered source into an owned backing store.
    pub fn from_reader(mut source: impl Read, limit: usize) -> Result<Self> {
        if limit == usize::MAX {
            let mut bytes = Vec::new();
            source.read_to_end(&mut bytes).map_err(Error::Io)?;
            return Self::from_owned_bytes(bytes, limit);
        }
        let mut prefix = [0u8; 4];
        let mut filled = 0usize;
        while filled < 4 {
            match source.read(&mut prefix[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(Error::Io(e)),
            }
        }
        let mut bytes = Vec::new();
        if filled == 4 && &prefix == b"BLEN" {
            if limit < 4 {
                return Err(Error::Invalid("decompression limit exceeded".into()));
            }
            bytes.extend_from_slice(&prefix);
            source
                .take((limit - 4) as u64 + 1)
                .read_to_end(&mut bytes)
                .map_err(Error::Io)?;
            if bytes.len() > limit {
                return Err(Error::Invalid("decompression limit exceeded".into()));
            }
            return Self::from_owned_bytes(bytes, limit);
        }
        bytes.extend_from_slice(&prefix[..filled]);
        source.read_to_end(&mut bytes).map_err(Error::Io)?;
        Self::from_owned_bytes(bytes, limit)
    }
}

impl Blend<'static> {
    #[allow(dead_code)]
    pub(crate) fn from_blood_meta(r: &mut R<'_>) -> std::result::Result<Blend<'static>, String> {
        let meta = read_doc_meta(r)?;
        let backing: BlendBacking<'static> = if meta.is_ext {
            BlendBacking::Borrowed(&[])
        } else {
            BlendBacking::BloodOwned {
                ptr: meta.base_ptr as usize as *const u8,
                len: meta.base_len,
            }
        };
        build_blend(meta, backing)
    }
}

// ---------------------------------------------------------------------------
// ABI compatibility modules: codec, buffers, triangulate, noise.
// ---------------------------------------------------------------------------

pub mod codec {
    pub use super::{AddedBlockSpec, Blend, BlockDelta, BlockMeta};
    /// High-bit tag distinguishing overlay-allocated block tokens from base offsets.
    pub const OVERLAY_START_BIT: usize = 1usize << (usize::BITS - 1);
}

pub mod buffers {
    use super::*;

    /// Borrowed packed items of one mesh attribute buffer.
    #[derive(Clone, Copy, Debug)]
    pub struct Buffer<'a, const N: usize> {
        pub items: &'a [[u8; N]],
        pub len: usize,
    }

    impl<'a, const N: usize> Buffer<'a, N> {
        #[must_use]
        pub fn get(self, i: usize) -> Option<&'a [u8; N]> {
            if i >= self.len {
                return None;
            }
            self.items.get(if self.items.len() == 1 { 0 } else { i })
        }
    }

    /// Raw position and topology views from Blender 5.0+ `AttributeStorage`.
    #[derive(Clone, Copy, Debug)]
    pub struct MeshBuffers<'a> {
        pub name: &'a str,
        pub old: u64,
        pub endian: Endian,
        pub positions: Buffer<'a, 12>,
        pub edges: Buffer<'a, 8>,
        pub corner_verts: Buffer<'a, 4>,
        pub corner_edges: Buffer<'a, 4>,
        pub face_offsets: Buffer<'a, 4>,
        pub uvs: Option<Buffer<'a, 8>>,
        pub material_indices: Option<Buffer<'a, 4>>,
        pub sharp_faces: Option<Buffer<'a, 1>>,
    }

    struct Desc {
        ptr: u64,
        width: u64,
        len: u64,
        count: u64,
    }

    fn read_desc(r: &mut R<'_>) -> std::result::Result<Desc, String> {
        Ok(Desc {
            ptr: r.u64()?,
            width: r.u64()?,
            len: r.u64()?,
            count: r.u64()?,
        })
    }

    fn make_buffer<'a, const N: usize>(d: &Desc) -> Result<Buffer<'a, N>> {
        if d.width != N as u64 {
            return Err(Error::Invalid("short mesh buffer".to_owned()));
        }
        let count = to_usize(d.count).map_err(Error::Invalid)?;
        let len = to_usize(d.len).map_err(Error::Invalid)?;
        let items: &'a [[u8; N]] = if count == 0 || d.ptr == 0 {
            &[]
        } else {
            // SAFETY: Blood buffer descriptors point at pinned file payload memory.
            unsafe {
                std::slice::from_raw_parts(d.ptr as usize as *const [u8; N], count)
            }
        };
        Ok(Buffer { items, len })
    }

    fn read_opt_desc(r: &mut R<'_>) -> std::result::Result<Option<Desc>, String> {
        if r.bool()? {
            Ok(Some(read_desc(r)?))
        } else {
            Ok(None)
        }
    }

    impl Blend<'_> {
        /// Borrow essential mesh arrays and the first corner float2 layer.
        pub fn mesh_buffers(&self) -> impl Iterator<Item = Result<MeshBuffers<'_>>> {
            let mut out = Vec::new();
            let mut w = W::new();
            w.u64(self.handle.0);
            let (rc, body) = hook::call(OP_BLEND_MESH_BUFFERS, &w.buf, self.aux(), &[]);
            if rc != 0 {
                out.push(Err(decode_err(rc, &body)));
                return out.into_iter();
            }
            let mut r = R::new(&body);
            let Ok(count) = r.usize() else {
                return out.into_iter();
            };
            for _ in 0..count {
                let ok = match r.bool() {
                    Ok(v) => v,
                    Err(e) => {
                        out.push(Err(Error::Invalid(e)));
                        break;
                    }
                };
                if !ok {
                    let item = match (r.u8(), r.str()) {
                        (Ok(1), Ok(msg)) => Err(Error::Io(io::Error::other(msg))),
                        (Ok(_), Ok(msg)) => Err(Error::Invalid(msg)),
                        (Err(e), _) | (_, Err(e)) => Err(Error::Invalid(e)),
                    };
                    out.push(item);
                    continue;
                }
                let parsed = (|| -> Result<MeshBuffers<'_>> {
                    let old = r.u64().map_err(Error::Invalid)?;
                    let pos = read_desc(&mut r).map_err(Error::Invalid)?;
                    let edg = read_desc(&mut r).map_err(Error::Invalid)?;
                    let cv = read_desc(&mut r).map_err(Error::Invalid)?;
                    let ce = read_desc(&mut r).map_err(Error::Invalid)?;
                    let fo = read_desc(&mut r).map_err(Error::Invalid)?;
                    let uv = read_opt_desc(&mut r).map_err(Error::Invalid)?;
                    let mi = read_opt_desc(&mut r).map_err(Error::Invalid)?;
                    let sf = read_opt_desc(&mut r).map_err(Error::Invalid)?;
                    let name = self.get(old).map_or("", |v| v.id_name());
                    let uvs = match uv {
                        Some(d) => Some(make_buffer::<8>(&d)?),
                        None => None,
                    };
                    let material_indices = match mi {
                        Some(d) => Some(make_buffer::<4>(&d)?),
                        None => None,
                    };
                    let sharp_faces = match sf {
                        Some(d) => Some(make_buffer::<1>(&d)?),
                        None => None,
                    };
                    Ok(MeshBuffers {
                        name,
                        old,
                        endian: Endian::Little,
                        positions: make_buffer::<12>(&pos)?,
                        edges: make_buffer::<8>(&edg)?,
                        corner_verts: make_buffer::<4>(&cv)?,
                        corner_edges: make_buffer::<4>(&ce)?,
                        face_offsets: make_buffer::<4>(&fo)?,
                        uvs,
                        material_indices,
                        sharp_faces,
                    })
                })();
                out.push(parsed);
            }
            out.into_iter()
        }
    }
}

pub mod triangulate {
    use super::*;

    /// Fill `out` with local corner indices, retaining input winding.
    pub fn triangles(
        count: usize,
        point: impl Fn(usize) -> [f32; 3],
        out: &mut Vec<[usize; 3]>,
    ) -> Result<()> {
        out.clear();
        if count < 3 {
            return Err(Error::Invalid("invalid polygon".to_owned()));
        }
        let mut pts = Vec::with_capacity(count);
        for i in 0..count {
            pts.push(point(i));
        }
        let mut w = W::new();
        w.f32_3s(&pts);
        let (rc, body) = hook::call(OP_BLEND_TRI_TRIANGLES, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &body));
        }
        let mut r = R::new(&body);
        let n = r.count(24).map_err(Error::Invalid)?;
        for _ in 0..n {
            let a = to_usize(r.u64().map_err(Error::Invalid)?).map_err(Error::Invalid)?;
            let b = to_usize(r.u64().map_err(Error::Invalid)?).map_err(Error::Invalid)?;
            let c = to_usize(r.u64().map_err(Error::Invalid)?).map_err(Error::Invalid)?;
            out.push([a, b, c]);
        }
        Ok(())
    }

    /// Emit local corner triples for a strictly convex n-gon in polyfill order.
    pub fn convex_ears(count: usize, mut emit: impl FnMut([usize; 3])) {
        let mut w = W::new();
        w.u64(count as u64);
        let (rc, body) = hook::call(OP_BLEND_TRI_CONVEX_EARS, &w.buf, &[], &[]);
        if rc != 0 {
            return;
        }
        let mut r = R::new(&body);
        let Ok(n) = r.count(24) else {
            return;
        };
        for _ in 0..n {
            let Ok(a) = r.u64() else { return };
            let Ok(b) = r.u64() else { return };
            let Ok(c) = r.u64() else { return };
            let (Ok(a), Ok(b), Ok(c)) = (to_usize(a), to_usize(b), to_usize(c)) else {
                return;
            };
            emit([a, b, c]);
        }
    }
}

pub mod noise {
    use super::*;

    /// SplitMix64 seed for the clean-room lattice noise tables.
    pub const NS_SEED: u64 = 0x73696f6e756b6162u64;

    /// Fade and contrast style for lattice noise.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum NoiseBasis {
        Bold,
        Classic,
        Improved,
        Cell,
    }

    /// Deterministic hash, gradient and feature-point tables for lattice noise.
    #[derive(Debug, Clone, Default)]
    pub struct NoiseTables {
        pub hash: Vec<u8>,
        pub gradients: Vec<[f32; 3]>,
        pub points: Vec<[f32; 3]>,
    }

    fn basis_u8(basis: NoiseBasis) -> u8 {
        match basis {
            NoiseBasis::Bold => 0,
            NoiseBasis::Classic => 1,
            NoiseBasis::Improved => 2,
            NoiseBasis::Cell => 3,
        }
    }

    #[must_use]
    pub fn noise_tables() -> NoiseTables {
        let (rc, body) = hook::call(OP_BLEND_NOISE_TABLES, &[], &[], &[]);
        if rc != 0 {
            return NoiseTables::default();
        }
        let mut r = R::new(&body);
        let Ok(hash) = r.bytes() else {
            return NoiseTables::default();
        };
        let Ok(gradients) = r.f32_3s() else {
            return NoiseTables::default();
        };
        let Ok(points) = r.f32_3s() else {
            return NoiseTables::default();
        };
        NoiseTables {
            hash,
            gradients,
            points,
        }
    }

    #[must_use]
    pub fn noise_hash(t: NoiseTables, i: u64) -> u8 {
        if t.hash.is_empty() {
            return 0;
        }
        t.hash[(i % 512) as usize]
    }

    fn scalar_op(op: u32, p: [f32; 3], basis: NoiseBasis) -> f32 {
        let mut w = W::new();
        w.f32_3(p);
        w.u8(basis_u8(basis));
        let (rc, body) = hook::call(op, &w.buf, &[], &[]);
        if rc != 0 {
            return 0.0;
        }
        let mut r = R::new(&body);
        r.f32().unwrap_or(0.0)
    }

    #[must_use]
    pub fn noise_signed(_t: NoiseTables, p: [f32; 3], basis: NoiseBasis) -> f32 {
        scalar_op(OP_BLEND_NOISE_SIGNED, p, basis)
    }

    #[must_use]
    pub fn noise_unsigned(_t: NoiseTables, p: [f32; 3], basis: NoiseBasis) -> f32 {
        scalar_op(OP_BLEND_NOISE_UNSIGNED, p, basis)
    }

    #[must_use]
    pub fn noise_turbulence(
        _t: NoiseTables,
        p: [f32; 3],
        octaves: i32,
        hard: bool,
        basis: NoiseBasis,
    ) -> f32 {
        let mut w = W::new();
        w.f32_3(p);
        w.i32(octaves);
        w.bool(hard);
        w.u8(basis_u8(basis));
        let (rc, body) = hook::call(OP_BLEND_NOISE_TURBULENCE, &w.buf, &[], &[]);
        if rc != 0 {
            return 0.0;
        }
        let mut r = R::new(&body);
        r.f32().unwrap_or(0.0)
    }

    #[must_use]
    pub fn noise_nearest_point(_t: NoiseTables, p: [f32; 3]) -> [f32; 3] {
        let mut w = W::new();
        w.f32_3(p);
        let (rc, body) = hook::call(OP_BLEND_NOISE_NEAREST, &w.buf, &[], &[]);
        if rc != 0 {
            return p;
        }
        let mut r = R::new(&body);
        r.f32_3().unwrap_or(p)
    }

    #[must_use]
    pub fn noise_bli_turbulence(size: f32, x: f32, y: f32, z: f32, oct: i32) -> f32 {
        let mut w = W::new();
        w.f32(size);
        w.f32(x);
        w.f32(y);
        w.f32(z);
        w.i32(oct);
        let (rc, body) = hook::call(OP_BLEND_NOISE_BLI, &w.buf, &[], &[]);
        if rc != 0 {
            return 0.0;
        }
        let mut r = R::new(&body);
        r.f32().unwrap_or(0.0)
    }
}