//! Blender DNA (SDNA) schema parsing and encoding.
//!
//! The SDNA payload is a self-describing schema: interned member names,
//! interned type names, one size per type, and a layout per structure. Fields
//! store indexes into those tables rather than copied strings, so parsing a
//! large schema allocates no string per field. Pointer and function-pointer
//! members use the file pointer width, and any number of nested array
//! dimensions are folded into the field's element count and total byte size.

use crate::{Endian, Error, Header, Result};
use std::collections::{HashMap, HashSet};

/// Maximum count Blender accepts for a table or a flattened field array.
const MAX_IDS: usize = i16::MAX as usize;

/// Parsed SDNA schema.
#[derive(Debug, Clone)]
pub struct Dna {
    endian: Endian,
    pointer_size: usize,
    names: Vec<String>,
    types: Vec<String>,
    type_sizes: Vec<usize>,
    structures: Vec<Structure>,
    by_name: HashMap<String, usize>,
}

#[derive(Debug, Clone, Copy)]
struct NameMeta {
    /// Product of all bracketed array dimensions, or 1.
    count: usize,
    /// True for `*name`, `**name`, and `(*name)()` spellings.
    pointer: bool,
}

/// One structure layout in the schema.
#[derive(Debug, Clone)]
pub struct Structure {
    /// Structure type name (same text as `Dna::type_name(self.ty)`).
    pub name: String,
    /// Declared byte size from TLEN; validated to equal the sum of field sizes.
    pub size: usize,
    /// Index of this structure's type in the SDNA type table.
    pub ty: usize,
    /// Fields in declaration order.
    pub fields: Vec<Field>,
}

/// One member of a [`Structure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field {
    /// Index into the DNA member-name table.
    pub name: usize,
    /// Byte offset from the start of the containing structure.
    pub offset: usize,
    /// Total byte size of the field, including every array element.
    pub size: usize,
    /// Number of elements: product of all array dimensions, or 1.
    pub count: usize,
    /// True for pointers and function pointers (stored at file pointer width).
    pub pointer: bool,
    /// Index into the SDNA type table.
    pub ty: usize,
}

impl Dna {
    /// Parse a DNA1 payload (starting with `SDNA`) using the file header's
    /// byte order and pointer width.
    pub fn parse(bytes: &[u8], header: Header) -> Result<Self> {
        if header.pointer_size != 4 && header.pointer_size != 8 {
            return Err(Error::Invalid("invalid SDNA pointer size"));
        }
        // Current Blender schemas are ~135 KiB. Bound the total storage for
        // interned strings as well as the individual table counts.
        if bytes.len() > 16 << 20 {
            return Err(Error::Invalid("SDNA exceeds size limit"));
        }
        let mut reader = Reader {
            bytes,
            pos: 0,
            endian: header.endian,
        };
        reader.tag(b"SDNA")?;

        let names = reader.strings(b"NAME")?;
        let mut metas = Vec::with_capacity(names.len());
        for name in &names {
            metas.push(parse_member_name(name)?);
        }

        let types = reader.strings(b"TYPE")?;

        reader.tag(b"TLEN")?;
        let mut type_sizes = Vec::with_capacity(types.len());
        for _ in &types {
            type_sizes.push(reader.u16()? as usize);
        }
        reader.align4()?;

        reader.tag(b"STRC")?;
        let struct_count = reader.u32()? as usize;
        // Every structure uses a distinct type index, so there can be no more
        // structures than types. This also bounds allocation before reading.
        if struct_count == 0 || struct_count > types.len() {
            return Err(Error::Invalid("invalid SDNA struct count"));
        }
        let min_struct_bytes = struct_count
            .checked_mul(4)
            .ok_or(Error::Invalid("SDNA struct count overflow"))?;
        if min_struct_bytes > reader.remaining() {
            return Err(Error::Invalid("truncated SDNA structs"));
        }

        let mut structures = Vec::with_capacity(struct_count);
        let mut seen_types = HashSet::with_capacity(struct_count);
        let mut total_members = 0usize;

        for _ in 0..struct_count {
            let type_idx = reader.u16()? as usize;
            let field_count = reader.u16()? as usize;
            if type_idx >= types.len() {
                return Err(Error::Invalid("invalid SDNA struct type index"));
            }
            if !seen_types.insert(type_idx) {
                return Err(Error::Invalid("duplicate SDNA struct type index"));
            }

            let new_total = total_members
                .checked_add(field_count)
                .ok_or(Error::Invalid("SDNA member count overflow"))?;
            if new_total > MAX_IDS {
                return Err(Error::Invalid("too many SDNA struct members"));
            }
            total_members = new_total;

            let field_bytes = field_count
                .checked_mul(4)
                .ok_or(Error::Invalid("SDNA field count overflow"))?;
            if field_bytes > reader.remaining() {
                return Err(Error::Invalid("truncated SDNA fields"));
            }

            let declared_size = type_sizes[type_idx];
            let mut fields = Vec::with_capacity(field_count);
            let mut offset = 0usize;
            for _ in 0..field_count {
                let ty = reader.u16()? as usize;
                let name_idx = reader.u16()? as usize;
                if ty >= types.len() {
                    return Err(Error::Invalid("invalid SDNA field type index"));
                }
                if name_idx >= names.len() {
                    return Err(Error::Invalid("invalid SDNA field name index"));
                }
                let meta = metas[name_idx];
                let unit = if meta.pointer {
                    header.pointer_size
                } else {
                    type_sizes[ty]
                };
                let size = unit
                    .checked_mul(meta.count)
                    .ok_or(Error::Invalid("SDNA field size overflow"))?;
                let next = offset
                    .checked_add(size)
                    .ok_or(Error::Invalid("SDNA field offset overflow"))?;
                if next > declared_size {
                    return Err(Error::Invalid("SDNA field exceeds struct size"));
                }
                fields.push(Field {
                    name: name_idx,
                    offset,
                    size,
                    count: meta.count,
                    pointer: meta.pointer,
                    ty,
                });
                offset = next;
            }
            if offset != declared_size {
                return Err(Error::Invalid("SDNA struct size mismatch"));
            }
            structures.push(Structure {
                name: types[type_idx].clone(),
                size: declared_size,
                ty: type_idx,
                fields,
            });
        }

        if reader.pos != bytes.len() {
            return Err(Error::Invalid("trailing data in SDNA"));
        }

        let mut by_name = HashMap::with_capacity(structures.len());
        for (index, structure) in structures.iter().enumerate() {
            by_name.entry(structure.name.clone()).or_insert(index);
        }

        Ok(Self {
            endian: header.endian,
            pointer_size: header.pointer_size,
            names,
            types,
            type_sizes,
            structures,
            by_name,
        })
    }

    /// Encode the schema back to a canonical DNA1 payload using the byte order
    /// and pointer width it was parsed with.
    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.names.is_empty()
            || self.types.is_empty()
            || self.names.len() > MAX_IDS
            || self.types.len() > MAX_IDS
        {
            return Err(Error::Invalid("invalid SDNA table size"));
        }
        if self.structures.is_empty() || self.structures.len() > self.types.len() {
            return Err(Error::Invalid("invalid SDNA struct count"));
        }
        if self.type_sizes.len() != self.types.len() {
            return Err(Error::Invalid("SDNA type table length mismatch"));
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"SDNA");
        encode_strings(&mut out, self.endian, b"NAME", &self.names)?;
        encode_strings(&mut out, self.endian, b"TYPE", &self.types)?;

        out.extend_from_slice(b"TLEN");
        for &size in &self.type_sizes {
            let size = u16::try_from(size)
                .map_err(|_| Error::Invalid("SDNA type size does not fit TLEN"))?;
            put_u16(&mut out, self.endian, size);
        }
        pad4(&mut out);

        out.extend_from_slice(b"STRC");
        let struct_count = u32::try_from(self.structures.len())
            .map_err(|_| Error::Invalid("SDNA struct count overflow"))?;
        put_u32(&mut out, self.endian, struct_count);

        let mut seen_types = HashSet::with_capacity(self.structures.len());
        for structure in &self.structures {
            if structure.ty >= self.types.len() || !seen_types.insert(structure.ty) {
                return Err(Error::Invalid("invalid SDNA struct type index"));
            }
            let type_idx = u16::try_from(structure.ty)
                .map_err(|_| Error::Invalid("SDNA struct type index overflow"))?;
            let field_count = u16::try_from(structure.fields.len())
                .map_err(|_| Error::Invalid("SDNA field count overflow"))?;
            put_u16(&mut out, self.endian, type_idx);
            put_u16(&mut out, self.endian, field_count);
            for field in &structure.fields {
                if field.ty >= self.types.len() || field.name >= self.names.len() {
                    return Err(Error::Invalid("invalid SDNA field index"));
                }
                let ty = u16::try_from(field.ty)
                    .map_err(|_| Error::Invalid("SDNA field type index overflow"))?;
                let name = u16::try_from(field.name)
                    .map_err(|_| Error::Invalid("SDNA field name index overflow"))?;
                put_u16(&mut out, self.endian, ty);
                put_u16(&mut out, self.endian, name);
            }
        }
        Ok(out)
    }

    /// Structure at SDNA index `sdna`.
    pub fn structure(&self, sdna: usize) -> Option<&Structure> {
        self.structures.get(sdna)
    }

    /// SDNA index of the structure with the exact type name `name`.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    /// Field of structure `sdna` named `name`.
    ///
    /// A query without pointer or array decoration matches the member's bare
    /// identifier (so `"name"` matches `name[258]` and `"prev"` matches
    /// `*prev`); a full decorated spelling is also accepted.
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
    pub fn type_name(&self, ty: usize) -> &str {
        self.types.get(ty).map_or("", String::as_str)
    }

    /// Declared TLEN size of type index `ty`, or 0 when out of range.
    pub fn type_size(&self, ty: usize) -> usize {
        self.type_sizes.get(ty).copied().unwrap_or(0)
    }

    /// Full interned member spelling for a member-name index.
    pub fn member_name(&self, index: usize) -> &str {
        self.names.get(index).map_or("", String::as_str)
    }

    /// Full interned member spelling of `field`.
    pub fn field_name(&self, field: &Field) -> &str {
        self.member_name(field.name)
    }

    /// All structures in SDNA order.
    pub fn structures(&self) -> &[Structure] {
        &self.structures
    }

    /// Pointer width this schema was parsed with.
    pub fn pointer_size(&self) -> usize {
        self.pointer_size
    }

    /// Byte order this schema was parsed with.
    pub fn endian(&self) -> Endian {
        self.endian
    }
}

impl Field {
    /// Full interned member spelling of this field.
    pub fn name<'a>(&self, dna: &'a Dna) -> &'a str {
        dna.field_name(self)
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    endian: Endian,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(count)
            .ok_or(Error::Invalid("SDNA offset overflow"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or(Error::Invalid("truncated SDNA"))?;
        self.pos = end;
        Ok(slice)
    }

    fn u16(&mut self) -> Result<u16> {
        let bytes = self.take(2)?;
        Ok(match self.endian {
            Endian::Little => u16::from_le_bytes([bytes[0], bytes[1]]),
            Endian::Big => u16::from_be_bytes([bytes[0], bytes[1]]),
        })
    }

    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(match self.endian {
            Endian::Little => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            Endian::Big => u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        })
    }

    fn tag(&mut self, expected: &[u8; 4]) -> Result<()> {
        if self.take(4)? != expected {
            return Err(Error::Invalid("bad SDNA section tag"));
        }
        Ok(())
    }

    fn align4(&mut self) -> Result<()> {
        let pad = (4 - (self.pos & 3)) & 3;
        self.take(pad).map(|_| ())
    }

    fn strings(&mut self, tag: &[u8; 4]) -> Result<Vec<String>> {
        self.tag(tag)?;
        let count = self.u32()? as usize;
        if count == 0 || count > MAX_IDS {
            return Err(Error::Invalid("invalid SDNA string count"));
        }
        // Every string is non-empty and NUL-terminated, so one byte per
        // entry is a safe lower bound and rejects huge counts before alloc.
        if count > self.remaining() {
            return Err(Error::Invalid("SDNA string count exceeds input"));
        }
        let mut strings = Vec::with_capacity(count);
        for _ in 0..count {
            let rest = &self.bytes[self.pos..];
            let len = rest
                .iter()
                .position(|&byte| byte == 0)
                .ok_or(Error::Invalid("unterminated SDNA string"))?;
            if len == 0 {
                return Err(Error::Invalid("empty SDNA string"));
            }
            let value = std::str::from_utf8(&rest[..len])
                .map_err(|_| Error::Invalid("invalid UTF-8 in SDNA"))?;
            strings.push(value.to_owned());
            self.pos = self
                .pos
                .checked_add(len + 1)
                .ok_or(Error::Invalid("SDNA offset overflow"))?;
        }
        self.align4()?;
        Ok(strings)
    }
}

/// Parse the pointer and array decorations of a member name once per unique
/// NAME entry, rejecting malformed brackets and overflowing counts.
fn parse_member_name(name: &str) -> Result<NameMeta> {
    let pointer = name.starts_with('*') || name.starts_with("(*");
    let bytes = name.as_bytes();
    let mut count = 1usize;
    let mut index = 0usize;
    while index < bytes.len() {
        match bytes[index] {
            b'[' => {
                let mut cursor = index + 1;
                let mut digits = 0usize;
                let mut dim = 0usize;
                while cursor < bytes.len() && bytes[cursor] != b']' {
                    let byte = bytes[cursor];
                    if !byte.is_ascii_digit() {
                        return Err(Error::Invalid("invalid SDNA array dimension"));
                    }
                    dim = dim
                        .checked_mul(10)
                        .and_then(|value| value.checked_add(usize::from(byte - b'0')))
                        .ok_or(Error::Invalid("SDNA array dimension overflow"))?;
                    if dim > MAX_IDS {
                        return Err(Error::Invalid("SDNA array dimension too large"));
                    }
                    digits += 1;
                    cursor += 1;
                }
                if cursor >= bytes.len() || digits == 0 || dim == 0 {
                    return Err(Error::Invalid("invalid SDNA array dimension"));
                }
                count = count
                    .checked_mul(dim)
                    .ok_or(Error::Invalid("SDNA array count overflow"))?;
                if count > MAX_IDS {
                    return Err(Error::Invalid("SDNA array count too large"));
                }
                index = cursor + 1;
            }
            b']' => return Err(Error::Invalid("unbalanced SDNA array bracket")),
            _ => index += 1,
        }
    }
    Ok(NameMeta { count, pointer })
}

/// Bare C identifier of a decorated member spelling, e.g. `*rect[2]` -> `rect`.
fn bare_name(full: &str) -> &str {
    fn is_id(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || byte == b'_'
    }
    let bytes = full.as_bytes();
    let Some(start) = bytes.iter().position(|&byte| is_id(byte)) else {
        return "";
    };
    let rest = &full[start..];
    let end = rest
        .bytes()
        .position(|byte| !is_id(byte))
        .unwrap_or(rest.len());
    &rest[..end]
}

fn encode_strings(
    out: &mut Vec<u8>,
    endian: Endian,
    tag: &[u8; 4],
    values: &[String],
) -> Result<()> {
    if values.is_empty() || values.len() > MAX_IDS {
        return Err(Error::Invalid("invalid SDNA table size"));
    }
    out.extend_from_slice(tag);
    let count =
        u32::try_from(values.len()).map_err(|_| Error::Invalid("SDNA string count overflow"))?;
    put_u32(out, endian, count);
    for value in values {
        if value.is_empty() || value.as_bytes().contains(&0) {
            return Err(Error::Invalid("invalid SDNA string"));
        }
        out.extend_from_slice(value.as_bytes());
        out.push(0);
    }
    pad4(out);
    Ok(())
}

fn put_u16(out: &mut Vec<u8>, endian: Endian, value: u16) {
    match endian {
        Endian::Little => out.extend_from_slice(&value.to_le_bytes()),
        Endian::Big => out.extend_from_slice(&value.to_be_bytes()),
    }
}

fn put_u32(out: &mut Vec<u8>, endian: Endian, value: u32) {
    match endian {
        Endian::Little => out.extend_from_slice(&value.to_le_bytes()),
        Endian::Big => out.extend_from_slice(&value.to_be_bytes()),
    }
}

fn pad4(out: &mut Vec<u8>) {
    let pad = (4 - (out.len() & 3)) & 3;
    out.resize(out.len() + pad, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn modern_header() -> Header {
        Header::parse(b"BLENDER17-01v0503").expect("header")
    }

    fn legacy_header(little: bool, pointer_size: usize) -> Header {
        let text: &[u8] = match (little, pointer_size) {
            (true, 8) => b"BLENDER-v300",
            (true, 4) => b"BLENDER_v300",
            (false, 8) => b"BLENDER-V300",
            (false, 4) => b"BLENDER_V300",
            _ => panic!("unsupported header"),
        };
        Header::parse(text).expect("legacy header")
    }

    /// Build a small schema with nested arrays, pointers, and a function pointer.
    fn synthetic(endian: Endian, pointer: usize) -> Vec<u8> {
        let names = ["a", "mat[2][3]", "*ptr", "(*fn)()", "*ptrs[2]", "bytes[4]"];
        let types = ["char", "float", "void", "Thing"];
        let sizes: [usize; 4] = [1, 4, 0, 1 + 24 + 4 + 4 * pointer];

        let mut out = Vec::new();
        out.extend_from_slice(b"SDNA");
        out.extend_from_slice(b"NAME");
        put_u32(&mut out, endian, names.len() as u32);
        for name in names {
            out.extend_from_slice(name.as_bytes());
            out.push(0);
        }
        pad4(&mut out);
        out.extend_from_slice(b"TYPE");
        put_u32(&mut out, endian, types.len() as u32);
        for ty in types {
            out.extend_from_slice(ty.as_bytes());
            out.push(0);
        }
        pad4(&mut out);
        out.extend_from_slice(b"TLEN");
        for size in sizes {
            put_u16(&mut out, endian, size as u16);
        }
        pad4(&mut out);
        out.extend_from_slice(b"STRC");
        put_u32(&mut out, endian, 1);
        put_u16(&mut out, endian, 3); // Thing
        put_u16(&mut out, endian, 6);
        let fields: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (2, 3), (2, 4), (0, 5)];
        for (ty, name) in fields {
            put_u16(&mut out, endian, ty as u16);
            put_u16(&mut out, endian, name as u16);
        }
        out
    }

    #[test]
    fn parses_and_roundtrips_synthetic() {
        for (little, pointer) in [(true, 8), (true, 4), (false, 8), (false, 4)] {
            let endian = if little { Endian::Little } else { Endian::Big };
            let bytes = synthetic(endian, pointer);
            let header = legacy_header(little, pointer);
            let dna = Dna::parse(&bytes, header).expect("parse");
            assert_eq!(dna.encode().expect("encode"), bytes);

            let sdna = dna.find("Thing").expect("Thing");
            let structure = dna.structure(sdna).expect("structure");
            assert_eq!(structure.size, 29 + 4 * pointer);
            assert_eq!(structure.name, "Thing");
            assert_eq!(dna.type_name(structure.ty), "Thing");

            let mat = dna.field(sdna, "mat").expect("mat");
            assert_eq!(
                (mat.offset, mat.size, mat.count, mat.pointer),
                (1, 24, 6, false)
            );
            assert_eq!(dna.field(sdna, "mat[2][3]"), Some(mat));

            let ptr = dna.field(sdna, "ptr").expect("ptr");
            assert_eq!(
                (ptr.offset, ptr.size, ptr.count, ptr.pointer),
                (25, pointer, 1, true)
            );
            let func = dna.field(sdna, "fn").expect("fn");
            assert_eq!(
                (func.offset, func.size, func.count, func.pointer),
                (25 + pointer, pointer, 1, true)
            );
            let ptrs = dna.field(sdna, "ptrs").expect("ptrs");
            assert_eq!(
                (ptrs.offset, ptrs.size, ptrs.count, ptrs.pointer),
                (25 + 2 * pointer, 2 * pointer, 2, true)
            );
            let bytes_field = dna.field(sdna, "bytes").expect("bytes");
            assert_eq!(
                (
                    bytes_field.offset,
                    bytes_field.size,
                    bytes_field.count,
                    bytes_field.pointer
                ),
                (25 + 4 * pointer, 4, 4, false)
            );
        }
    }

    #[test]
    fn rejects_malicious_counts() {
        let header = modern_header();
        let bytes = synthetic(Endian::Little, 8);
        assert!(Dna::parse(&bytes, header).is_ok());

        // Huge NAME count.
        let mut bad = b"SDNA NAME".to_vec();
        put_u32(&mut bad, Endian::Little, u32::MAX);
        assert!(Dna::parse(&bad, header).is_err());

        // Huge TYPE count after a valid NAME table.
        let name_count = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let mut pos = 12;
        for _ in 0..name_count {
            while bytes[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
        pos = (pos + 3) & !3;
        let mut bad = bytes[..pos].to_vec();
        bad.extend_from_slice(b"TYPE");
        put_u32(&mut bad, Endian::Little, u32::MAX);
        assert!(Dna::parse(&bad, header).is_err());

        // Huge STRC count.
        let strc = bytes
            .windows(4)
            .position(|window| window == b"STRC")
            .expect("STRC");
        let mut bad = bytes[..strc].to_vec();
        bad.extend_from_slice(b"STRC");
        put_u32(&mut bad, Endian::Little, u32::MAX);
        assert!(Dna::parse(&bad, header).is_err());

        // Huge field count in STRC.
        let mut bad = bytes[..strc].to_vec();
        bad.extend_from_slice(b"STRC");
        put_u32(&mut bad, Endian::Little, 1);
        put_u16(&mut bad, Endian::Little, 3);
        put_u16(&mut bad, Endian::Little, u16::MAX);
        assert!(Dna::parse(&bad, header).is_err());

        // Huge array dimension in a member name.
        let needle = b"bytes[4]";
        let at = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("name");
        let replacement = b"bytes[999999999]";
        let mut bad = bytes.clone();
        bad.splice(at..at + needle.len(), replacement.iter().copied());
        assert!(Dna::parse(&bad, header).is_err());
    }

    #[test]
    fn rejects_truncation_and_layout_errors() {
        let header = modern_header();
        let bytes = synthetic(Endian::Little, 8);
        assert!(Dna::parse(&bytes[..bytes.len() - 1], header).is_err());

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(Dna::parse(&trailing, header).is_err());

        // Change declared Thing size so the field sum no longer matches.
        let tlen = bytes
            .windows(4)
            .position(|window| window == b"TLEN")
            .expect("TLEN");
        let mut bad = bytes.clone();
        let last_size = tlen + 4 + 3 * 2;
        bad[last_size] = bad[last_size].wrapping_add(1);
        assert!(Dna::parse(&bad, header).is_err());

        // Out-of-range field name index.
        let mut bad = bytes;
        let last = bad.len() - 2;
        bad[last] = 0xff;
        bad[last + 1] = 0xff;
        assert!(Dna::parse(&bad, header).is_err());
    }
}
