//! Blender 5.0+ DNA (SDNA) schema parsing and encoding (64-bit little-endian).
//!
//! The SDNA payload is a self-describing schema: interned member names,
//! interned type names, one size per type, and a layout per structure. Fields
//! store indexes into those tables rather than copied strings, so parsing a
//! large schema allocates no string per field. Pointer and function-pointer
//! members use 8-byte 64-bit pointers, and any number of nested array
//! dimensions are folded into the field's element count and total byte size.

use crate::{Endian, Error, Header, Result};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// SDNA table indices are signed shorts in Blender.
const MAX_IDS: usize = i16::MAX as usize;
const POINTER_SIZE: usize = 8;

/// Parsed SDNA schema.
#[derive(Debug, Clone)]
pub struct Dna {
    names: Vec<String>,
    types: Vec<String>,
    type_sizes: Vec<usize>,
    structures: Vec<Structure>,
    by_name: HashMap<String, usize>,
    field_indices: Vec<OnceLock<HashMap<String, usize>>>,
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
    /// True for pointers and function pointers (stored as 8-byte 64-bit pointers).
    pub pointer: bool,
    /// Index into the SDNA type table.
    pub ty: usize,
}

impl Dna {
    /// Parse a Blender 5.0+ DNA1 payload (starting with `SDNA`).
    pub fn parse(bytes: &[u8], header: Header) -> Result<Self> {
        header.validate()?;
        let mut reader = Reader { bytes, pos: 0 };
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

        for _ in 0..struct_count {
            let type_idx = reader.u16()? as usize;
            let field_count = reader.u16()? as usize;
            if type_idx >= types.len() {
                return Err(Error::Invalid("invalid SDNA struct type index"));
            }
            if !seen_types.insert(type_idx) {
                return Err(Error::Invalid("duplicate SDNA struct type index"));
            }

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
                    POINTER_SIZE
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
            names,
            types,
            type_sizes,
            structures,
            by_name,
            field_indices: vec![OnceLock::new(); struct_count],
        })
    }

    /// Encode the schema back to a canonical little-endian DNA1 payload.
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
        encode_strings(&mut out, b"NAME", &self.names)?;
        encode_strings(&mut out, b"TYPE", &self.types)?;

        out.extend_from_slice(b"TLEN");
        for &size in &self.type_sizes {
            let size = u16::try_from(size)
                .map_err(|_| Error::Invalid("SDNA type size does not fit TLEN"))?;
            out.extend_from_slice(&size.to_le_bytes());
        }
        pad4(&mut out);

        out.extend_from_slice(b"STRC");
        let struct_count = u32::try_from(self.structures.len())
            .map_err(|_| Error::Invalid("SDNA struct count overflow"))?;
        out.extend_from_slice(&struct_count.to_le_bytes());

        let mut seen_types = HashSet::with_capacity(self.structures.len());
        for structure in &self.structures {
            if structure.ty >= self.types.len() || !seen_types.insert(structure.ty) {
                return Err(Error::Invalid("invalid SDNA struct type index"));
            }
            let type_idx = u16::try_from(structure.ty)
                .map_err(|_| Error::Invalid("SDNA struct type index overflow"))?;
            let field_count = u16::try_from(structure.fields.len())
                .map_err(|_| Error::Invalid("SDNA field count overflow"))?;
            out.extend_from_slice(&type_idx.to_le_bytes());
            out.extend_from_slice(&field_count.to_le_bytes());
            for field in &structure.fields {
                if field.ty >= self.types.len() || field.name >= self.names.len() {
                    return Err(Error::Invalid("invalid SDNA field index"));
                }
                let ty = u16::try_from(field.ty)
                    .map_err(|_| Error::Invalid("SDNA field type index overflow"))?;
                let name = u16::try_from(field.name)
                    .map_err(|_| Error::Invalid("SDNA field name index overflow"))?;
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&name.to_le_bytes());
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
    pub fn field(&self, sdna: usize, name: &str) -> Option<&Field> {
        if name.is_empty() {
            return None;
        }
        let structure = self.structure(sdna)?;
        // Most schemas contain many types a scene never uses. Index a layout
        // on first access, keeping the first declaration for either spelling.
        let index = self.field_indices[sdna].get_or_init(|| {
            let mut index = HashMap::with_capacity(structure.fields.len());
            for (i, field) in structure.fields.iter().enumerate() {
                let full = self.field_name(field);
                let bare = bare_name(full);
                index.entry(full.to_owned()).or_insert(i);
                if bare != full && !bare.is_empty() {
                    index.entry(bare.to_owned()).or_insert(i);
                }
            }
            index
        });
        structure.fields.get(*index.get(name)?)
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

    /// Pointer width (always 8 for Blender 5.0+).
    pub fn pointer_size(&self) -> usize {
        POINTER_SIZE
    }

    /// Byte order (always little-endian for Blender 5.0+).
    pub fn endian(&self) -> Endian {
        Endian::Little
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
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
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
                    digits += 1;
                    cursor += 1;
                }
                if cursor >= bytes.len() || digits == 0 || dim == 0 {
                    return Err(Error::Invalid("invalid SDNA array dimension"));
                }
                count = count
                    .checked_mul(dim)
                    .ok_or(Error::Invalid("SDNA array count overflow"))?;
                index = cursor + 1;
            }
            b']' => return Err(Error::Invalid("unbalanced SDNA array bracket")),
            _ => index += 1,
        }
    }
    Ok(NameMeta { count, pointer })
}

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

fn encode_strings(out: &mut Vec<u8>, tag: &[u8; 4], values: &[String]) -> Result<()> {
    if values.is_empty() || values.len() > MAX_IDS {
        return Err(Error::Invalid("invalid SDNA table size"));
    }
    out.extend_from_slice(tag);
    let count =
        u32::try_from(values.len()).map_err(|_| Error::Invalid("SDNA string count overflow"))?;
    out.extend_from_slice(&count.to_le_bytes());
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

    fn synthetic() -> Vec<u8> {
        let names = ["a", "mat[2][3]", "*ptr", "(*fn)()", "*ptrs[2]", "bytes[4]"];
        let types = ["char", "float", "void", "Thing"];
        let sizes: [u16; 4] = [1, 4, 0, 1 + 24 + 4 + 4 * 8];

        let mut out = Vec::new();
        out.extend_from_slice(b"SDNA");
        out.extend_from_slice(b"NAME");
        out.extend_from_slice(&(names.len() as u32).to_le_bytes());
        for name in names {
            out.extend_from_slice(name.as_bytes());
            out.push(0);
        }
        pad4(&mut out);
        out.extend_from_slice(b"TYPE");
        out.extend_from_slice(&(types.len() as u32).to_le_bytes());
        for ty in types {
            out.extend_from_slice(ty.as_bytes());
            out.push(0);
        }
        pad4(&mut out);
        out.extend_from_slice(b"TLEN");
        for size in sizes {
            out.extend_from_slice(&size.to_le_bytes());
        }
        pad4(&mut out);
        out.extend_from_slice(b"STRC");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes()); // Thing
        out.extend_from_slice(&6u16.to_le_bytes());
        let fields: [(u16, u16); 6] = [(0, 0), (1, 1), (2, 2), (2, 3), (2, 4), (0, 5)];
        for (ty, name) in fields {
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&name.to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_and_roundtrips_synthetic() {
        let bytes = synthetic();
        let header = modern_header();
        let dna = Dna::parse(&bytes, header).expect("parse");
        assert_eq!(dna.encode().expect("encode"), bytes);
        assert_eq!(dna.pointer_size(), 8);
        assert_eq!(dna.endian(), Endian::Little);

        let sdna = dna.find("Thing").expect("Thing");
        let structure = dna.structure(sdna).expect("structure");
        assert_eq!(structure.size, 29 + 32);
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
            (25, 8, 1, true)
        );
        let func = dna.field(sdna, "fn").expect("fn");
        assert_eq!(
            (func.offset, func.size, func.count, func.pointer),
            (33, 8, 1, true)
        );
        let ptrs = dna.field(sdna, "ptrs").expect("ptrs");
        assert_eq!(
            (ptrs.offset, ptrs.size, ptrs.count, ptrs.pointer),
            (41, 16, 2, true)
        );
        let bytes_field = dna.field(sdna, "bytes").expect("bytes");
        assert_eq!(
            (
                bytes_field.offset,
                bytes_field.size,
                bytes_field.count,
                bytes_field.pointer
            ),
            (57, 4, 4, false)
        );
    }

    #[test]
    fn field_index_preserves_declaration_order_and_full_spellings() {
        let mut dna = Dna::parse(&synthetic(), modern_header()).unwrap();
        dna.names[5] = "ptr[4]".into();
        let bytes = dna.encode().unwrap();
        let dna = Dna::parse(&bytes, modern_header()).unwrap();
        let sdna = dna.find("Thing").unwrap();
        let fields = &dna.structure(sdna).unwrap().fields;
        assert_eq!(dna.field(sdna, "ptr[4]"), Some(&fields[5]));
        assert_eq!(dna.field(sdna, "ptr"), Some(&fields[2]));
        assert_eq!(dna.field(sdna, "*ptr"), Some(&fields[2]));
        assert_eq!(dna.field(sdna, "(*fn)()"), dna.field(sdna, "fn"));
        assert_eq!(dna.field(sdna, "ptr[3]"), None);
        assert_eq!(dna.field(sdna, ""), None);
        assert_eq!(dna.field(usize::MAX, "ptr"), None);
        assert_eq!(dna.encode().unwrap(), bytes);
    }

    #[test]
    fn rejects_malicious_counts() {
        let header = modern_header();
        let bytes = synthetic();
        assert!(Dna::parse(&bytes, header).is_ok());

        let mut bad = b"SDNA NAME".to_vec();
        bad.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(Dna::parse(&bad, header).is_err());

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
        bad.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(Dna::parse(&bad, header).is_err());

        let strc = bytes
            .windows(4)
            .position(|window| window == b"STRC")
            .expect("STRC");
        let mut bad = bytes[..strc].to_vec();
        bad.extend_from_slice(b"STRC");
        bad.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(Dna::parse(&bad, header).is_err());

        let mut bad = bytes[..strc].to_vec();
        bad.extend_from_slice(b"STRC");
        bad.extend_from_slice(&1u32.to_le_bytes());
        bad.extend_from_slice(&3u16.to_le_bytes());
        bad.extend_from_slice(&u16::MAX.to_le_bytes());
        assert!(Dna::parse(&bad, header).is_err());

        let needle = b"bytes[4]";
        let at = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("name");
        let replacement = b"bytes[999999999]";
        let mut bad = bytes;
        bad.splice(at..at + needle.len(), replacement.iter().copied());
        assert!(Dna::parse(&bad, header).is_err());
    }

    #[test]
    fn rejects_truncation_and_layout_errors() {
        let header = modern_header();
        let bytes = synthetic();
        assert!(Dna::parse(&bytes[..bytes.len() - 1], header).is_err());

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(Dna::parse(&trailing, header).is_err());

        let tlen = bytes
            .windows(4)
            .position(|window| window == b"TLEN")
            .expect("TLEN");
        let mut bad = bytes.clone();
        let last_size = tlen + 4 + 3 * 2;
        bad[last_size] = bad[last_size].wrapping_add(1);
        assert!(Dna::parse(&bad, header).is_err());

        let mut bad = bytes;
        let last = bad.len() - 2;
        bad[last] = 0xff;
        bad[last + 1] = 0xff;
        assert!(Dna::parse(&bad, header).is_err());
    }
}
