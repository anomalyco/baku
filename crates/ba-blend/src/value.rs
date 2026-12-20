//! Checked, borrowed SDNA field views. Dotted paths descend through inline
//! structs only. Use `follow` to explicitly cross a pointer.
use crate::{Blend, Block, Header};
use std::collections::HashSet;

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
    pub(crate) fn new(file: &'a Blend<'a>, b: &Block, i: usize) -> Option<Self> {
        if b.sdna == 0 {
            return None;
        }
        let st = file.dna().structure(b.sdna)?;
        let offset = i.checked_mul(st.size)?;
        let data = file.payload(b).get(offset..)?.get(..st.size)?;
        Some(Self {
            file,
            old: b.old,
            start: b.start,
            offset,
            data,
            ty: &st.name,
            count: 1,
            pointer: false,
        })
    }
    pub(crate) fn block_start(self) -> usize {
        self.start
    }
    /// Owning stream. Serialized addresses are meaningful only in this file.
    pub fn file(self) -> &'a Blend<'a> {
        self.file
    }

    pub(crate) fn is_pointer(self) -> bool {
        self.pointer
    }
    pub fn old(self) -> u64 {
        self.old
    }
    pub fn offset(self) -> usize {
        self.offset
    }
    pub fn ty(self) -> &'a str {
        self.ty
    }
    pub fn bytes(self) -> &'a [u8] {
        self.data
    }
    pub fn header(self) -> Header {
        self.file.header()
    }
    pub fn field(mut self, name: &str) -> Option<Self> {
        let dna = self.file.dna();
        if name.is_empty() {
            return Some(self);
        }
        for segment in name.split('.') {
            if self.pointer {
                return None;
            }
            let f = dna.field(dna.find(self.ty)?, segment)?;
            self.data = self.data.get(f.offset..)?.get(..f.size)?;
            self.offset += f.offset;
            self.count = f.count;
            self.ty = dna.type_name(f.ty);
            self.pointer = f.pointer;
        }
        Some(self)
    }
    pub fn at(self, index: usize) -> Option<Self> {
        if index >= self.count {
            return None;
        }
        let size = self.data.len() / self.count;
        let start = size * index;
        Some(Self {
            offset: self.offset + start,
            data: self.data.get(start..start + size)?,
            count: 1,
            ..self
        })
    }
    fn address(self, bytes: &[u8]) -> Option<u64> {
        let h = self.header();
        match h.pointer_size {
            4 => Some(h.endian.u32(bytes.get(..4)?.try_into().ok()?) as u64),
            _ => Some(h.endian.u64(bytes.get(..8)?.try_into().ok()?)),
        }
    }
    pub fn ptr(self, name: &str) -> u64 {
        self.field(name)
            .filter(|v| v.pointer)
            .and_then(|v| v.address(v.data))
            .unwrap_or_default()
    }
    /// Scalar accessors default to zero for fields absent in this file version.
    pub fn int(self, name: &str) -> i64 {
        let Some(v) = self
            .field(name)
            .filter(|v| !v.pointer)
            .and_then(|v| v.at(0))
        else {
            return 0;
        };
        let e = self.header().endian;
        let unsigned = v.ty.starts_with('u') || matches!(v.ty, "bool" | "char");
        match v.data.len() {
            1 if unsigned => v.data[0] as i64,
            1 => v.data[0] as i8 as i64,
            2 => {
                let x = e.u16(v.data.try_into().unwrap());
                if unsigned { x as i64 } else { x as i16 as i64 }
            }
            4 => {
                let x = e.u32(v.data.try_into().unwrap());
                if unsigned { x as i64 } else { x as i32 as i64 }
            }
            8 => e.u64(v.data.try_into().unwrap()) as i64,
            _ => 0,
        }
    }
    pub fn float(self, name: &str) -> f32 {
        self.floats::<1>(name)[0]
    }
    pub fn floats<const N: usize>(self, name: &str) -> [f32; N] {
        let mut out = [0.; N];
        if let Some(v) = self.field(name).filter(|v| !v.pointer) {
            for (x, chunk) in out.iter_mut().zip(v.data.as_chunks::<4>().0) {
                *x = self.header().endian.f32(*chunk);
            }
        }
        out
    }
    /// Bound C strings before scanning or copying them into typed snapshots.
    /// A reference to a shared payload must not make each FCurve or socket
    /// clone that entire payload. Longer strings remain available via data().
    pub fn string(self, name: &str) -> &'a str {
        let Some(v) = self.field(name) else { return "" };
        let data = if v.pointer {
            v.data("").unwrap_or_default()
        } else {
            v.data
        };
        const MAX_TEXT: usize = 1024;
        let prefix = &data[..data.len().min(MAX_TEXT + 1)];
        let len = prefix.iter().position(|&x| x == 0).unwrap_or(prefix.len());
        if len > MAX_TEXT {
            return "";
        }
        std::str::from_utf8(&prefix[..len]).unwrap_or_default()
    }
    pub fn id_name(self) -> &'a str {
        self.string(if self.ty == "ID" { "name" } else { "id.name" })
            .get(2..)
            .unwrap_or_default()
    }
    /// Resolve an address in this ID's DATA namespace.
    pub fn block(self, old: u64) -> Option<&'a Block> {
        self.file.local_data(self.start, old)
    }
    pub fn get(self, old: u64) -> Option<Self> {
        Self::new(self.file, self.file.resolve(self.start, old)?, 0)
    }
    pub fn follow(self, name: &str) -> Option<Self> {
        let field = self.field(name)?;
        let old = field.ptr("");
        if let Some(b) = self.file.global(old)
            && let Some(target) = Self::new(self.file, b, 0)
            && (target.ty() == field.ty || field.ty == "ID" || target.ty() == "ID")
        {
            return Some(target);
        }
        self.get(old)
    }
    pub fn data(self, name: &str) -> Option<&'a [u8]> {
        Some(
            self.file
                .payload(self.file.local_data(self.start, self.ptr(name))?),
        )
    }
    pub fn array(self, name: &str) -> impl Iterator<Item = Self> {
        self.file
            .local_data(self.start, self.ptr(name))
            .into_iter()
            .filter(|b| b.sdna != 0)
            .flat_map(move |b| (0..b.count).filter_map(move |i| Self::new(self.file, b, i)))
    }
    pub fn pointers(self, name: &str) -> impl Iterator<Item = u64> {
        self.data(name)
            .unwrap_or_default()
            .chunks_exact(self.header().pointer_size)
            .filter_map(move |b| self.address(b))
    }
    pub fn list(self, name: &str) -> impl Iterator<Item = Self> {
        let mut next = self.field(name).and_then(|v| v.follow("first"));
        let mut seen = HashSet::new();
        std::iter::from_fn(move || {
            let item = next.take()?;
            if !seen.insert(item.old) {
                return None;
            }
            // Link can be embedded as the first member of a derived struct.
            next = item.address(item.data).and_then(|old| item.get(old));
            Some(item)
        })
    }
}
