//! Canonical little-endian encoding. Never cast native structs to bytes.
use crate::{Error, H, NULL, require};
use std::sync::LazyLock;

pub const MAX_ENTRIES: usize = 16_777_216;
pub const MAX_BYTES: u64 = 64 << 30;
pub const HEADER: usize = 128;
pub const ENTRY: usize = 64;
pub const RAW_STRIDES: [u32; 10] = [1, 2, 4, 4, 4, 8, 12, 16, 12, 48];
pub static SCHEMA: LazyLock<H> = LazyLock::new(|| {
    let mut h = blake3::Hasher::new();
    h.update(
        b"BSG1/v1/LE/Zup/metres/linear/affine3x4/triangles/slots-id/attrs80/motion/graph/options0",
    );
    h.update(crate::types::LAYOUT.as_bytes());
    h.update(crate::shader::REGISTRY.as_bytes());
    h.finalize().into()
});

pub(crate) trait Codec: Sized {
    fn put(&self, b: &mut Vec<u8>);
    fn read(c: &mut &[u8]) -> Result<Self, Error>;
    fn encode(&self) -> Vec<u8> {
        let mut b = Vec::new();
        self.put(&mut b);
        b
    }
    fn decode(mut c: &[u8]) -> Result<Self, Error> {
        let result = Self::read(&mut c)?;
        require(c.is_empty(), "trailing bytes")?;
        Ok(result)
    }
}

pub(crate) fn take<'a>(c: &mut &'a [u8], n: usize) -> Result<&'a [u8], Error> {
    let (a, b) = c.split_at_checked(n).ok_or(Error::Size)?;
    *c = b;
    Ok(a)
}
macro_rules! number {
    ($($t:ty),*)=>{$(
        impl Codec for $t {
            fn put(&self,b:&mut Vec<u8>){ b.extend(self.to_le_bytes()) }
            fn read(c:&mut &[u8])->Result<Self,Error>{
                Ok(Self::from_le_bytes(take(c,size_of::<Self>())?.try_into().unwrap()))
            }
        }
    )*};
}
number!(u8, u16, u32, i32, u64);

impl Codec for f32 {
    fn put(&self, b: &mut Vec<u8>) {
        (if *self == 0. { 0 } else { self.to_bits() }).put(b)
    }
    fn read(c: &mut &[u8]) -> Result<Self, Error> {
        let bits = u32::read(c)?;
        let f = Self::from_bits(bits);
        require(f.is_finite() && bits != 0x8000_0000, "noncanonical float")?;
        Ok(f)
    }
}
impl<T: Codec + Copy + Default, const N: usize> Codec for [T; N] {
    fn put(&self, b: &mut Vec<u8>) {
        for x in self {
            x.put(b)
        }
    }
    fn read(c: &mut &[u8]) -> Result<Self, Error> {
        let mut v = [T::default(); N];
        for x in &mut v {
            *x = T::read(c)?
        }
        Ok(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub hash: H,
    pub kind: u16,
    pub format: u16,
    pub stride: u32,
    pub count: u64,
    pub byte_len: u64,
}

impl Entry {
    pub(crate) fn check(&self) -> Result<(), Error> {
        let (format, stride) = match self.kind {
            2 => (1, 48),
            5 => (1, 80),
            13 => (
                self.format,
                *RAW_STRIDES
                    .get(
                        usize::from(self.format)
                            .checked_sub(1)
                            .ok_or(Error::Invalid("format"))?,
                    )
                    .ok_or(Error::Invalid("raw format"))?,
            ),
            1..=17 => (1, 1),
            _ => return Err(Error::Invalid("kind")),
        };
        require(
            self.hash != NULL && (format, stride) == (self.format, self.stride),
            "format/stride",
        )?;
        if self.count > i32::MAX as u64
            || self.count.checked_mul(u64::from(self.stride)) != Some(self.byte_len)
        {
            return Err(Error::Size);
        }
        Ok(())
    }
    pub(crate) fn put(&self, b: &mut Vec<u8>) {
        self.hash.put(b);
        self.kind.put(b);
        self.format.put(b);
        self.stride.put(b);
        self.count.put(b);
        self.byte_len.put(b);
        0u64.put(b);
    }
}

const RAYON_HASH_BYTES: usize = 1 << 16;

pub(crate) fn update_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    if bytes.len() >= RAYON_HASH_BYTES {
        hasher.update_rayon(bytes);
    } else {
        hasher.update(bytes);
    }
}

pub fn slab_hash(kind: u16, format: u16, stride: u32, count: u64, bytes: &[u8]) -> H {
    let mut hasher = slab_hasher(kind, format, stride, count, bytes.len() as u64);
    update_bytes(&mut hasher, bytes);
    hasher.finalize().into()
}

pub fn slab_hasher(
    kind: u16,
    format: u16,
    stride: u32,
    count: u64,
    len: u64,
) -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(b"BSG1/slab")
        .update(&*SCHEMA)
        .update(&kind.to_le_bytes())
        .update(&format.to_le_bytes())
        .update(&stride.to_le_bytes())
        .update(&count.to_le_bytes())
        .update(&len.to_le_bytes());
    h
}

fn table_hash(bytes: &[u8]) -> H {
    let mut h = blake3::Hasher::new();
    h.update(b"BSG1/table")
        .update(&bytes[..96])
        .update(&bytes[HEADER..]);
    h.finalize().into()
}

pub(crate) fn descriptor(
    revision: u64,
    root: H,
    entries: impl ExactSizeIterator<Item = Entry>,
) -> Vec<u8> {
    let mut b = Vec::with_capacity(HEADER + ENTRY * entries.len());
    b.extend(b"BSG1");
    1u16.put(&mut b);
    0u16.put(&mut b);
    0u64.put(&mut b);
    revision.put(&mut b);
    (entries.len() as u32).put(&mut b);
    64u32.put(&mut b);
    root.put(&mut b);
    SCHEMA.put(&mut b);
    NULL.put(&mut b);
    for e in entries {
        e.put(&mut b)
    }
    let hash = table_hash(&b);
    b[96..128].copy_from_slice(&hash);
    b
}

pub fn parse(bytes: &[u8]) -> Result<(u64, H, Vec<Entry>), Error> {
    let mut c = bytes;
    require(
        take(&mut c, 4)? == b"BSG1" && u32::read(&mut c)? == 1 && u64::read(&mut c)? == 0,
        "header/capabilities",
    )?;
    let rev = u64::read(&mut c)?;
    let n = u32::read(&mut c)? as usize;
    if n == 0 || n > MAX_ENTRIES || bytes.len() != HEADER + ENTRY * n {
        return Err(Error::Size);
    }
    require(u32::read(&mut c)? == 64, "entry size")?;
    let root = H::read(&mut c)?;
    require(H::read(&mut c)? == *SCHEMA, "schema")?;
    if H::read(&mut c)? != table_hash(bytes) {
        return Err(Error::Digest);
    }
    let mut entries = Vec::with_capacity(n);
    let mut prev = NULL;
    let mut total = 0u64;
    for _ in 0..n {
        let e = Entry {
            hash: H::read(&mut c)?,
            kind: u16::read(&mut c)?,
            format: u16::read(&mut c)?,
            stride: u32::read(&mut c)?,
            count: u64::read(&mut c)?,
            byte_len: u64::read(&mut c)?,
        };
        require(
            e.hash > prev && u64::read(&mut c)? == 0,
            "table order/reserved",
        )?;
        e.check()?;
        total = total
            .checked_add(e.byte_len)
            .filter(|&t| t <= MAX_BYTES)
            .ok_or(Error::Size)?;
        prev = e.hash;
        entries.push(e);
    }
    Ok((rev, root, entries))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_slab_hash_matches_scalar_digest() {
        let bytes: Vec<u8> = (0..300_000usize).map(|i| (i * 131 + 7) as u8).collect();
        let parallel = slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
        let scalar: H = slab_hasher(13, 1, 1, bytes.len() as u64, bytes.len() as u64)
            .update(&bytes)
            .finalize()
            .into();
        assert_eq!(parallel, scalar);
    }
}
