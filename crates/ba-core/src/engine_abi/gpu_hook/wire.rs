//! BGPU v1 packed little-endian binary wire codec for the GPU solver hook.
//!
//! Every non-empty request and response message starts with the 8-byte header
//! `magic: u32 = 0x55504742`, `version: u32 = 1`. All integers and IEEE-754
//! floats are little-endian with zero padding.

use anyhow::{Result, anyhow};

pub(super) const MAGIC: u32 = 0x5550_4742;
pub(super) const VERSION: u32 = 1;

/// Validate an element count against an element size and return the exact byte
/// length, rejecting multiplication or `usize` conversion overflow.
pub(super) fn check_count(count: u64, elem_bytes: usize) -> Result<usize> {
    let elem_bytes = u64::try_from(elem_bytes)
        .map_err(|_| anyhow!("BGPU element size {elem_bytes} exceeds u64"))?;
    let bytes = count
        .checked_mul(elem_bytes)
        .ok_or_else(|| anyhow!("BGPU length overflow: {count} * {elem_bytes}"))?;
    usize::try_from(bytes).map_err(|_| anyhow!("BGPU length {bytes} exceeds usize"))
}

/// BGPU v1 message writer.
#[allow(dead_code)]
pub(super) struct Writer {
    buf: Vec<u8>,
}

#[allow(dead_code)]
impl Writer {
    pub(super) fn new_with_header() -> Self {
        let mut buf = Vec::with_capacity(16);
        buf.extend_from_slice(&MAGIC.to_le_bytes());
        buf.extend_from_slice(&VERSION.to_le_bytes());
        Self { buf }
    }

    pub(super) fn push_u8(&mut self, value: u8) {
        self.buf.push(value);
    }

    pub(super) fn push_bool(&mut self, value: bool) {
        self.push_u8(u8::from(value));
    }

    pub(super) fn push_u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    pub(super) fn push_u64(&mut self, value: u64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    pub(super) fn push_f32(&mut self, value: f32) {
        self.push_u32(value.to_bits());
    }

    pub(super) fn push_f64(&mut self, value: f64) {
        self.push_u64(value.to_bits());
    }

    pub(super) fn push_str(&mut self, value: &str) {
        let bytes = value.as_bytes();
        self.push_u64(u64::try_from(bytes.len()).expect("BGPU string length fits u64"));
        self.buf.extend_from_slice(bytes);
    }

    pub(super) fn push_f32x2(&mut self, value: [f32; 2]) {
        for component in value {
            self.push_f32(component);
        }
    }

    pub(super) fn push_f32x3(&mut self, value: [f32; 3]) {
        for component in value {
            self.push_f32(component);
        }
    }

    pub(super) fn push_f32x4(&mut self, value: [f32; 4]) {
        for component in value {
            self.push_f32(component);
        }
    }

    pub(super) fn push_u32x3(&mut self, value: [u32; 3]) {
        for component in value {
            self.push_u32(component);
        }
    }

    pub(super) fn push_u32_slice(&mut self, values: &[u32]) {
        self.push_u64(u64::try_from(values.len()).expect("BGPU slice length fits u64"));
        for &value in values {
            self.push_u32(value);
        }
    }

    pub(super) fn into_vec(self) -> Vec<u8> {
        self.buf
    }
}

/// BGPU v1 message reader.
#[allow(dead_code)]
pub(super) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[allow(dead_code)]
impl<'a> Reader<'a> {
    pub(super) fn new_with_header(data: &'a [u8]) -> Result<Self> {
        if data.len() < 8 {
            return Err(anyhow!("truncated BGPU header"));
        }
        let magic = u32::from_le_bytes(data[0..4].try_into().unwrap());
        if magic != MAGIC {
            return Err(anyhow!("bad BGPU magic 0x{magic:08x}"));
        }
        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(anyhow!("unsupported BGPU version {version}"));
        }
        Ok(Self { data, pos: 8 })
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let remaining = self.data.len() - self.pos;
        if len > remaining {
            return Err(anyhow!(
                "truncated BGPU payload: need {len} bytes, {remaining} remaining"
            ));
        }
        let start = self.pos;
        let end = start + len;
        self.pos = end;
        Ok(&self.data[start..end])
    }

    /// Bytes not yet consumed by this reader.
    pub(super) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Read a length-prefixed element count and validate that the full element
    /// payload is present in the remaining bytes before any allocation.
    pub(super) fn read_count(&mut self, elem_bytes: usize) -> Result<usize> {
        if elem_bytes == 0 {
            return Err(anyhow!("BGPU element size must be non-zero"));
        }
        let count = self.read_u64()?;
        let bytes = check_count(count, elem_bytes)?;
        if bytes > isize::MAX as usize {
            return Err(anyhow!("BGPU payload length {bytes} exceeds isize::MAX"));
        }
        let remaining = self
            .data
            .len()
            .checked_sub(self.pos)
            .ok_or_else(|| anyhow!("BGPU reader position exceeds payload"))?;
        if bytes > remaining {
            return Err(anyhow!(
                "truncated BGPU payload: need {bytes} bytes, {remaining} remaining"
            ));
        }
        Ok(bytes / elem_bytes)
    }

    pub(super) fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn read_bool(&mut self) -> Result<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(anyhow!("invalid BGPU bool byte {other}")),
        }
    }

    pub(super) fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
    }

    pub(super) fn read_u64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
    }

    pub(super) fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    pub(super) fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    pub(super) fn read_str(&mut self) -> Result<String> {
        let len = self.read_count(1)?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|err| anyhow!("invalid BGPU UTF-8 string: {err}"))
    }

    pub(super) fn read_opt_f64(&mut self) -> Result<Option<f64>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_f64()?)),
            other => Err(anyhow!("invalid BGPU option tag {other}")),
        }
    }

    pub(super) fn read_f32x2(&mut self) -> Result<[f32; 2]> {
        Ok([self.read_f32()?, self.read_f32()?])
    }

    pub(super) fn read_f32x3(&mut self) -> Result<[f32; 3]> {
        Ok([self.read_f32()?, self.read_f32()?, self.read_f32()?])
    }

    pub(super) fn read_f32x4(&mut self) -> Result<[f32; 4]> {
        Ok([
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ])
    }

    pub(super) fn read_u32x3(&mut self) -> Result<[u32; 3]> {
        Ok([self.read_u32()?, self.read_u32()?, self.read_u32()?])
    }

    pub(super) fn read_u32_vec(&mut self) -> Result<Vec<u32>> {
        let count = self.read_count(4)?;
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| anyhow!("BGPU u32 vector length overflow"))?;
        let raw = self.take(bytes)?;
        let mut out = Vec::with_capacity(count);
        let (chunks, _) = raw.as_chunks::<4>();
        for chunk in chunks {
            out.push(u32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    pub(super) fn finish(self) -> Result<()> {
        if self.pos != self.data.len() {
            return Err(anyhow!(
                "trailing bytes after BGPU payload: {} unconsumed",
                self.data.len() - self.pos
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_with_count(count: u64) -> Vec<u8> {
        let mut bytes = MAGIC.to_le_bytes().to_vec();
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes
    }

    #[test]
    fn read_count_rejects_huge_count_without_panicking() {
        let bytes = header_with_count(1u64 << 60);
        let mut reader = Reader::new_with_header(&bytes).unwrap();
        assert!(reader.read_count(4).is_err());
        let mut reader = Reader::new_with_header(&bytes).unwrap();
        assert!(reader.read_u32_vec().is_err());
        let mut reader = Reader::new_with_header(&bytes).unwrap();
        assert!(reader.read_str().is_err());
    }
}
