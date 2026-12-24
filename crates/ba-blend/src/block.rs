//! Blend-file block (`LargeBHead8`) header parsing and encoding for Blender 5.0+.

use crate::{Error, Header, Result};

/// One 32-byte `LargeBHead8` block header and the location of its payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Block {
    /// Four-byte block code, e.g. `b"OB\0\0"`, `b"DATA"`, or `b"DNA1"`.
    pub code: [u8; 4],
    /// Block address at save time, used to resolve pointers.
    pub old: u64,
    /// Index into the DNA struct table (`SDNAnr`).
    pub sdna: usize,
    /// Number of structs in the payload (`nr`).
    pub count: usize,
    /// Payload length in bytes.
    pub len: usize,
    /// Absolute offset of the payload in the raw file (immediately after this header).
    pub start: usize,
}

impl Block {
    /// Parse the 32-byte `LargeBHead8` block header at `offset` in `bytes`,
    /// validating that the payload lies within `bytes`.
    pub fn parse(bytes: &[u8], offset: usize, header: Header) -> Result<Self> {
        header.validate()?;
        let header_end = offset
            .checked_add(header.block_size())
            .ok_or(Error::Invalid("block header offset overflow"))?;
        let head = bytes
            .get(offset..header_end)
            .ok_or(Error::Invalid("truncated block header"))?;

        let code = take_array::<4>(head, 0)?;
        let sdna = nonneg_i32(u32::from_le_bytes(take_array::<4>(head, 4)?))?;
        let old = u64::from_le_bytes(take_array::<8>(head, 8)?);
        let len = nonneg_i64(u64::from_le_bytes(take_array::<8>(head, 16)?))?;
        let count = nonneg_i64(u64::from_le_bytes(take_array::<8>(head, 24)?))?;

        let start = header_end;
        let payload_end = start
            .checked_add(len)
            .ok_or(Error::Invalid("block payload offset overflow"))?;
        if bytes.get(start..payload_end).is_none() {
            return Err(Error::Invalid("truncated block payload"));
        }
        Ok(Self {
            code,
            old,
            sdna,
            count,
            len,
            start,
        })
    }

    /// Validate that this block's header fields fit in `LargeBHead8`.
    pub fn validate_header(&self, header: Header) -> Result<()> {
        header.validate()?;
        let _ = i32_bits(self.sdna, "struct index too large for block header")?;
        let _ = i64_bits(self.len, "block length too large for 64-bit field")?;
        let _ = i64_bits(self.count, "struct count too large for 64-bit field")?;
        Ok(())
    }

    /// Append this block's 32-byte `LargeBHead8` header bytes into `out`.
    pub fn encode_into(&self, header: Header, out: &mut Vec<u8>) -> Result<()> {
        header.validate()?;
        let sdna = i32_bits(self.sdna, "struct index too large for block header")?;
        let len = i64_bits(self.len, "block length too large for 64-bit field")?;
        let count = i64_bits(self.count, "struct count too large for 64-bit field")?;
        out.extend_from_slice(&self.code);
        out.extend_from_slice(&sdna.to_le_bytes());
        out.extend_from_slice(&self.old.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        Ok(())
    }

    /// Encode just this block's 32-byte `LargeBHead8` header bytes.
    pub fn encode(&self, header: Header) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(header.block_size());
        self.encode_into(header, &mut out)?;
        Ok(out)
    }
}

fn take_array<const N: usize>(bytes: &[u8], at: usize) -> Result<[u8; N]> {
    let end = at
        .checked_add(N)
        .ok_or(Error::Invalid("block header offset overflow"))?;
    let slice = bytes
        .get(at..end)
        .ok_or(Error::Invalid("truncated block header"))?;
    let mut out = [0u8; N];
    out.copy_from_slice(slice);
    Ok(out)
}

fn nonneg_i32(raw: u32) -> Result<usize> {
    let value = i32::try_from(raw).map_err(|_| Error::Invalid("negative 32-bit block field"))?;
    usize::try_from(value).map_err(|_| Error::Invalid("block field too large for platform"))
}

fn nonneg_i64(raw: u64) -> Result<usize> {
    let value = i64::try_from(raw).map_err(|_| Error::Invalid("negative 64-bit block field"))?;
    usize::try_from(value).map_err(|_| Error::Invalid("block field too large for platform"))
}

fn i32_bits(value: usize, message: &'static str) -> Result<u32> {
    let value = i32::try_from(value).map_err(|_| Error::Invalid(message))?;
    Ok(value as u32)
}

fn i64_bits(value: usize, message: &'static str) -> Result<u64> {
    let value = i64::try_from(value).map_err(|_| Error::Invalid(message))?;
    Ok(value as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Endian;

    fn assert_invalid<T: std::fmt::Debug>(result: Result<T>) {
        assert!(matches!(result, Err(Error::Invalid(_))));
    }

    fn sample(code: [u8; 4], old: u64, sdna: usize, count: usize, len: usize) -> Block {
        Block {
            code,
            old,
            sdna,
            count,
            len,
            start: 0,
        }
    }

    #[test]
    fn parses_and_encodes_modern_large_block() {
        let header = Header::parse(b"BLENDER17-01v0503").unwrap();
        let block = sample(*b"OB\0\0", 0x1122_3344_5566_7788, 12, 3, 5);
        let encoded = block.encode(header).unwrap();
        assert_eq!(
            encoded,
            [
                b'O', b'B', 0, 0, // code
                12, 0, 0, 0, // sdna (int32)
                0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // old
                5, 0, 0, 0, 0, 0, 0, 0, // len (int64)
                3, 0, 0, 0, 0, 0, 0, 0, // count (int64)
            ]
        );

        let mut file = header.encode().unwrap();
        file.extend_from_slice(b"padding");
        let offset = file.len();
        file.extend_from_slice(&encoded);
        file.extend_from_slice(b"hello");
        let parsed = Block::parse(&file, offset, header).unwrap();
        assert_eq!(
            parsed,
            Block {
                start: offset + 32,
                ..block
            }
        );
    }

    #[test]
    fn accepts_zero_length_payload_at_eof() {
        let header = Header::parse(b"BLENDER17-01v0503").unwrap();
        let block = sample(*b"ENDB", 0, 0, 0, 0);
        let file = block.encode(header).unwrap();
        let parsed = Block::parse(&file, 0, header).unwrap();
        assert_eq!(parsed.len, 0);
        assert_eq!(parsed.start, file.len());
        assert_eq!(parsed.code, *b"ENDB");

        let nonempty = sample(*b"DATA", 0, 0, 1, 2);
        let mut file = nonempty.encode(header).unwrap();
        file.extend_from_slice(b"x");
        assert_invalid(Block::parse(&file, 0, header));
    }

    #[test]
    fn rejects_truncated_headers_and_payloads() {
        let header = Header::parse(b"BLENDER17-01v0503").unwrap();
        let block = sample(*b"DATA", 1, 2, 1, 4);
        let encoded = block.encode(header).unwrap();
        for cut in 0..encoded.len() {
            assert_invalid(Block::parse(&encoded[..cut], 0, header));
        }
        let mut file = encoded.clone();
        file.extend_from_slice(b"abc");
        assert_invalid(Block::parse(&file, 0, header));
        file.extend_from_slice(b"d");
        assert_invalid(Block::parse(&file, file.len() + 1, header));
        assert_invalid(Block::parse(&file, usize::MAX, header));
        let zero = sample(*b"ENDB", 0, 0, 0, 0);
        let zero_encoded = zero.encode(header).unwrap();
        assert_invalid(Block::parse(&zero_encoded, 1, header));
    }

    #[test]
    fn rejects_negative_signed_fields_on_parse() {
        let modern = Header::parse(b"BLENDER17-01v0503").unwrap();
        let base = sample(*b"DATA", 7, 2, 1, 0).encode(modern).unwrap();
        for (_start, end) in [(4usize, 8usize), (16, 24), (24, 32)] {
            let mut raw = base.clone();
            raw[end - 1] |= 0x80;
            assert_invalid(Block::parse(&raw, 0, modern));
        }
    }

    #[test]
    fn encode_and_parse_reject_legacy_or_invalid_headers() {
        let modern = Header::parse(b"BLENDER17-01v0503").unwrap();
        let too_big_i32 = (i32::MAX as usize) + 1;
        assert_invalid(sample(*b"DATA", 0, too_big_i32, 1, 0).encode(modern));
        if let Ok(too_big_i64) = usize::try_from((i64::MAX as u64) + 1) {
            assert_invalid(sample(*b"DATA", 0, 1, 1, too_big_i64).encode(modern));
            assert_invalid(sample(*b"DATA", 0, 1, too_big_i64, 0).encode(modern));
        }

        for bad_header in [
            Header {
                endian: Endian::Little,
                pointer_size: 4,
                version: 503,
                large: true,
            },
            Header {
                endian: Endian::Big,
                pointer_size: 8,
                version: 503,
                large: true,
            },
            Header {
                endian: Endian::Little,
                pointer_size: 8,
                version: 403,
                large: false,
            },
        ] {
            assert_invalid(sample(*b"DATA", 0, 0, 1, 0).encode(bad_header));
            assert_invalid(Block::parse(&[0u8; 32], 0, bad_header));
        }
    }

    #[test]
    fn parse_never_scans_or_accepts_trailing_garbage_for_boundary() {
        let header = Header::parse(b"BLENDER17-01v0503").unwrap();
        let block = sample(*b"DATA", 0x10, 1, 2, 3);
        let encoded = block.encode(header).unwrap();
        let mut file = encoded;
        file.extend_from_slice(b"xyz");
        let parsed = Block::parse(&file, 0, header).unwrap();
        assert_eq!(parsed.len, 3);
        assert_eq!(parsed.start, 32);
        assert_eq!(parsed.code, *b"DATA");
    }
}
