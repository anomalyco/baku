//! Blend-file block (`BHead`) header parsing and encoding.

use crate::{Error, Header, Result};

/// One block header and the location of its payload.
///
/// The layout on disk follows the file header: 20-byte `BHead4` for 32-bit
/// classic files, 24-byte `SmallBHead8` for 64-bit classic files, and 32-byte
/// `LargeBHead8` for v1 files.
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
    /// Parse the block header at `offset` in `bytes`, validating that the
    /// payload lies within `bytes`.
    ///
    /// `offset` is the absolute start of the `BHead` and `bytes` is the whole
    /// uncompressed file. No scanning is performed; malformed sizes, negative
    /// signed fields, arithmetic overflow, and truncation are rejected.
    pub fn parse(bytes: &[u8], offset: usize, header: Header) -> Result<Self> {
        if header.pointer_size != 4 && header.pointer_size != 8 {
            return Err(Error::Invalid("invalid blend pointer size"));
        }
        let header_end = offset
            .checked_add(header.block_size())
            .ok_or(Error::Invalid("block header offset overflow"))?;
        let head = bytes
            .get(offset..header_end)
            .ok_or(Error::Invalid("truncated block header"))?;
        let endian = header.endian;
        let u32_at = |at: usize| -> Result<u32> { Ok(endian.u32(take_array::<4>(head, at)?)) };
        let u64_at = |at: usize| -> Result<u64> { Ok(endian.u64(take_array::<8>(head, at)?)) };
        let mut code = take_array::<4>(head, 0)?;
        // Legacy two-letter IDs occupy the low half of a native int.
        if endian == crate::Endian::Big && code[..2] == [0, 0] {
            code.rotate_left(2)
        }

        let (old, sdna, len, count) = if header.pointer_size == 4 {
            let len = nonneg_i32(u32_at(4)?)?;
            let old = u64::from(u32_at(8)?);
            let sdna = nonneg_i32(u32_at(12)?)?;
            let count = nonneg_i32(u32_at(16)?)?;
            (old, sdna, len, count)
        } else if header.large {
            let sdna = nonneg_i32(u32_at(4)?)?;
            let old = u64_at(8)?;
            let len = nonneg_i64(u64_at(16)?)?;
            let count = nonneg_i64(u64_at(24)?)?;
            (old, sdna, len, count)
        } else {
            let len = nonneg_i32(u32_at(4)?)?;
            let old = u64_at(8)?;
            let sdna = nonneg_i32(u32_at(16)?)?;
            let count = nonneg_i32(u32_at(20)?)?;
            (old, sdna, len, count)
        };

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

    /// Encode just this block's header bytes in the layout selected by `header`.
    ///
    /// The payload is not included. Fields that do not fit the header layout
    /// (such as a 64-bit `old` in a 32-bit file, or negative-sized `int32`
    /// fields) are rejected with an error.
    pub fn encode(&self, header: Header) -> Result<Vec<u8>> {
        if header.pointer_size != 4 && header.pointer_size != 8 {
            return Err(Error::Invalid("invalid blend pointer size"));
        }
        let endian = header.endian;
        let mut code = self.code;
        if endian == crate::Endian::Big && code[2..] == [0, 0] {
            code.rotate_right(2)
        }
        if header.pointer_size == 4 {
            let len = i32_bits(self.len, "block length too large for 32-bit header")?;
            let old = u32::try_from(self.old)
                .map_err(|_| Error::Invalid("pointer does not fit 32-bit block header"))?;
            let sdna = i32_bits(self.sdna, "struct index too large for block header")?;
            let count = i32_bits(self.count, "struct count too large for 32-bit header")?;
            let mut out = Vec::with_capacity(header.block_size());
            out.extend_from_slice(&code);
            out.extend_from_slice(&endian.put_u32(len));
            out.extend_from_slice(&endian.put_u32(old));
            out.extend_from_slice(&endian.put_u32(sdna));
            out.extend_from_slice(&endian.put_u32(count));
            return Ok(out);
        }
        if header.large {
            let sdna = i32_bits(self.sdna, "struct index too large for block header")?;
            let len = i64_bits(self.len, "block length too large for 64-bit field")?;
            let count = i64_bits(self.count, "struct count too large for 64-bit field")?;
            let mut out = Vec::with_capacity(header.block_size());
            out.extend_from_slice(&code);
            out.extend_from_slice(&endian.put_u32(sdna));
            out.extend_from_slice(&endian.put_u64(self.old));
            out.extend_from_slice(&endian.put_u64(len));
            out.extend_from_slice(&endian.put_u64(count));
            return Ok(out);
        }
        let len = i32_bits(self.len, "block length too large for 64-bit classic header")?;
        let sdna = i32_bits(self.sdna, "struct index too large for block header")?;
        let count = i32_bits(
            self.count,
            "struct count too large for 64-bit classic header",
        )?;
        let mut out = Vec::with_capacity(header.block_size());
        out.extend_from_slice(&code);
        out.extend_from_slice(&endian.put_u32(len));
        out.extend_from_slice(&endian.put_u64(self.old));
        out.extend_from_slice(&endian.put_u32(sdna));
        out.extend_from_slice(&endian.put_u32(count));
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
    fn parses_classic_32_and_64_both_endians() {
        let headers = [
            Header::parse(b"BLENDER_v402").unwrap(),
            Header::parse(b"BLENDER_V305").unwrap(),
            Header::parse(b"BLENDER-v403").unwrap(),
            Header::parse(b"BLENDER-V404").unwrap(),
        ];
        for header in headers {
            let block = sample(*b"ME\0\0", 0x1234_5678, 7, 2, 4);
            let encoded = block.encode(header).unwrap();
            assert_eq!(encoded.len(), header.block_size());
            let mut file = vec![0xAA; 5];
            let offset = file.len();
            file.extend_from_slice(&encoded);
            file.extend_from_slice(b"data");
            let parsed = Block::parse(&file, offset, header).unwrap();
            assert_eq!(
                parsed,
                Block {
                    start: offset + header.block_size(),
                    ..block
                }
            );
        }
    }

    #[test]
    fn classic_32_big_endian_layout_is_exact() {
        let header = Header::parse(b"BLENDER_V305").unwrap();
        let block = sample(*b"ME\0\0", 0xA1B2_C3D4, 7, 2, 3);
        let encoded = block.encode(header).unwrap();
        assert_eq!(
            encoded,
            [
                0, 0, b'M', b'E', // code
                0, 0, 0, 3, // len (int32 BE)
                0xA1, 0xB2, 0xC3, 0xD4, // old (uint32 BE)
                0, 0, 0, 7, // sdna (int32 BE)
                0, 0, 0, 2, // count (int32 BE)
            ]
        );
        let mut file = encoded;
        file.extend_from_slice(b"abc");
        let parsed = Block::parse(&file, 0, header).unwrap();
        assert_eq!(parsed, Block { start: 20, ..block });
    }

    #[test]
    fn classic_64_big_endian_layout_is_exact() {
        let header = Header::parse(b"BLENDER-V404").unwrap();
        let block = sample(*b"DATA", 0x0102_0304_0506_0708, 9, 1, 2);
        let encoded = block.encode(header).unwrap();
        assert_eq!(
            encoded,
            [
                b'D', b'A', b'T', b'A', // code
                0, 0, 0, 2, // len (int32 BE)
                1, 2, 3, 4, 5, 6, 7, 8, // old (uint64 BE)
                0, 0, 0, 9, // sdna (int32 BE)
                0, 0, 0, 1, // count (int32 BE)
            ]
        );
    }

    #[test]
    fn accepts_zero_length_payload_at_eof() {
        let header = Header::parse(b"BLENDER17-01v0503").unwrap();
        let block = sample(*b"ENDB", 0, 0, 0, 0);
        let mut file = block.encode(header).unwrap();
        let parsed = Block::parse(&file, 0, header).unwrap();
        assert_eq!(parsed.len, 0);
        assert_eq!(parsed.start, file.len());
        assert_eq!(parsed.code, *b"ENDB");
        // A non-empty payload with no bytes after the header must fail.
        file.extend_from_slice(b"x");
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
        // Header truncated at every shorter prefix.
        for cut in 0..encoded.len() {
            assert_invalid(Block::parse(&encoded[..cut], 0, header));
        }
        // Complete header, payload one byte short.
        let mut file = encoded.clone();
        file.extend_from_slice(b"abc");
        assert_invalid(Block::parse(&file, 0, header));
        // Offset beyond EOF and arithmetic overflowed offset.
        file.extend_from_slice(b"d");
        assert_invalid(Block::parse(&file, file.len() + 1, header));
        assert_invalid(Block::parse(&file, usize::MAX, header));
        // Zero-length block at invalid offset beyond EOF.
        let zero = sample(*b"ENDB", 0, 0, 0, 0);
        let zero_encoded = zero.encode(header).unwrap();
        assert_invalid(Block::parse(&zero_encoded, 1, header));
    }

    #[test]
    fn rejects_negative_signed_fields_on_parse() {
        let modern = Header::parse(b"BLENDER17-01v0503").unwrap();
        let base = sample(*b"DATA", 7, 2, 1, 0).encode(modern).unwrap();
        for (start, end) in [(4usize, 8usize), (16, 24), (24, 32)] {
            let mut raw = base.clone();
            let sign = if modern.endian == Endian::Little {
                end - 1
            } else {
                start
            };
            raw[sign] |= 0x80;
            assert_invalid(Block::parse(&raw, 0, modern));
        }

        for header in [
            Header::parse(b"BLENDER_v402").unwrap(),
            Header::parse(b"BLENDER_V305").unwrap(),
            Header::parse(b"BLENDER-v403").unwrap(),
            Header::parse(b"BLENDER-V404").unwrap(),
        ] {
            let base = sample(*b"DATA", 7, 2, 1, 0).encode(header).unwrap();
            let ranges: &[(usize, usize)] = if header.pointer_size == 4 {
                &[(4, 8), (12, 16), (16, 20)]
            } else {
                &[(4, 8), (16, 20), (20, 24)]
            };
            for &(start, end) in ranges {
                let mut raw = base.clone();
                let sign = if header.endian == Endian::Little {
                    end - 1
                } else {
                    start
                };
                raw[sign] |= 0x80;
                assert_invalid(Block::parse(&raw, 0, header));
                assert!(end <= raw.len());
            }
        }
    }

    #[test]
    fn encode_rejects_unrepresentable_fields() {
        let modern = Header::parse(b"BLENDER17-01v0503").unwrap();
        let classic64 = Header::parse(b"BLENDER-v403").unwrap();
        let classic32 = Header::parse(b"BLENDER_v402").unwrap();
        let too_big_i32 = (i32::MAX as usize) + 1;

        assert_invalid(sample(*b"DATA", 0, too_big_i32, 1, 0).encode(modern));
        assert_invalid(sample(*b"DATA", u64::from(u32::MAX) + 1, 1, 1, 0).encode(classic32));
        assert_invalid(sample(*b"DATA", 0, 1, 1, too_big_i32).encode(classic32));
        assert_invalid(sample(*b"DATA", 0, 1, too_big_i32, 0).encode(classic32));
        assert_invalid(sample(*b"DATA", 0, too_big_i32, 1, 0).encode(classic64));
        assert_invalid(sample(*b"DATA", 0, 1, 1, too_big_i32).encode(classic64));
        assert_invalid(sample(*b"DATA", 0, 1, too_big_i32, 0).encode(classic64));
        if let Ok(too_big_i64) = usize::try_from((i64::MAX as u64) + 1) {
            assert_invalid(sample(*b"DATA", 0, 1, 1, too_big_i64).encode(modern));
            assert_invalid(sample(*b"DATA", 0, 1, too_big_i64, 0).encode(modern));
        }

        let bad_header = Header {
            endian: Endian::Little,
            pointer_size: 3,
            version: 500,
            large: false,
        };
        assert_invalid(sample(*b"DATA", 0, 0, 1, 0).encode(bad_header));
        assert_invalid(Block::parse(&[0u8; 32], 0, bad_header));
    }

    #[test]
    fn parse_never_scans_or_accepts_trailing_garbage_for_boundary() {
        let header = Header::parse(b"BLENDER17-01v0503").unwrap();
        let block = sample(*b"DATA", 0x10, 1, 2, 3);
        let encoded = block.encode(header).unwrap();
        let mut file = encoded.clone();
        file.extend_from_slice(b"xyz");
        let parsed = Block::parse(&file, 0, header).unwrap();
        assert_eq!(parsed.len, 3);
        assert_eq!(parsed.start, 32);
        assert_eq!(parsed.code, *b"DATA");
    }
}
