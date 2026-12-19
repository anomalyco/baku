//! Blend-file and block-header encoding and decoding.
//!
//! Blender 5.x uses the 17-byte variable-length header (`BLENDER17-01v####`) with
//! 32-byte `LargeBHead8` block headers. Older files use the 12-byte header
//! (`BLENDER-v###`/`BLENDER_v###`, with `v` or `V` for endianness) and either
//! 24-byte `SmallBHead8` (64-bit pointers) or 20-byte `BHead4` (32-bit pointers)
//! block headers.

use crate::{Error, Result};

/// Byte order of multi-byte values in a blend file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Endian {
    /// Little-endian (`v` in the file header).
    Little,
    /// Big-endian (`V` in a legacy file header).
    Big,
}

impl Endian {
    /// Decode a 16-bit unsigned integer.
    #[must_use]
    pub fn u16(self, bytes: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        }
    }

    /// Decode a 32-bit unsigned integer.
    #[must_use]
    pub fn u32(self, bytes: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        }
    }

    /// Decode a 64-bit unsigned integer.
    #[must_use]
    pub fn u64(self, bytes: [u8; 8]) -> u64 {
        match self {
            Self::Little => u64::from_le_bytes(bytes),
            Self::Big => u64::from_be_bytes(bytes),
        }
    }

    /// Decode a 32-bit IEEE-754 float.
    #[must_use]
    pub fn f32(self, bytes: [u8; 4]) -> f32 {
        f32::from_bits(self.u32(bytes))
    }

    /// Encode a 32-bit unsigned integer in this byte order.
    pub(crate) fn put_u32(self, value: u32) -> [u8; 4] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }

    /// Encode a 64-bit unsigned integer in this byte order.
    pub(crate) fn put_u64(self, value: u64) -> [u8; 8] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }
}

/// Parsed `.blend` file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Header {
    /// Byte order of all block headers and field data in the file.
    pub endian: Endian,
    /// Pointer width in bytes: 4 (classic `BHead4`) or 8.
    pub pointer_size: usize,
    /// Blender version number, e.g. `503` for 5.3 and `402` for 4.2.
    pub version: u16,
    /// `true` for the 17-byte v1 header and `LargeBHead8` block headers.
    pub large: bool,
}

const LEGACY_HEADER_LEN: usize = 12;
const MODERN_HEADER_LEN: usize = 17;
const BHEAD4_SIZE: usize = 20;
const SMALL_BHEAD8_SIZE: usize = 24;
const LARGE_BHEAD8_SIZE: usize = 32;

impl Header {
    /// Parse the header at the start of `bytes`.
    ///
    /// `bytes` may be a complete file or just its prefix. Modern v1 headers are
    /// always 64-bit little-endian; classic headers support 32/64-bit pointers
    /// and both byte orders.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let magic = bytes
            .get(..7)
            .ok_or(Error::Invalid("truncated blend header"))?;
        if magic != b"BLENDER" {
            return Err(Error::Invalid("invalid blend header magic"));
        }
        let style = *bytes
            .get(7)
            .ok_or(Error::Invalid("truncated blend header"))?;
        if style == b'_' || style == b'-' {
            let head = bytes
                .get(..LEGACY_HEADER_LEN)
                .ok_or(Error::Invalid("truncated blend header"))?;
            let pointer_size = if style == b'_' { 4 } else { 8 };
            let endian = match head[8] {
                b'v' => Endian::Little,
                b'V' => Endian::Big,
                _ => return Err(Error::Invalid("invalid blend header endianness")),
            };
            let version = parse_digits(&head[9..12])?;
            return Ok(Self {
                endian,
                pointer_size,
                version,
                large: false,
            });
        }
        if style != b'1' {
            return Err(Error::Invalid("unsupported blend header"));
        }
        let head = bytes
            .get(..MODERN_HEADER_LEN)
            .ok_or(Error::Invalid("truncated blend header"))?;
        if &head[7..9] != b"17" {
            return Err(Error::Invalid("unsupported blend header size"));
        }
        if head[9] != b'-' {
            return Err(Error::Invalid("malformed blend header"));
        }
        if &head[10..12] != b"01" {
            return Err(Error::Invalid("unsupported blend format version"));
        }
        if head[12] != b'v' {
            return Err(Error::Invalid("unsupported blend header endianness"));
        }
        let version = parse_digits(&head[13..17])?;
        Ok(Self {
            endian: Endian::Little,
            pointer_size: 8,
            version,
            large: true,
        })
    }

    /// Encode this header in its canonical form.
    ///
    /// Fails if the fields cannot be represented by the selected header format.
    pub fn encode(self) -> Result<Vec<u8>> {
        if self.large {
            if self.pointer_size != 8 {
                return Err(Error::Invalid("v1 blend header requires 64-bit pointers"));
            }
            if self.endian != Endian::Little {
                return Err(Error::Invalid("v1 blend header requires little-endian"));
            }
            if self.version > 9999 {
                return Err(Error::Invalid("blend version does not fit header"));
            }
            let mut out = Vec::with_capacity(MODERN_HEADER_LEN);
            out.extend_from_slice(b"BLENDER17-01v");
            push_decimal(&mut out, self.version, 4);
            return Ok(out);
        }
        if self.pointer_size != 4 && self.pointer_size != 8 {
            return Err(Error::Invalid("invalid blend pointer size"));
        }
        if self.version > 999 {
            return Err(Error::Invalid("blend version does not fit header"));
        }
        let mut out = Vec::with_capacity(LEGACY_HEADER_LEN);
        out.extend_from_slice(b"BLENDER");
        out.push(if self.pointer_size == 4 { b'_' } else { b'-' });
        out.push(match self.endian {
            Endian::Little => b'v',
            Endian::Big => b'V',
        });
        push_decimal(&mut out, self.version, 3);
        Ok(out)
    }

    /// Length of this encoded file header in bytes: 12 for classic and 17 for v1.
    #[must_use]
    pub fn len_bytes(self) -> usize {
        if self.large {
            MODERN_HEADER_LEN
        } else {
            LEGACY_HEADER_LEN
        }
    }

    /// Size in bytes of one `BHead` following this header.
    #[must_use]
    pub fn block_size(self) -> usize {
        if self.pointer_size == 4 {
            BHEAD4_SIZE
        } else if self.large {
            LARGE_BHEAD8_SIZE
        } else {
            SMALL_BHEAD8_SIZE
        }
    }
}

fn parse_digits(bytes: &[u8]) -> Result<u16> {
    let mut value = 0u16;
    for &byte in bytes {
        if !byte.is_ascii_digit() {
            return Err(Error::Invalid("non-numeric blend version"));
        }
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(u16::from(byte - b'0')))
            .ok_or(Error::Invalid("blend version overflow"))?;
    }
    Ok(value)
}

fn push_decimal(out: &mut Vec<u8>, mut value: u16, width: usize) {
    let mut digits = [b'0'; 4];
    for slot in digits[..width].iter_mut().rev() {
        *slot = b'0' + (value % 10) as u8;
        value /= 10;
    }
    out.extend_from_slice(&digits[..width]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_invalid<T: std::fmt::Debug>(result: Result<T>) {
        assert!(matches!(result, Err(Error::Invalid(_))));
    }

    #[test]
    fn endian_reads_both_orders() {
        assert_eq!(Endian::Little.u16([0x34, 0x12]), 0x1234);
        assert_eq!(Endian::Big.u16([0x12, 0x34]), 0x1234);
        assert_eq!(Endian::Little.u32([0x78, 0x56, 0x34, 0x12]), 0x1234_5678);
        assert_eq!(Endian::Big.u32([0x12, 0x34, 0x56, 0x78]), 0x1234_5678);
        assert_eq!(
            Endian::Little.u64([1, 2, 3, 4, 5, 6, 7, 8]),
            0x0807_0605_0403_0201
        );
        assert_eq!(
            Endian::Big.u64([1, 2, 3, 4, 5, 6, 7, 8]),
            0x0102_0304_0506_0708
        );
        assert_eq!(Endian::Little.f32(1.5f32.to_le_bytes()), 1.5);
        assert_eq!(Endian::Big.f32((-2.25f32).to_be_bytes()), -2.25);
    }

    #[test]
    fn parses_and_encodes_modern_header() {
        let raw = b"BLENDER17-01v0503";
        let h = Header::parse(raw).unwrap();
        assert_eq!(
            h,
            Header {
                endian: Endian::Little,
                pointer_size: 8,
                version: 503,
                large: true,
            }
        );
        assert_eq!(h.len_bytes(), 17);
        assert_eq!(h.block_size(), 32);
        assert_eq!(h.encode().unwrap(), raw);
    }

    #[test]
    fn parses_and_encodes_classic_headers() {
        let cases = [
            (
                b"BLENDER_v402".as_slice(),
                Header {
                    endian: Endian::Little,
                    pointer_size: 4,
                    version: 402,
                    large: false,
                },
                20,
            ),
            (
                b"BLENDER_V305".as_slice(),
                Header {
                    endian: Endian::Big,
                    pointer_size: 4,
                    version: 305,
                    large: false,
                },
                20,
            ),
            (
                b"BLENDER-v403".as_slice(),
                Header {
                    endian: Endian::Little,
                    pointer_size: 8,
                    version: 403,
                    large: false,
                },
                24,
            ),
            (
                b"BLENDER-V404".as_slice(),
                Header {
                    endian: Endian::Big,
                    pointer_size: 8,
                    version: 404,
                    large: false,
                },
                24,
            ),
        ];
        for (raw, expected, block_size) in cases {
            let h = Header::parse(raw).unwrap();
            assert_eq!(h, expected);
            assert_eq!(h.len_bytes(), 12);
            assert_eq!(h.block_size(), block_size);
            assert_eq!(h.encode().unwrap(), raw);
        }
    }

    #[test]
    fn parse_ignores_bytes_after_header() {
        let mut raw = b"BLENDER17-01v0503".to_vec();
        raw.extend_from_slice(b"TRAILING DATA");
        let h = Header::parse(&raw).unwrap();
        assert_eq!((h.version, h.large), (503, true));
    }

    #[test]
    fn rejects_malformed_headers() {
        assert_invalid(Header::parse(b""));
        assert_invalid(Header::parse(b"BLENDE"));
        assert_invalid(Header::parse(b"NOTBLEN"));
        assert_invalid(Header::parse(b"BLENDER"));
        assert_invalid(Header::parse(b"BLENDER_"));
        assert_invalid(Header::parse(b"BLENDER_v40"));
        assert_invalid(Header::parse(b"BLENDER_v4x2"));
        assert_invalid(Header::parse(b"BLENDER_x402"));
        assert_invalid(Header::parse(b"BLENDER-X402"));
        assert_invalid(Header::parse(b"BLENDER17-01v050"));
        assert_invalid(Header::parse(b"BLENDER16-01v0503"));
        assert_invalid(Header::parse(b"BLENDER17_01v0503"));
        assert_invalid(Header::parse(b"BLENDER17-02v0503"));
        assert_invalid(Header::parse(b"BLENDER17-01V0503"));
        assert_invalid(Header::parse(b"BLENDER17-01v05x3"));
        assert_invalid(Header::parse(b"BLENDER18-01v0503"));
    }

    #[test]
    fn encode_rejects_unrepresentable_headers() {
        assert_invalid(
            Header {
                endian: Endian::Little,
                pointer_size: 4,
                version: 100,
                large: true,
            }
            .encode(),
        );
        assert_invalid(
            Header {
                endian: Endian::Big,
                pointer_size: 8,
                version: 500,
                large: true,
            }
            .encode(),
        );
        assert_invalid(
            Header {
                endian: Endian::Little,
                pointer_size: 2,
                version: 100,
                large: false,
            }
            .encode(),
        );
        assert_invalid(
            Header {
                endian: Endian::Little,
                pointer_size: 8,
                version: 1000,
                large: false,
            }
            .encode(),
        );
        assert_invalid(
            Header {
                endian: Endian::Little,
                pointer_size: 8,
                version: 10_000,
                large: true,
            }
            .encode(),
        );
    }

    #[test]
    fn encode_pads_small_versions() {
        let h = Header {
            endian: Endian::Big,
            pointer_size: 4,
            version: 7,
            large: false,
        };
        assert_eq!(h.encode().unwrap(), b"BLENDER_V007");
        assert_eq!(Header::parse(b"BLENDER17-01v0007").unwrap().version, 7);
    }
}
