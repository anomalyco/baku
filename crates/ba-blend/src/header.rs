//! Blend-file header encoding and decoding for Blender 5.0+ (`BLENDER17-01v05xx`).

use crate::{Error, Result};

/// User-facing error returned for pre-Blender 5.0 `.blend` files.
pub const LEGACY_BLEND_UNSUPPORTED: &str =
    "Blender < 5.0 .blend files are unsupported; please re-save in Blender 5.0+";

/// Byte order of multi-byte values in a blend file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Endian {
    /// Little-endian (`v` in the file header).
    Little,
    /// Big-endian (retained only for downstream enum exhaustiveness; rejected on parse).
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
}

/// Parsed Blender 5.0+ `.blend` file header (`BLENDER17-01v####`, 64-bit little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Header {
    /// Byte order of all block headers and field data in the file (always `Endian::Little`).
    pub endian: Endian,
    /// Pointer width in bytes (always `8`).
    pub pointer_size: usize,
    /// Blender version number, e.g. `503` for 5.3 (`>= 500`).
    pub version: u16,
    /// `true` for the 17-byte v1 header and `LargeBHead8` block headers.
    pub large: bool,
}

const CLASSIC_HEADER_LEN: usize = 12;
const MODERN_HEADER_LEN: usize = 17;
const LARGE_BHEAD8_SIZE: usize = 32;
const MIN_BLENDER_VERSION: u16 = 500;

impl Header {
    /// Parse the Blender 5.0+ v1 header at the start of `bytes`.
    ///
    /// Classic 12-byte `.blend` headers (`BLENDER-v...`, `BLENDER_v...`, `BLENDER-V...`,
    /// `BLENDER_V...`) and v1 headers with version `< 500` are rejected with a clear
    /// user-facing error asking to re-save in Blender 5.0+.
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
                .get(..CLASSIC_HEADER_LEN)
                .ok_or(Error::Invalid("truncated blend header"))?;
            if !matches!(head[8], b'v' | b'V') {
                return Err(Error::Invalid("invalid blend header endianness"));
            }
            let _ = parse_digits(&head[9..12])?;
            return Err(Error::Invalid(LEGACY_BLEND_UNSUPPORTED));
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
        if version < MIN_BLENDER_VERSION {
            return Err(Error::Invalid(LEGACY_BLEND_UNSUPPORTED));
        }
        Ok(Self {
            endian: Endian::Little,
            pointer_size: 8,
            version,
            large: true,
        })
    }

    /// Encode this header in canonical 17-byte v1 form (`BLENDER17-01v####`).
    pub fn encode(self) -> Result<Vec<u8>> {
        self.validate()?;
        if self.version > 9999 {
            return Err(Error::Invalid("blend version does not fit header"));
        }
        let mut out = Vec::with_capacity(MODERN_HEADER_LEN);
        out.extend_from_slice(b"BLENDER17-01v");
        push_decimal_4(&mut out, self.version);
        Ok(out)
    }

    pub(crate) fn validate(self) -> Result<()> {
        if self.pointer_size != 8 {
            return Err(Error::Invalid("v1 blend header requires 64-bit pointers"));
        }
        if self.endian != Endian::Little {
            return Err(Error::Invalid("v1 blend header requires little-endian"));
        }
        if !self.large || self.version < MIN_BLENDER_VERSION {
            return Err(Error::Invalid(LEGACY_BLEND_UNSUPPORTED));
        }
        Ok(())
    }

    /// Length of this encoded file header in bytes (always 17 for v1).
    #[must_use]
    pub fn len_bytes(self) -> usize {
        MODERN_HEADER_LEN
    }

    /// Size in bytes of one `LargeBHead8` following this header (always 32).
    #[must_use]
    pub fn block_size(self) -> usize {
        LARGE_BHEAD8_SIZE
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

fn push_decimal_4(out: &mut Vec<u8>, mut value: u16) {
    let mut digits = [b'0'; 4];
    for slot in digits.iter_mut().rev() {
        *slot = b'0' + (value % 10) as u8;
        value /= 10;
    }
    out.extend_from_slice(&digits);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_invalid<T: std::fmt::Debug>(result: Result<T>) {
        assert!(matches!(result, Err(Error::Invalid(_))));
    }

    #[test]
    fn endian_reads_little_endian_values() {
        assert_eq!(Endian::Little.u16([0x34, 0x12]), 0x1234);
        assert_eq!(Endian::Little.u32([0x78, 0x56, 0x34, 0x12]), 0x1234_5678);
        assert_eq!(
            Endian::Little.u64([1, 2, 3, 4, 5, 6, 7, 8]),
            0x0807_0605_0403_0201
        );
        assert_eq!(Endian::Little.f32(1.5f32.to_le_bytes()), 1.5);
    }

    #[test]
    fn parses_and_encodes_blender_5_headers() {
        for (raw, version) in [
            (b"BLENDER17-01v0500".as_slice(), 500),
            (b"BLENDER17-01v0503".as_slice(), 503),
        ] {
            let h = Header::parse(raw).unwrap();
            assert_eq!(
                h,
                Header {
                    endian: Endian::Little,
                    pointer_size: 8,
                    version,
                    large: true,
                }
            );
            assert_eq!(h.len_bytes(), 17);
            assert_eq!(h.block_size(), 32);
            assert_eq!(h.encode().unwrap(), raw);
        }
    }

    #[test]
    fn rejects_pre_blender_5_headers_with_clear_message() {
        for raw in [
            b"BLENDER-v279".as_slice(),
            b"BLENDER-v293".as_slice(),
            b"BLENDER-v360".as_slice(),
            b"BLENDER_v402".as_slice(),
            b"BLENDER_V305".as_slice(),
            b"BLENDER-v403".as_slice(),
            b"BLENDER-V404".as_slice(),
            b"BLENDER17-01v0405".as_slice(),
            b"BLENDER17-01v0499".as_slice(),
        ] {
            let err = Header::parse(raw).unwrap_err();
            assert!(
                matches!(err, Error::Invalid(LEGACY_BLEND_UNSUPPORTED)),
                "unexpected error for {:?}: {err}",
                std::str::from_utf8(raw)
            );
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
                version: 503,
                large: true,
            }
            .encode(),
        );
        assert_invalid(
            Header {
                endian: Endian::Big,
                pointer_size: 8,
                version: 503,
                large: true,
            }
            .encode(),
        );
        assert_invalid(
            Header {
                endian: Endian::Little,
                pointer_size: 8,
                version: 403,
                large: false,
            }
            .encode(),
        );
        assert_invalid(
            Header {
                endian: Endian::Little,
                pointer_size: 8,
                version: 499,
                large: true,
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
}
