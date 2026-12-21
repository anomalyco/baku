//! KTX2 containers read in Rust: the header, the level index, and the base
//! level of uncompressed 8-bit formats, stored plain or zstd-supercompressed.
//! A Basis Universal or block-compressed payload is named instead of decoded,
//! so an importer can fall back to the texture's other source.
use std::io::Read;

pub const IDENTIFIER: &[u8; 12] = b"\xABKTX 20\xBB\r\n\x1A\n";

/// Decoded pixels one image may expand to (256 MiB of RGBA8).
const MAX_PIXELS: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub vk_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layers: u32,
    pub faces: u32,
    pub levels: u32,
    pub supercompression: u32,
}

pub fn is_ktx2(bytes: &[u8]) -> bool {
    bytes.starts_with(IDENTIFIER)
}

fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn le64(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

pub fn header(bytes: &[u8]) -> Result<Header, String> {
    if !is_ktx2(bytes) {
        return Err("not a KTX2 file".into());
    }
    let field = |at| le32(bytes, at).ok_or("truncated KTX2 header");
    let header = Header {
        vk_format: field(12)?,
        width: field(20)?,
        height: field(24)?,
        depth: field(28)?,
        layers: field(32)?,
        faces: field(36)?,
        levels: field(40)?,
        supercompression: field(44)?,
    };
    if header.width == 0 {
        return Err("KTX2 image has no width".into());
    }
    Ok(header)
}

/// Why a valid KTX2 file was not decoded.
fn undecoded(header: &Header) -> Option<String> {
    match header.supercompression {
        0 | 2 => {}
        1 => return Some("Basis Universal (BasisLZ/ETC1S) needs a transcoder".into()),
        3 => return Some("zlib supercompression is not supported".into()),
        other => return Some(format!("supercompression scheme {other} is not supported")),
    }
    if header.depth > 1 || header.layers > 1 || header.faces != 1 {
        return Some("3D, array and cube textures are not imported".into());
    }
    match header.vk_format {
        9 | 15 | 16 | 22 | 23 | 29 | 37 | 43 | 44 | 50 => None,
        0 => Some("Basis Universal (UASTC) needs a transcoder".into()),
        other => Some(format!(
            "vkFormat {other} is not an uncompressed 8-bit format"
        )),
    }
}

/// The base level as an RGBA8 PNG. `Err` names the reason, for a warning.
pub fn to_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let header = header(bytes)?;
    if let Some(reason) = undecoded(&header) {
        return Err(reason);
    }
    let (width, height) = (header.width, header.height.max(1));
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_PIXELS {
        return Err(format!("{width}x{height} exceeds the decode budget"));
    }
    let offset = le64(bytes, 80).ok_or("truncated KTX2 level index")?;
    let length = le64(bytes, 88).ok_or("truncated KTX2 level index")?;
    let plain = le64(bytes, 96).ok_or("truncated KTX2 level index")?;
    let stored = usize::try_from(offset)
        .ok()
        .zip(usize::try_from(length).ok())
        .and_then(|(start, len)| bytes.get(start..start.checked_add(len)?))
        .ok_or("KTX2 level data lies outside the file")?;
    let channels = match header.vk_format {
        9 | 15 => 1,
        16 | 22 => 2,
        23 | 29 => 3,
        _ => 4,
    };
    let expected = pixels as usize * channels;
    let level = if header.supercompression == 2 {
        if plain != expected as u64 {
            return Err("KTX2 level length does not match its dimensions".into());
        }
        let mut out = Vec::with_capacity(expected);
        ruzstd::decoding::StreamingDecoder::new(stored)
            .map_err(|e| format!("invalid zstd level: {e}"))?
            .take(expected as u64 + 1)
            .read_to_end(&mut out)
            .map_err(|e| format!("invalid zstd level: {e}"))?;
        out
    } else {
        stored.to_vec()
    };
    if level.len() != expected {
        return Err("KTX2 level length does not match its dimensions".into());
    }
    let mut rgba = Vec::with_capacity(pixels as usize * 4);
    for texel in level.chunks_exact(channels) {
        rgba.extend_from_slice(&match (header.vk_format, texel) {
            (44 | 50, [b, g, r, a]) => [*r, *g, *b, *a],
            (_, [r, g, b, a]) => [*r, *g, *b, *a],
            (_, [r, g, b]) => [*r, *g, *b, 255],
            (_, [r, g]) => [*r, *g, 0, 255],
            (_, [v]) => [*v, *v, *v, 255],
            _ => unreachable!("one to four channels"),
        });
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&rgba).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

/// A single-level KTX2 file of RGBA8 texels, zstd-supercompressed on request.
pub fn encode_rgba8(width: u32, height: u32, rgba: &[u8], zstd: bool) -> Vec<u8> {
    let level = if zstd {
        ruzstd::encoding::compress_to_vec(rgba, ruzstd::encoding::CompressionLevel::Fastest)
    } else {
        rgba.to_vec()
    };
    let mut out = Vec::with_capacity(104 + level.len());
    out.extend_from_slice(IDENTIFIER);
    for value in [37, 1, width, height, 0, 0, 1, 1, if zstd { 2 } else { 0 }] {
        out.extend_from_slice(&u32::to_le_bytes(value));
    }
    // No data format descriptor, key/value data or supercompression global data.
    out.extend_from_slice(&[0; 32]);
    for value in [104, level.len() as u64, rgba.len() as u64] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&level);
    out
}
