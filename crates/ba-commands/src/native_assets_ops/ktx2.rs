//! KTX2 containers read in Rust: the header, the level index, and the base
//! level of uncompressed 8-bit formats, stored plain or zstd-supercompressed.
//! A Basis Universal or block-compressed payload is named instead of decoded,
//! so an importer can fall back to the texture's other source.
use std::io::Read;

pub const IDENTIFIER: &[u8; 12] = b"\xABKTX 20\xBB\r\n\x1A\n";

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
    if bytes.len() < 80 {
        return Err("truncated KTX2 header".into());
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

/// GPU bytes of `levels` mip levels from `width` x `height` down (0: the full
/// chain), in blocks of `block` texels of `bytes` each.
pub fn level_bytes(
    width: u32,
    height: u32,
    levels: u32,
    block: (u64, u64),
    copies: u64,
    bytes: u64,
) -> u64 {
    let (mut w, mut h) = (u64::from(width.max(1)), u64::from(height.max(1)));
    let (mut total, mut level) = (0u64, 0);
    loop {
        let blocks = w.div_ceil(block.0).saturating_mul(h.div_ceil(block.1));
        total = total.saturating_add(blocks.saturating_mul(bytes));
        level += 1;
        if (w == 1 && h == 1) || (levels > 0 && level >= levels) {
            return total.saturating_mul(copies);
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
}

impl Header {
    /// Estimated resident GPU bytes: the format's texel size over the stored
    /// levels, layers and faces. Basis Universal counts as BC7 or ASTC 4x4,
    /// and a format not listed as RGBA8.
    pub fn resident_bytes(&self) -> u64 {
        // ASTC block sizes in VkFormat order, sixteen bytes a block.
        const ASTC: [(u64, u64); 14] = [
            (4, 4),
            (5, 4),
            (5, 5),
            (6, 5),
            (6, 6),
            (8, 5),
            (8, 6),
            (8, 8),
            (10, 5),
            (10, 6),
            (10, 8),
            (10, 10),
            (12, 10),
            (12, 12),
        ];
        let (block, bytes) = match self.vk_format {
            0 | 135..=138 | 141..=146 | 151 | 152 | 155 | 156 => ((4, 4), 16),
            131..=134 | 139 | 140 | 147..=150 | 153 | 154 => ((4, 4), 8),
            format @ 157..=184 => (ASTC[(format as usize - 157) / 2], 16),
            format @ 1_000_066_000..=1_000_066_013 => (ASTC[format as usize - 1_000_066_000], 16),
            1 | 9..=15 | 127 => ((1, 1), 1),
            2..=8 | 16..=22 | 70..=76 | 124 => ((1, 1), 2),
            23..=36 => ((1, 1), 3),
            84..=90 => ((1, 1), 6),
            91..=97 | 101..=103 | 110..=112 => ((1, 1), 8),
            104..=106 => ((1, 1), 12),
            107..=109 | 113..=115 => ((1, 1), 16),
            116..=118 => ((1, 1), 24),
            119..=121 => ((1, 1), 32),
            _ => ((1, 1), 4),
        };
        let copies = u64::from(self.layers.max(1)) * u64::from(self.faces.max(1));
        level_bytes(
            self.width,
            self.height.max(1),
            self.levels,
            block,
            copies,
            bytes,
        )
    }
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
    // Four bytes a texel must fit an address.
    let pixels = u64::from(width) * u64::from(height);
    if usize::try_from(pixels)
        .ok()
        .and_then(|n| n.checked_mul(4))
        .is_none()
    {
        return Err(format!("{width}x{height} texels cannot be addressed"));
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
        // The window is bounded by what the level may hold, not by a default.
        let window = (expected as u64).next_power_of_two().max(8 << 20);
        ruzstd::decoding::StreamingDecoder::new_with_max_window_size(stored, window)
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
