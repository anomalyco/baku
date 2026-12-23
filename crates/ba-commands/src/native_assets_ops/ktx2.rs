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
        131..=134 | 137..=142 => None,
        0 => Some("Basis Universal (UASTC) needs a transcoder".into()),
        other => Some(format!(
            "vkFormat {other} is not a supported uncompressed 8-bit or BCn format"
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
    let is_bcn = matches!(header.vk_format, 131..=134 | 137..=142);
    let expected = if is_bcn {
        let bx = (width as usize).div_ceil(4);
        let by = (height as usize).div_ceil(4);
        let bsz = if matches!(header.vk_format, 131..=134 | 139..=140) {
            8
        } else {
            16
        };
        bx * by * bsz
    } else {
        let channels = match header.vk_format {
            9 | 15 => 1,
            16 | 22 => 2,
            23 | 29 => 3,
            _ => 4,
        };
        pixels as usize * channels
    };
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
    let rgba = if is_bcn {
        decode_bcn(header.vk_format, width, height, &level)?
    } else {
        let channels = match header.vk_format {
            9 | 15 => 1,
            16 | 22 => 2,
            23 | 29 => 3,
            _ => 4,
        };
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
        rgba
    };
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&rgba).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

/// Encode an RGBA8 image into a valid KTX2 v2 container (uncompressed single-level
/// `VK_FORMAT_R8G8B8A8_SRGB` when `srgb` is true or `VK_FORMAT_R8G8B8A8_UNORM` otherwise).
pub fn from_rgba8(width: u32, height: u32, rgba: &[u8], srgb: bool) -> Vec<u8> {
    let vk_format: u32 = if srgb { 43 } else { 37 };
    // Basic Data Format Descriptor (108 bytes total: 4-byte totalSize + 24-byte header + 4*16-byte samples + 16 = 92 bytes).
    // Standard KTX2 RGBA8 DFD: totalSize = 92 bytes (4 + 24 + 4 * 16).
    let mut dfd = Vec::with_capacity(92);
    dfd.extend_from_slice(&92u32.to_le_bytes()); // dfdTotalSize
    dfd.extend_from_slice(&0u32.to_le_bytes()); // vendorId=0, descriptorType=0
    dfd.extend_from_slice(&((2u32) | (88u32 << 16)).to_le_bytes()); // versionNumber=2, descriptorBlockSize=88
    let transfer: u8 = if srgb { 2 } else { 1 }; // KHR_DF_TRANSFER_SRGB=2, LINEAR=1
    dfd.extend_from_slice(&[1, 1, transfer, 0]); // colorModel=RGBSDA(1), primaries=BT709(1), transfer, flags=0
    dfd.extend_from_slice(&[0, 0, 0, 0]); // texelBlockDimension 1x1x1x1 (stored as dim-1)
    dfd.extend_from_slice(&[4, 0, 0, 0, 0, 0, 0, 0]); // bytesPlane[0]=4
    for (ch, bit_offset) in [(0u8, 0u16), (1, 8), (2, 16), (15, 24)] {
        dfd.extend_from_slice(&bit_offset.to_le_bytes());
        dfd.push(7); // bitLength - 1 = 7
        dfd.push(ch); // channelType (0=R, 1=G, 2=B, 15=A)
        dfd.extend_from_slice(&[0, 0, 0, 0]); // samplePosition
        dfd.extend_from_slice(&0u32.to_le_bytes()); // lower
        dfd.extend_from_slice(&255u32.to_le_bytes()); // upper
    }
    let dfd_offset: u32 = 80 + 24; // header(80) + 1 levelIndex entry(24) = 104
    let dfd_length: u32 = dfd.len() as u32;
    let level_offset: u64 = ((dfd_offset + dfd_length) as u64).next_multiple_of(16);
    let level_len: u64 = rgba.len() as u64;

    let mut out = Vec::with_capacity(level_offset as usize + rgba.len());
    out.extend_from_slice(IDENTIFIER);
    out.extend_from_slice(&vk_format.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // typeSize
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // pixelDepth
    out.extend_from_slice(&0u32.to_le_bytes()); // layerCount
    out.extend_from_slice(&1u32.to_le_bytes()); // faceCount
    out.extend_from_slice(&1u32.to_le_bytes()); // levelCount
    out.extend_from_slice(&0u32.to_le_bytes()); // supercompressionScheme (None)
    out.extend_from_slice(&dfd_offset.to_le_bytes());
    out.extend_from_slice(&dfd_length.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // kvdByteOffset
    out.extend_from_slice(&0u32.to_le_bytes()); // kvdByteLength
    out.extend_from_slice(&0u64.to_le_bytes()); // sgdByteOffset
    out.extend_from_slice(&0u64.to_le_bytes()); // sgdByteLength
    // Level 0 index
    out.extend_from_slice(&level_offset.to_le_bytes());
    out.extend_from_slice(&level_len.to_le_bytes());
    out.extend_from_slice(&level_len.to_le_bytes());
    out.extend_from_slice(&dfd);
    out.resize(level_offset as usize, 0);
    out.extend_from_slice(rgba);
    out
}

fn decode_rgb565(c: u16) -> [u8; 3] {
    let r = ((c >> 11) & 0x1f) as u8;
    let g = ((c >> 5) & 0x3f) as u8;
    let b = (c & 0x1f) as u8;
    [(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)]
}

fn decode_bc1_block(block: &[u8], punchthrough: bool) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let rgb0 = decode_rgb565(c0);
    let rgb1 = decode_rgb565(c1);
    let mut pal = [[0u8; 4]; 4];
    pal[0] = [rgb0[0], rgb0[1], rgb0[2], 255];
    pal[1] = [rgb1[0], rgb1[1], rgb1[2], 255];
    if c0 > c1 || !punchthrough {
        for i in 0..3 {
            pal[2][i] = ((2 * u16::from(rgb0[i]) + u16::from(rgb1[i]) + 1) / 3) as u8;
            pal[3][i] = ((u16::from(rgb0[i]) + 2 * u16::from(rgb1[i]) + 1) / 3) as u8;
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for i in 0..3 {
            pal[2][i] = ((u16::from(rgb0[i]) + u16::from(rgb1[i])) / 2) as u8;
        }
        pal[2][3] = 255;
        pal[3] = [0, 0, 0, 0];
    }
    let mut out = [[0u8; 4]; 16];
    for i in 0..16 {
        out[i] = pal[((bits >> (2 * i)) & 3) as usize];
    }
    out
}

fn decode_bc4_block(block: &[u8], signed: bool) -> [u8; 16] {
    let mut pal = [0u8; 8];
    if signed {
        let a0 = i32::from(block[0] as i8);
        let a1 = i32::from(block[1] as i8);
        let to_u8 = |v: i32| ((v.clamp(-127, 127) + 127) * 255 / 254) as u8;
        pal[0] = to_u8(a0);
        pal[1] = to_u8(a1);
        if a0 > a1 {
            for k in 1..7 {
                pal[k + 1] = to_u8(((7 - k as i32) * a0 + (k as i32) * a1) / 7);
            }
        } else {
            for k in 1..5 {
                pal[k + 1] = to_u8(((5 - k as i32) * a0 + (k as i32) * a1) / 5);
            }
            pal[6] = 0;
            pal[7] = 255;
        }
    } else {
        let a0 = u16::from(block[0]);
        let a1 = u16::from(block[1]);
        pal[0] = block[0];
        pal[1] = block[1];
        if a0 > a1 {
            for k in 1..7 {
                pal[k + 1] = (((7 - k as u16) * a0 + (k as u16) * a1 + 3) / 7) as u8;
            }
        } else {
            for k in 1..5 {
                pal[k + 1] = (((5 - k as u16) * a0 + (k as u16) * a1 + 2) / 5) as u8;
            }
            pal[6] = 0;
            pal[7] = 255;
        }
    }
    let mut idx = 0u64;
    for (i, &b) in block[2..8].iter().enumerate() {
        idx |= u64::from(b) << (i * 8);
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = pal[((idx >> (3 * i)) & 7) as usize];
    }
    out
}

fn decode_bcn(vk_format: u32, width: u32, height: u32, level: &[u8]) -> Result<Vec<u8>, String> {
    let bx = (width as usize).div_ceil(4);
    let by = (height as usize).div_ceil(4);
    let block_bytes = match vk_format {
        131..=134 | 139..=140 => 8,
        137..=138 | 141..=142 => 16,
        _ => return Err(format!("unsupported BCn vkFormat {vk_format}")),
    };
    let expected = bx
        .checked_mul(by)
        .and_then(|n| n.checked_mul(block_bytes))
        .ok_or("KTX2 BCn dimensions overflow")?;
    if level.len() < expected {
        return Err("KTX2 BCn level length does not match its dimensions".into());
    }
    let mut rgba = vec![0u8; width as usize * height as usize * 4];
    for ty in 0..by {
        for tx in 0..bx {
            let block = &level[(ty * bx + tx) * block_bytes..][..block_bytes];
            let texels: [[u8; 4]; 16] = match vk_format {
                131 | 132 => decode_bc1_block(block, false),
                133 | 134 => decode_bc1_block(block, true),
                137 | 138 => {
                    let alpha = decode_bc4_block(&block[..8], false);
                    let mut rgb = decode_bc1_block(&block[8..16], false);
                    for i in 0..16 {
                        rgb[i][3] = alpha[i];
                    }
                    rgb
                }
                139 | 140 => {
                    let r = decode_bc4_block(block, vk_format == 140);
                    let mut t = [[0u8; 4]; 16];
                    for i in 0..16 {
                        t[i] = [r[i], r[i], r[i], 255];
                    }
                    t
                }
                141 | 142 => {
                    let r = decode_bc4_block(&block[..8], vk_format == 142);
                    let g = decode_bc4_block(&block[8..16], vk_format == 142);
                    let mut t = [[0u8; 4]; 16];
                    for i in 0..16 {
                        // Reconstruct Z for tangent-space BC5 normal maps when R,G are in [0,255].
                        let nx = f32::from(r[i]) / 127.5 - 1.0;
                        let ny = f32::from(g[i]) / 127.5 - 1.0;
                        let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
                        let b = ((nz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                        t[i] = [r[i], g[i], b, 255];
                    }
                    t
                }
                _ => unreachable!(),
            };
            for py in 0..4 {
                let y = ty * 4 + py;
                if y >= height as usize {
                    continue;
                }
                for px in 0..4 {
                    let x = tx * 4 + px;
                    if x >= width as usize {
                        continue;
                    }
                    let dst = (y * width as usize + x) * 4;
                    rgba[dst..dst + 4].copy_from_slice(&texels[py * 4 + px]);
                }
            }
        }
    }
    Ok(rgba)
}