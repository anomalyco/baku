//! Pure-Rust spec-compliant QOI (`qoif` v1.0) lossless RGBA8 encoder and decoder.
//!
//! Used by `BKU2` (`Encoding::Qoi`) for zero-PNG inline and remote Cycles/preview
//! raster transfers (`< 2 ms` at 1080p, zero external C dependencies).

use std::io;

pub const QOI_MAGIC: [u8; 4] = *b"qoif";
pub const QOI_HEADER_LEN: usize = 14;
pub const QOI_END_MARKER: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 1];
/// Maximum image payload budget (`128 MiB` RGBA8 = `33,554,432` pixels).
pub const MAX_RGBA_BYTES: usize = ba_protocol::watch::TOTAL;

const QOI_OP_INDEX: u8 = 0x00; // 00xxxxxx
const QOI_OP_DIFF: u8 = 0x40; // 01xxxxxx
const QOI_OP_LUMA: u8 = 0x80; // 10xxxxxx
const QOI_OP_RUN: u8 = 0xc0; // 11xxxxxx (0xc0..=0xfd, run 1..=62)
const QOI_OP_RGB: u8 = 0xfe;
const QOI_OP_RGBA: u8 = 0xff;
const QOI_MASK_2: u8 = 0xc0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QoiImage {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub colorspace: u8,
    pub pixels: Vec<u8>,
}

#[inline(always)]
const fn color_hash(px: [u8; 4]) -> usize {
    ((px[0] as usize)
        .wrapping_mul(3)
        .wrapping_add((px[1] as usize).wrapping_mul(5))
        .wrapping_add((px[2] as usize).wrapping_mul(7))
        .wrapping_add((px[3] as usize).wrapping_mul(11)))
        & 63
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Encode a 4-channel `RGBA8` buffer (`width * height * 4` bytes) into a lossless QOI stream.
pub fn encode_rgba8(width: u32, height: u32, rgba: &[u8], colorspace: u8) -> io::Result<Vec<u8>> {
    if width == 0 || height == 0 || colorspace > 1 {
        return Err(invalid("invalid QOI dimensions or colorspace"));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .filter(|&n| n <= MAX_RGBA_BYTES)
        .ok_or_else(|| invalid("QOI image dimensions exceed safety limit"))?;
    if rgba.len() != expected {
        return Err(invalid("QOI input buffer length mismatch"));
    }

    let mut out = Vec::with_capacity(QOI_HEADER_LEN + (expected / 2).max(64) + 8);
    out.extend_from_slice(&QOI_MAGIC);
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.push(4);
    out.push(colorspace);

    let mut index = [[0u8; 4]; 64];
    let mut prev = [0u8, 0, 0, 255];
    let mut run = 0u8;
    let pixels = rgba.as_chunks::<4>().0;
    let last_idx = pixels.len() - 1;

    for (i, &px) in pixels.iter().enumerate() {
        if px == prev {
            run += 1;
            if run == 62 || i == last_idx {
                out.push(QOI_OP_RUN | (run - 1));
                run = 0;
            }
            continue;
        }
        if run > 0 {
            out.push(QOI_OP_RUN | (run - 1));
            run = 0;
        }

        let idx = color_hash(px);
        if index[idx] == px {
            out.push(QOI_OP_INDEX | (idx as u8));
        } else {
            index[idx] = px;
            if px[3] == prev[3] {
                let vr = px[0].wrapping_sub(prev[0]) as i8;
                let vg = px[1].wrapping_sub(prev[1]) as i8;
                let vb = px[2].wrapping_sub(prev[2]) as i8;
                let vg_r = vr.wrapping_sub(vg);
                let vg_b = vb.wrapping_sub(vg);

                if (-2..=1).contains(&vr) && (-2..=1).contains(&vg) && (-2..=1).contains(&vb) {
                    out.push(
                        QOI_OP_DIFF
                            | (((vr + 2) as u8) << 4)
                            | (((vg + 2) as u8) << 2)
                            | ((vb + 2) as u8),
                    );
                } else if (-32..=31).contains(&vg)
                    && (-8..=7).contains(&vg_r)
                    && (-8..=7).contains(&vg_b)
                {
                    out.push(QOI_OP_LUMA | ((vg + 32) as u8));
                    out.push((((vg_r + 8) as u8) << 4) | ((vg_b + 8) as u8));
                } else {
                    out.extend_from_slice(&[QOI_OP_RGB, px[0], px[1], px[2]]);
                }
            } else {
                out.extend_from_slice(&[QOI_OP_RGBA, px[0], px[1], px[2], px[3]]);
            }
        }
        prev = px;
    }

    out.extend_from_slice(&QOI_END_MARKER);
    Ok(out)
}

/// Decode a QOI (`qoif`) stream (3-channel RGB or 4-channel RGBA) into 4-channel `RGBA8`.
pub fn decode_rgba8(data: &[u8]) -> io::Result<QoiImage> {
    if data.len() < QOI_HEADER_LEN + QOI_END_MARKER.len() {
        return Err(invalid("truncated QOI stream"));
    }
    if data[0..4] != QOI_MAGIC {
        return Err(invalid("invalid QOI magic"));
    }
    let width = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let height = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
    let channels = data[12];
    let colorspace = data[13];
    if width == 0 || height == 0 || !matches!(channels, 3 | 4) || colorspace > 1 {
        return Err(invalid("invalid QOI header fields"));
    }
    let rgba_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .filter(|&n| n <= MAX_RGBA_BYTES)
        .ok_or_else(|| invalid("QOI image exceeds safety limit"))?;
    if data[data.len() - 8..] != QOI_END_MARKER {
        return Err(invalid("missing QOI 8-byte end marker"));
    }

    let chunks_end = data.len() - 8;
    let mut p = QOI_HEADER_LEN;
    let mut index = [[0u8; 4]; 64];
    let mut px = [0u8, 0, 0, 255];
    let mut run = 0u8;
    let mut out = vec![0u8; rgba_len];

    for dst in out.as_chunks_mut::<4>().0 {
        if run > 0 {
            run -= 1;
        } else {
            if p >= chunks_end {
                return Err(invalid("truncated QOI pixel stream"));
            }
            let b1 = data[p];
            p += 1;
            if b1 == QOI_OP_RGB {
                if p + 3 > chunks_end {
                    return Err(invalid("truncated QOI_OP_RGB"));
                }
                px[0] = data[p];
                px[1] = data[p + 1];
                px[2] = data[p + 2];
                p += 3;
            } else if b1 == QOI_OP_RGBA {
                if p + 4 > chunks_end {
                    return Err(invalid("truncated QOI_OP_RGBA"));
                }
                px[0] = data[p];
                px[1] = data[p + 1];
                px[2] = data[p + 2];
                px[3] = data[p + 3];
                p += 4;
            } else {
                match b1 & QOI_MASK_2 {
                    QOI_OP_INDEX => {
                        px = index[(b1 & 0x3f) as usize];
                    }
                    QOI_OP_DIFF => {
                        px[0] = px[0].wrapping_add(((b1 >> 4) & 0x03).wrapping_sub(2));
                        px[1] = px[1].wrapping_add(((b1 >> 2) & 0x03).wrapping_sub(2));
                        px[2] = px[2].wrapping_add((b1 & 0x03).wrapping_sub(2));
                    }
                    QOI_OP_LUMA => {
                        if p >= chunks_end {
                            return Err(invalid("truncated QOI_OP_LUMA"));
                        }
                        let b2 = data[p];
                        p += 1;
                        let vg = (b1 & 0x3f).wrapping_sub(32);
                        px[0] = px[0].wrapping_add(vg.wrapping_sub(8).wrapping_add((b2 >> 4) & 0x0f));
                        px[1] = px[1].wrapping_add(vg);
                        px[2] = px[2].wrapping_add(vg.wrapping_sub(8).wrapping_add(b2 & 0x0f));
                    }
                    QOI_OP_RUN => {
                        run = b1 & 0x3f;
                    }
                    _ => unreachable!(),
                }
            }
            if (b1 & QOI_MASK_2) != QOI_OP_RUN || b1 >= QOI_OP_RGB {
                index[color_hash(px)] = px;
            }
        }
        *dst = px;
    }

    if p != chunks_end || run != 0 {
        return Err(invalid("trailing or overrun QOI pixel data"));
    }

    Ok(QoiImage {
        width,
        height,
        channels,
        colorspace,
        pixels: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qoi_exercises_all_six_ops_and_roundtrips_bit_exact() {
        let w = 64u32;
        let h = 48u32;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let px = match (x + y) % 9 {
                    0..=2 => [20, 40, 60, 255], // QOI_OP_RUN + QOI_OP_INDEX
                    3 => [21, 39, 61, 255],     // QOI_OP_DIFF
                    4 => [0, 255, 1, 255],      // wrap-around mod 256
                    5 => [1, 0, 255, 255],      // wrap-around QOI_OP_DIFF (-1 / +1 across 0/255!)
                    6 => [18, 24, 15, 255],     // QOI_OP_LUMA
                    7 => [200, 11, 140, 255],   // QOI_OP_RGB
                    _ => [90, 180, 240, 127],   // QOI_OP_RGBA (alpha change)
                };
                rgba.extend_from_slice(&px);
            }
        }
        let encoded = encode_rgba8(w, h, &rgba, 0).expect("qoi encode");
        assert_eq!(&encoded[0..4], b"qoif");
        assert_eq!(&encoded[encoded.len() - 8..], &QOI_END_MARKER);

        let decoded = decode_rgba8(&encoded).expect("qoi decode");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        assert_eq!(decoded.channels, 4);
        assert_eq!(decoded.colorspace, 0);
        assert_eq!(decoded.pixels, rgba);
    }

    #[test]
    fn qoi_fail_closed_rejects_corrupt_streams() {
        let valid = encode_rgba8(
            2,
            2,
            &[10, 20, 30, 255, 10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 128],
            0,
        )
        .unwrap();
        assert!(decode_rgba8(&valid[..10]).is_err());
        let mut bad_magic = valid.clone();
        bad_magic[0] = 0x89; // PNG byte rejected!
        assert!(decode_rgba8(&bad_magic).is_err());

        let mut bad_end = valid.clone();
        let n = bad_end.len();
        bad_end[n - 1] = 2;
        assert!(decode_rgba8(&bad_end).is_err());

        let mut trailing = valid;
        let insert_at = trailing.len() - 8;
        trailing.insert(insert_at, 0x00);
        assert!(decode_rgba8(&trailing).is_err());
    }
}