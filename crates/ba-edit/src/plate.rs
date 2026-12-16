//! Opaque linear RGBA HALF plates. Have exr validate and serialize the
//! header. Append single-part ZIP16 scanline chunks in increasing order.
use crate::{color, parallel};
use anyhow::{Result, ensure};
use exr::{
    compression::Compression,
    meta::{
        BlockDescription, MetaData,
        attribute::{ChannelDescription, LineOrder, SampleType},
        header::Header,
        magic_number,
    },
    prelude::f16,
};
use flate2::{Compress, FlushCompress, Status};
use std::{cell::RefCell, path::Path, sync::LazyLock};

mod predict;

static LINEAR: LazyLock<[u16; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| f16::from_f64(color::srgb_eotf(i as u8)).to_bits()));

struct Zip {
    codec: Compress,
    delta: Vec<u8>,
}

impl Zip {
    fn new() -> Self {
        Self {
            codec: Compress::new(flate2::Compression::fast(), true),
            delta: Vec::new(),
        }
    }

    fn block(&mut self, width: usize, rgb: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let n = rgb.len() / 3 * 8;
        self.delta.resize(n, 0);
        predict::encode(width, rgb, &mut self.delta);
        self.codec.reset();
        let start = out.len();
        out.reserve(n);
        let status = self
            .codec
            .compress_vec(&self.delta, out, FlushCompress::Finish)?;
        if status != Status::StreamEnd || out.len() - start >= n {
            // ZIP would expand. Store the original interleaved HALF data.
            out.truncate(start);
            let lut = &*LINEAR;
            for row in rgb.chunks_exact(3 * width) {
                for _ in 0..width {
                    out.extend(f16::ONE.to_le_bytes());
                }
                for c in [2, 1, 0] {
                    for p in row.as_chunks::<3>().0 {
                        out.extend(lut[p[c] as usize].to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }
}

struct Plate {
    size: (usize, usize),
    prefix: usize,
    bytes: Vec<u8>,
    zip: Zip,
}

thread_local! {
    static PLATE: RefCell<Plate> = RefCell::new(Plate {
        size: (0, 0),
        prefix: 0,
        bytes: Vec::new(),
        zip: Zip::new(),
    });
}

impl Plate {
    fn prepare(&mut self, w: usize, h: usize) -> Result<()> {
        if self.size != (w, h) {
            let channels = ["A", "B", "G", "R"]
                .into_iter()
                .map(|c| ChannelDescription::named(c, SampleType::F16))
                .collect();
            let header = Header::new("plate".into(), (w, h), channels).with_encoding(
                Compression::ZIP16,
                BlockDescription::ScanLines,
                LineOrder::Increasing,
            );
            let headers = [header];
            let requirements = MetaData::validate(&headers, true)?;
            self.bytes.clear();
            magic_number::write(&mut self.bytes)?;
            requirements.write(&mut self.bytes)?;
            Header::write_all(&headers, &mut self.bytes, false)?;
            self.size = (w, h);
            self.prefix = self.bytes.len();
        }
        self.bytes.resize(self.prefix + 8 * h.div_ceil(16), 0);
        Ok(())
    }
}

pub(super) fn write_plate(path: &Path, img: &image::RgbImage, lanes: usize) -> Result<()> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    ensure!(w > 0 && h > 0, "empty EXR");
    let rows = img.as_raw().chunks(16 * 3 * w);
    let lanes = lanes.min(rows.len()).max(1);
    // A whole take already parallelizes frames. Use independent stripes
    // only on short exports; the common path compresses into the file
    // buffer itself and reuses both it and the deflater across frames.
    let mut parts = if lanes > 1 {
        parallel::map(lanes, lanes, |i| {
            let mut zip = Zip::new();
            let blocks = rows
                .clone()
                .skip(i)
                .step_by(lanes)
                .map(|rgb| {
                    let mut out = Vec::new();
                    zip.block(w, rgb, &mut out)?;
                    Ok(out)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(blocks.into_iter())
        })?
    } else {
        Vec::new()
    };
    PLATE.with_borrow_mut(|plate| {
        plate.prepare(w, h)?;
        let out = &mut plate.bytes;
        for (i, rgb) in rows.enumerate() {
            let offset = plate.prefix + 8 * i;
            let start = out.len();
            out[offset..offset + 8].copy_from_slice(&(start as u64).to_le_bytes());
            out.extend(i32::try_from(i * 16)?.to_le_bytes());
            out.extend([0; 4]);
            if lanes == 1 {
                plate.zip.block(w, rgb, out)?;
            } else {
                out.extend(parts[i % lanes].next().unwrap());
            }
            let len = i32::try_from(out.len() - start - 8)?;
            out[start + 4..start + 8].copy_from_slice(&len.to_le_bytes());
        }
        std::fs::write(path, out)?;
        Ok(())
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use exr::prelude::{MetaData, Vec2, read_first_rgba_layer_from_file};
    #[test]
    fn zip16_round_trip_exact_linear_half() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("plate.exr");
        for (w, h, lanes) in [
            (1, 1, 1),
            (257, 16, 1),
            (259, 35, 3),
            (256, 33, 1),
            (256, 33, 1),
        ] {
            let img = image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([x as u8, (y * 7 + x * 13) as u8, (255 - x % 256) as u8])
            });
            write_plate(&path, &img, lanes)?;
            let meta = MetaData::read_from_file(&path, true)?;
            let header = &meta.headers[0];
            assert_eq!(header.compression, Compression::ZIP16);
            assert_eq!(header.blocks, BlockDescription::ScanLines);
            assert_eq!(header.layer_size, Vec2(w as usize, h as usize));
            assert_eq!(header.own_attributes.layer_position, Vec2(0, 0));
            assert_eq!(
                header.shared_attributes.display_window,
                exr::meta::attribute::IntegerBounds::from_dimensions(header.layer_size)
            );
            assert_eq!(header.channels.list.len(), 4);
            for (c, name) in header.channels.list.iter().zip(["A", "B", "G", "R"]) {
                assert_eq!(c, &ChannelDescription::named(name, SampleType::F16));
            }
            let image = read_first_rgba_layer_from_file(
                &path,
                |size, _| vec![[f16::ZERO; 4]; size.area()],
                move |out, p, (r, g, b, a): (f16, f16, f16, f16)| {
                    out[p.y() * w as usize + p.x()] = [r, g, b, a]
                },
            )?;
            for (actual, p) in image
                .layer_data
                .channel_data
                .pixels
                .iter()
                .zip(img.pixels())
            {
                let [r, g, b] = p.0.map(|x| f16::from_f64(color::srgb_eotf(x)));
                assert_eq!(
                    actual.map(f16::to_bits),
                    [r, g, b, f16::ONE].map(f16::to_bits)
                );
            }
        }
        Ok(())
    }
}
