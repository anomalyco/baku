//! Opaque, associated linear RGBA HALF plates. Use exr for the header,
//! offset table and chunks; specialize the RGB8 -> ZIP16 path.
use crate::{color, parallel};
use anyhow::{Result, ensure};
use exr::{
    block::{
        chunk::{Chunk, CompressedBlock, CompressedScanLineBlock},
        writer::{ChunksWriter, write_chunks_with},
    },
    compression::Compression,
    meta::{
        BlockDescription,
        attribute::{ChannelDescription, LineOrder, SampleType},
        header::Header,
    },
    prelude::f16,
};
use flate2::{Compress, FlushCompress, Status};
use std::{fs::File, io::BufWriter, path::Path, sync::LazyLock};

static LINEAR: LazyLock<[u16; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| f16::from_f64(color::srgb_eotf(i as u8)).to_bits()));

struct Zip {
    codec: Compress,
    shuffled: Vec<u8>,
    delta: Vec<u8>,
}

impl Zip {
    fn new() -> Self {
        Self {
            codec: Compress::new(flate2::Compression::fast(), true),
            shuffled: Vec::new(),
            delta: Vec::new(),
        }
    }

    fn block(&mut self, width: usize, rgb: &[u8]) -> Result<Vec<u8>> {
        let lut = &*LINEAR;
        let n = rgb.len() / 3 * 8;
        self.shuffled.resize(n, 0);
        let (low, high) = self.shuffled.split_at_mut(n / 2);
        // ZIP splits the little-endian stream into even and odd bytes.
        // Emit directly into those planes in scanline-major A,B,G,R order.
        for ((src, lo), hi) in rgb
            .chunks_exact(3 * width)
            .zip(low.chunks_exact_mut(4 * width))
            .zip(high.chunks_exact_mut(4 * width))
        {
            lo[..width].fill(0);
            hi[..width].fill(0x3c);
            for (c, (l, h)) in lo[width..]
                .chunks_exact_mut(width)
                .zip(hi[width..].chunks_exact_mut(width))
                .enumerate()
            {
                for ((pixel, a), b) in src.as_chunks::<3>().0.iter().zip(l).zip(h) {
                    [*a, *b] = lut[pixel[2 - c] as usize].to_le_bytes();
                }
            }
        }
        // Separate input and output let LLVM vectorize adjacent differences.
        self.delta.resize(n, 0);
        self.delta[0] = self.shuffled[0];
        for (out, pair) in self.delta[1..].iter_mut().zip(self.shuffled.windows(2)) {
            *out = pair[1].wrapping_sub(pair[0]).wrapping_add(128);
        }
        self.codec.reset();
        let mut out = Vec::with_capacity(n);
        let status = self
            .codec
            .compress_vec(&self.delta, &mut out, FlushCompress::Finish)?;
        if status != Status::StreamEnd || out.len() >= n {
            // An unprofitable ZIP block must be stored untransformed.
            out.clear();
            let (low, high) = self.shuffled.split_at(n / 2);
            for (&a, &b) in low.iter().zip(high) {
                out.extend([a, b]);
            }
        }
        Ok(out)
    }
}

pub(super) fn write_plate(path: &Path, img: &image::RgbImage, lanes: usize) -> Result<()> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    ensure!(w > 0 && h > 0, "empty EXR");
    let channels = ["A", "B", "G", "R"]
        .into_iter()
        .map(|c| ChannelDescription::named(c, SampleType::F16))
        .collect();
    let header = Header::new("plate".into(), (w, h), channels).with_encoding(
        Compression::ZIP16,
        BlockDescription::ScanLines,
        LineOrder::Increasing,
    );
    let rows = img.as_raw().chunks(16 * 3 * w);
    // Whole takes already parallelize frames. Share the worker budget
    // across stripes when there are fewer frames than workers.
    let lanes = lanes.min(rows.len());
    let parts = parallel::map(lanes, lanes, |i| {
        let mut zip = Zip::new();
        rows.clone()
            .skip(i)
            .step_by(lanes)
            .map(|rgb| zip.block(w, rgb))
            .collect::<Result<Vec<_>>>()
    })?;
    let mut parts: Vec<_> = parts.into_iter().map(Vec::into_iter).collect();
    let file = BufWriter::with_capacity(256 * 1024, File::create(path)?);
    write_chunks_with(
        file,
        std::iter::once(header).collect(),
        true,
        |_, writer| {
            for i in 0..rows.len() {
                let block = CompressedScanLineBlock {
                    y_coordinate: (16 * i) as i32,
                    compressed_pixels_le: parts[i % lanes].next().unwrap(),
                };
                writer.write_chunk(
                    i,
                    Chunk {
                        layer_index: 0,
                        compressed_block: CompressedBlock::ScanLine(block),
                    },
                )?;
            }
            Ok(())
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use exr::prelude::{MetaData, Vec2, read_first_rgba_layer_from_file};
    #[test]
    fn zip16_round_trip_exact_linear_half() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("plate.exr");
        for (w, h) in [(1, 1), (257, 16), (259, 35)] {
            let img = image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([x as u8, (y * 7 + x * 13) as u8, (255 - x % 256) as u8])
            });
            write_plate(&path, &img, 3)?;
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
