use super::*;
use std::{
    fs::{self, File},
    io::BufWriter,
    path::{Path, PathBuf},
    thread,
};

impl Bake {
    fn index(&self, x: u32, y: u32) -> Option<usize> {
        let n = self.settings.resolution;
        if x >= n || y >= n {
            return None;
        }
        let p = self.seeds[(x + y * n) as usize].checked_sub(1)?;
        let (x, y) = (p % n, p / n);
        let tile = self.lookup[(x / 8 + y / 8 * n.div_ceil(8)) as usize];
        Some((tile * 64 + (y % 8) * 8 + x % 8) as usize)
    }
    fn read(&self, map: usize, pixel: usize) -> [f32; 3] {
        let at = pixel * self.settings.maps.len() + map;
        if self.settings.format == Format::Png8 {
            let bytes = self.data[at].to_le_bytes();
            return std::array::from_fn(|i| f32::from(bytes[i]) / 255.);
        }
        let offset = at * 3;
        std::array::from_fn(|i| f32::from_bits(self.data[offset + i]))
    }
    pub fn pixel(&self, map: Map, x: u32, y: u32) -> Option<[f32; 3]> {
        let i = self.settings.maps.iter().position(|m| *m == map)?;
        Some(self.read(i, self.index(x, y)?))
    }
    fn encode(&self, map: usize, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let n = self.settings.resolution;
        let rgb = |x, y| self.index(x, y).map_or([0.; 3], |p| self.read(map, p));
        if self.settings.format == Format::Exr32 {
            exr::prelude::write_rgb_file(path, n as usize, n as usize, |x, y| {
                let [r, g, b] = rgb(x as u32, y as u32);
                (r, g, b)
            })?;
            return Ok(());
        }
        let wide = self.settings.format == Format::Png16;
        let mut enc = png::Encoder::new(BufWriter::new(File::create(path)?), n, n);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(if wide {
            png::BitDepth::Sixteen
        } else {
            png::BitDepth::Eight
        });
        enc.set_compression(png::Compression::Fast);
        let mut writer = enc.write_header()?;
        let mut bytes = Vec::with_capacity((n * n * if wide { 6 } else { 3 }) as usize);
        for y in 0..n {
            for x in 0..n {
                if wide {
                    for v in rgb(x, y) {
                        bytes.extend_from_slice(&((v * 65535.).round() as u16).to_be_bytes());
                    }
                } else {
                    let packed = self
                        .index(x, y)
                        .map_or(0, |p| self.data[p * self.settings.maps.len() + map]);
                    bytes.extend_from_slice(&packed.to_le_bytes()[..3]);
                }
            }
        }
        writer.write_image_data(&bytes)?;
        writer.finish()?;
        Ok(())
    }
    /// Callers that publish sets transactionally should supply staged paths.
    pub fn write(&self, paths: &[PathBuf]) -> Result<()> {
        ensure!(
            paths.len() == self.settings.maps.len(),
            "provide one output per map"
        );
        thread::scope(|scope| {
            let threads: Vec<_> = paths
                .iter()
                .enumerate()
                .map(|(i, path)| scope.spawn(move || self.encode(i, path)))
                .collect();
            for t in threads {
                t.join().map_err(|_| anyhow::anyhow!("encoder panic"))??;
            }
            Ok(())
        })
    }
}
