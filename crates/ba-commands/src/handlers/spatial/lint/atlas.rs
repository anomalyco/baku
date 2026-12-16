// A tile stores two 8x8 bit planes: differences from the left and below.
// A rectangle is flat iff no edge inside it differs. Colour values and
// RNA handles never leave the caller thread. 16 MiB for an 8K atlas.
use crate::handlers::asset::{rna::R, shader};
use glam::DVec2;
use std::io::BufReader;

pub(super) struct Atlas {
    top_down: bool,
    width: usize,
    height: usize,
    tiles: Vec<[u64; 2]>,
    mixed: Vec<u32>,
}

impl Atlas {
    fn new(width: usize, height: usize) -> Option<Self> {
        if width == 0 || height == 0 || width.checked_mul(height)? > 16384 * 16384 {
            return None;
        }
        let len = width.div_ceil(8) * height.div_ceil(8);
        Some(Self {
            top_down: false,
            width,
            height,
            tiles: vec![[0; 2]; len],
            mixed: Vec::new(),
        })
    }

    fn row<T: PartialEq>(&mut self, y: usize, row: &[T], previous: &[T], stride: usize) {
        for x in 0..self.width {
            let k = x * stride;
            let pixel = &row[k..k + stride];
            let tile = &mut self.tiles[(y / 8) * self.width.div_ceil(8) + x / 8];
            let bit = 1 << ((y % 8) * 8 + x % 8);
            if x > 0 && pixel != &row[k - stride..k] {
                tile[0] |= bit;
            }
            if y > 0 && pixel != &previous[k..k + stride] {
                tile[1] |= bit;
            }
        }
    }

    // Only called by a face using this image. Stream nonresident PNGs
    // one row at a time. The RNA interface only offers whole-array reads:
    // never materialize an unbounded float buffer for a lint exemption.
    pub(super) fn read(image: R) -> Option<Self> {
        let source = image.string("source").ok()?;
        if source == "FILE"
            && !image.boolean("has_data").ok()?
            && image.opt("packed_file").ok()?.is_none()
        {
            let path = shader::resolved_image_disk_path(&image.string("filepath").ok()?)?;
            let mut reader = png::Decoder::new(BufReader::new(std::fs::File::open(path).ok()?))
                .read_info()
                .ok()?;
            let info = reader.info();
            if info.interlaced
                || info.animation_control.is_some()
                || !matches!(
                    info.bit_depth,
                    png::BitDepth::Eight | png::BitDepth::Sixteen
                )
            {
                return None;
            }
            let mut a = Self::new(info.width as usize, info.height as usize)?;
            let mut prev = Vec::new();
            for y in 0..a.height {
                let row = reader.next_row().ok()??;
                let data = row.data();
                // PNG rows arrive top down. Build from the top; flip the
                // query coordinates once instead of reversing the stream.
                a.row(y, data, &prev, data.len() / a.width);
                prev.clear();
                prev.extend_from_slice(data);
            }
            reader.finish().ok()?;
            a.top_down = true;
            return Some(a.finish());
        }
        if !matches!(source.as_str(), "FILE" | "GENERATED") {
            return None;
        }
        let size = image.array("size").ok()?;
        let [w, h] = size[..] else { return None };
        let (w, h) = (w as usize, h as usize);
        if w.checked_mul(h)? > 4 * 1024 * 1024 {
            return None;
        }
        let mut a = Self::new(w, h)?;
        let pixels = image.pixels().ok()?;
        if pixels.len() != w * h * 4 {
            return None;
        }
        let mut prev = &[][..];
        for (y, row) in pixels.chunks_exact(w * 4).enumerate() {
            a.row(y, row, prev, 4);
            prev = row;
        }
        Some(a.finish())
    }

    // Summed area of nonempty tiles. Reject a varied interior in O(1)
    // and check only boundary bits in partially covered tiles.
    fn finish(mut self) -> Self {
        let stride = self.width.div_ceil(8) + 1;
        self.mixed = vec![0; stride * (self.height.div_ceil(8) + 1)];
        for (y, row) in self.tiles.chunks(stride - 1).enumerate() {
            let mut sum = 0;
            for (x, tile) in row.iter().enumerate() {
                sum += u32::from(*tile != [0, 0]);
                let i = (y + 1) * stride + x + 1;
                self.mixed[i] = self.mixed[i - stride] + sum;
            }
        }
        self
    }

    pub(super) fn uniform(&self, uv: [DVec2; 3], nearest: bool) -> bool {
        let range = |axis: usize, n: usize| {
            let [a, b, c] = uv.map(|v| v[axis] * n as f64);
            let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
            let (lo, hi) = if nearest {
                (lo.floor(), hi.floor())
            } else {
                ((lo - 0.5).floor(), (hi - 0.5).ceil())
            };
            if lo < 0. || hi >= n as f64 {
                return None;
            }
            // One texel proves nothing about the surrounding swatch.
            let (lo, hi) = (lo as usize, hi as usize);
            Some(if lo == hi {
                (lo.saturating_sub(1), (hi + 1).min(n - 1))
            } else {
                (lo, hi)
            })
        };
        let (Some((x0, x1)), Some((mut y0, mut y1))) =
            (range(0, self.width), range(1, self.height))
        else {
            return false;
        };
        if self.top_down {
            (y0, y1) = (self.height - 1 - y1, self.height - 1 - y0);
        }
        let stride = self.width.div_ceil(8);
        let sum = |x, y| self.mixed[y * (stride + 1) + x];
        let (l, r, b, t) = (x0 / 8, x1 / 8, y0 / 8, y1 / 8);
        let mixed = |x, y, u, v| sum(x, y) + sum(u, v) != sum(x, v) + sum(u, y);
        if !mixed(l, b, r + 1, t + 1) {
            return true;
        }
        if r > l + 1 && t > b + 1 && mixed(l + 1, b + 1, r, t) {
            return false;
        }
        let tile_ok = |tx: usize, ty: usize| {
            let [dx, dy] = self.tiles[ty * stride + tx];
            if dx | dy == 0 {
                return true;
            }
            let mask = |start: usize, end: usize, base: usize| {
                let lo = start.saturating_sub(base).min(8);
                let hi = (end + 1 - base).min(8);
                (1u64 << hi) - (1u64 << lo)
            };
            let xs = mask(x0, x1, tx * 8);
            let cols = |x| x * 0x0101010101010101u64;
            let row_mask = |start: usize| {
                let lo = start.saturating_sub(ty * 8).min(8);
                let hi = (y1 + 1 - ty * 8).min(8);
                let ones = |n: usize| {
                    if n == 8 {
                        u64::MAX
                    } else {
                        (1u64 << (8 * n)) - 1
                    }
                };
                ones(hi) ^ ones(lo)
            };
            dx & cols(mask(x0 + 1, x1, tx * 8)) & row_mask(y0) == 0
                && dy & cols(xs) & row_mask(y0 + 1) == 0
        };
        (l..=r).all(|x| tile_ok(x, b) && tile_ok(x, t))
            && (b + 1..t).all(|y| tile_ok(l, y) && tile_ok(r, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edge_tiles_and_interior_differences_match_a_pixel_oracle() {
        let (w, h) = (37, 29);
        let mut pixels = vec![0; w * h];
        for (x, y) in [(0, 0), (8, 8), (17, 11), (36, 28)] {
            pixels[y * w + x] = 1;
        }
        let mut atlas = Atlas::new(w, h).unwrap();
        for y in 0..h {
            atlas.row(
                y,
                &pixels[y * w..(y + 1) * w],
                &pixels[y.saturating_sub(1) * w..y * w],
                1,
            );
        }
        let atlas = atlas.finish();
        let p = |x, y| DVec2::new((x as f64 + 0.5) / w as f64, (y as f64 + 0.5) / h as f64);
        for y in 0..h - 1 {
            for x in 0..w - 1 {
                for (u, v) in [
                    (x + 1, y + 1),
                    ((x + 9).min(w - 1), (y + 7).min(h - 1)),
                    (w - 1, h - 1),
                ] {
                    let expected =
                        (y..=v).all(|j| (x..=u).all(|i| pixels[j * w + i] == pixels[y * w + x]));
                    assert_eq!(
                        atlas.uniform([p(x, y), p(u, y), p(x, v)], true),
                        expected,
                        "{x} {y} {u} {v}"
                    );
                }
            }
        }
    }
}
