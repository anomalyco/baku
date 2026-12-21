// A tile stores two 8x8 bit planes: differences from the left and below.
// A rectangle is flat iff no edge inside it differs. Colour values never
// leave the caller thread. 16 MiB for an 8K atlas.
use ba_core::dom::{Kind, NativeEngine};
use glam::DVec2;
use std::io::{BufRead, BufReader, Cursor, Seek};
use std::path::{Component, Path, PathBuf};

const SOURCE_FILE: i64 = 1;
const SOURCE_GENERATED: i64 = 4;
/// Pixels an image may have to be decoded whole.
const MAX_DECODED: u64 = 4 * 1024 * 1024;

// The file a stored image path names, when it is one inside the folder of
// the open document, which is where the engine reads image files from.
fn document_file(document: &str, stored: &str) -> Option<PathBuf> {
    if document.is_empty() {
        return None;
    }
    let relative = Path::new(stored.strip_prefix("//").unwrap_or(stored));
    if !relative
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
    {
        return None;
    }
    let base = Path::new(document)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let root = base.canonicalize().ok()?;
    let target = root.join(relative).canonicalize().ok()?;
    (target.starts_with(&root) && target.is_file()).then_some(target)
}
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

    // Only called by a face using this image, once per pose. Still images
    // only: a sequence or movie has no single atlas. A PNG is streamed a row
    // at a time; other formats are decoded whole, and only when small.
    pub(super) fn read(engine: &NativeEngine, image: u64) -> Option<Self> {
        let record = engine.document().get(image)?;
        let source = record.int("source");
        // The image the node points at, not another one of its name.
        let handle = engine
            .items(Kind::Image)
            .into_iter()
            .find(|handle| handle.old() == image)?;
        let pixels = match source {
            SOURCE_FILE => {
                let size = match engine.image_packed_bytes(handle).ok()? {
                    Some(bytes) => {
                        if let Some(atlas) = Self::stream(Cursor::new(bytes.as_slice())) {
                            return Some(atlas);
                        }
                        image::ImageReader::new(Cursor::new(bytes.as_slice()))
                            .with_guessed_format()
                            .ok()?
                            .into_dimensions()
                    }
                    None => {
                        let stored = engine.image_filepath(handle).ok()?;
                        let path = document_file(&engine.file_path(), &stored)?;
                        if let Some(atlas) =
                            Self::stream(BufReader::new(std::fs::File::open(&path).ok()?))
                        {
                            return Some(atlas);
                        }
                        image::image_dimensions(&path)
                    }
                };
                let (w, h) = size.ok()?;
                u64::from(w) * u64::from(h)
            }
            SOURCE_GENERATED => {
                let side = |key: &str| u64::try_from(record.int(key)).ok();
                side("gen_x")?.checked_mul(side("gen_y")?)?
            }
            _ => return None,
        };
        if pixels > MAX_DECODED {
            return None;
        }
        let pixels = engine.image_pixels(handle).ok()?;
        let (w, h) = (pixels.width as usize, pixels.height as usize);
        if pixels.rgba.len() != w.checked_mul(h)?.checked_mul(4)? {
            return None;
        }
        let mut a = Self::new(w, h)?;
        let mut prev = &[][..];
        for (y, row) in pixels.rgba.chunks_exact(w * 4).enumerate() {
            a.row(y, row, prev, 4);
            prev = row;
        }
        Some(a.finish())
    }

    // A non-interlaced still PNG of 8 or 16 bits, one row in memory at a time.
    fn stream<R: BufRead + Seek>(encoded: R) -> Option<Self> {
        let mut reader = png::Decoder::new(encoded).read_info().ok()?;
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
            let stride = data.len() / a.width;
            if stride == 0 || (y > 0 && prev.len() != data.len()) {
                return None;
            }
            // PNG rows arrive top down. Build from the top; flip the
            // query coordinates once instead of reversing the stream.
            a.row(y, data, &prev, stride);
            prev.clear();
            prev.extend_from_slice(data);
        }
        a.top_down = true;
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

    #[test]
    fn image_files_are_read_inside_the_document_folder_only() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("project");
        std::fs::create_dir_all(folder.join("textures")).unwrap();
        std::fs::write(folder.join("textures/label.png"), b"png").unwrap();
        std::fs::write(dir.path().join("secret.png"), b"png").unwrap();
        let document = folder.join("scene.blend");
        let document = document.to_str().unwrap();
        let inside = document_file(document, "//textures/label.png").unwrap();
        assert!(inside.ends_with("textures/label.png"));
        assert!(document_file(document, "textures/./label.png").is_some());
        for stored in [
            "//../secret.png",
            "//textures/../../secret.png",
            "//textures/missing.png",
            "//textures",
            "/etc/hosts",
            "",
        ] {
            assert!(document_file(document, stored).is_none(), "{stored}");
        }
        // An unsaved document has no folder to read from.
        assert!(document_file("", "//textures/label.png").is_none());
        assert!(document_file("", "/etc/hosts").is_none());
    }

    #[test]
    fn a_streamed_png_is_the_atlas_its_pixels_are() {
        let mut image = image::RgbaImage::from_pixel(16, 16, image::Rgba([200, 10, 10, 255]));
        // One odd texel in the top row, which is the last row of the atlas.
        image.put_pixel(12, 0, image::Rgba([0, 0, 0, 255]));
        let mut png = Cursor::new(vec![]);
        image.write_to(&mut png, image::ImageFormat::Png).unwrap();
        let atlas = Atlas::stream(Cursor::new(png.get_ref().as_slice())).unwrap();
        let at = |x: f64, y: f64| DVec2::new(x / 16., y / 16.);
        assert!(atlas.uniform([at(1., 1.), at(9., 1.), at(1., 9.)], true));
        assert!(atlas.uniform([at(1., 10.), at(9., 15.5), at(1., 15.5)], true));
        assert!(!atlas.uniform([at(10., 10.), at(14., 15.5), at(10., 15.5)], true));
        // Not a PNG, or cut short.
        assert!(Atlas::stream(Cursor::new(&b"GIF89a"[..])).is_none());
        let cut = &png.get_ref()[..png.get_ref().len() / 2];
        assert!(Atlas::stream(Cursor::new(cut)).is_none());
    }
}
