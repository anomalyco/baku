//! PNG writer: export_uv_png.py's GPU pass, rasterised in Rust.
//!
//! Stock draws the layout into an offscreen RGBA8 framebuffer (GPUOffScreen, no MSAA): one
//! triangle batch of every polygon in its material's colour at the operator's opacity, with
//! GPU_BLEND_ALPHA, then one LINES batch of every polygon edge in black.
//!
//! Three details of that pass decide the bytes of the image, so they are reproduced here:
//! * Flat fills are rasterised at sample points (pixel centres) with the top-left inclusion rule,
//!   so fill edges are hard, not anti-aliased.
//! * Edges are drawn as screen-space quads one pixel either side of the segment, with alpha
//!   1 - |distance| (the POLYLINE_UNIFORM_COLOR shader's smooth line), so outlines are
//!   anti-aliased and join with butt caps.
//! * Each draw blends into 8-bit storage (dst = src*src_a + dst*(1-src_a), alpha
//!   dst = src_a + dst_a*(1-src_a)) quantised per write. The GPU's float-to-8-bit conversion
//!   rounds halves down, which is what the pixel values below reproduce.
//!
//! The framebuffer holds premultiplied colour. The add-on saves the pixels through OpenImageIO,
//! whose PNG writer unassociates alpha (rgb/a), so the file's colour channels are the
//! unpremultiplied values while its alpha channel is the framebuffer's.
//!
//! Fills, alpha and axis-aligned outlines come out bit-identical to stock. A diagonal or
//! fractional anti-aliased outline can land one 8-bit step the other side of stock's: the GPU
//! interpolates the outline coverage in single precision, and its last-bit rounding decides
//! whether a value exactly halfway between two steps rounds up or down.

use super::Face;
use super::Result;
use image::ImageEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use std::io::{BufWriter, Write};
use std::path::Path;

/// export_uv_png.export: one offscreen pass per tile, saved as RGBA8 PNG.
pub fn write(
    path: &Path,
    tile: [i32; 2],
    faces: &[Face],
    width: i32,
    height: i32,
    opacity: f64,
) -> Result<()> {
    let (width, height) = (width.max(1) as usize, height.max(1) as usize);
    let pixel_count = width
        .checked_mul(height)
        .ok_or("size: the image is too large")?;
    // The canvas is six bytes per pixel while it is rasterised (one RGBA8 tile plus the blends'
    // working values), so bound it per tile instead of trusting the operator's size range.
    if pixel_count as u64 > super::MAX_TILE_PIXELS {
        return Err(format!(
            "size: a {width}x{height} tile needs {pixel_count} pixels, above the {} pixel per-tile budget",
            super::MAX_TILE_PIXELS
        ));
    }
    let pixels = pixel_count
        .checked_mul(4)
        .ok_or("size: the image is too large")?;
    let mut canvas = Canvas {
        width,
        height,
        pixels: vec![0; pixels],
    };
    let opacity = (opacity.clamp(0.0, 1.0)) as f32;
    let corners: Vec<Vec<[f64; 2]>> = faces
        .iter()
        .map(|face| {
            face.uvs
                .iter()
                .map(|uv| {
                    [
                        (uv[0] - f64::from(tile[0])) * width as f64,
                        (1.0 - uv[1] + f64::from(tile[1])) * height as f64,
                    ]
                })
                .collect()
        })
        .collect();
    // draw_background_colors: every polygon's triangles, in file order.
    for (face, points) in faces.iter().zip(&corners) {
        let color = [
            face.color[0] as f32,
            face.color[1] as f32,
            face.color[2] as f32,
        ];
        for triangle in triangulate(points) {
            canvas.fill_triangle(
                [
                    points[triangle[0]],
                    points[triangle[1]],
                    points[triangle[2]],
                ],
                color,
                opacity,
            );
        }
    }
    // draw_lines: every polygon edge, in file order, over the fills.
    for points in &corners {
        for index in 0..points.len() {
            let start = points[index];
            let end = points[(index + 1) % points.len()];
            canvas.line(start, end);
        }
    }
    canvas.save(path)
}

struct Canvas {
    width: usize,
    height: usize,
    /// Premultiplied RGBA8, row 0 at the top of the image (the add-on's OIIO write order).
    pixels: Vec<u8>,
}

impl Canvas {
    /// The GPU's float-to-unorm8 conversion: round to nearest, halves toward zero.
    /// The GPU's float-to-8-bit conversion: the normalised value times 255, rounded to the
    /// nearest step with halves toward zero (as the offscreen pass' bytes show).
    fn quantize(value: f32) -> u8 {
        let scaled = f64::from(value) * 255.0;
        if scaled <= 0.0 || scaled.is_nan() {
            return 0;
        }
        let rounded = (scaled - 0.5).ceil();
        if rounded >= 255.0 { 255 } else { rounded as u8 }
    }

    fn blend(&mut self, x: usize, y: usize, src: [f32; 4]) {
        // GPU_BLEND_ALPHA: rgb = src.rgb*src_a + dst.rgb*(1-src_a), alpha = src_a +
        // dst_a*(1-src_a), with the destination read back as a normalised float (the division
        // by 255 is part of the GPU's own blend, and its rounding is what the image shows).
        let index = (y * self.width + x) * 4;
        let dst = &mut self.pixels[index..index + 4];
        let alpha = src[3];
        let inverse = 1.0 - alpha;
        for channel in 0..4 {
            let value = if channel == 3 {
                alpha + f32::from(dst[3]) / 255.0 * inverse
            } else {
                src[channel] * alpha + f32::from(dst[channel]) / 255.0 * inverse
            };
            dst[channel] = Self::quantize(value);
        }
    }

    /// One flat-shaded triangle, sampled at pixel centres with the top-left rule.
    fn fill_triangle(&mut self, points: [[f64; 2]; 3], color: [f32; 3], opacity: f32) {
        let [a, b, c] = points;
        let area = edge(a, b, c);
        if area == 0.0 {
            return;
        }
        let (a, b, c) = if area > 0.0 { (a, b, c) } else { (a, c, b) };
        let min_x = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
        let max_x = (a[0].max(b[0]).max(c[0]).ceil() as i64).min(self.width as i64);
        let min_y = a[1].min(b[1]).min(c[1]).floor().max(0.0) as usize;
        let max_y = (a[1].max(b[1]).max(c[1]).ceil() as i64).min(self.height as i64);
        if max_x <= min_x as i64 || max_y <= min_y as i64 {
            return;
        }
        let src = [color[0], color[1], color[2], opacity];
        for y in min_y..max_y as usize {
            let py = y as f64 + 0.5;
            for x in min_x..max_x as usize {
                let px = x as f64 + 0.5;
                let point = [px, py];
                let e0 = edge(b, c, point);
                let e1 = edge(c, a, point);
                let e2 = edge(a, b, point);
                if e0 < 0.0 || e1 < 0.0 || e2 < 0.0 {
                    continue;
                }
                if (e0 == 0.0 && !top_left(b, c))
                    || (e1 == 0.0 && !top_left(c, a))
                    || (e2 == 0.0 && !top_left(a, b))
                {
                    continue;
                }
                self.blend(x, y, src);
            }
        }
    }

    /// One anti-aliased line segment: the POLYLINE_UNIFORM_COLOR shader's quad, alpha 1 - |d|.
    fn line(&mut self, start: [f64; 2], end: [f64; 2]) {
        let (dx, dy) = (end[0] - start[0], end[1] - start[1]);
        let length = (dx * dx + dy * dy).sqrt();
        if length <= 0.0 || !length.is_finite() {
            return;
        }
        let direction = [dx / length, dy / length];
        let normal = [-direction[1], direction[0]];
        let corners = [
            [start[0] + normal[0], start[1] + normal[1]],
            [end[0] + normal[0], end[1] + normal[1]],
            [end[0] - normal[0], end[1] - normal[1]],
            [start[0] - normal[0], start[1] - normal[1]],
        ];
        let min_x = (corners
            .iter()
            .map(|p| p[0])
            .fold(f64::INFINITY, f64::min)
            .floor()
            .max(0.0)) as usize;
        let max_x = (corners
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as i64)
            .min(self.width as i64);
        let min_y = (corners
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min)
            .floor()
            .max(0.0)) as usize;
        let max_y = (corners
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as i64)
            .min(self.height as i64);
        if max_x <= min_x as i64 || max_y <= min_y as i64 {
            return;
        }
        for y in min_y..max_y as usize {
            let py = y as f64 + 0.5;
            for x in min_x..max_x as usize {
                let px = x as f64 + 0.5;
                let rel = [px - start[0], py - start[1]];
                let along = rel[0] * direction[0] + rel[1] * direction[1];
                if along < 0.0 || along > length {
                    continue;
                }
                // The GPU interpolates the coverage attribute in single precision, so the
                // distance and 1 - distance are single-precision values too (that is what
                // decides whether a half-way value rounds up).
                let distance = (rel[0] * normal[0] + rel[1] * normal[1]).abs() as f32;
                if distance >= 1.0 {
                    continue;
                }
                let alpha = 1.0 - distance;
                self.blend(x, y, [0.0, 0.0, 0.0, alpha]);
            }
        }
    }

    /// save_pixels: unassociate alpha, then write the PNG.
    ///
    /// The unassociation runs in place on the canvas: the previous version cloned the whole tile
    /// (another 4 bytes per pixel, up to 256 MiB) before writing. The pixels are then encoded from
    /// that one buffer through a buffered temporary file, which is flushed and checked before the
    /// final rename.
    fn save(&mut self, path: &Path) -> Result<()> {
        for pixel in self.pixels.as_chunks_mut::<4>().0 {
            let alpha = f64::from(pixel[3]);
            if alpha > 0.0 {
                for channel in &mut pixel[..3] {
                    let value = f64::from(*channel) / alpha * 255.0;
                    let rounded = (value + 0.5).floor();
                    *channel = if rounded >= 255.0 { 255 } else { rounded as u8 };
                }
            } else {
                pixel[..3].fill(0);
            }
        }
        let width = self.width as u32;
        let height = self.height as u32;
        let pixels = &self.pixels;
        super::write_atomically(path, |file| {
            let mut writer = BufWriter::new(&mut *file);
            // The pixel bytes are what stock's add-on is compared on; the container settings only
            // decide how fast the file is written.
            PngEncoder::new_with_quality(&mut writer, CompressionType::Fast, FilterType::NoFilter)
                .write_image(pixels, width, height, image::ExtendedColorType::Rgba8)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            writer
                .flush()
                .map_err(|error| format!("{}: {error}", path.display()))
        })
    }
}

/// The signed area of the triangle (a, b, c) doubled.
fn edge(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether a boundary edge (a, b) counts as a top or left edge for the inclusion rule.
fn top_left(a: [f64; 2], b: [f64; 2]) -> bool {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    if dy < 0.0 {
        true
    } else if dy > 0.0 {
        false
    } else {
        dx < 0.0
    }
}

/// Ear clipping in the polygon's own plane; a fan when the polygon cannot be clipped (it
/// self-intersects), as the drawing of such a polygon is undefined in stock too.
fn triangulate(points: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let count = points.len();
    if count < 3 {
        return Vec::new();
    }
    if count == 3 {
        return vec![[0, 1, 2]];
    }
    let mut order: Vec<usize> = (0..count).collect();
    let signed = polygon_area(points);
    if signed < 0.0 {
        order.reverse();
    }
    let mut triangles = Vec::with_capacity(count - 2);
    let mut guard = 0;
    while order.len() > 3 {
        let mut clipped = false;
        for index in 0..order.len() {
            let previous = order[(index + order.len() - 1) % order.len()];
            let current = order[index];
            let next = order[(index + 1) % order.len()];
            let (a, b, c) = (points[previous], points[current], points[next]);
            if edge(a, b, c) <= 0.0 {
                continue;
            }
            let mut contains = false;
            for &other in &order {
                if other == previous || other == current || other == next {
                    continue;
                }
                if point_in_triangle(points[other], a, b, c) {
                    contains = true;
                    break;
                }
            }
            if contains {
                continue;
            }
            triangles.push([previous, current, next]);
            order.remove(index);
            clipped = true;
            break;
        }
        guard += 1;
        if !clipped || guard > count * count {
            break;
        }
    }
    if order.len() == 3 {
        triangles.push([order[0], order[1], order[2]]);
    } else if order.len() > 3 {
        // Ear clipping stalled on a self-intersecting or degenerate ring: fan the vertices that
        // are left so the whole face is still covered, instead of dropping the remainder of it.
        for index in 1..order.len() - 1 {
            triangles.push([order[0], order[index], order[index + 1]]);
        }
    }
    triangles
}

fn polygon_area(points: &[[f64; 2]]) -> f64 {
    let mut area = 0.0;
    for index in 0..points.len() {
        let a = points[index];
        let b = points[(index + 1) % points.len()];
        area += a[0] * b[1] - b[0] * a[1];
    }
    area
}

fn point_in_triangle(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let d1 = edge(a, b, p);
    let d2 = edge(b, c, p);
    let d3 = edge(c, a, p);
    !((d1 < 0.0 || d2 < 0.0 || d3 < 0.0) && (d1 > 0.0 || d2 > 0.0 || d3 > 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stalls_fan_the_remaining_ring() {
        // A self-intersecting bow tie: ear clipping cannot consume every ear, and the remainder
        // is fanned rather than dropped.
        let points = [[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]];
        let triangles = triangulate(&points);
        assert_eq!(triangles.len(), 2, "{triangles:?}");
    }

    #[test]
    fn rejects_tiles_above_the_pixel_budget() {
        let dir = tempfile::tempdir().unwrap();
        let error = write(&dir.path().join("tile.png"), [0, 0], &[], 8193, 8193, 0.25)
            .expect_err("8193x8193 is above the per-tile budget");
        assert!(error.contains("budget"), "{error}");
    }
}
