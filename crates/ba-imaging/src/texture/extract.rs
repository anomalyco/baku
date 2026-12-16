use super::color;
use anyhow::{Result, ensure};
use glam::{DMat3, DVec2, Vec4};
use image::RgbaImage;
use rayon::prelude::*;

/// Unit square to pixel centres, TL TR BR BL. The third column is translation.
#[derive(Clone, Copy)]
pub struct Homography(DMat3);
impl Homography {
    pub fn new(quad: [[f64; 2]; 4]) -> Result<Self> {
        let q = quad.map(DVec2::from_array);
        for i in 0..4 {
            ensure!(
                (q[(i + 1) % 4] - q[i]).perp_dot(q[(i + 2) % 4] - q[(i + 1) % 4]) > 1e-8,
                "quad must be convex, clockwise in image coordinates"
            );
        }
        let [a, b, c, d] = q;
        let u = b - c;
        let v = d - c;
        let r = a - b + c - d;
        let g = r.perp_dot(v) / u.perp_dot(v);
        let h = u.perp_dot(r) / u.perp_dot(v);
        Ok(Self(DMat3::from_cols(
            (b - a + b * g).extend(g),
            (d - a + d * h).extend(h),
            a.extend(1.),
        )))
    }
    pub fn inverse(self) -> Self {
        Self(self.0.inverse())
    }
    pub fn map(self, p: [f64; 2]) -> [f64; 2] {
        let v = self.0 * DVec2::from_array(p).extend(1.);
        (v.truncate() / v.z).to_array()
    }
}

fn cubic(t: f32) -> [f32; 4] {
    let a = t * t;
    let b = a * t;
    [
        a - 0.5 * (b + t),
        1. - 2.5 * a + 1.5 * b,
        0.5 * t + 2. * a - 1.5 * b,
        0.5 * (b - a),
    ]
}

pub fn extract(src: &RgbaImage, quad: [[f64; 2]; 4], size: u32) -> Result<RgbaImage> {
    ensure!((2..=4096).contains(&size), "size must be 2..4096");
    let (w, h) = src.dimensions();
    ensure!(
        quad.iter()
            .all(|&[x, y]| x >= 0. && y >= 0. && x < w as f64 && y < h as f64),
        "quad outside source"
    );
    let transform = Homography::new(quad)?;
    let mut out = RgbaImage::new(size, size);
    let step = 1. / (size - 1) as f64;
    out.par_chunks_mut(size as usize * 4)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, p) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let [u, v] = transform
                    .map([x as f64 * step, y as f64 * step])
                    .map(|t| t.max(0.) as f32);
                let mut c = Vec4::ZERO;
                let wx = cubic(u.fract());
                for (j, wy) in cubic(v.fract()).into_iter().enumerate() {
                    let sy = (v as u32 + j as u32).saturating_sub(1).min(h - 1);
                    for (i, &weight) in wx.iter().enumerate() {
                        let sx = (u as u32 + i as u32).saturating_sub(1).min(w - 1);
                        c += color::premul(&src.get_pixel(sx, sy).0) * (weight * wy);
                    }
                }
                *p = color::straight(c);
            }
        });
    Ok(out)
}

// Quilt overlapping copies with a minimum-cost connected cut per axis. Sample
// one full period including the duplicated endpoint, so both borders agree.
pub fn tile(img: &mut RgbaImage) {
    for vertical in [false, true] {
        let (n, lines) = if vertical {
            (img.height(), img.width())
        } else {
            img.dimensions()
        };
        if n < 2 || lines == 0 {
            continue;
        }
        let overlap = (n / 5).max(1);
        let period = n - overlap;
        let before = img.clone();
        let coords = |x, y| if vertical { (y, x) } else { (x, y) };
        let pixel = |x, y| {
            let (u, v) = coords(x, y);
            color::premul(&before.get_pixel(u, v).0)
        };
        let mut cuts = vec![0; lines as usize * overlap as usize];
        let mut cost = vec![0.; overlap as usize];
        let anchor = overlap / 2;
        for y in 0..lines {
            let last = cost.clone();
            for x in 0..overlap {
                let prev = (x.saturating_sub(1)..=(x + 1).min(overlap - 1))
                    .min_by(|&a, &b| f32::total_cmp(&last[a as usize], &last[b as usize]))
                    .unwrap();
                cuts[(y * overlap + x) as usize] = prev;
                cost[x as usize] = if (y == 0 || y + 1 == lines) && x != anchor {
                    f32::INFINITY
                } else {
                    last[prev as usize] + pixel(x, y).distance_squared(pixel(x + period, y))
                };
            }
        }
        let mut cut = cost
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let mut seam = vec![0; lines as usize];
        for y in (0..lines).rev() {
            seam[y as usize] = cut;
            cut = cuts[(y * overlap + cut) as usize];
        }
        let width = img.width() as usize;
        let len = width * img.height() as usize * 4;
        img.as_mut()[..len]
            .par_chunks_mut(width * 4)
            .enumerate()
            .for_each(|(v, row)| {
                for (u, p) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (x, y) = coords(u as u32, v as u32);
                    let cut = seam[y as usize];
                    let t = ((x % (n - 1)) as f32 / (n - 1) as f32 * period as f32
                        + period as f32 * 0.5)
                        % period as f32;
                    let sample = |i: u32| {
                        if i >= overlap {
                            return pixel(i, y);
                        }
                        // Never cross-fade outside the overlap. Move a cut
                        // at the boundary inwards to retain a full ramp.
                        let radius = (overlap as f32 * 0.5).min(4.);
                        let pivot = (cut as f32).clamp(radius, overlap as f32 - radius);
                        let blend = ((i as f32 - (pivot - radius)) / (2. * radius)).clamp(0., 1.);
                        pixel(i + period, y).lerp(pixel(i, y), blend)
                    };
                    let i = t.floor() as u32;
                    let color = sample(i).lerp(sample((i + 1) % period), t.fract());
                    *p = color::straight(color);
                }
            });
    }
}
