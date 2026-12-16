use super::color;
use glam::{Vec2, Vec3, Vec4};
use image::RgbaImage;
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub struct Lighting {
    pub strength: f32,
    pub specular_suppress: f32,
}
impl Default for Lighting {
    fn default() -> Self {
        Self {
            strength: 0.85,
            specular_suppress: 0.6,
        }
    }
}
const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);
const BLACK: f32 = 0.0006;
fn log_luma(v: f32) -> f32 {
    (v + BLACK).ln() + 1.6
}

const STEP: usize = 8;

// Summed-area statistics let large and small windows share the same pass.
// Fit a local linear guide y=a*x+b to log intensity, then smooth coefficients.
fn windows(data: &[Vec4], width: usize, r: usize, fun: impl Fn(Vec4) -> Vec4) -> Vec<Vec4> {
    let h = data.len() / width;
    let stride = width + 1;
    let mut table = vec![Vec4::ZERO; stride * (h + 1)];
    let mut out = Vec::with_capacity(data.len());
    for y in 0..h {
        let mut sum = Vec4::ZERO;
        for x in 0..width {
            sum += data[y * width + x];
            table[(y + 1) * stride + x + 1] = table[y * stride + x + 1] + sum;
        }
    }
    for y in 0..h {
        let t = y.saturating_sub(r) * stride;
        let b = (y + r + 1).min(h) * stride;
        for x in 0..width {
            let l = x.saturating_sub(r);
            let u = (x + r + 1).min(width);
            out.push(fun(
                (table[b + u] - table[b + l]) - (table[t + u] - table[t + l])
            ));
        }
    }
    out
}

fn guided(grid: &[Vec4], width: usize, r: usize) -> Vec<Vec4> {
    let ab = windows(grid, width, r, |s| {
        let n = s.z.max(0.001);
        let m = s.x / n;
        let var = (s.y / n - m * m).max(0.);
        let a = var / (var + 0.4);
        Vec4::new(a, m * (1. - a), 1., 0.) * s.z
    });
    windows(&ab, width, r, |v| v / v.z.max(0.001))
}

pub fn delight(img: &mut RgbaImage, opts: Lighting) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return;
    }
    let cols = w.div_ceil(STEP);
    let rows = h.div_ceil(STEP);
    let mut grid = vec![Vec4::ZERO; cols * rows];
    let total = grid
        .par_chunks_mut(cols)
        .enumerate()
        .map(|(j, row)| {
            let mut sum = Vec4::ZERO;
            for (i, cell) in row.iter_mut().enumerate() {
                let mut c = Vec4::ZERO;
                for y in j * STEP..h.min((j + 1) * STEP) {
                    let start = (y * w + i * STEP) * 4;
                    for p in img.as_raw()[start..start + 4 * STEP.min(w - i * STEP)]
                        .as_chunks::<4>()
                        .0
                    {
                        c += color::premul(p);
                    }
                }
                sum += c;
                let v = log_luma(if c.w > 0. {
                    c.truncate().dot(LUMA) / c.w
                } else {
                    0.
                });
                *cell = Vec4::new(v, v * v, 1., 0.) * (c.w / (STEP * STEP) as f32);
            }
            sum
        })
        .reduce(|| Vec4::ZERO, |a, b| a + b);
    if total.w == 0. {
        return;
    }
    let mean = total.truncate() / total.w;
    let target = log_luma(mean.dot(LUMA));
    // Only estimate a neutral illuminant when the observed mean is near gray.
    let gray = (mean.x + mean.y + mean.z) / 3.;
    let cast = (1. - (mean.max_element() - mean.min_element()) / (gray + BLACK) * 1.6).max(0.);
    let balance = Vec3::ONE.lerp((gray + BLACK) / (mean + BLACK), cast * opts.strength);
    let radius = (cols.min(rows) / 16).max(1);
    let (mut coeff, large) = rayon::join(
        || guided(&grid, cols, (radius / 3).max(1)),
        || guided(&grid, cols, radius),
    );
    for (a, b) in coeff.iter_mut().zip(large) {
        *a = a.lerp(b, 0.7)
    }
    let axis = |x: usize, n: usize| {
        let p = ((x as f32 + 0.5) / STEP as f32 - 0.5).max(0.);
        (p as usize, (p as usize + 1).min(n - 1), p.fract())
    };
    let xs = (0..w).map(|x| axis(x, cols)).collect::<Vec<_>>();
    img.as_mut()[..w * h * 4]
        .par_chunks_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let (j, k, t) = axis(y, rows);
            let interp = |x: usize| {
                coeff[j * cols + x]
                    .lerp(coeff[k * cols + x], t)
                    .truncate()
                    .truncate()
            };
            let line = (0..cols).map(interp).collect::<Vec<Vec2>>();
            for (p, &(a, b, s)) in row.as_chunks_mut::<4>().0.iter_mut().zip(&xs) {
                if p[3] == 0 {
                    continue;
                }
                let ab = line[a].lerp(line[b], s);
                let c = color::rgb(p);
                let l = c.dot(LUMA);
                let log = log_luma(l);
                let illumination = ab.x * log + ab.y;
                // Large guide slopes indicate a material boundary. Keep that
                // contrast instead of treating it as a change of illuminant.
                let confidence = 1. - 0.8 * ab.x.clamp(0., 1.);
                let highlight = ((l - 0.515) / 0.485).clamp(0., 1.)
                    * ((log - illumination) * 1.5).clamp(0., 1.)
                    * opts.specular_suppress;
                let gain = ((target - illumination) * confidence * opts.strength - highlight * 0.9)
                    .clamp(-2.5, 2.5)
                    .exp();
                let rgb = c.lerp(Vec3::splat(l), highlight * 0.4) * balance * gain;
                p[..3].copy_from_slice(&color::encode(rgb));
            }
        });
}

pub(super) struct Maps {
    pub normal: Vec<u8>,
    pub height: Vec<u8>,
    pub roughness: Vec<u8>,
    pub cavity: Vec<u8>,
}

// Tangent +Y points up. A local high-pass approximates micro relief; local
// slope energy broadens the specular lobe. These are priors, not measured BRDFs.
pub(super) fn detail(img: &RgbaImage, periodic: bool) -> Maps {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut m = Maps {
        normal: vec![0; 3 * w * h],
        height: vec![0; w * h],
        roughness: vec![0; w * h],
        cavity: vec![0; w * h],
    };
    let neighbors = |i: usize, n: usize| {
        if periodic && n > 2 && (i == 0 || i == n - 1) {
            (n - 2, 1)
        } else {
            (i.saturating_sub(1), (i + 1).min(n - 1))
        }
    };
    let mut lum = vec![0.; w * h];
    lum.par_iter_mut()
        .zip(img.as_raw()[..w * h * 4].par_chunks_exact(4))
        .for_each(|(v, p)| *v = color::rgb(p).dot(LUMA) * 255.);
    let xs = (0..w).map(|x| neighbors(x, w)).collect::<Vec<_>>();
    (
        m.normal.par_chunks_mut(w * 3),
        m.height.par_chunks_mut(w),
        m.roughness.par_chunks_mut(w),
        m.cavity.par_chunks_mut(w),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(y, (normal, height, rough, cavity))| {
            let (u, d) = neighbors(y, h);
            for (x, &(l, r)) in xs.iter().enumerate() {
                let center = y * w + x;
                let v = lum[center];
                let alpha = |i: usize| img.as_raw()[4 * i + 3];
                let [a, b, c, e] = [y * w + l, y * w + r, u * w + x, d * w + x].map(|i| {
                    if alpha(center) == 0 || alpha(i) == 0 {
                        v
                    } else {
                        lum[i]
                    }
                });
                let delta = v - (a + b + c + e) * 0.25;
                // Reject step edges: a painted line is not a deep groove.
                let slope = |x: f32, y: f32| {
                    let d = x - y;
                    d / (1. + (d / 28.).powi(2))
                };
                let n = Vec3::new(slope(a, b), slope(e, c), 155.).normalize();
                normal[x * 3..x * 3 + 3]
                    .copy_from_slice(&(n * 127.5 + 128.).to_array().map(|t| t as u8));
                height[x] = (128. + delta * 2.) as u8;
                cavity[x] = (255. + delta * 2.) as u8;
                rough[x] = (105. + (1. - n.z) * 110. + delta.abs() * 0.8).min(230.) as u8;
            }
        });
    m
}
