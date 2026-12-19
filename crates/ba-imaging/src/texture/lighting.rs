use super::color;
use glam::{Vec3, Vec4};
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

fn solve_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for (row, vals) in a.iter().enumerate().skip(col + 1) {
            if vals[col].abs() > best {
                best = vals[col].abs();
                pivot = row;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let inv = 1.0 / a[col][col];
        for row in (col + 1)..6 {
            let f = a[row][col] * inv;
            if f == 0.0 {
                continue;
            }
            let pivot_row = a[col];
            for (dst, &src) in a[row][col..6].iter_mut().zip(&pivot_row[col..6]) {
                *dst -= f * src;
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0_f64; 6];
    for col in (0..6).rev() {
        let mut s = b[col];
        for k in (col + 1)..6 {
            s -= a[col][k] * x[k];
        }
        x[col] = s / a[col][col];
    }
    Some(x)
}

#[inline]
fn quad_basis(u: f64, v: f64) -> [f64; 6] {
    [1.0, u, v, u * u, u * v, v * v]
}

#[inline]
fn eval_quad(c: &[f64; 6], u: f64, v: f64) -> f64 {
    c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v
}

/// Separable box blur over a weighted scalar field `(sum, weight)`.
fn box_blur_2d(src: &[(f32, f32)], cols: usize, rows: usize, rx: usize, ry: usize) -> Vec<(f32, f32)> {
    let mut tmp = vec![(0.0_f32, 0.0_f32); cols * rows];
    for y in 0..rows {
        let row = &src[y * cols..(y + 1) * cols];
        let mut psum = Vec::with_capacity(cols + 1);
        let mut pw = Vec::with_capacity(cols + 1);
        psum.push(0.0_f32);
        pw.push(0.0_f32);
        for &(s, w) in row {
            psum.push(psum.last().unwrap() + s);
            pw.push(pw.last().unwrap() + w);
        }
        for x in 0..cols {
            let l = x.saturating_sub(rx);
            let r = (x + rx + 1).min(cols);
            tmp[y * cols + x] = (psum[r] - psum[l], pw[r] - pw[l]);
        }
    }
    let mut dst = vec![(0.0_f32, 0.0_f32); cols * rows];
    for x in 0..cols {
        let mut psum = Vec::with_capacity(rows + 1);
        let mut pw = Vec::with_capacity(rows + 1);
        psum.push(0.0_f32);
        pw.push(0.0_f32);
        for y in 0..rows {
            let (s, w) = tmp[y * cols + x];
            psum.push(psum.last().unwrap() + s);
            pw.push(pw.last().unwrap() + w);
        }
        for y in 0..rows {
            let t = y.saturating_sub(ry);
            let b = (y + ry + 1).min(rows);
            dst[y * cols + x] = (psum[b] - psum[t], pw[b] - pw[t]);
        }
    }
    dst
}

/// Estimate a smooth, halo-free macro illumination field via robust IRLS 2D
/// quadratic regression plus a very-low-frequency residual pass, then flatten
/// shading while strictly preserving chromaticity.
pub fn delight(img: &mut RgbaImage, opts: Lighting) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 {
        return;
    }
    let step_x = (w / 64).max(1);
    let step_y = (h / 64).max(1);
    let cols = w.div_ceil(step_x);
    let rows = h.div_ceil(step_y);
    let mut cells = vec![(0.0_f32, 0.0_f32); cols * rows]; // (log_luma, alpha_weight)
    let total_alpha: f32 = cells
        .par_chunks_mut(cols)
        .enumerate()
        .map(|(j, row)| {
            let y0 = j * step_y;
            let y1 = h.min(y0 + step_y);
            let mut row_alpha = 0.0_f32;
            for (i, cell) in row.iter_mut().enumerate() {
                let x0 = i * step_x;
                let x1 = w.min(x0 + step_x);
                let mut c = Vec4::ZERO;
                for y in y0..y1 {
                    let start = (y * w + x0) * 4;
                    let count = x1 - x0;
                    for p in img.as_raw()[start..start + 4 * count].as_chunks::<4>().0 {
                        c += color::premul(p);
                    }
                }
                let area = ((x1 - x0) * (y1 - y0)) as f32;
                if c.w > 0.0 {
                    let l = c.truncate().dot(LUMA) / c.w;
                    *cell = (log_luma(l), c.w / area);
                    row_alpha += c.w;
                }
            }
            row_alpha
        })
        .sum();
    if total_alpha == 0.0 {
        return;
    }

    // Precompute normalized grid cell coordinates in [-1, 1].
    let u_cell: Vec<f64> = (0..cols)
        .map(|i| {
            let x0 = i * step_x;
            let x1 = w.min(x0 + step_x);
            let cx = 0.5 * (x0 + x1) as f64;
            2.0 * (cx / w as f64) - 1.0
        })
        .collect();
    let v_cell: Vec<f64> = (0..rows)
        .map(|j| {
            let y0 = j * step_y;
            let y1 = h.min(y0 + step_y);
            let cy = 0.5 * (y0 + y1) as f64;
            2.0 * (cy / h as f64) - 1.0
        })
        .collect();

    // Robust IRLS 2D quadratic fit in log-luminance space. Huber down-weighting
    // prevents deep texture crevices (pantile overlaps, mortar) or bright glints
    // from pulling the macro shading plane.
    let mut robust_w: Vec<f64> = cells.iter().map(|&(_, aw)| f64::from(aw)).collect();
    let mut coeffs = [0.0_f64; 6];
    for iter in 0..3 {
        let mut ata = [[0.0_f64; 6]; 6];
        let mut atb = [0.0_f64; 6];
        for (j, &v) in v_cell.iter().enumerate() {
            for (i, &u) in u_cell.iter().enumerate() {
                let idx = j * cols + i;
                let wt = robust_w[idx];
                if wt <= 0.0 {
                    continue;
                }
                let b = quad_basis(u, v);
                let yv = f64::from(cells[idx].0);
                for r in 0..6 {
                    atb[r] += wt * b[r] * yv;
                    for c in 0..6 {
                        ata[r][c] += wt * b[r] * b[c];
                    }
                }
            }
        }
        // Mild ridge on non-constant terms only, so flat images stay exact and
        // thin/degenerate strips stay well-conditioned.
        for (k, row) in ata.iter_mut().enumerate().skip(1) {
            row[k] += 1e-4;
        }
        if let Some(solved) = solve_6x6(ata, atb) {
            coeffs = solved;
        } else {
            let mut sum_y = 0.0;
            let mut sum_w = 0.0;
            for (idx, &(lv, _)) in cells.iter().enumerate() {
                sum_y += robust_w[idx] * f64::from(lv);
                sum_w += robust_w[idx];
            }
            coeffs = [if sum_w > 0.0 { sum_y / sum_w } else { 0.0 }, 0., 0., 0., 0., 0.];
            break;
        }
        if iter < 2 {
            let mut abs_res = Vec::with_capacity(cells.len());
            for (j, &v) in v_cell.iter().enumerate() {
                for (i, &u) in u_cell.iter().enumerate() {
                    let idx = j * cols + i;
                    if cells[idx].1 > 0.0 {
                        let r = (f64::from(cells[idx].0) - eval_quad(&coeffs, u, v)).abs();
                        abs_res.push(r);
                    }
                }
            }
            if abs_res.is_empty() {
                break;
            }
            let mid = abs_res.len() / 2;
            abs_res.select_nth_unstable_by(mid, f64::total_cmp);
            let sigma = (1.4826 * abs_res[mid]).max(0.15);
            let delta = 1.345 * sigma;
            for (j, &v) in v_cell.iter().enumerate() {
                for (i, &u) in u_cell.iter().enumerate() {
                    let idx = j * cols + i;
                    let aw = f64::from(cells[idx].1);
                    if aw <= 0.0 {
                        robust_w[idx] = 0.0;
                        continue;
                    }
                    let r = (f64::from(cells[idx].0) - eval_quad(&coeffs, u, v)).abs();
                    let huber = if r <= delta { 1.0 } else { delta / r };
                    robust_w[idx] = aw * huber;
                }
            }
        }
    }

    // Very-low-frequency smooth residual over half-image scale (2 box passes at
    // radius = dim/4). Averages over multiple periods of repeating structures so
    // meso-scale features never halo, while capturing broad non-quadratic shadows.
    let mut res_field = vec![(0.0_f32, 0.0_f32); cols * rows];
    for (j, &v) in v_cell.iter().enumerate() {
        for (i, &u) in u_cell.iter().enumerate() {
            let idx = j * cols + i;
            let wt = robust_w[idx] as f32;
            if wt > 0.0 {
                let r = (f64::from(cells[idx].0) - eval_quad(&coeffs, u, v)) as f32;
                res_field[idx] = (r * wt, wt);
            }
        }
    }
    let rx = (cols / 4).max(1);
    let ry = (rows / 4).max(1);
    let smooth1 = box_blur_2d(&res_field, cols, rows, rx, ry);
    let smooth2 = box_blur_2d(&smooth1, cols, rows, rx, ry);
    let mut illum_grid = vec![0.0_f32; cols * rows];
    let mut target_sum = 0.0_f64;
    let mut target_w = 0.0_f64;
    for (j, &v) in v_cell.iter().enumerate() {
        for (i, &u) in u_cell.iter().enumerate() {
            let idx = j * cols + i;
            let base = eval_quad(&coeffs, u, v) as f32;
            let (rs, rw) = smooth2[idx];
            let res = if rw > 1e-6 { (rs / rw).clamp(-0.75, 0.75) } else { 0.0 };
            let val = base + res;
            illum_grid[idx] = val;
            let aw = f64::from(cells[idx].1);
            target_sum += aw * f64::from(val);
            target_w += aw;
        }
    }
    let target = (target_sum / target_w.max(1e-6)) as f32;

    let axis = |x: usize, step: usize, n: usize| {
        let p = ((x as f32 + 0.5) / step as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        let a = p as usize;
        (a, (a + 1).min(n - 1), p - a as f32)
    };
    let xs: Vec<(usize, usize, f32)> = (0..w).map(|x| axis(x, step_x, cols)).collect();

    img.as_mut()[..w * h * 4]
        .par_chunks_mut(w * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let (j0, j1, ty) = axis(y, step_y, rows);
            let row0 = &illum_grid[j0 * cols..(j0 + 1) * cols];
            let row1 = &illum_grid[j1 * cols..(j1 + 1) * cols];
            for (p, &(i0, i1, tx)) in row.as_chunks_mut::<4>().0.iter_mut().zip(&xs) {
                if p[3] == 0 {
                    continue;
                }
                let top = row0[i0] + (row0[i1] - row0[i0]) * tx;
                let bot = row1[i0] + (row1[i1] - row1[i0]) * tx;
                let illumination = top + (bot - top) * ty;
                let c = color::rgb(p);
                let l = c.dot(LUMA);
                let log = log_luma(l);

                let mut log_gain = (target - illumination) * opts.strength;
                if opts.specular_suppress > 0.0 && l > 0.65 {
                    let excess_luma = ((l - 0.65) / 0.35).clamp(0.0, 1.0);
                    let excess_log = ((log - illumination - 0.35) / 0.65).clamp(0.0, 1.0);
                    let max_c = c.max_element();
                    let min_c = c.min_element();
                    let chroma = if max_c > BLACK {
                        (max_c - min_c) / max_c
                    } else {
                        0.0
                    };
                    let achromatic = (1.0 - chroma * 0.8).clamp(0.15, 1.0);
                    let spec = excess_luma * excess_log * achromatic * opts.specular_suppress;
                    log_gain -= spec * 0.65;
                }
                let gain = log_gain.clamp(-2.5, 2.5).exp();
                let mut rgb = c * gain;
                // Preserve exact chromaticity when scaling bright warm hues:
                // never let one channel clip while the other two keep growing.
                let peak = rgb.max_element();
                if peak > 1.0 {
                    rgb /= peak;
                }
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