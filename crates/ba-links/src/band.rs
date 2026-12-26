//! Symmetric positive-definite banded `f64` Cholesky (`A = L L^T`).
//!
//! Lower-triangular band storage (column-major): for `0 <= j <= i <= min(n - 1, j + bw)`,
//! entry `A[i, j]` lives at `data[j * stride + (i - j)]` where `stride = bw + 1`.
//! Column-major lower storage keeps the inner `k`-loop unit-stride and cache-hot.

use glam::DMat3;

#[derive(Clone, Debug, Default)]
pub(crate) struct BandMatrix {
    n: usize,
    bw: usize,
    stride: usize,
    data: Vec<f64>,
}

impl BandMatrix {
    pub fn reset(&mut self, n: usize, bw: usize) {
        self.n = n;
        self.bw = bw.min(n.saturating_sub(1));
        self.stride = self.bw + 1;
        let len = n * self.stride;
        self.data.clear();
        self.data.resize(len, 0.0);
    }

    #[cfg(test)]
    #[inline]
    pub fn add(&mut self, i: usize, j: usize, val: f64) {
        if i >= j {
            let d = i - j;
            debug_assert!(d <= self.bw, "band overflow: i={i} j={j} bw={}", self.bw);
            self.data[j * self.stride + d] += val;
        }
    }

    /// Add a 3×3 block at `(row, col)` (only entries in the lower triangle are stored).
    /// `m` is column-major (`DMat3`).
    #[inline]
    pub fn add_block3(&mut self, row: usize, col: usize, m: DMat3) {
        let cols = m.to_cols_array_2d();
        if row == col {
            for (c, col_v) in cols.iter().enumerate() {
                let base = (col + c) * self.stride;
                for (r, &v) in col_v.iter().enumerate().skip(c) {
                    self.data[base + (r - c)] += v;
                }
            }
        } else if row > col {
            let diff = row - col;
            debug_assert!(
                diff + 2 <= self.bw,
                "block3 band overflow: row={row} col={col} bw={}",
                self.bw
            );
            for (c, col_v) in cols.iter().enumerate() {
                let base = (col + c) * self.stride + diff - c;
                for (r, &v) in col_v.iter().enumerate() {
                    self.data[base + r] += v;
                }
            }
        }
    }

    /// Add a symmetric 3×3 diagonal block at `idx`.
    #[inline]
    pub fn add_diag3(&mut self, idx: usize, m: DMat3) {
        self.add_block3(idx, idx, m);
    }

    /// Add a symmetric pair: `m` at `(a, b)` and `m^T` at `(b, a)` (with `a != b`).
    #[inline]
    pub fn add_sym_block3(&mut self, a: usize, b: usize, m: DMat3) {
        if a > b {
            self.add_block3(a, b, m);
        } else if b > a {
            self.add_block3(b, a, m.transpose());
        } else {
            self.add_block3(a, a, m + m.transpose());
        }
    }

    /// Factor `A = L L^T` in place and solve `A x = b` (overwriting `rhs` with `x`).
    /// Returns `false` if a pivot is non-positive so the caller can re-assemble with
    /// a diagonal shift (avoids copying the matrix on the 99.99% SPD fast path).
    pub fn factor_and_solve(&mut self, rhs: &mut [f64]) -> bool {
        let n = self.n;
        if n == 0 {
            return true;
        }
        debug_assert_eq!(rhs.len(), n);
        let stride = self.stride;
        let bw = self.bw;

        match bw {
            5 => return factor_solve_const::<5, 6>(&mut self.data, rhs, n),
            8 => return factor_solve_const::<8, 9>(&mut self.data, rhs, n),
            11 => return factor_solve_const::<11, 12>(&mut self.data, rhs, n),
            14 => return factor_solve_const::<14, 15>(&mut self.data, rhs, n),
            _ => {}
        }

        if !factor_in_place(&mut self.data, n, bw, stride) {
            return false;
        }

        // Forward substitution: L y = b
        for j in 0..n {
            let col = &self.data[j * stride..j * stride + stride];
            let yj = rhs[j] * col[0]; // col[0] stores 1 / L_jj!
            rhs[j] = yj;
            let end = (n - 1 - j).min(bw);
            let dst = &mut rhs[j + 1..j + 1 + end];
            let src = &col[1..1 + end];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d -= s * yj;
            }
        }

        // Back substitution: L^T x = y
        for j in (0..n).rev() {
            let col = &self.data[j * stride..j * stride + stride];
            let end = (n - 1 - j).min(bw);
            let mut sum = rhs[j];
            let src_r = &rhs[j + 1..j + 1 + end];
            let src_c = &col[1..1 + end];
            for (&s, &r) in src_c.iter().zip(src_r) {
                sum -= s * r;
            }
            rhs[j] = sum * col[0];
        }

        true
    }

    pub fn add_diag_shift(&mut self, shift: f64) {
        let stride = self.stride;
        for j in 0..self.n {
            self.data[j * stride] += shift;
        }
    }

    pub fn max_diag(&self) -> f64 {
        let stride = self.stride;
        let mut m = 0.0f64;
        for j in 0..self.n {
            let d = self.data[j * stride];
            if d > m {
                m = d;
            }
        }
        m
    }
}

/// Const-bandwidth unrolled Cholesky + forward/back substitution for the common
/// rod bandwidths (open=5, closed/open+bend=8, closed+body=11, closed+bend=14).
#[inline(never)]
fn factor_solve_const<const BW: usize, const STRIDE: usize>(
    data: &mut [f64],
    rhs: &mut [f64],
    n: usize,
) -> bool {
    let full_end = n.saturating_sub(BW);
    for j in 0..full_end {
        let j_base = j * STRIDE;
        let (_, tail) = data.split_at_mut(j_base);
        let (col_j, rest) = tail.split_at_mut(STRIDE);
        let diag = col_j[0];
        if !diag.is_finite() || diag <= 1e-30 {
            return false;
        }
        let inv = 1.0 / diag.sqrt();
        col_j[0] = inv;
        for v in &mut col_j[1..=BW] {
            *v *= inv;
        }
        for k in 1..=BW {
            let l_kj = col_j[k];
            let k_off = (k - 1) * STRIDE;
            for r in 0..=(BW - k) {
                rest[k_off + r] -= l_kj * col_j[k + r];
            }
        }
    }
    for j in full_end..n {
        let j_base = j * STRIDE;
        let (_, tail) = data.split_at_mut(j_base);
        let (col_j, rest) = tail.split_at_mut(STRIDE);
        let diag = col_j[0];
        if !diag.is_finite() || diag <= 1e-30 {
            return false;
        }
        let inv = 1.0 / diag.sqrt();
        col_j[0] = inv;
        let m = n - 1 - j;
        for v in &mut col_j[1..=m] {
            *v *= inv;
        }
        for k in 1..=m {
            let l_kj = col_j[k];
            let k_off = (k - 1) * STRIDE;
            for r in 0..=(m - k) {
                rest[k_off + r] -= l_kj * col_j[k + r];
            }
        }
    }
    // Forward substitution
    for j in 0..full_end {
        let base = j * STRIDE;
        let yj = rhs[j] * data[base];
        rhs[j] = yj;
        for d in 1..=BW {
            rhs[j + d] -= data[base + d] * yj;
        }
    }
    for j in full_end..n {
        let base = j * STRIDE;
        let yj = rhs[j] * data[base];
        rhs[j] = yj;
        for d in 1..=(n - 1 - j) {
            rhs[j + d] -= data[base + d] * yj;
        }
    }
    // Back substitution
    for j in (full_end..n).rev() {
        let base = j * STRIDE;
        let mut sum = rhs[j];
        for d in 1..=(n - 1 - j) {
            sum -= data[base + d] * rhs[j + d];
        }
        rhs[j] = sum * data[base];
    }
    for j in (0..full_end).rev() {
        let base = j * STRIDE;
        let mut sum = rhs[j];
        for d in 1..=BW {
            sum -= data[base + d] * rhs[j + d];
        }
        rhs[j] = sum * data[base];
    }
    true
}

/// Right-looking (outer-product) banded Cholesky in column-major lower storage.
/// Stores `1 / L_jj` on the diagonal to replace divisions with multiplies during solve.
/// Uses `split_at_mut` so the compiler knows source and destination columns do not alias.
#[inline]
fn factor_in_place(data: &mut [f64], n: usize, bw: usize, stride: usize) -> bool {
    for j in 0..n {
        let j_base = j * stride;
        let (_, tail) = data.split_at_mut(j_base);
        let (col_j, rest) = tail.split_at_mut(stride);
        let diag = col_j[0];
        if !diag.is_finite() || diag <= 1e-30 {
            return false;
        }
        let inv = 1.0 / diag.sqrt();
        col_j[0] = inv;
        let m = (n - 1 - j).min(bw);
        for v in &mut col_j[1..=m] {
            *v *= inv;
        }
        for k in 1..=m {
            let l_kj = col_j[k];
            if l_kj == 0.0 {
                continue;
            }
            let len = m - k + 1;
            let k_off = (k - 1) * stride;
            let dst = &mut rest[k_off..k_off + len];
            let src = &col_j[k..k + len];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d -= l_kj * s;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_banded_spd() {
        let n = 15;
        let bw = 4;
        let mut a = BandMatrix::default();
        a.reset(n, bw);
        let mut dense = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            let d = 10.0 + i as f64;
            a.add(i, i, d);
            dense[i][i] = d;
            for k in 1..=bw.min(i) {
                let v = -0.5 / k as f64;
                a.add(i, i - k, v);
                dense[i][i - k] = v;
                dense[i - k][i] = v;
            }
        }
        let x_true: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                rhs[i] += dense[i][j] * x_true[j];
            }
        }
        assert!(a.factor_and_solve(&mut rhs));
        for i in 0..n {
            assert!((rhs[i] - x_true[i]).abs() < 1e-12, "i={i}");
        }
    }
}
