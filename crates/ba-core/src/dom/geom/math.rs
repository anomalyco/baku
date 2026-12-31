//! Double-precision vectors and 4x4 matrices.
//!
//! A matrix is row-major (`m[row][col]`) and acts on column vectors: `world = M · local`,
//! so the translation is the last column.

use ba_data_abi::scene_graph::Affine;

/// A point or a direction.
pub type V3 = [f64; 3];
/// A row-major 4x4 matrix acting on column vectors.
pub type M4 = [[f64; 4]; 4];

/// A single-precision point widened without rounding.
pub fn v3(p: [f32; 3]) -> V3 {
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}

/// `a - b`.
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `a + b`.
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// `a` times the scalar `s`.
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Dot product.
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product `a × b`.
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `a` divided by its largest component, and that component: a vector of length between 1
/// and √3, whose square neither overflows nor underflows. `None` for a zero vector and for
/// one with a component that is not finite.
fn at_unit_magnitude(a: V3) -> Option<(V3, f64)> {
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    (m > 0.0 && a.iter().all(|x| x.is_finite())).then(|| ([a[0] / m, a[1] / m, a[2] / m], m))
}

/// Euclidean length.
pub fn length(a: V3) -> f64 {
    let squared = dot(a, a);
    if squared.is_normal() {
        return squared.sqrt();
    }
    // The square left the range: measure the vector at a magnitude of one.
    at_unit_magnitude(a).map_or(squared.sqrt(), |(unit, m)| m * dot(unit, unit).sqrt())
}

/// `a` at unit length; a zero vector, or one that is not finite, is returned unchanged.
pub fn normalize(a: V3) -> V3 {
    let squared = dot(a, a);
    if squared.is_normal() {
        let l = squared.sqrt();
        return [a[0] / l, a[1] / l, a[2] / l];
    }
    at_unit_magnitude(a).map_or(a, |(unit, _)| {
        let l = dot(unit, unit).sqrt();
        [unit[0] / l, unit[1] / l, unit[2] / l]
    })
}

/// Distance between two points.
pub fn distance(a: V3, b: V3) -> f64 {
    length(sub(a, b))
}

/// `a` at `t = 0`, `b` at `t = 1`.
pub fn lerp(a: V3, b: V3, t: f64) -> V3 {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// The identity matrix.
pub fn identity() -> M4 {
    let mut m = [[0.0; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

/// `m · p` for a point (the translation applies; the last row is taken as `0 0 0 1`).
pub fn transform_point(m: &M4, p: V3) -> V3 {
    let mut out = [0.0; 3];
    for (r, o) in out.iter_mut().enumerate() {
        *o = m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3];
    }
    out
}

/// `m · d` for a direction (the upper 3x3 only, no translation).
pub fn transform_dir(m: &M4, d: V3) -> V3 {
    let mut out = [0.0; 3];
    for (r, o) in out.iter_mut().enumerate() {
        *o = m[r][0] * d[0] + m[r][1] * d[1] + m[r][2] * d[2];
    }
    out
}

/// The matrix product `a · b` (`b` applies first).
pub fn mat_mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

/// Rows and columns exchanged.
pub fn transpose(m: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = m[c][r];
        }
    }
    out
}

/// The inverse by Gauss-Jordan elimination with partial pivoting; `None` when singular.
pub fn invert(m: &M4) -> Option<M4> {
    let mut a = [[0.0f64; 8]; 4];
    for (r, row) in a.iter_mut().enumerate() {
        row[..4].copy_from_slice(&m[r]);
        row[4 + r] = 1.0;
    }
    for col in 0..4 {
        let mut pivot = col;
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > a[pivot][col].abs() {
                pivot = r;
            }
        }
        let d = a[pivot][col];
        if !d.is_finite() || d.abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        for cell in &mut a[col] {
            *cell /= d;
        }
        let pivot_row = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let f = row[col];
            for (cell, &p) in row.iter_mut().zip(pivot_row.iter()) {
                *cell -= f * p;
            }
        }
    }
    let mut out = [[0.0f64; 4]; 4];
    for (row, solved) in out.iter_mut().zip(&a) {
        row.copy_from_slice(&solved[4..]);
    }
    Some(out)
}

/// Column `c` of the upper three rows: an axis for `c < 3`, the translation for `c == 3`.
pub fn column(m: &M4, c: usize) -> V3 {
    [m[0][c], m[1][c], m[2][c]]
}

/// The translation part.
pub fn translation(m: &M4) -> V3 {
    column(m, 3)
}

/// `m` with its translation replaced by `t`.
pub fn with_translation(m: &M4, t: V3) -> M4 {
    let mut out = *m;
    for (r, row) in out.iter_mut().enumerate().take(3) {
        row[3] = t[r];
    }
    out
}

/// `m` with unit-length axes and the same translation (Blender's `Matrix.normalized()`).
pub fn normalized_axes(m: &M4) -> M4 {
    let mut out = *m;
    for c in 0..3 {
        let axis = normalize(column(m, c));
        for (r, row) in out.iter_mut().enumerate().take(3) {
            row[c] = axis[r];
        }
    }
    out
}

/// The bounding box (min, max) of `points`; `None` when there are none.
pub fn aabb_of(points: &[V3]) -> Option<(V3, V3)> {
    let (first, rest) = points.split_first()?;
    let (mut lo, mut hi) = (*first, *first);
    for p in rest {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    Some((lo, hi))
}

/// The eight corners of a box; bit 2 of the index selects max x, bit 1 max y, bit 0 max z.
pub fn box_corners(min: V3, max: V3) -> [V3; 8] {
    let mut out = [[0.0; 3]; 8];
    for (i, c) in out.iter_mut().enumerate() {
        *c = [
            if i & 4 != 0 { max[0] } else { min[0] },
            if i & 2 != 0 { max[1] } else { min[1] },
            if i & 1 != 0 { max[2] } else { min[2] },
        ];
    }
    out
}

/// A scene-graph transform as a matrix. The twelve floats are the upper three rows in row
/// order (`a[row * 4 + col]`), so `a[3]`, `a[7]` and `a[11]` are the translation.
pub fn from_affine(a: &Affine) -> M4 {
    let mut m = identity();
    for (r, row) in m.iter_mut().enumerate().take(3) {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = f64::from(a[r * 4 + c]);
        }
    }
    m
}
