//! Double-precision vectors and 4x4 matrices.
//!
//! A matrix is row-major (`m[row][col]`) and acts on column vectors: `world = M · local`,
//! so the translation is the last column.

use ba_scene_graph::Affine;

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

#[cfg(test)]
mod tests {
    use super::super::author;
    use super::*;
    use crate::native_core_ops::testkit::Harness;

    /// SplitMix64 as a uniform value in -1..1.
    fn next(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn euler_xyz(r: V3) -> M4 {
        let (sx, cx) = r[0].sin_cos();
        let (sy, cy) = r[1].sin_cos();
        let (sz, cz) = r[2].sin_cos();
        let rx = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, cx, -sx, 0.0],
            [0.0, sx, cx, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let ry = [
            [cy, 0.0, sy, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-sy, 0.0, cy, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let rz = [
            [cz, -sz, 0.0, 0.0],
            [sz, cz, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        mat_mul(&rz, &mat_mul(&ry, &rx))
    }

    fn trs(location: V3, rotation: V3, size: V3) -> M4 {
        let mut s = identity();
        for i in 0..3 {
            s[i][i] = size[i];
        }
        with_translation(&mat_mul(&euler_xyz(rotation), &s), location)
    }

    #[test]
    fn inverse_times_matrix_is_identity() {
        let mut seed = 7;
        for _ in 0..500 {
            let location = [
                next(&mut seed) * 10.0,
                next(&mut seed) * 10.0,
                next(&mut seed),
            ];
            let rotation = [
                next(&mut seed) * 3.0,
                next(&mut seed) * 3.0,
                next(&mut seed) * 3.0,
            ];
            let size = [
                0.2 + next(&mut seed).abs() * 3.0,
                -(0.2 + next(&mut seed).abs() * 3.0),
                0.2 + next(&mut seed).abs() * 3.0,
            ];
            let m = trs(location, rotation, size);
            let inverse = invert(&m).expect("affine matrix inverts");
            for product in [mat_mul(&inverse, &m), mat_mul(&m, &inverse)] {
                for r in 0..4 {
                    for c in 0..4 {
                        let expected = if r == c { 1.0 } else { 0.0 };
                        assert!((product[r][c] - expected).abs() < 1e-11, "{product:?}");
                    }
                }
            }
            let p = [next(&mut seed), next(&mut seed), next(&mut seed)];
            let back = transform_point(&inverse, transform_point(&m, p));
            assert!(distance(p, back) < 1e-11);
        }
        assert!(invert(&[[0.0; 4]; 4]).is_none());
        let mut flat = identity();
        flat[2][2] = 0.0;
        assert!(invert(&flat).is_none());
    }

    #[test]
    fn vector_helpers() {
        let (x, y) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert_eq!(cross(x, y), [0.0, 0.0, 1.0]);
        assert_eq!(dot(add(x, y), sub(x, y)), 0.0);
        assert_eq!(normalize([0.0, 3.0, 4.0]), [0.0, 0.6, 0.8]);
        assert_eq!(normalize([0.0; 3]), [0.0; 3]);
        assert_eq!(lerp(x, y, 0.25), [0.75, 0.25, 0.0]);
        assert_eq!(distance([1.0, 2.0, 3.0], [1.0, 5.0, 7.0]), 5.0);
        assert_eq!(aabb_of(&[]), None);
        assert_eq!(
            aabb_of(&[[1.0, -2.0, 0.0], [-1.0, 4.0, 0.5]]),
            Some(([-1.0, -2.0, 0.0], [1.0, 4.0, 0.5]))
        );
        let m = trs([1.0, 2.0, 3.0], [0.0; 3], [2.0, 2.0, 2.0]);
        assert_eq!(transform_point(&m, [1.0, 1.0, 1.0]), [3.0, 4.0, 5.0]);
        assert_eq!(transform_dir(&m, [1.0, 1.0, 1.0]), [2.0, 2.0, 2.0]);
        assert_eq!(translation(&m), [1.0, 2.0, 3.0]);
        assert_eq!(transpose(&transpose(&m)), m);
        assert_eq!(
            normalized_axes(&m),
            with_translation(&identity(), [1.0, 2.0, 3.0])
        );
        assert_eq!(box_corners([0.0; 3], [1.0; 3])[5], [1.0, 0.0, 1.0]);
    }

    #[test]
    fn affine_layout_matches_the_evaluated_object() {
        let mut h = Harness::empty();
        let name =
            author::create_mesh_object(&mut h.engine, "Probe", &author::cube(1.0), None).unwrap();
        let (location, rotation, size) = ([1.0, 2.0, 3.0], [0.3, -0.5, 1.1], [2.0, 0.5, 1.5]);
        author::set_transform(
            &mut h.engine,
            &name,
            Some(location),
            Some(rotation),
            Some(size),
        )
        .unwrap();
        let snapshot = h.engine.snapshot();
        let mesh = ba_core::dom::eval::evaluated_mesh_named(&snapshot, &name).unwrap();
        let world = from_affine(&mesh.transform);
        let expected = trs(location, rotation, size);
        for r in 0..4 {
            for c in 0..4 {
                assert!(
                    (world[r][c] - expected[r][c]).abs() < 1e-5,
                    "row {r} col {c}: {world:?} != {expected:?}"
                );
            }
        }
        // The engine reports the same matrix column by column.
        let object = author::object_handle(&h.engine, &name).unwrap();
        let flat = h.engine.get_json(object, "matrix_world").unwrap();
        for c in 0..4 {
            for r in 0..4 {
                let cell = flat[c * 4 + r].as_f64().unwrap();
                assert!((cell - world[r][c]).abs() < 1e-6, "column {c} row {r}");
            }
        }
        let corner = transform_point(&world, [1.0, 1.0, 1.0]);
        assert!(distance(corner, transform_point(&expected, [1.0, 1.0, 1.0])) < 1e-5);
    }

    #[test]
    fn lengths_survive_squares_that_leave_the_range() {
        for size in [1e200, 1e154, 1.0, 1e-162, 1e-200, 5e-324] {
            let a = [3.0 * size, -4.0 * size, 0.0];
            if size > 1e-300 {
                assert!(
                    (length(a) / size - 5.0).abs() < 1e-12,
                    "{size}: {}",
                    length(a)
                );
                assert!((distance(a, [0.0; 3]) / size - 5.0).abs() < 1e-12);
            }
            let unit = normalize(a);
            assert!((dot(unit, unit) - 1.0).abs() < 1e-12, "{size}: {unit:?}");
            assert!(unit[0] > 0.0 && unit[1] < 0.0 && unit[2] == 0.0, "{size}");
        }
        // Longer than a number can say, yet with a direction.
        let longest = normalize([f64::MAX, f64::MAX, f64::MAX]);
        assert!(
            (longest[0] - 1.0 / 3.0f64.sqrt()).abs() < 1e-12,
            "{longest:?}"
        );
        // Ordinary vectors are measured as before.
        assert_eq!(length([3.0, 4.0, 12.0]), 13.0);
        assert_eq!(normalize([0.0, 0.0, 2.0]), [0.0, 0.0, 1.0]);
        // Nothing to normalise.
        assert_eq!(normalize([0.0; 3]), [0.0; 3]);
        assert_eq!(length([0.0; 3]), 0.0);
        let endless = normalize([f64::INFINITY, 1.0, 0.0]);
        assert_eq!(endless, [f64::INFINITY, 1.0, 0.0]);
        assert!(normalize([f64::NAN, 1.0, 0.0])[0].is_nan());
    }
}
