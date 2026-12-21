//! Blender's single-precision 4x4 product and inverse in its operation
//! order. Deform matrices built any other way differ in their last bits.
use glam::{Mat4, Vec4};

/// `mul_m4_m4m4`: every column adds its four products as two pairs.
pub fn mul_m4_m4m4(a: Mat4, b: Mat4) -> Mat4 {
    let column = |v: Vec4| (a.x_axis * v.x + a.y_axis * v.y) + (a.z_axis * v.z + a.w_axis * v.w);
    Mat4::from_cols(
        column(b.x_axis),
        column(b.y_axis),
        column(b.z_axis),
        column(b.w_axis),
    )
}

fn pick(a: Vec4, b: Vec4, lanes: [usize; 4]) -> Vec4 {
    Vec4::new(a[lanes[0]], a[lanes[1]], b[lanes[2]], b[lanes[3]])
}

/// `invert_m4_m4`: the cofactor inverse by 2x2 blocks that Eigen runs for
/// `Matrix4f`. `None` when the determinant is zero or the result overflows.
pub fn invert_m4_m4(m: Mat4) -> Option<Mat4> {
    let same = |v: Vec4, lanes| pick(v, v, lanes);
    // [[A, B], [C, D]], each block in column order.
    let a = pick(m.x_axis, m.y_axis, [0, 1, 0, 1]);
    let b = pick(m.x_axis, m.y_axis, [2, 3, 2, 3]);
    let c = pick(m.z_axis, m.w_axis, [0, 1, 0, 1]);
    let d = pick(m.z_axis, m.w_axis, [2, 3, 2, 3]);
    // adj(A) B and adj(D) C.
    let ab = same(a, [3, 3, 0, 0]) * b - same(a, [1, 1, 2, 2]) * same(b, [2, 3, 0, 1]);
    let dc = same(d, [3, 3, 0, 0]) * c - same(d, [1, 1, 2, 2]) * same(c, [2, 3, 0, 1]);
    let det2 = |v: Vec4| v.w * v.x - v.y * v.z;
    let (da, db, dc2, dd) = (det2(a), det2(b), det2(c), det2(d));
    let trace = same(dc, [0, 2, 1, 3]) * ab;
    let trace = (trace.x + trace.z) + (trace.y + trace.w);
    let det = (da * dd + db * dc2) - trace;
    let rd = 1. / det;
    let rd = Vec4::new(rd, -rd, -rd, rd);
    let low = |v: Vec4| same(v, [0, 1, 0, 1]);
    let high = |v: Vec4| same(v, [2, 3, 2, 3]);
    let id = same(c, [0, 0, 2, 2]) * low(ab) + same(c, [1, 1, 3, 3]) * high(ab);
    let id = (d * da - id) * rd;
    let ia = same(b, [0, 0, 2, 2]) * low(dc) + same(b, [1, 1, 3, 3]) * high(dc);
    let ia = (a * dd - ia) * rd;
    let ib = d * same(ab, [3, 0, 3, 0]) - same(d, [1, 0, 3, 2]) * same(ab, [2, 1, 2, 1]);
    let ib = (c * db - ib) * rd;
    let ic = a * same(dc, [3, 0, 3, 0]) - same(a, [1, 0, 3, 2]) * same(dc, [2, 1, 2, 1]);
    let ic = (b * dc2 - ic) * rd;
    let inverse = Mat4::from_cols(
        pick(ia, ib, [3, 1, 3, 1]),
        pick(ia, ib, [2, 0, 2, 0]),
        pick(ic, id, [3, 1, 3, 1]),
        pick(ic, id, [2, 0, 2, 0]),
    );
    (det != 0. && inverse.is_finite()).then_some(inverse)
}
