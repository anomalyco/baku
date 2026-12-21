//! Rotation and matrix conventions shared by the transform key writers: row-major 4x4 world
//! matrices, quaternions in w, x, y, z order and Euler angles in Blender's six orders.

use std::f64::consts::{PI, TAU};

pub(crate) type V3 = [f64; 3];
pub(crate) type M3 = [[f64; 3]; 3];
pub(crate) type M4 = [[f64; 4]; 4];
fn v_add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[allow(dead_code)]
fn v_sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn v_scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn v_dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn v_cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn v_len(a: V3) -> f64 {
    v_dot(a, a).sqrt()
}
#[allow(dead_code)]
fn v_norm(a: V3) -> Option<V3> {
    let l = v_len(a);
    if l < 1e-12 {
        return None;
    }
    Some(v_scale(a, 1.0 / l))
}

pub(crate) fn mat3_from_quat(q: [f64; 4]) -> M3 {
    let [w, x, y, z] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn quat_from_mat3(m: M3) -> [f64; 4] {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let mut q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        ]
    };
    quat_normalize(&mut q);
    q
}

fn quat_normalize(q: &mut [f64; 4]) {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-12 {
        for v in q.iter_mut() {
            *v /= l;
        }
    } else {
        *q = [1.0, 0.0, 0.0, 0.0];
    }
}

#[allow(dead_code)]
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[allow(dead_code)]
fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[allow(dead_code)]
fn rot_axis(axis: char, angle: f64) -> M3 {
    let (s, c) = angle.sin_cos();
    match axis {
        'X' => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        'Y' => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

#[allow(dead_code)]
fn mat3_mul(a: M3, b: M3) -> M3 {
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[allow(dead_code)]
pub(crate) fn euler_to_quat(e: V3, order: &str) -> [f64; 4] {
    let mut m = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // Blender applies the axes in string order: "XYZ" = Rz * Ry * Rx.
    for (idx, axis) in order.chars().enumerate() {
        let angle = match axis {
            'X' => e[0],
            'Y' => e[1],
            _ => e[2],
        };
        let _ = idx;
        m = mat3_mul(rot_axis(axis, angle), m);
    }
    quat_from_mat3(m)
}

fn clamp_unit(v: f64) -> f64 {
    v.clamp(-1.0, 1.0)
}

/// Inverse of `euler_to_quat`: Blender's order "ABC" is R = Rc * Rb * Ra.
pub(crate) fn mat3_to_euler(m: M3, order: &str) -> V3 {
    let (m11, m12, m13) = (m[0][0], m[0][1], m[0][2]);
    let (m21, m22, m23) = (m[1][0], m[1][1], m[1][2]);
    let (m31, m32, m33) = (m[2][0], m[2][1], m[2][2]);
    match order {
        "YZX" => {
            let z = clamp_unit(-m12).asin();
            if m12.abs() < 0.999_999_9 {
                [m32.atan2(m22), m13.atan2(m11), z]
            } else {
                [0.0, (-m31).atan2(m33), z]
            }
        }
        "ZXY" => {
            let x = clamp_unit(-m23).asin();
            if m23.abs() < 0.999_999_9 {
                [x, m13.atan2(m33), m21.atan2(m22)]
            } else {
                [x, (-m31).atan2(m11), 0.0]
            }
        }
        "XZY" => {
            let z = clamp_unit(m21).asin();
            if m21.abs() < 0.999_999_9 {
                [(-m23).atan2(m22), (-m31).atan2(m11), z]
            } else {
                [0.0, m13.atan2(m33), z]
            }
        }
        "YXZ" => {
            let x = clamp_unit(m32).asin();
            if m32.abs() < 0.999_999_9 {
                [x, (-m31).atan2(m33), (-m12).atan2(m22)]
            } else {
                [x, 0.0, m21.atan2(m11)]
            }
        }
        "ZYX" => {
            let y = clamp_unit(m13).asin();
            if m13.abs() < 0.999_999_9 {
                [(-m23).atan2(m33), y, (-m12).atan2(m11)]
            } else {
                [m32.atan2(m22), y, 0.0]
            }
        }
        // "XYZ": R = Rz * Ry * Rx.
        _ => {
            let y = clamp_unit(-m31).asin();
            if m31.abs() < 0.999_999_9 {
                [m32.atan2(m33), y, m21.atan2(m11)]
            } else {
                [(-m23).atan2(m22), y, 0.0]
            }
        }
    }
}

fn mat3_from_cols(x: V3, y: V3, z: V3) -> M3 {
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

fn axis_angle_from_quat(q: [f64; 4]) -> [f64; 4] {
    let w = clamp_unit(q[0]);
    let angle = 2.0 * w.acos();
    let s = (1.0 - w * w).sqrt();
    if s < 1e-9 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [angle, q[1] / s, q[2] / s, q[3] / s]
    }
}

pub(crate) fn decompose(m: [[f64; 4]; 4]) -> (V3, [f64; 4], V3) {
    let t = [m[0][3], m[1][3], m[2][3]];
    let mut c0 = [m[0][0], m[1][0], m[2][0]];
    let mut c1 = [m[0][1], m[1][1], m[2][1]];
    let c2 = [m[0][2], m[1][2], m[2][2]];
    let mut s = [v_len(c0), v_len(c1), v_len(c2)];
    let det = v_dot(c0, v_cross(c1, c2));
    if det < 0.0 {
        s[0] = -s[0];
        c0 = v_scale(c0, -1.0);
    }
    if s[0] == 0.0 {
        c0 = [1.0, 0.0, 0.0];
    } else {
        c0 = v_scale(c0, 1.0 / s[0].abs());
    }
    if s[1] == 0.0 {
        c1 = [0.0, 1.0, 0.0];
    } else {
        c1 = v_scale(c1, 1.0 / s[1]);
    }
    let c2n = if s[2] == 0.0 {
        v_cross(c0, c1)
    } else {
        v_scale(c2, 1.0 / s[2])
    };
    let q = quat_from_mat3(mat3_from_cols(c0, c1, c2n));
    (t, q, s)
}

/// Euler angles of `q` in `order`, in the branch and winding nearest `prev`: of the two
/// equivalent Euler solutions, each wound to within half a turn of `prev`, the closer one.
/// Sampled rotations otherwise jump by a full turn or between the two solutions mid-curve
/// (bpy: Matrix.to_euler(order, previous)).
pub(crate) fn continuous_euler(q: [f64; 4], order: &str, prev: Option<[f64; 3]>) -> [f64; 3] {
    let first = mat3_to_euler(mat3_from_quat(q), order);
    let Some(prev) = prev else {
        return first;
    };
    // Order "ABC" has a second solution A + pi, pi - B, C + pi in the axis slots of A, B, C.
    let axis = |position: usize| match order.chars().nth(position) {
        Some('X') => 0,
        Some('Y') => 1,
        _ => 2,
    };
    let mut second = first;
    second[axis(0)] = first[axis(0)] + PI;
    second[axis(1)] = PI - first[axis(1)];
    second[axis(2)] = first[axis(2)] + PI;
    let wind = |mut euler: [f64; 3]| {
        for component in 0..3 {
            while euler[component] - prev[component] > PI {
                euler[component] -= TAU;
            }
            while euler[component] - prev[component] < -PI {
                euler[component] += TAU;
            }
        }
        euler
    };
    let (first, second) = (wind(first), wind(second));
    let distance = |e: [f64; 3]| (0..3).map(|i| (e[i] - prev[i]).abs()).sum::<f64>();
    if distance(second) < distance(first) {
        second
    } else {
        first
    }
}

pub(crate) fn identity4() -> M4 {
    let mut m = [[0.0; 4]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

pub(crate) fn mat4_mul(a: M4, b: M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

/// Inverse of an affine or projective 4x4 matrix, `None` when it is singular.
pub(crate) fn invert4(m: M4) -> Option<M4> {
    let flat: Vec<f64> = m.iter().flatten().copied().collect();
    let matrix = glam::DMat4::from_cols_array(&flat.try_into().ok()?).transpose();
    let determinant = matrix.determinant();
    if !determinant.is_finite() || determinant.abs() < 1e-18 {
        return None;
    }
    Some(from_glam(matrix.inverse()))
}

pub(crate) fn from_glam(matrix: glam::DMat4) -> M4 {
    let columns = matrix.to_cols_array_2d();
    let mut out = [[0.0; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = columns[c][r];
        }
    }
    out
}

pub(crate) fn to_glam(matrix: M4) -> glam::DMat4 {
    glam::DMat4::from_cols_array_2d(&matrix).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same_rotation(a: [f64; 4], b: [f64; 4]) -> bool {
        let dot: f64 = (0..4).map(|i| a[i] * b[i]).sum();
        dot.abs() > 1.0 - 1e-9
    }

    #[test]
    fn both_euler_solutions_are_the_same_rotation_in_every_order() {
        let q = euler_to_quat([0.4, -1.1, 2.3], "XYZ");
        for order in ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"] {
            let near = continuous_euler(q, order, Some([0.0; 3]));
            let far = continuous_euler(q, order, Some([PI, PI, PI]));
            assert!(same_rotation(euler_to_quat(near, order), q), "{order}");
            assert!(same_rotation(euler_to_quat(far, order), q), "{order}");
        }
    }

    #[test]
    fn sampled_rotation_keys_stay_continuous_across_a_full_turn() {
        let mut previous = None;
        for step in 0..=48 {
            let angle = TAU * 1.5 * step as f64 / 48.0;
            let q = euler_to_quat([0.0, 0.0, angle], "XYZ");
            let euler = continuous_euler(q, "XYZ", previous);
            if let Some(previous) = previous {
                let previous: [f64; 3] = previous;
                assert!((euler[2] - previous[2]).abs() < 0.5, "step {step}");
            }
            previous = Some(euler);
        }
    }

    #[test]
    fn decompose_inverts_compose_and_matrix_helpers_agree_with_glam() {
        let q = euler_to_quat([0.3, 0.7, -1.2], "ZXY");
        let r = mat3_from_quat(q);
        let scale = [2.0, 0.5, 1.5];
        let mut m = identity4();
        for row in 0..3 {
            for col in 0..3 {
                m[row][col] = r[row][col] * scale[col];
            }
        }
        m[0][3] = 1.0;
        m[1][3] = -2.0;
        m[2][3] = 3.0;
        let (location, rotation, size) = decompose(m);
        assert_eq!(location, [1.0, -2.0, 3.0]);
        assert!(same_rotation(rotation, q));
        for axis in 0..3 {
            assert!((size[axis] - scale[axis]).abs() < 1e-12);
        }
        let inverse = invert4(m).unwrap();
        let product = mat4_mul(m, inverse);
        for (r, row) in product.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                assert!((value - f64::from(u8::from(r == c))).abs() < 1e-12);
            }
        }
        assert_eq!(from_glam(to_glam(m)), m);
        assert!(invert4([[0.0; 4]; 4]).is_none());
    }
}
