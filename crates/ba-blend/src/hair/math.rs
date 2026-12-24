//! Float maths matching Blender's particle path helpers (vector, quaternion
//! and curve table conventions).

pub type V3 = [f32; 3];
pub type Q4 = [f32; 4];

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn madd(a: V3, b: V3, s: f32) -> V3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
pub fn normalize(a: V3) -> V3 {
    let l = len(a);
    if l != 0. { mul(a, 1. / l) } else { a }
}
pub fn normalize_len(a: V3) -> (V3, f32) {
    let l = len(a);
    (if l != 0. { mul(a, 1. / l) } else { a }, l)
}
pub fn project(p: V3, v: V3) -> V3 {
    if v == [0.; 3] {
        return [0.; 3];
    }
    mul(v, dot(p, v) / dot(v, v))
}
pub fn interp(a: V3, b: V3, t: f32) -> V3 {
    let s = 1. - t;
    [
        s * a[0] + t * b[0],
        s * a[1] + t * b[1],
        s * a[2] + t * b[2],
    ]
}
pub fn interp3(a: V3, b: V3, c: V3, w: [f32; 3]) -> V3 {
    [
        a[0] * w[0] + b[0] * w[1] + c[0] * w[2],
        a[1] * w[0] + b[1] * w[1] + c[1] * w[2],
        a[2] * w[0] + b[2] * w[1] + c[2] * w[2],
    ]
}
pub fn interp4(a: V3, b: V3, c: V3, d: V3, w: [f32; 4]) -> V3 {
    [
        a[0] * w[0] + b[0] * w[1] + c[0] * w[2] + d[0] * w[3],
        a[1] * w[0] + b[1] * w[1] + c[1] * w[2] + d[1] * w[3],
        a[2] * w[0] + b[2] * w[1] + c[2] * w[2] + d[2] * w[3],
    ]
}
pub fn interp4_scalar(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let s = 1. - t;
    std::array::from_fn(|i| s * a[i] + t * b[i])
}
pub fn safe_acos(v: f32) -> f32 {
    v.clamp(-1., 1.).acos()
}

pub fn unit_qt() -> Q4 {
    [1., 0., 0., 0.]
}
pub fn mul_qt_qtqt(a: Q4, b: Q4) -> Q4 {
    let t0 = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    let t1 = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    let t2 = a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3];
    let t3 = a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1];
    [t0, t1, t2, t3]
}
pub fn mul_qt_v3(q: Q4, r: V3) -> V3 {
    let t0 = -q[1] * r[0] - q[2] * r[1] - q[3] * r[2];
    let t1 = q[0] * r[0] + q[2] * r[2] - q[3] * r[1];
    let t2 = q[0] * r[1] + q[3] * r[0] - q[1] * r[2];
    let t3 = q[0] * r[2] + q[1] * r[1] - q[2] * r[0];
    let t1b = t0 * -q[1] + t1 * q[0] - t2 * q[3] + t3 * q[2];
    let t2b = t0 * -q[2] + t2 * q[0] - t3 * q[1] + t1 * q[3];
    let t3b = t0 * -q[3] + t3 * q[0] - t1 * q[2] + t2 * q[1];
    [t1b, t2b, t3b]
}
pub fn axis_angle_to_quat(axis: V3, angle: f32) -> Q4 {
    let (nor, l) = normalize_len(axis);
    if l == 0. {
        return unit_qt();
    }
    let phi = 0.5 * angle;
    let (si, co) = phi.sin_cos();
    [co, nor[0] * si, nor[1] * si, nor[2] * si]
}
pub fn rotate_normalized(p: V3, axis: V3, angle: f32) -> V3 {
    let (sin, cos) = angle.sin_cos();
    let c = 1. - cos;
    [
        (cos + c * axis[0] * axis[0]) * p[0]
            + (c * axis[0] * axis[1] - axis[2] * sin) * p[1]
            + (c * axis[0] * axis[2] + axis[1] * sin) * p[2],
        (c * axis[0] * axis[1] + axis[2] * sin) * p[0]
            + (cos + c * axis[1] * axis[1]) * p[1]
            + (c * axis[1] * axis[2] - axis[0] * sin) * p[2],
        (c * axis[0] * axis[2] - axis[1] * sin) * p[0]
            + (c * axis[1] * axis[2] + axis[0] * sin) * p[1]
            + (cos + c * axis[2] * axis[2]) * p[2],
    ]
}
pub fn rotate(p: V3, axis: V3, angle: f32) -> V3 {
    let (n, _) = normalize_len(axis);
    rotate_normalized(p, n, angle)
}
pub fn quat_to_mat3(q: Q4) -> [[f32; 3]; 3] {
    let s = std::f64::consts::SQRT_2;
    let q0 = s * f64::from(q[0]);
    let q1 = s * f64::from(q[1]);
    let q2 = s * f64::from(q[2]);
    let q3 = s * f64::from(q[3]);
    let (qda, qdb, qdc) = (q0 * q1, q0 * q2, q0 * q3);
    let (qaa, qab, qac) = (q1 * q1, q1 * q2, q1 * q3);
    let (qbb, qbc, qcc) = (q2 * q2, q2 * q3, q3 * q3);
    [
        [
            (1. - qbb - qcc) as f32,
            (qdc + qab) as f32,
            (-qdb + qac) as f32,
        ],
        [
            (-qdc + qab) as f32,
            (1. - qaa - qcc) as f32,
            (qda + qbc) as f32,
        ],
        [
            (qdb + qac) as f32,
            (-qda + qbc) as f32,
            (1. - qaa - qbb) as f32,
        ],
    ]
}
pub fn mat3_to_quat_legacy(wmat: [[f32; 3]; 3]) -> Q4 {
    let mut mat = wmat;
    for row in &mut mat {
        *row = normalize(*row);
    }
    let mut nor = [mat[2][1], -mat[2][0], 0.];
    nor = normalize(nor);
    let angle = 0.5 * safe_acos(mat[2][2]);
    let (si, co) = angle.sin_cos();
    let q1 = [co, -nor[0] * si, -nor[1] * si, -nor[2] * si];
    let matr = quat_to_mat3(q1);
    let matn = invert_m3(matr);
    let x = [
        matn[0][0] * mat[0][0] + matn[1][0] * mat[0][1] + matn[2][0] * mat[0][2],
        matn[0][1] * mat[0][0] + matn[1][1] * mat[0][1] + matn[2][1] * mat[0][2],
        matn[0][2] * mat[0][0] + matn[1][2] * mat[0][1] + matn[2][2] * mat[0][2],
    ];
    let angle2 = 0.5 * x[1].atan2(x[0]);
    let (si2, co2) = angle2.sin_cos();
    let q2 = [co2, 0., 0., si2];
    mul_qt_qtqt(q1, q2)
}
pub fn invert_m3(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c02 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let det = m[0][0] * c00 + m[1][0] * c01 + m[2][0] * c02;
    if det == 0. || !det.is_finite() {
        return [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    }
    let inv = 1. / det;
    [
        [c00 * inv, c01 * inv, c02 * inv],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

pub fn interp_qt(a: Q4, b: Q4, t: f32) -> Q4 {
    let mut cosom = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let a = if cosom < 0. {
        cosom = -cosom;
        [-a[0], -a[1], -a[2], -a[3]]
    } else {
        a
    };
    let (w0, w1) = if (1. - cosom) > 1e-4 {
        let omega = safe_acos(cosom);
        let sinom = omega.sin();
        (((1. - t) * omega).sin() / sinom, (t * omega).sin() / sinom)
    } else {
        (1. - t, t)
    };
    let q = [
        w0 * a[0] + w1 * b[0],
        w0 * a[1] + w1 * b[1],
        w0 * a[2] + w1 * b[2],
        w0 * a[3] + w1 * b[3],
    ];
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 0. {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        unit_qt()
    }
}

/// Blender KEY_CARDINAL / KEY_BSPLINE position weights.
pub fn key_weights(t: f32, bspline: bool) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    if bspline {
        [
            -0.16666666 * t3 + 0.5 * t2 - 0.5 * t + 0.16666666,
            0.5 * t3 - t2 + 2.0 / 3.0,
            -0.5 * t3 + 0.5 * t2 + 0.5 * t + 0.16666666,
            0.16666666 * t3,
        ]
    } else {
        let fc = 0.71f32;
        [
            -fc * t3 + 2. * fc * t2 - fc * t,
            (2. - fc) * t3 + (fc - 3.) * t2 + 1.,
            (fc - 2.) * t3 + (3. - 2. * fc) * t2 + fc * t,
            fc * t3 - fc * t2,
        ]
    }
}

/// Particle key cubic interpolation: hair keys have no velocity, so only the
/// weighted position sum is used.
pub fn interpolate_particle(keys: &[V3; 4], t: f32, bspline: bool) -> V3 {
    let w = key_weights(t, bspline);
    interp4(keys[0], keys[1], keys[2], keys[3], w)
}

/// Zero-allocation mean value weights of a triangle or quad in the XY plane
/// (matching Blender's `interp_weights_poly_v3` with z = 0).
#[inline]
pub fn poly_weights_4(v: &[[f32; 2]], p: [f32; 2]) -> [f32; 4] {
    let n = v.len();
    debug_assert!(matches!(n, 3 | 4));
    let mut w = [0.0f32; 4];
    let dir = |vp: [f32; 2]| -> ([f32; 2], f32) {
        let d = [vp[0] - p[0], vp[1] - p[1]];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
        (d, l)
    };
    let half_tan = |a: ([f32; 2], f32), b: ([f32; 2], f32)| -> f32 {
        let area = a.0[0] * b.0[1] - a.0[1] * b.0[0];
        if area != 0. {
            let dot = a.0[0] * b.0[0] + a.0[1] * b.0[1];
            let len = a.1 * b.1;
            let r = (len - dot) / area;
            if r.is_finite() {
                return r;
            }
        }
        0.
    };
    let mut i_curr = n - 1;
    let mut i_next = 0usize;
    let mut d_curr = dir(v[n - 2]);
    let mut d_next = dir(v[n - 1]);
    let mut ht_prev = half_tan(d_curr, d_next);
    while i_next < n {
        d_curr = d_next;
        d_next = dir(v[i_next]);
        let ht = half_tan(d_curr, d_next);
        if d_curr.1 == 0. {
            w = [0.0; 4];
            w[i_curr] = 1.0;
            return w;
        }
        w[i_curr] = (ht_prev + ht) / d_curr.1;
        i_curr = i_next;
        i_next += 1;
        ht_prev = ht;
    }
    let tot = w[0] + w[1] + w[2] + w[3];
    if tot != 0. {
        let inv = 1.0 / tot;
        for x in &mut w[..n] {
            *x *= inv;
        }
    }
    w
}
