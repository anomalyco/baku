//! Rigid local-to-world domain transform for sparse grids, VDB export and nested domains.
//!
//! The transform maps domain-local coordinates `p_local` to world coordinates
//! `p_world = origin + R * p_local`, where `R` is the rotation matrix of a
//! unit quaternion stored in XYZW order (`[x, y, z, w]`, identity
//! `[0, 0, 0, 1]`). The identity transform takes exact bitwise fast paths.

use crate::error::{FluidError, FluidResult};
use serde::{Deserialize, Serialize};

/// Tolerance for unit-quaternion and orthonormal-basis validation.
pub const TRANSFORM_TOLERANCE: f32 = 1e-3;

/// Serializable rigid domain transform with an exact identity fast path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DomainTransform {
    /// World-space position of the domain-local origin in metres.
    pub origin: [f32; 3],
    /// Unit rotation quaternion in XYZW order (`[0, 0, 0, 1]` is identity).
    pub rotation: [f32; 4],
}

impl Default for DomainTransform {
    fn default() -> Self {
        Self::identity()
    }
}

impl DomainTransform {
    /// Identity transform: zero origin and identity rotation.
    pub const fn identity() -> Self {
        Self {
            origin: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Bitwise identity test used to take exact fast paths.
    pub fn is_identity(&self) -> bool {
        self.origin == [0.0, 0.0, 0.0] && self.rotation == [0.0, 0.0, 0.0, 1.0]
    }

    /// Serialization helper: omit default fields from configuration payloads.
    pub fn is_default(&self) -> bool {
        *self == Self::identity()
    }

    /// Build from a finite origin and an XYZW quaternion, normalizing the quaternion.
    pub fn from_origin_quat_xyzw(origin: [f32; 3], quat: [f32; 4]) -> FluidResult<Self> {
        validate_vec3("origin", origin)?;
        let rotation = normalize_unit_quat(quat)?;
        Ok(Self { origin, rotation })
    }

    /// Build from a finite origin and a WXYZ quaternion, normalizing the quaternion.
    pub fn from_origin_quat_wxyz(origin: [f32; 3], quat: [f32; 4]) -> FluidResult<Self> {
        let [w, x, y, z] = quat;
        Self::from_origin_quat_xyzw(origin, [x, y, z, w])
    }

    /// Build from Blender-style Euler XYZ radians (`R = Rz * Ry * Rx`).
    pub fn from_euler_xyz(origin: [f32; 3], euler_rad: [f32; 3]) -> FluidResult<Self> {
        validate_vec3("origin", origin)?;
        if euler_rad.iter().any(|v| !v.is_finite()) {
            return Err(FluidError::InvalidConfig(
                "transform.euler_rad must be finite".into(),
            ));
        }
        let [ax, ay, az] = euler_rad;
        let qx = axis_angle_quat([1.0, 0.0, 0.0], ax);
        let qy = axis_angle_quat([0.0, 1.0, 0.0], ay);
        let qz = axis_angle_quat([0.0, 0.0, 1.0], az);
        let rotation = normalize_unit_quat(quat_mul(qz, quat_mul(qy, qx)))?;
        Ok(Self { origin, rotation })
    }

    /// Build from the world-space images of the three local basis axes (columns of `R`).
    pub fn from_basis(
        origin: [f32; 3],
        x: [f32; 3],
        y: [f32; 3],
        z: [f32; 3],
    ) -> FluidResult<Self> {
        validate_vec3("origin", origin)?;
        for (name, axis) in [("x", x), ("y", y), ("z", z)] {
            validate_vec3(&format!("transform.basis.{name}"), axis)?;
            let len = vec_len(axis);
            if (len - 1.0).abs() > TRANSFORM_TOLERANCE {
                return Err(FluidError::InvalidConfig(format!(
                    "transform.basis.{name} must be unit length (got {len})"
                )));
            }
        }
        let xy = vec_dot(x, y);
        let xz = vec_dot(x, z);
        let yz = vec_dot(y, z);
        if xy.abs() > TRANSFORM_TOLERANCE
            || xz.abs() > TRANSFORM_TOLERANCE
            || yz.abs() > TRANSFORM_TOLERANCE
        {
            return Err(FluidError::InvalidConfig(format!(
                "transform.basis axes must be orthogonal (dots: xy={xy}, xz={xz}, yz={yz})"
            )));
        }
        let det = vec_dot(x, vec_cross(y, z));
        if det <= 0.0 || (det - 1.0).abs() > TRANSFORM_TOLERANCE {
            return Err(FluidError::InvalidConfig(format!(
                "transform.basis must be right-handed with det > 0 and |det-1| <= {TRANSFORM_TOLERANCE} (got det={det})"
            )));
        }
        let rotation = normalize_unit_quat(quat_from_basis_columns(x, y, z))?;
        Ok(Self { origin, rotation })
    }

    /// Validate finiteness and unit quaternion length within `1e-3`.
    pub fn validate(&self) -> FluidResult<()> {
        validate_vec3("transform.origin", self.origin)?;
        if self.rotation.iter().any(|v| !v.is_finite()) {
            return Err(FluidError::InvalidConfig(
                "transform.rotation must be finite".into(),
            ));
        }
        let norm = quat_norm(self.rotation);
        if (norm - 1.0).abs() > TRANSFORM_TOLERANCE {
            return Err(FluidError::InvalidConfig(format!(
                "transform.rotation must be unit length (got norm={norm})"
            )));
        }
        Ok(())
    }

    /// Row-major rotation matrix `R` such that `p_world = origin + R * p_local`.
    pub fn rotation_matrix(&self) -> [[f32; 3]; 3] {
        quat_to_matrix(self.unit_rotation())
    }

    /// Transform a local point to world space.
    pub fn point_local_to_world(&self, p: [f32; 3]) -> [f32; 3] {
        if self.is_identity() {
            return p;
        }
        let r = self.rotation_matrix();
        [
            self.origin[0] + r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
            self.origin[1] + r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
            self.origin[2] + r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
        ]
    }

    /// Transform a world point to local space.
    pub fn point_world_to_local(&self, p: [f32; 3]) -> [f32; 3] {
        if self.is_identity() {
            return p;
        }
        let d = [
            p[0] - self.origin[0],
            p[1] - self.origin[1],
            p[2] - self.origin[2],
        ];
        let r = self.rotation_matrix();
        [
            r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2],
            r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2],
            r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2],
        ]
    }

    /// Rotate a local direction vector into world space (translation-free).
    pub fn dir_local_to_world(&self, v: [f32; 3]) -> [f32; 3] {
        if self.is_identity() {
            return v;
        }
        let r = self.rotation_matrix();
        [
            r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
            r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
            r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
        ]
    }

    /// Rotate a world direction vector into local space (translation-free).
    pub fn dir_world_to_local(&self, v: [f32; 3]) -> [f32; 3] {
        if self.is_identity() {
            return v;
        }
        let r = self.rotation_matrix();
        [
            r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
            r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
            r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
        ]
    }

    /// Re-express a world-space orientation quaternion (XYZW) in local space.
    pub fn quat_world_to_local_xyzw(&self, q: [f32; 4]) -> [f32; 4] {
        if self.is_identity() {
            return q;
        }
        normalize_lenient(quat_mul(quat_conj(self.unit_rotation()), q))
    }

    /// Re-express a local-space orientation quaternion (XYZW) in world space.
    pub fn quat_local_to_world_xyzw(&self, q: [f32; 4]) -> [f32; 4] {
        if self.is_identity() {
            return q;
        }
        normalize_lenient(quat_mul(self.unit_rotation(), q))
    }

    /// World-space AABB of a local-space AABB under this rigid transform.
    pub fn world_aabb(&self, local_min: [f32; 3], local_max: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        if self.is_identity() {
            return (local_min, local_max);
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for ix in 0..2 {
            for iy in 0..2 {
                for iz in 0..2 {
                    let p = [
                        if ix == 0 { local_min[0] } else { local_max[0] },
                        if iy == 0 { local_min[1] } else { local_max[1] },
                        if iz == 0 { local_min[2] } else { local_max[2] },
                    ];
                    let w = self.point_local_to_world(p);
                    for axis in 0..3 {
                        min[axis] = min[axis].min(w[axis]);
                        max[axis] = max[axis].max(w[axis]);
                    }
                }
            }
        }
        (min, max)
    }

    /// OpenVDB `Mat4d` row-vector affine transform for a voxel grid.
    ///
    /// `[i, j, k, 1] * M = [wx, wy, wz, 1]` where
    /// `w = origin + R * (local_min + (i + 0.5, j + 0.5, k + 0.5) * voxel_size)`.
    pub fn to_vdb_affine_row_vector(&self, local_min: [f32; 3], voxel_size: f32) -> [[f64; 4]; 4] {
        let r = self.rotation_matrix();
        let dx = f64::from(voxel_size);
        let r64 = r.map(|row| row.map(f64::from));
        let origin = self.origin.map(f64::from);
        let local = local_min.map(f64::from);
        let center = [
            local[0] + 0.5 * dx,
            local[1] + 0.5 * dx,
            local[2] + 0.5 * dx,
        ];
        let t = [
            origin[0] + r64[0][0] * center[0] + r64[0][1] * center[1] + r64[0][2] * center[2],
            origin[1] + r64[1][0] * center[0] + r64[1][1] * center[1] + r64[1][2] * center[2],
            origin[2] + r64[2][0] * center[0] + r64[2][1] * center[1] + r64[2][2] * center[2],
        ];
        [
            [dx * r64[0][0], dx * r64[1][0], dx * r64[2][0], 0.0],
            [dx * r64[0][1], dx * r64[1][1], dx * r64[2][1], 0.0],
            [dx * r64[0][2], dx * r64[1][2], dx * r64[2][2], 0.0],
            [t[0], t[1], t[2], 1.0],
        ]
    }

    /// Pack origin and rotation as 7 little-endian `f32` values (28 bytes).
    pub fn to_le_bytes(&self) -> [u8; 28] {
        let mut out = [0u8; 28];
        let mut offset = 0;
        for v in self.origin.into_iter().chain(self.rotation) {
            out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
            offset += 4;
        }
        out
    }

    /// Unpack a transform produced by [`Self::to_le_bytes`].
    pub fn from_le_bytes(bytes: [u8; 28]) -> Self {
        let read = |i: usize| -> f32 {
            let start = i * 4;
            let mut chunk = [0u8; 4];
            chunk.copy_from_slice(&bytes[start..start + 4]);
            f32::from_le_bytes(chunk)
        };
        Self {
            origin: [read(0), read(1), read(2)],
            rotation: [read(3), read(4), read(5), read(6)],
        }
    }

    fn unit_rotation(&self) -> [f32; 4] {
        normalize_lenient(self.rotation)
    }
}

fn validate_vec3(name: &str, v: [f32; 3]) -> FluidResult<()> {
    if v.iter().any(|c| !c.is_finite()) {
        return Err(FluidError::InvalidConfig(format!("{name} must be finite")));
    }
    Ok(())
}

fn normalize_unit_quat(q: [f32; 4]) -> FluidResult<[f32; 4]> {
    if q.iter().any(|v| !v.is_finite()) {
        return Err(FluidError::InvalidConfig(
            "transform.rotation must be finite".into(),
        ));
    }
    let norm = quat_norm(q);
    if (norm - 1.0).abs() > TRANSFORM_TOLERANCE {
        return Err(FluidError::InvalidConfig(format!(
            "transform.rotation must be unit length within {TRANSFORM_TOLERANCE} (got norm={norm})"
        )));
    }
    let inv = 1.0 / norm;
    Ok([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
}

fn normalize_lenient(q: [f32; 4]) -> [f32; 4] {
    let norm = quat_norm(q);
    if !norm.is_finite() || norm <= 0.0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / norm;
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

fn quat_norm(q: [f32; 4]) -> f32 {
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt()
}

fn axis_angle_quat(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let half = 0.5 * angle;
    let s = half.sin();
    [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()]
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

fn quat_to_matrix(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [x, y, z, w] = q;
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

fn quat_from_basis_columns(x: [f32; 3], y: [f32; 3], z: [f32; 3]) -> [f32; 4] {
    let m00 = f64::from(x[0]);
    let m01 = f64::from(y[0]);
    let m02 = f64::from(z[0]);
    let m10 = f64::from(x[1]);
    let m11 = f64::from(y[1]);
    let m12 = f64::from(z[1]);
    let m20 = f64::from(x[2]);
    let m21 = f64::from(y[2]);
    let m22 = f64::from(z[2]);
    let trace = m00 + m11 + m22;
    let (qx, qy, qz, qw) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    [qx as f32, qy as f32, qz as f32, qw as f32]
}

fn vec_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vec_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn vec_len(a: [f32; 3]) -> f32 {
    vec_dot(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    fn approx3(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
        (0..3).all(|i| approx(a[i], b[i], tol))
    }

    fn approx4(a: [f32; 4], b: [f32; 4], tol: f32) -> bool {
        (0..4).all(|i| approx(a[i], b[i], tol))
    }

    fn mat3_mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        out
    }

    fn rot_x(a: f32) -> [[f32; 3]; 3] {
        let (s, c) = a.sin_cos();
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    }

    fn rot_y(a: f32) -> [[f32; 3]; 3] {
        let (s, c) = a.sin_cos();
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    }

    fn rot_z(a: f32) -> [[f32; 3]; 3] {
        let (s, c) = a.sin_cos();
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    }

    #[test]
    fn identity_is_exact() {
        let t = DomainTransform::identity();
        assert!(t.is_identity());
        assert!(t.is_default());
        t.validate().unwrap();
        let p = [1.25, -3.5, 0.125];
        assert_eq!(t.point_local_to_world(p), p);
        assert_eq!(t.point_world_to_local(p), p);
        assert_eq!(t.dir_local_to_world(p), p);
        assert_eq!(t.dir_world_to_local(p), p);
        assert_eq!(
            t.quat_local_to_world_xyzw([0.1, 0.2, 0.3, 0.9]),
            [0.1, 0.2, 0.3, 0.9]
        );
        assert_eq!(
            t.rotation_matrix(),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        );
        assert_eq!(
            t.world_aabb([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0]),
            ([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0])
        );
    }

    #[test]
    fn euler_xyz_matches_rz_ry_rx() {
        for (ax, ay, az) in [
            (PI / 6.0, 0.0, 0.0),
            (0.0, PI / 4.0, 0.0),
            (PI / 6.0, PI / 4.0, 0.0),
            (PI / 5.0, -PI / 7.0, PI / 3.0),
        ] {
            let t = DomainTransform::from_euler_xyz([0.0; 3], [ax, ay, az]).unwrap();
            let expected = mat3_mul(rot_z(az), mat3_mul(rot_y(ay), rot_x(ax)));
            let actual = t.rotation_matrix();
            for (i, (actual_row, expected_row)) in actual.iter().zip(expected).enumerate() {
                for (j, (a, e)) in actual_row.iter().zip(expected_row).enumerate() {
                    assert!(approx(*a, e, 1e-5), "entry [{i}][{j}]");
                }
            }
            let p = [0.4, -0.7, 1.3];
            let expected_p = [
                expected[0][0] * p[0] + expected[0][1] * p[1] + expected[0][2] * p[2],
                expected[1][0] * p[0] + expected[1][1] * p[1] + expected[1][2] * p[2],
                expected[2][0] * p[0] + expected[2][1] * p[1] + expected[2][2] * p[2],
            ];
            assert!(approx3(t.dir_local_to_world(p), expected_p, 1e-5));
        }
    }

    #[test]
    fn wxyz_and_xyzw_agree() {
        let origin = [1.0, 2.0, 3.0];
        let q = [0.1, 0.2, 0.3, 0.9];
        let norm = quat_norm(q);
        let n = [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm];
        let a = DomainTransform::from_origin_quat_wxyz(origin, n).unwrap();
        let b = DomainTransform::from_origin_quat_xyzw(origin, [n[1], n[2], n[3], n[0]]).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn construction_normalizes_and_rejects_bad_inputs() {
        let t = DomainTransform::from_origin_quat_xyzw([0.0; 3], [0.0, 0.0, 0.0, 1.0005]).unwrap();
        assert!(approx(quat_norm(t.rotation), 1.0, 1e-6));
        assert!(DomainTransform::from_origin_quat_xyzw([0.0; 3], [0.0, 0.0, 0.0, 1.01]).is_err());
        assert!(
            DomainTransform::from_origin_quat_xyzw([f32::NAN, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
                .is_err()
        );
        assert!(DomainTransform::from_euler_xyz([0.0; 3], [0.0, f32::INFINITY, 0.0]).is_err());
        assert!(
            DomainTransform {
                origin: [0.0; 3],
                rotation: [0.0, 0.0, 0.0, 2.0]
            }
            .validate()
            .is_err()
        );
        assert!(
            DomainTransform {
                origin: [f32::INFINITY, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0]
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn basis_validation_and_conversion() {
        let t = DomainTransform::from_basis(
            [1.0, 2.0, 3.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        )
        .unwrap();
        assert!(!t.is_identity());
        assert!(approx3(t.origin, [1.0, 2.0, 3.0], 1e-6));
        assert!(approx4(t.rotation, [0.0, 0.0, 0.0, 1.0], 1e-6));
        assert!(
            DomainTransform::from_basis(
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0]
            )
            .is_err()
        );
        assert!(
            DomainTransform::from_basis(
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            )
            .is_err()
        );
        assert!(
            DomainTransform::from_basis(
                [0.0; 3],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            )
            .is_err()
        );
    }

    #[test]
    fn point_dir_and_quat_roundtrip() {
        let t = DomainTransform::from_euler_xyz([0.5, -1.0, 2.0], [0.3, -0.4, 0.7]).unwrap();
        let p = [1.2, -0.4, 0.9];
        let world = t.point_local_to_world(p);
        assert!(approx3(t.point_world_to_local(world), p, 1e-5));
        let v = [0.3, -1.1, 0.2];
        let wv = t.dir_local_to_world(v);
        assert!(approx3(t.dir_world_to_local(wv), v, 1e-5));
        let q = normalize_lenient([0.1, 0.2, 0.3, 0.9]);
        let q_world = t.quat_local_to_world_xyzw(q);
        assert!(approx4(t.quat_world_to_local_xyzw(q_world), q, 1e-5));
        assert!(approx(quat_norm(q_world), 1.0, 1e-5));
    }

    #[test]
    fn world_aabb_contains_transformed_corners() {
        let t = DomainTransform::from_euler_xyz([2.0, -1.0, 0.5], [0.2, 0.5, -0.8]).unwrap();
        let local_min = [-1.0, -2.0, -0.5];
        let local_max = [1.5, 0.75, 1.25];
        let (min, max) = t.world_aabb(local_min, local_max);
        for i in 0..8u32 {
            let corner = [
                if i & 1 == 0 {
                    local_min[0]
                } else {
                    local_max[0]
                },
                if i & 2 == 0 {
                    local_min[1]
                } else {
                    local_max[1]
                },
                if i & 4 == 0 {
                    local_min[2]
                } else {
                    local_max[2]
                },
            ];
            let w = t.point_local_to_world(corner);
            for a in 0..3 {
                assert!(w[a] >= min[a] - 1e-5 && w[a] <= max[a] + 1e-5);
            }
        }
        assert!(
            min[0] - t.origin[0] < local_min[0] && max[0] - t.origin[0] > local_max[0]
        );
    }

    #[test]
    fn vdb_affine_matches_point_transform() {
        let t = DomainTransform::from_euler_xyz([0.25, -0.5, 1.0], [0.3, 0.6, -0.2]).unwrap();
        let local_min = [-2.0, -1.0, -0.5];
        let dx = 0.05_f32;
        let m = t.to_vdb_affine_row_vector(local_min, dx);
        assert_eq!(m[0][3], 0.0);
        assert_eq!(m[1][3], 0.0);
        assert_eq!(m[2][3], 0.0);
        assert_eq!(m[3][3], 1.0);
        for i in 0..3 {
            for j in 0..3 {
                let q = [
                    local_min[0] + (i as f32 + 0.5) * dx,
                    local_min[1] + (j as f32 + 0.5) * dx,
                    local_min[2] + (1.0 + 0.5) * dx,
                ];
                let expected = t.point_local_to_world(q);
                let k = 1.0_f64;
                let got = [
                    (i as f64) * m[0][0] + (j as f64) * m[1][0] + k * m[2][0] + m[3][0],
                    (i as f64) * m[0][1] + (j as f64) * m[1][1] + k * m[2][1] + m[3][1],
                    (i as f64) * m[0][2] + (j as f64) * m[1][2] + k * m[2][2] + m[3][2],
                ];
                for a in 0..3 {
                    assert!((got[a] - f64::from(expected[a])).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn le_bytes_roundtrip() {
        let t = DomainTransform::from_origin_quat_xyzw(
            [1.5, -2.25, 3.0],
            normalize_lenient([0.1, 0.2, 0.3, 0.9]),
        )
        .unwrap();
        let bytes = t.to_le_bytes();
        assert_eq!(bytes.len(), 28);
        let back = DomainTransform::from_le_bytes(bytes);
        assert_eq!(back, t);
        assert_eq!(back.to_le_bytes(), bytes);
    }
}
