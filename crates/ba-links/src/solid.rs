//! Mass, centroid, and inertia tensor of closed triangle meshes.
//! Shared with `ba-rigid-gpu` without pulling GPU dependencies into `ba-links`.

use glam::{DVec3, Vec3};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SolidError {
    #[error("{0}")]
    Invalid(String),
}

/// Computed mass properties of a triangle mesh in its local space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidProps {
    pub com: Vec3,
    /// Symmetric inertia tensor about `com`: `[ixx, iyy, izz, ixy, ixz, iyz]`.
    pub inertia: [f32; 6],
    /// Inverse inertia tensor about `com`, row-major 3×3 (zero when `mass <= 0`).
    pub inv_inertia: [[f32; 3]; 3],
    /// Maximum vertex distance from `com`.
    pub bounding: f32,
}

/// Signed volume of a closed triangle mesh (positive for CCW outward winding).
pub fn signed_volume(vertices: &[Vec3], faces: &[[u32; 3]]) -> f64 {
    let mut vol = 0.0f64;
    for f in faces {
        let a = vertices[f[0] as usize].as_dvec3();
        let b = vertices[f[1] as usize].as_dvec3();
        let c = vertices[f[2] as usize].as_dvec3();
        vol += a.dot(b.cross(c)) / 6.0;
    }
    vol
}

/// Invert a symmetric positive-definite 3×3 matrix.
pub fn invert_symmetric_3x3(m: [[f64; 3]; 3]) -> Result<[[f32; 3]; 3], SolidError> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let trace = m[0][0] + m[1][1] + m[2][2];
    if !det.is_finite() || !trace.is_finite() || trace <= 0.0 || det <= 1e-30 * trace.powi(3) {
        return Err(SolidError::Invalid(
            "mesh inertia tensor is degenerate or non-positive-definite".into(),
        ));
    }
    let inv = 1.0 / det;
    let out = [
        [(c00 * inv) as f32, (c01 * inv) as f32, (c02 * inv) as f32],
        [(c01 * inv) as f32, (c11 * inv) as f32, (c12 * inv) as f32],
        [(c02 * inv) as f32, (c12 * inv) as f32, (c22 * inv) as f32],
    ];
    if out.iter().flatten().any(|v| !v.is_finite()) {
        return Err(SolidError::Invalid(
            "mesh inverse inertia is not finite".into(),
        ));
    }
    Ok(out)
}

/// Compute centroid, inertia tensor, inverse inertia, and bounding radius for
/// a uniform-density triangle mesh.
pub fn solid_props(
    vertices: &[Vec3],
    faces: &[[u32; 3]],
    mass: f32,
    closed: bool,
) -> Result<SolidProps, SolidError> {
    if !closed && mass > 0.0 {
        return Err(SolidError::Invalid(
            "dynamic triangle mesh must be closed with consistent outward winding".into(),
        ));
    }
    let vol = signed_volume(vertices, faces);
    if !vol.is_finite() {
        return Err(SolidError::Invalid("mesh volume is not finite".into()));
    }
    if closed && vol <= 0.0 {
        return Err(SolidError::Invalid(
            "shape winding is inward; faces must be counter-clockwise viewed from outside".into(),
        ));
    }
    if mass <= 0.0 {
        let mut com = Vec3::ZERO;
        if closed && vol > 0.0 {
            let mut csum = DVec3::ZERO;
            for f in faces {
                let a = vertices[f[0] as usize].as_dvec3();
                let b = vertices[f[1] as usize].as_dvec3();
                let c = vertices[f[2] as usize].as_dvec3();
                let vt = a.dot(b.cross(c)) / 6.0;
                csum += vt * (a + b + c) / 4.0;
            }
            let c = csum / vol;
            com = Vec3::new(c.x as f32, c.y as f32, c.z as f32);
            if !com.is_finite() {
                return Err(SolidError::Invalid("mesh centroid is not finite".into()));
            }
        }
        let mut bounding = 0.0f32;
        for v in vertices {
            let d = (*v - com).length();
            if d > bounding {
                bounding = d;
            }
        }
        if !bounding.is_finite() || bounding <= 0.0 {
            return Err(SolidError::Invalid(
                "mesh has degenerate bounding radius".into(),
            ));
        }
        return Ok(SolidProps {
            com,
            inertia: [0.0; 6],
            inv_inertia: [[0.0; 3]; 3],
            bounding,
        });
    }

    if vol <= 0.0 {
        return Err(SolidError::Invalid("shape has non-positive volume".into()));
    }
    let mut csum = DVec3::ZERO;
    let mut second = [[0.0f64; 3]; 3];
    for f in faces {
        let a = vertices[f[0] as usize].as_dvec3();
        let b = vertices[f[1] as usize].as_dvec3();
        let c = vertices[f[2] as usize].as_dvec3();
        let vt = a.dot(b.cross(c)) / 6.0;
        csum += vt * (a + b + c) / 4.0;
        let s = a + b + c;
        let vs = [a, b, c, s];
        let scale = vt / 20.0;
        for i in 0..3 {
            for j in 0..3 {
                let mut prod = 0.0;
                for v in vs {
                    prod += v[i] * v[j];
                }
                second[i][j] += scale * prod;
            }
        }
    }
    let c = csum / vol;
    let com = Vec3::new(c.x as f32, c.y as f32, c.z as f32);
    if !com.is_finite() {
        return Err(SolidError::Invalid("mesh centroid is not finite".into()));
    }
    let density = f64::from(mass) / vol;
    let m = f64::from(mass);
    let mut centered = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            centered[i][j] = second[i][j] * density - m * c[i] * c[j];
        }
    }
    let trace = centered[0][0] + centered[1][1] + centered[2][2];
    let inertia_mat = [
        [trace - centered[0][0], -centered[0][1], -centered[0][2]],
        [-centered[1][0], trace - centered[1][1], -centered[1][2]],
        [-centered[2][0], -centered[2][1], trace - centered[2][2]],
    ];
    let inv_inertia = invert_symmetric_3x3(inertia_mat)?;
    let mut bounding = 0.0f32;
    for v in vertices {
        let d = (*v - com).length();
        if d > bounding {
            bounding = d;
        }
    }
    if !bounding.is_finite() || bounding <= 0.0 {
        return Err(SolidError::Invalid(
            "mesh has degenerate bounding radius".into(),
        ));
    }
    let inertia = [
        inertia_mat[0][0] as f32,
        inertia_mat[1][1] as f32,
        inertia_mat[2][2] as f32,
        inertia_mat[0][1] as f32,
        inertia_mat[0][2] as f32,
        inertia_mat[1][2] as f32,
    ];
    Ok(SolidProps {
        com,
        inertia,
        inv_inertia,
        bounding,
    })
}
