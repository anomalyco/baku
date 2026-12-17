//! Armature (skin) deformation backend matching Blender's armature modifier.
//!
//! `poses[frame][bone]` are precombined rest->deformed bone transforms in mesh
//! or rig space (see `bind_spaces`). Linear blend accepts any finite affine transform. Preserve-volume
//! uses Blender's dual-quaternion path, which is supported here only for rigid
//! transforms (orthonormal, positive determinant).

use anyhow::{Result, ensure};
use glam::{Mat4, Vec3};

use crate::{Mesh, Pass};

const SHADER: &str = include_str!("armature.wgsl");
const HEADER_LEN: usize = 6;
const LINEAR_STRIDE: usize = 12;
const DQ_STRIDE: usize = 8;
const RIGID_TOL: f32 = 1e-4;

fn to_u32(v: usize, what: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| anyhow::anyhow!("armature: {what} overflows u32"))
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len != 0.0 {
        let s = 1.0 / len;
        [v[0] * s, v[1] * s, v[2] * s]
    } else {
        v
    }
}

fn normalize_qt(q: &mut [f32; 4]) {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len != 0.0 {
        let s = 1.0 / len;
        for c in q.iter_mut() {
            *c *= s;
        }
    } else {
        *q = [0.0, 1.0, 0.0, 0.0];
    }
}

/// Blender's `mat3_normalized_to_quat_fast` / `mat4_to_quat` (including its
/// canonical quaternion sign selection, which matters for dual-quaternion
/// blend sign flips).
fn mat4_to_quat(m: &Mat4) -> [f32; 4] {
    let bx = normalize3([m.x_axis.x, m.x_axis.y, m.x_axis.z]);
    let by = normalize3([m.y_axis.x, m.y_axis.y, m.y_axis.z]);
    let bz = normalize3([m.z_axis.x, m.z_axis.y, m.z_axis.z]);
    let mut b = [bx, by, bz];

    let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    if !det.is_finite() {
        b = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    } else if det < 0.0 {
        for c in b.iter_mut() {
            for x in c.iter_mut() {
                *x = -*x;
            }
        }
    }

    let mut q = [0.0f32; 4];
    if b[2][2] < 0.0 {
        if b[0][0] > b[1][1] {
            let trace = 1.0 + b[0][0] - b[1][1] - b[2][2];
            let mut s = 2.0 * trace.sqrt();
            if b[1][2] < b[2][1] {
                s = -s;
            }
            q[1] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (b[1][2] - b[2][1]) * s;
            q[2] = (b[0][1] + b[1][0]) * s;
            q[3] = (b[2][0] + b[0][2]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
                q[1] = 1.0;
            }
        } else {
            let trace = 1.0 - b[0][0] + b[1][1] - b[2][2];
            let mut s = 2.0 * trace.sqrt();
            if b[2][0] < b[0][2] {
                s = -s;
            }
            q[2] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (b[2][0] - b[0][2]) * s;
            q[1] = (b[0][1] + b[1][0]) * s;
            q[3] = (b[1][2] + b[2][1]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[3] == 0.0 {
                q[2] = 1.0;
            }
        }
    } else if b[0][0] < -b[1][1] {
        let trace = 1.0 - b[0][0] - b[1][1] + b[2][2];
        let mut s = 2.0 * trace.sqrt();
        if b[0][1] < b[1][0] {
            s = -s;
        }
        q[3] = 0.25 * s;
        s = 1.0 / s;
        q[0] = (b[0][1] - b[1][0]) * s;
        q[1] = (b[2][0] + b[0][2]) * s;
        q[2] = (b[1][2] + b[2][1]) * s;
        if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[2] == 0.0 {
            q[3] = 1.0;
        }
    } else {
        let trace = 1.0 + b[0][0] + b[1][1] + b[2][2];
        let mut s = 2.0 * trace.sqrt();
        q[0] = 0.25 * s;
        s = 1.0 / s;
        q[1] = (b[1][2] - b[2][1]) * s;
        q[2] = (b[2][0] - b[0][2]) * s;
        q[3] = (b[0][1] - b[1][0]) * s;
        if trace == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
            q[0] = 1.0;
        }
    }

    let q_len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    const THRESHOLD: f32 = 0.0002 * 3.0;
    if (q_len_sq - 1.0).abs() >= THRESHOLD {
        normalize_qt(&mut q);
    }
    q
}

fn validate_affine(m: &Mat4, frame: usize, bone: usize) -> Result<()> {
    ensure!(
        m.to_cols_array().iter().all(|v| v.is_finite()),
        "armature: non-finite transform at frame {frame} bone {bone}"
    );
    ensure!(
        m.x_axis.w.abs() <= 1e-6
            && m.y_axis.w.abs() <= 1e-6
            && m.z_axis.w.abs() <= 1e-6
            && (m.w_axis.w - 1.0).abs() <= 1e-6,
        "armature: non-affine transform at frame {frame} bone {bone}"
    );
    Ok(())
}

pub(super) fn validate_rigid(m: &Mat4, frame: usize, bone: usize) -> Result<()> {
    validate_affine(m, frame, bone)?;
    let c = [
        Vec3::new(m.x_axis.x, m.x_axis.y, m.x_axis.z),
        Vec3::new(m.y_axis.x, m.y_axis.y, m.y_axis.z),
        Vec3::new(m.z_axis.x, m.z_axis.y, m.z_axis.z),
    ];
    for (i, col) in c.iter().enumerate() {
        ensure!(
            (col.length_squared() - 1.0).abs() <= RIGID_TOL,
            "armature: preserve_volume requires rigid bone transforms (scale at frame {frame} bone {bone}, axis {i})"
        );
    }
    for i in 0..3 {
        for j in 0..i {
            ensure!(
                c[i].dot(c[j]).abs() <= RIGID_TOL,
                "armature: preserve_volume requires rigid bone transforms (shear at frame {frame} bone {bone})"
            );
        }
    }
    let det = c[0].dot(c[1].cross(c[2]));
    ensure!(
        det > 0.0 && (det - 1.0).abs() <= 2.0 * RIGID_TOL,
        "armature: preserve_volume requires rigid bone transforms (negative/improper rotation at frame {frame} bone {bone})"
    );
    Ok(())
}

fn rigid_to_dq(m: &Mat4) -> [f32; 8] {
    let q = mat4_to_quat(m);
    let t = [m.w_axis.x, m.w_axis.y, m.w_axis.z];
    let d0 = -0.5 * (t[0] * q[1] + t[1] * q[2] + t[2] * q[3]);
    let d1 = 0.5 * (t[0] * q[0] + t[1] * q[3] - t[2] * q[2]);
    let d2 = 0.5 * (-t[0] * q[3] + t[1] * q[0] + t[2] * q[1]);
    let d3 = 0.5 * (t[0] * q[2] - t[1] * q[1] + t[2] * q[0]);
    [q[0], q[1], q[2], q[3], d0, d1, d2, d3]
}

pub(crate) fn build(
    mesh: &Mesh,
    weights: &[Vec<(u32, f32)>],
    poses: &[Vec<Mat4>],
    preserve_volume: bool,
) -> Result<Pass> {
    ensure!(
        !poses.is_empty(),
        "armature: poses must contain at least one frame"
    );
    ensure!(
        weights.len() == mesh.positions.len(),
        "armature: weights length ({}) does not match mesh vertex count ({})",
        weights.len(),
        mesh.positions.len()
    );
    let num_bones = poses[0].len();
    ensure!(
        num_bones > 0,
        "armature: poses must contain at least one bone"
    );
    ensure!(
        poses.iter().all(|frame| frame.len() == num_bones),
        "armature: every pose frame must have the same bone count ({num_bones})"
    );
    for (vi, p) in mesh.positions.iter().enumerate() {
        ensure!(
            p.iter().all(|v| v.is_finite()),
            "armature: non-finite mesh position at vertex {vi}"
        );
    }
    for (vi, ws) in weights.iter().enumerate() {
        let mut seen: Vec<u32> = Vec::with_capacity(ws.len());
        for &(bone, w) in ws {
            ensure!(
                (bone as usize) < num_bones,
                "armature: vertex {vi} references bone {bone}, but only {num_bones} bones exist"
            );
            ensure!(
                w.is_finite() && w >= 0.0,
                "armature: invalid weight {w} at vertex {vi}"
            );
            ensure!(
                !seen.contains(&bone),
                "armature: duplicate bone {bone} at vertex {vi}"
            );
            seen.push(bone);
        }
    }

    let n_verts = mesh.positions.len();
    to_u32(n_verts, "vertex count")?;
    let _ = to_u32(poses.len(), "frame count")?;
    let n_bones_u32 = to_u32(num_bones, "bone count")?;

    let vert_off = HEADER_LEN;
    let mut data = vec![0u32; HEADER_LEN + n_verts];
    data[0] = n_bones_u32;
    data[1] = poses.len() as u32;
    data[2] = to_u32(vert_off, "vertex table offset")?;
    data[4] = if preserve_volume { 1 } else { 0 };

    for (i, ws) in weights.iter().enumerate() {
        let rec = data.len();
        ensure!(
            rec <= u32::MAX as usize,
            "armature: weight data overflows u32"
        );
        data[vert_off + i] = rec as u32;
        let count = ws.iter().filter(|(_, w)| *w != 0.0).count();
        data.push(to_u32(count, "weight count")?);
        for &(bone, w) in ws {
            if w != 0.0 {
                data.push(bone);
                data.push(w.to_bits());
            }
        }
    }

    let bones_off = data.len();
    data[3] = to_u32(bones_off, "bone table offset")?;
    let stride = if preserve_volume {
        DQ_STRIDE
    } else {
        LINEAR_STRIDE
    };
    let total_floats = poses
        .len()
        .checked_mul(num_bones)
        .and_then(|v| v.checked_mul(stride))
        .ok_or_else(|| anyhow::anyhow!("armature: transform table size overflow"))?;
    ensure!(
        bones_off
            .checked_add(total_floats)
            .is_some_and(|v| v <= u32::MAX as usize),
        "armature: transform data overflows u32"
    );

    data.reserve(total_floats);
    for (index, frame) in poses.iter().enumerate() {
        pack_frame(&mut data, frame, index, preserve_volume)?;
    }
    debug_assert_eq!(data.len(), bones_off + total_floats);

    Ok(Pass {
        shader: SHADER,
        data,
        count: n_verts,
        repeats: 1,
    })
}

// Optional per-pose bind spaces follow the bone table. Blend first in rig
// space: conjugation before quaternion extraction breaks exact half turns
// and makes a rigid channel appear sheared under nonuniform object scale.
pub(crate) fn bind_spaces(pass: &mut Pass, spaces: &[Mat4]) -> Result<()> {
    if spaces.is_empty() {
        return Ok(());
    }
    ensure!(
        spaces.len() == pass.data[1] as usize,
        "one bind space per pose required"
    );
    pass.data[5] = to_u32(pass.data.len(), "bind table offset")?;
    for (frame, &to_mesh) in spaces.iter().enumerate() {
        pack_space(&mut pass.data, to_mesh, frame)?;
    }
    Ok(())
}

fn pack_frame(
    data: &mut Vec<u32>,
    frame: &[Mat4],
    index: usize,
    preserve_volume: bool,
) -> Result<()> {
    for (bone, m) in frame.iter().enumerate() {
        if preserve_volume {
            validate_rigid(m, index, bone)?;
            data.extend(rigid_to_dq(m).map(f32::to_bits));
        } else {
            validate_affine(m, index, bone)?;
            let x = m.x_axis;
            let y = m.y_axis;
            let z = m.z_axis;
            let t = m.w_axis;
            let rows = [x.x, y.x, z.x, t.x, x.y, y.y, z.y, t.y, x.z, y.z, z.z, t.z];
            data.extend(rows.map(f32::to_bits));
        }
    }
    Ok(())
}

fn pack_space(data: &mut Vec<u32>, to_mesh: Mat4, frame: usize) -> Result<()> {
    for m in [to_mesh.inverse(), to_mesh] {
        validate_affine(&m, frame, 0)?;
        data.extend(m.to_cols_array().map(f32::to_bits));
    }
    Ok(())
}

/// Only the contiguous bone and bind-space suffix changes between submissions.
pub(super) struct Palette {
    pub offset: u64,
    pub words: Vec<u32>,
    bones: usize,
    preserve_volume: bool,
}

impl Palette {
    pub fn new(pass: &mut Pass, spaces: &[Mat4]) -> Result<Self> {
        // A mesh-local initial palette can still switch spaces on later poses.
        bind_spaces(
            pass,
            if spaces.is_empty() {
                &[Mat4::IDENTITY]
            } else {
                spaces
            },
        )?;
        let start = pass.data[3] as usize;
        Ok(Self {
            offset: 4 * start as u64,
            words: Vec::with_capacity(pass.data.len() - start),
            bones: pass.data[0] as usize,
            preserve_volume: pass.data[4] != 0,
        })
    }

    pub fn pack(&mut self, bones: &[Mat4], to_mesh: Mat4) -> Result<()> {
        ensure!(
            bones.len() == self.bones,
            "armature: expected {} bones",
            self.bones
        );
        self.words.clear();
        pack_frame(&mut self.words, bones, 0, self.preserve_volume)?;
        pack_space(&mut self.words, to_mesh, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    fn mesh(positions: &[[f32; 3]]) -> Mesh {
        Mesh {
            positions: positions.to_vec(),
            faces: Vec::new(),
            edges: Vec::new(),
        }
    }

    fn float(data: &[u32], k: usize) -> f32 {
        f32::from_bits(data[k])
    }

    /// CPU mirror of the WGSL evaluator (only the shader itself is GPU code).
    fn eval(pass: &Pass, p: [f32; 3], frame: u32, i: u32) -> [f32; 3] {
        let data = &pass.data;
        if frame >= data[1] {
            return p;
        }
        let num_bones = data[0];
        let vert_off = data[2] as usize;
        let bones_off = data[3] as usize;
        let mode = data[4];
        let rec = data[vert_off + i as usize] as usize;
        let n = data[rec] as usize;
        let pv = Vec3::from_array(p);
        if mode == 1 {
            let mut qsum = glam::Vec4::ZERO;
            let mut tsum = glam::Vec4::ZERO;
            let mut total = 0.0f32;
            for j in 0..n {
                let e = rec + 1 + j * 2;
                let bone = data[e];
                let w = float(data, e + 1);
                if w != 0.0 {
                    let o = bones_off + ((frame * num_bones + bone) as usize) * 8;
                    let qb = Vec4::new(
                        float(data, o),
                        float(data, o + 1),
                        float(data, o + 2),
                        float(data, o + 3),
                    );
                    let tb = Vec4::new(
                        float(data, o + 4),
                        float(data, o + 5),
                        float(data, o + 6),
                        float(data, o + 7),
                    );
                    let mut ww = w;
                    if qb.dot(qsum) < 0.0 {
                        ww = -w;
                    }
                    qsum += qb * ww;
                    tsum += tb * ww;
                    total += w;
                }
            }
            if total > 0.0001 {
                let s = 1.0 / total;
                let q = qsum * s;
                let t = tsum * s;
                let (w, x, y, z) = (q.x, q.y, q.z, q.w);
                let (t0, t1, t2, t3) = (t.x, t.y, t.z, t.w);
                let m00 = w * w + x * x - y * y - z * z;
                let m10 = 2.0 * (x * y - w * z);
                let m20 = 2.0 * (x * z + w * y);
                let m01 = 2.0 * (x * y + w * z);
                let m11 = w * w + y * y - x * x - z * z;
                let m21 = 2.0 * (y * z - w * x);
                let m02 = 2.0 * (x * z - w * y);
                let m12 = 2.0 * (y * z + w * x);
                let m22 = w * w + z * z - x * x - y * y;
                let tr = Vec3::new(
                    2.0 * (-t0 * x + w * t1 - t2 * z + y * t3),
                    2.0 * (-t0 * y + t1 * z - x * t3 + w * t2),
                    2.0 * (-t0 * z + x * t2 + w * t3 - t1 * y),
                );
                let qlen2 = q.dot(q);
                let len2 = if qlen2 > 0.0 { 1.0 / qlen2 } else { 0.0 };
                let r = Vec3::new(
                    m00 * pv.x + m10 * pv.y + m20 * pv.z,
                    m01 * pv.x + m11 * pv.y + m21 * pv.z,
                    m02 * pv.x + m12 * pv.y + m22 * pv.z,
                );
                return ((r + tr) * len2).to_array();
            }
            return p;
        }
        let mut delta = Vec3::ZERO;
        let mut total = 0.0f32;
        for j in 0..n {
            let e = rec + 1 + j * 2;
            let bone = data[e];
            let w = float(data, e + 1);
            if w != 0.0 {
                let o = bones_off + ((frame * num_bones + bone) as usize) * 12;
                let q = Vec3::new(
                    float(data, o) * pv.x
                        + float(data, o + 1) * pv.y
                        + float(data, o + 2) * pv.z
                        + float(data, o + 3),
                    float(data, o + 4) * pv.x
                        + float(data, o + 5) * pv.y
                        + float(data, o + 6) * pv.z
                        + float(data, o + 7),
                    float(data, o + 8) * pv.x
                        + float(data, o + 9) * pv.y
                        + float(data, o + 10) * pv.z
                        + float(data, o + 11),
                );
                delta += (q - pv) * w;
                total += w;
            }
        }
        if total > 0.0001 {
            return (pv + delta * (1.0 / total)).to_array();
        }
        p
    }

    fn assert_vec(actual: [f32; 3], expected: [f32; 3]) {
        for k in 0..3 {
            assert!(
                (actual[k] - expected[k]).abs() <= 1e-5,
                "actual {actual:?} expected {expected:?}"
            );
        }
    }

    #[test]
    fn linear_single_bone_translation() {
        let m = mesh(&[[1.0, 2.0, 3.0]]);
        let weights = vec![vec![(0, 1.0)]];
        let poses = vec![vec![Mat4::from_translation(Vec3::new(10.0, -4.0, 0.5))]];
        let pass = build(&m, &weights, &poses, false).unwrap();
        assert_eq!(pass.count, 1);
        assert_eq!(pass.repeats, 1);
        assert_vec(eval(&pass, m.positions[0], 0, 0), [11.0, -2.0, 3.5]);
    }

    #[test]
    fn linear_normalizes_weights_and_thresholds() {
        let m = mesh(&[[0.0, 0.0, 0.0]]);
        let weights = vec![vec![(0, 0.25), (1, 0.75)]];
        let poses = vec![vec![
            Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(20.0, 0.0, 0.0)),
        ]];
        let pass = build(&m, &weights, &poses, false).unwrap();
        assert_vec(eval(&pass, [0.0; 3], 0, 0), [17.5, 0.0, 0.0]);

        let small = vec![vec![(0, 0.00005)]];
        let p2 = build(
            &m,
            &small,
            &poses[..1].iter().map(|f| vec![f[0]]).collect::<Vec<_>>(),
            false,
        )
        .unwrap();
        assert_vec(eval(&p2, [1.0; 3], 0, 0), [1.0; 3]);

        let enough = vec![vec![(0, 0.0002)]];
        let p3 = build(
            &m,
            &enough,
            &poses[..1].iter().map(|f| vec![f[0]]).collect::<Vec<_>>(),
            false,
        )
        .unwrap();
        assert_vec(eval(&p3, [0.0; 3], 0, 0), [10.0, 0.0, 0.0]);
    }

    #[test]
    fn linear_supports_scale_and_shear() {
        let scale = Mat4::from_scale(Vec3::new(2.0, 3.0, 4.0));
        let shear = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.5, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        let m = mesh(&[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]);
        let weights = vec![vec![(0, 1.0)], vec![(1, 1.0)]];
        let pass = build(&m, &weights, &[vec![scale, shear]], false).unwrap();
        assert_vec(eval(&pass, m.positions[0], 0, 0), [2.0, 6.0, 12.0]);
        assert_vec(eval(&pass, m.positions[1], 0, 1), [2.0, 2.0, 3.0]);
    }

    #[test]
    fn dual_quat_single_bone_matches_rigid_matrix_and_frames() {
        let m = mesh(&[[1.0, 0.0, 0.0]]);
        let weights = vec![vec![(0, 1.0)]];
        let r = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let m0 = Mat4::from_translation(Vec3::new(2.0, 3.0, -1.0)) * r;
        let m1 = Mat4::from_translation(Vec3::new(-5.0, 0.0, 0.0)) * r;
        let pass = build(&m, &weights, &[vec![m0], vec![m1]], true).unwrap();
        assert_eq!(pass.count, 1);
        assert_eq!(pass.repeats, 1);
        let e0 = m0.transform_point3(Vec3::new(1.0, 0.0, 0.0)).to_array();
        let e1 = m1.transform_point3(Vec3::new(1.0, 0.0, 0.0)).to_array();
        assert_vec(eval(&pass, m.positions[0], 0, 0), e0);
        assert_vec(eval(&pass, m.positions[0], 1, 0), e1);
    }

    #[test]
    fn dual_quat_blender_antipodal_sign_flip() {
        let m = mesh(&[[1.0, 0.0, 0.0]]);
        let weights = vec![vec![(0, 0.5), (1, 0.5)]];
        let a = Mat4::from_rotation_z(170.0f32.to_radians());
        let b = Mat4::from_rotation_z(-170.0f32.to_radians());
        let pass = build(&m, &weights, &[vec![a, b]], true).unwrap();
        // Blender flips the second quaternion to the same hemisphere, giving 180 deg.
        assert_vec(eval(&pass, m.positions[0], 0, 0), [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn dual_quat_rejects_nonrigid_and_linear_rejects_nonaffine() {
        let m = mesh(&[[1.0, 2.0, 3.0]]);
        let weights = vec![vec![(0, 1.0)]];
        let scale = Mat4::from_scale(Vec3::new(2.0, 1.0, 1.0));
        assert!(build(&m, &weights, &[vec![scale]], true).is_err());
        let shear = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.5, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        assert!(build(&m, &weights, &[vec![shear]], true).is_err());
        let reflect = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        assert!(build(&m, &weights, &[vec![reflect]], true).is_err());
        let nonaffine = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 2.0),
        );
        assert!(build(&m, &weights, &[vec![nonaffine]], false).is_err());
        let nan = Mat4::from_translation(Vec3::new(f32::NAN, 0.0, 0.0));
        assert!(build(&m, &weights, &[vec![nan]], false).is_err());
    }

    #[test]
    fn rejects_invalid_inputs() {
        let m = mesh(&[[0.0; 3], [1.0; 3]]);
        let id = vec![vec![Mat4::IDENTITY]];
        assert!(build(&m, &[vec![]], &id, false).is_err());
        assert!(build(&m, &[vec![], vec![]], &[], false).is_err());
        assert!(build(&m, &[vec![], vec![]], &[vec![]], false).is_err());
        assert!(build(&m, &[vec![(1, 1.0)], vec![]], &id, false).is_err());
        assert!(build(&m, &[vec![(0, -1.0)], vec![]], &id, false).is_err());
        assert!(build(&m, &[vec![(0, f32::NAN)], vec![]], &id, false).is_err());
        assert!(build(&m, &[vec![(0, 1.0), (0, 1.0)], vec![]], &id, false).is_err());
        let bad_frames = vec![vec![Mat4::IDENTITY], vec![Mat4::IDENTITY, Mat4::IDENTITY]];
        assert!(build(&m, &[vec![], vec![]], &bad_frames, false).is_err());
    }

    #[test]
    fn empty_weights_leave_vertices_unchanged() {
        let m = mesh(&[[1.0, 2.0, 3.0]]);
        let weights = vec![vec![]];
        let poses = vec![vec![Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0))]];
        let linear = build(&m, &weights, &poses, false).unwrap();
        assert_vec(eval(&linear, m.positions[0], 0, 0), [1.0, 2.0, 3.0]);
        let dq = build(&m, &weights, &poses, true).unwrap();
        assert_vec(eval(&dq, m.positions[0], 0, 0), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn shader_exposes_evaluate_only() {
        assert!(SHADER.contains("fn evaluate(i: u32, frame: u32, base: u32) -> vec3<f32>"));
        assert!(!SHADER.contains("@group"));
        assert!(!SHADER.contains("@vertex"));
        assert!(!SHADER.contains("@fragment"));
        assert!(!SHADER.contains("@compute"));
    }
}
