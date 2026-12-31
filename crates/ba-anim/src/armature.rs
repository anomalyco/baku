//! Blender 5.3 pose-bone transforms and armature-space hierarchy evaluation.
//!
//! The local matrix of a pose channel is `T(location) * R * S`, where `R`
//! follows the channel's rotation mode (quaternion, Euler XYZ/XZY/YXZ/YZX/ZXY/
//! ZYX, or axis-angle). Hierarchy evaluation reproduces
//! `BKE_bone_parent_transform_calc_from_matrices()` and
//! `BKE_armature_mat_bone_to_pose()`: connected bones ignore their stored
//! translation, hinge bones discard parent rotation, and every scale
//! inheritance mode (full, fix shear, average, none, none-legacy, aligned) is
//! supported. Constraints are intentionally evaluated elsewhere.

use crate::rig::matrix::mul_m4_m4m4;
use anyhow::{Result, anyhow, bail, ensure};
use ba_data_abi::blend::Value;
use ba_data_abi::blend::pose::{Constraint, Pose, PoseChannel};
use ba_data_abi::blend::rig::{Armature, Bone};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};

/// `ArmatureModifierData.deformflag` bits used by native skinning.
pub const ARM_DEF_INVERT_VGROUP: i32 = 1 << 4;

/// Blender Armature modifier vertex-group mask.
///
/// `weights[i]` is the raw weight of vertex `i` in the selected vertex group
/// (`0.0` when absent). `invert` selects `1 - weight` for
/// `ARM_DEF_INVERT_VGROUP`. Blender scales the deformation delta by this
/// influence, so masked-out vertices keep their shape-key-evaluated position.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmatureMask {
    pub weights: Vec<f32>,
    pub invert: bool,
}

impl ArmatureMask {
    /// Effective per-vertex armature influence (Blender's `mask_weight`).
    pub fn influence(&self, vertex: usize) -> f32 {
        let raw = self.weights[vertex];
        if self.invert { 1.0 - raw } else { raw }
    }
}

/// Resolve `ArmatureModifierData.defgrp_name` against a saved mesh.
///
/// Missing or empty names are ignored by Blender (`BKE_defgroup_name_index`
/// returns -1) and yield `Ok(None)`. Non-finite weights are rejected instead
/// of silently falling back to unmasked deformation.
pub fn modifier_mask(
    mesh: &ba_data_abi::blend::mesh::Mesh,
    defgrp_name: &str,
    invert: bool,
) -> Result<Option<ArmatureMask>> {
    if defgrp_name.is_empty() {
        return Ok(None);
    }
    let Some(group) = mesh
        .vertex_groups
        .iter()
        .position(|name| name == defgrp_name)
    else {
        return Ok(None);
    };
    let target = u32::try_from(group).map_err(|_| anyhow!("vertex group index overflow"))?;
    let mut weights = Vec::with_capacity(mesh.positions.len());
    for vertex in 0..mesh.positions.len() {
        // BKE_defvert_find_index returns the first stored entry for the group.
        let raw = mesh
            .weights
            .get(vertex)
            .and_then(|entries| entries.iter().find(|&&(g, _)| g == target))
            .map_or(0.0f32, |&(_, w)| w);
        ensure!(
            raw.is_finite(),
            "vertex group mask weight at vertex {vertex} is not finite"
        );
        weights.push(raw);
    }
    Ok(Some(ArmatureMask { weights, invert }))
}

/// Read an Object's pose snapshot; delegates to `ba_data_abi::blend::pose::pose`.
pub fn pose(object: Value<'_>) -> Result<Option<Pose>> {
    ba_data_abi::blend::pose::pose(object).map_err(anyhow::Error::from)
}

/// Read constraints from an Object or pose channel; delegates to
/// `ba_data_abi::blend::pose::constraints`.
pub fn constraints(owner: Value<'_>) -> Result<Vec<Constraint>> {
    ba_data_abi::blend::pose::constraints(owner).map_err(anyhow::Error::from)
}

/// `BONE_CONNECTED`: head is locked to the parent's tail.
const BONE_CONNECTED: i32 = 1 << 4;
/// `BONE_HINGE`: ignore parent rotation and scale (except scale copied when
/// requested by the inheritance mode).
const BONE_HINGE: i32 = 1 << 9;
/// `BONE_NO_LOCAL_LOCATION`: bone location is in armature space.
const BONE_NO_LOCAL_LOCATION: i32 = 1 << 22;

const INHERIT_FULL: i32 = 0;
const INHERIT_FIX_SHEAR: i32 = 1;
const INHERIT_AVERAGE: i32 = 2;
const INHERIT_NONE: i32 = 3;
const INHERIT_NONE_LEGACY: i32 = 4;
const INHERIT_ALIGNED: i32 = 5;

/// Local pose-channel transform, matching Blender's `bPoseChannel` channels.
#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub location: Vec3,
    pub rotation_euler: Vec3,
    /// Rotation quaternion (identity by default; glam layout `xyzw`).
    pub rotation_quaternion: Quat,
    /// Axis for [`Self::rotation_mode`] `-1` (axis-angle).
    pub axis: Vec3,
    /// Angle in radians for [`Self::rotation_mode`] `-1`.
    pub angle: f32,
    /// Blender `eRotationModes`: `0` = quaternion, `-1` = axis-angle,
    /// `1..=6` = XYZ, XZY, YXZ, YZX, ZXY, ZYX Euler.
    pub rotation_mode: i32,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            location: Vec3::ZERO,
            rotation_euler: Vec3::ZERO,
            rotation_quaternion: Quat::IDENTITY,
            axis: Vec3::ZERO,
            angle: 0.0,
            rotation_mode: 0,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    /// Copy the channel fields of a serialized pose channel.
    ///
    /// `PoseChannel::rotation_quaternion` is stored as `[w, x, y, z]` like
    /// Blender DNA; `Transform::rotation_quaternion` uses glam's quaternion.
    pub fn from_channel(channel: &PoseChannel) -> Self {
        let [w, x, y, z] = channel.rotation_quaternion;
        Self {
            location: Vec3::from_array(channel.location),
            rotation_euler: Vec3::from_array(channel.rotation_euler),
            rotation_quaternion: Quat::from_xyzw(x, y, z, w),
            axis: Vec3::from_array(channel.axis),
            angle: channel.angle,
            rotation_mode: channel.rotation_mode,
            scale: Vec3::from_array(channel.scale),
        }
    }

    /// Local affine matrix `T(location) * R * S` (translation column last).
    ///
    /// Non-finite inputs and unknown rotation modes return an error. A zero
    /// quaternion uses Blender's `normalize_qt()` fallback (180 degrees about
    /// X); an axis with zero length leaves an axis-angle rotation unchanged.
    pub fn matrix(&self) -> Result<Mat4> {
        ensure!(
            self.location.is_finite() && self.scale.is_finite(),
            "non-finite location or scale"
        );
        let rotation = match self.rotation_mode {
            0 => {
                ensure!(
                    self.rotation_quaternion.is_finite(),
                    "non-finite rotation quaternion"
                );
                quat_to_mat3(self.rotation_quaternion)
            }
            -1 => {
                ensure!(
                    self.axis.is_finite() && self.angle.is_finite(),
                    "non-finite axis-angle rotation"
                );
                axis_angle_to_mat3(self.axis, self.angle)
            }
            mode @ 1..=6 => {
                ensure!(self.rotation_euler.is_finite(), "non-finite Euler rotation");
                euler_to_mat3(self.rotation_euler, mode)?
            }
            mode => bail!("unsupported rotation mode {mode}"),
        };
        let rotation_scale = rotation * Mat3::from_diagonal(self.scale);
        Ok(Mat4::from_cols(
            Vec4::new(
                rotation_scale.x_axis.x,
                rotation_scale.x_axis.y,
                rotation_scale.x_axis.z,
                0.0,
            ),
            Vec4::new(
                rotation_scale.y_axis.x,
                rotation_scale.y_axis.y,
                rotation_scale.y_axis.z,
                0.0,
            ),
            Vec4::new(
                rotation_scale.z_axis.x,
                rotation_scale.z_axis.y,
                rotation_scale.z_axis.z,
                0.0,
            ),
            Vec4::new(self.location.x, self.location.y, self.location.z, 1.0),
        ))
    }
}

/// Build a 3x3 rotation matrix from Blender DNA Euler order `mode` (`1..=6`).
///
/// This ports `eulO_to_mat3()` directly, including its double-precision
/// intermediates, so the axis permutation and parity signs match Blender.
fn euler_to_mat3(euler: Vec3, mode: i32) -> Result<Mat3> {
    let (axes, parity): ([usize; 3], bool) = match mode {
        1 => ([0, 1, 2], false), // XYZ
        2 => ([0, 2, 1], true),  // XZY
        3 => ([1, 0, 2], true),  // YXZ
        4 => ([1, 2, 0], false), // YZX
        5 => ([2, 0, 1], false), // ZXY
        6 => ([2, 1, 0], true),  // ZYX
        other => bail!("unsupported Euler rotation order {other}"),
    };
    let [i, j, k] = axes;
    let e = [euler.x as f64, euler.y as f64, euler.z as f64];
    let (ti, tj, th) = if parity {
        (-e[i], -e[j], -e[k])
    } else {
        (e[i], e[j], e[k])
    };
    let (si, ci) = ti.sin_cos();
    let (sj, cj) = tj.sin_cos();
    let (sh, ch) = th.sin_cos();
    let cc = ci * ch;
    let cs = ci * sh;
    let sc = si * ch;
    let ss = si * sh;

    // `m[column][row]`; `Mat3::from_cols_array_2d` consumes this layout.
    let mut m = [[0.0f64; 3]; 3];
    m[i][i] = cj * ch;
    m[j][i] = sj * sc - cs;
    m[k][i] = sj * cc + ss;
    m[i][j] = cj * sh;
    m[j][j] = sj * ss + cc;
    m[k][j] = sj * cs - sc;
    m[i][k] = -sj;
    m[j][k] = cj * si;
    m[k][k] = cj * ci;

    Ok(Mat3::from_cols_array_2d(&[
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]))
}

/// Normalize a quaternion like `normalize_qt_qt()` and convert it to a
/// rotation matrix like `quat_to_mat3_no_error()`.
fn quat_to_mat3(quat: Quat) -> Mat3 {
    let [x, y, z, w] = quat.to_array();
    let len = (w * w + x * x + y * y + z * z).sqrt();
    let q = if len != 0.0 {
        let scale = 1.0 / len;
        Quat::from_xyzw(x * scale, y * scale, z * scale, w * scale)
    } else {
        // Blender's fallback is (w=0, x=1, y=0, z=0): 180 degrees around X.
        Quat::from_xyzw(1.0, 0.0, 0.0, 0.0)
    };
    let q0 = std::f64::consts::SQRT_2 * q.w as f64;
    let q1 = std::f64::consts::SQRT_2 * q.x as f64;
    let q2 = std::f64::consts::SQRT_2 * q.y as f64;
    let q3 = std::f64::consts::SQRT_2 * q.z as f64;
    let qda = q0 * q1;
    let qdb = q0 * q2;
    let qdc = q0 * q3;
    let qaa = q1 * q1;
    let qab = q1 * q2;
    let qac = q1 * q3;
    let qbb = q2 * q2;
    let qbc = q2 * q3;
    let qcc = q3 * q3;
    let m = [
        [
            (1.0 - qbb - qcc) as f32,
            (qdc + qab) as f32,
            (-qdb + qac) as f32,
        ],
        [
            (-qdc + qab) as f32,
            (1.0 - qaa - qcc) as f32,
            (qda + qbc) as f32,
        ],
        [
            (qdb + qac) as f32,
            (-qda + qbc) as f32,
            (1.0 - qaa - qbb) as f32,
        ],
    ];
    Mat3::from_cols_array_2d(&m)
}

/// Convert an axis-angle rotation like `axis_angle_to_mat3()`.
fn axis_angle_to_mat3(axis: Vec3, angle: f32) -> Mat3 {
    let mut nor = axis;
    if normalize_vec3(&mut nor) == 0.0 {
        return Mat3::IDENTITY;
    }
    let (sin, cos) = angle.sin_cos();
    let ico = 1.0 - cos;
    let n00 = nor.x * nor.x * ico;
    let n01 = nor.x * nor.y * ico;
    let n11 = nor.y * nor.y * ico;
    let n02 = nor.x * nor.z * ico;
    let n12 = nor.y * nor.z * ico;
    let n22 = nor.z * nor.z * ico;
    let nsi = nor * sin;
    Mat3::from_cols_array_2d(&[
        [n00 + cos, n01 + nsi.z, n02 - nsi.y],
        [n01 - nsi.z, n11 + cos, n12 + nsi.x],
        [n02 + nsi.y, n12 - nsi.x, n22 + cos],
    ])
}

/// `normalize_v3()` with Blender's `1e-35` squared-length cutoff.
fn normalize_vec3(v: &mut Vec3) -> f32 {
    let d = v.length_squared();
    if d > 1.0e-35 {
        let len = d.sqrt();
        *v *= 1.0 / len;
        len
    } else {
        *v = Vec3::ZERO;
        0.0
    }
}

/// Normalize the first three components of a column, preserving `w` like
/// Blender's `normalize_m4_ex()`. Returns the original length.
fn normalize_axis(axis: &mut Vec4) -> f32 {
    let mut v = axis.truncate();
    let len = normalize_vec3(&mut v);
    let w = if len != 0.0 { axis.w / len } else { axis.w };
    *axis = Vec4::new(v.x, v.y, v.z, w);
    len
}

fn normalize_m4_ex(m: &mut Mat4) -> Vec3 {
    Vec3::new(
        normalize_axis(&mut m.x_axis),
        normalize_axis(&mut m.y_axis),
        normalize_axis(&mut m.z_axis),
    )
}

fn normalize_m4(m: &mut Mat4) {
    normalize_axis(&mut m.x_axis);
    normalize_axis(&mut m.y_axis);
    normalize_axis(&mut m.z_axis);
}

fn scale_axis_xyz(axis: &mut Vec4, factor: f32) {
    axis.x *= factor;
    axis.y *= factor;
    axis.z *= factor;
}

fn rescale_m4(m: &mut Mat4, scale: Vec3) {
    scale_axis_xyz(&mut m.x_axis, scale.x);
    scale_axis_xyz(&mut m.y_axis, scale.y);
    scale_axis_xyz(&mut m.z_axis, scale.z);
}

/// `mul_mat3_m4_fl()`: scale only the upper-left 3x3 block.
fn multiply_mat3_fl(m: &mut Mat4, factor: f32) {
    let scale = |axis: &mut Vec4| {
        let v = axis.truncate() * factor;
        *axis = Vec4::new(v.x, v.y, v.z, axis.w);
    };
    scale(&mut m.x_axis);
    scale(&mut m.y_axis);
    scale(&mut m.z_axis);
}

fn mat3_of(m: &Mat4) -> Mat3 {
    Mat3::from_cols(
        m.x_axis.truncate(),
        m.y_axis.truncate(),
        m.z_axis.truncate(),
    )
}

fn mat4_to_size(m: &Mat4) -> Vec3 {
    Vec3::new(
        m.x_axis.truncate().length(),
        m.y_axis.truncate().length(),
        m.z_axis.truncate().length(),
    )
}

fn mat4_volume_scale(m: &Mat4) -> f32 {
    mat3_of(m).determinant()
}

fn mat4_to_size_fix_shear(m: &Mat4) -> Vec3 {
    let mut size = mat4_to_size(m);
    let volume = size.x * size.y * size.z;
    if volume != 0.0 {
        let factor = (mat4_volume_scale(m).abs() / volume).cbrt();
        size *= factor;
    }
    size
}

/// Port of `orthogonalize_stable(v1, v2, v3, normalize)`.
fn orthogonalize_stable(v1: &mut Vec3, v2: &mut Vec3, v3: &mut Vec3, normalize: bool) {
    let len_sq_v1 = v1.length_squared();
    if len_sq_v1 > 0.0 {
        *v2 += *v1 * (-v2.dot(*v1) / len_sq_v1);
        *v3 += *v1 * (-v3.dot(*v1) / len_sq_v1);
        if normalize {
            *v1 *= 1.0 / len_sq_v1.sqrt();
        }
    }

    let mut norm_v2 = *v2;
    let mut norm_v3 = *v3;
    let length_v2 = normalize_vec3(&mut norm_v2);
    let length_v3 = normalize_vec3(&mut norm_v3);
    let cos_angle = norm_v2.dot(norm_v3);
    let abs_cos_angle = cos_angle.abs();

    if abs_cos_angle > 1.0e-4 && abs_cos_angle < 1.0 - f32::EPSILON {
        let angle = cos_angle.acos();
        let target_angle = angle + (std::f32::consts::FRAC_PI_2 - angle) / 2.0;

        norm_v2 += norm_v3 * (-cos_angle);
        let len = norm_v2.length();
        if len > 0.0 {
            norm_v2 *= target_angle.sin() / len;
            norm_v2 += norm_v3 * target_angle.cos();
            let tmp = norm_v2.cross(norm_v3);
            norm_v3 = tmp.cross(norm_v2);
            normalize_vec3(&mut norm_v3);
        }

        if !normalize {
            let scale_fac = angle.sin().sqrt();
            *v2 = norm_v2 * (length_v2 * scale_fac);
            *v3 = norm_v3 * (length_v3 * scale_fac);
        }
    }

    if normalize {
        *v2 = norm_v2;
        *v3 = norm_v3;
    }
}

/// `orthogonalize_m4_stable(R, 1, normalize)`: columns `y`, `x`, `z` form
/// `(primary, secondary, tertiary)`.
fn orthogonalize_axis_y(m: &mut Mat4, normalize: bool) {
    let mut v1 = m.y_axis.truncate();
    let mut v2 = m.x_axis.truncate();
    let mut v3 = m.z_axis.truncate();
    orthogonalize_stable(&mut v1, &mut v2, &mut v3, normalize);
    m.y_axis = Vec4::new(v1.x, v1.y, v1.z, m.y_axis.w);
    m.x_axis = Vec4::new(v2.x, v2.y, v2.z, m.x_axis.w);
    m.z_axis = Vec4::new(v3.x, v3.y, v3.z, m.z_axis.w);
}

fn bone_rest(bone: &Bone) -> Mat4 {
    Mat4::from_cols_array_2d(&bone.rest)
}

/// `BKE_bone_offset_matrix_get()`: parent tail offset + child head + child
/// bone orientation.
fn bone_offset(bone: &Bone, parent: &Bone) -> Mat4 {
    let orientation = Mat3::from_cols_array_2d(&bone.bone_mat);
    let mut head = Vec3::from_array(bone.head);
    head.y += parent.length;
    Mat4::from_cols(
        Vec4::new(
            orientation.x_axis.x,
            orientation.x_axis.y,
            orientation.x_axis.z,
            0.0,
        ),
        Vec4::new(
            orientation.y_axis.x,
            orientation.y_axis.y,
            orientation.y_axis.z,
            0.0,
        ),
        Vec4::new(
            orientation.z_axis.x,
            orientation.z_axis.y,
            orientation.z_axis.z,
            0.0,
        ),
        Vec4::new(head.x, head.y, head.z, 1.0),
    )
}

/// Compute `(rotscale_mat, loc_mat, post_scale)` like
/// `BKE_bone_parent_transform_calc_from_matrices()`.
fn parent_transform(
    bone: &Bone,
    parent_arm_mat: Mat4,
    offs_bone: Mat4,
    parent_pose_mat: Mat4,
) -> Result<(Mat4, Mat4, Vec3)> {
    let mode = bone.inherit_scale_mode;
    ensure!(
        (INHERIT_FULL..=INHERIT_ALIGNED).contains(&mode),
        "bone {} has unsupported scale inheritance mode {mode}",
        bone.name
    );
    let use_rotation = bone.flag & BONE_HINGE == 0;
    let full_transform = use_rotation && mode == INHERIT_FULL;
    let mut post_scale = Vec3::ONE;
    let rotscale_mat = if full_transform {
        mul_m4_m4m4(parent_pose_mat, offs_bone)
    } else {
        let mut tmat = if use_rotation {
            let mut tmat = parent_pose_mat;
            match mode {
                INHERIT_FULL | INHERIT_FIX_SHEAR => {}
                INHERIT_NONE | INHERIT_AVERAGE => {
                    orthogonalize_axis_y(&mut tmat, true);
                }
                INHERIT_ALIGNED => {
                    orthogonalize_axis_y(&mut tmat, false);
                    post_scale = normalize_m4_ex(&mut tmat);
                }
                INHERIT_NONE_LEGACY => normalize_m4(&mut tmat),
                _ => unreachable!(),
            }
            tmat
        } else {
            let mut tmat = parent_arm_mat;
            match mode {
                INHERIT_FULL => {
                    let tscale = mat4_to_size(&parent_pose_mat);
                    rescale_m4(&mut tmat, tscale);
                }
                INHERIT_FIX_SHEAR => {
                    let tscale = mat4_to_size_fix_shear(&parent_pose_mat);
                    rescale_m4(&mut tmat, tscale);
                }
                INHERIT_ALIGNED => {
                    post_scale = mat4_to_size_fix_shear(&parent_pose_mat);
                }
                INHERIT_NONE | INHERIT_AVERAGE | INHERIT_NONE_LEGACY => {}
                _ => unreachable!(),
            }
            tmat
        };

        if mode == INHERIT_AVERAGE {
            let factor = mat4_volume_scale(&parent_pose_mat).abs().cbrt();
            multiply_mat3_fl(&mut tmat, factor);
        }

        let mut rotscale = mul_m4_m4m4(tmat, offs_bone);
        if mode == INHERIT_FIX_SHEAR {
            orthogonalize_axis_y(&mut rotscale, false);
        }
        rotscale
    };

    let loc_mat = if bone.flag & BONE_NO_LOCAL_LOCATION != 0 {
        let translation = parent_pose_mat.transform_point3(offs_bone.w_axis.truncate());
        let rotation = mat3_of(&parent_pose_mat);
        Mat4::from_cols(
            Vec4::new(rotation.x_axis.x, rotation.x_axis.y, rotation.x_axis.z, 0.0),
            Vec4::new(rotation.y_axis.x, rotation.y_axis.y, rotation.y_axis.z, 0.0),
            Vec4::new(rotation.z_axis.x, rotation.z_axis.y, rotation.z_axis.z, 0.0),
            Vec4::new(translation.x, translation.y, translation.z, 1.0),
        )
    } else if !full_transform {
        mul_m4_m4m4(parent_pose_mat, offs_bone)
    } else {
        rotscale_mat
    };

    Ok((rotscale_mat, loc_mat, post_scale))
}

/// `BKE_bone_parent_transform_apply()`.
fn apply_parent_transform(
    inmat: Mat4,
    rotscale_mat: Mat4,
    loc_mat: Mat4,
    post_scale: Vec3,
) -> Mat4 {
    let translation = inmat.w_axis.truncate();
    let mut out = rotscale_mat * inmat;
    let loc = loc_mat.transform_point3(translation);
    out.w_axis = Vec4::new(loc.x, loc.y, loc.z, out.w_axis.w);
    rescale_m4(&mut out, post_scale);
    out
}

/// Transform of a root bone (`BKE_bone_parent_transform_calc_from_matrices`
/// with no parent).
fn root_transform(bone: &Bone, rest: Mat4) -> (Mat4, Mat4, Vec3) {
    let loc_mat = if bone.flag & BONE_NO_LOCAL_LOCATION != 0 {
        Mat4::from_cols(
            Vec4::X,
            Vec4::Y,
            Vec4::Z,
            Vec4::new(rest.w_axis.x, rest.w_axis.y, rest.w_axis.z, 1.0),
        )
    } else {
        rest
    };
    (rest, loc_mat, Vec3::ONE)
}

/// Solve one bone's pose matrix in armature space.
///
/// `local` supplies the pose-channel transform. For a bone with a parent,
/// `parent_pose` must be the already-evaluated armature-space matrix of the
/// parent bone; it is ignored for root bones. Connected bones ignore
/// `local.location`, matching Blender's pose-channel matrix construction.
/// Constraints are not applied here.
pub fn solve_bone(
    armature: &Armature,
    index: usize,
    local: Transform,
    parent_pose: Option<Mat4>,
) -> Result<Mat4> {
    let bone = armature.bones.get(index).ok_or_else(|| {
        anyhow!(
            "bone index {index} out of range ({} bones)",
            armature.bones.len()
        )
    })?;

    let mut chan_mat = local.matrix()?;
    if bone.flag & BONE_CONNECTED != 0 {
        chan_mat.w_axis = Vec4::W;
    }

    let (rotscale_mat, loc_mat, post_scale) = channel_basis(armature, index, parent_pose)?;
    let pose_mat = apply_parent_transform(chan_mat, rotscale_mat, loc_mat, post_scale);
    ensure!(
        pose_mat.is_finite(),
        "bone {} pose matrix is not finite",
        bone.name
    );
    Ok(pose_mat)
}

fn channel_basis(
    armature: &Armature,
    index: usize,
    parent_pose: Option<Mat4>,
) -> Result<(Mat4, Mat4, Vec3)> {
    let bone = &armature.bones[index];
    let parts = if let Some(parent_index) = bone.parent {
        let parent = armature
            .bones
            .get(parent_index)
            .ok_or_else(|| anyhow!("bone {} has invalid parent index {parent_index}", bone.name))?;
        let parent_pose = parent_pose
            .ok_or_else(|| anyhow!("bone {} requires a parent pose matrix", bone.name))?;
        ensure!(
            parent_pose.is_finite(),
            "bone {} parent pose matrix is not finite",
            bone.name
        );
        let offs_bone = bone_offset(bone, parent);
        let parent_arm_mat = bone_rest(parent);
        parent_transform(bone, parent_arm_mat, offs_bone, parent_pose)?
    } else {
        let rest = bone_rest(bone);
        root_transform(bone, rest)
    };

    Ok(parts)
}

/// Local location and orientation have distinct parent spaces. Aligned
/// inheritance also applies a diagonal scale on the right of the rotation.
pub(crate) fn convert_local(
    armature: &Armature,
    index: usize,
    pose: &[Mat4],
    m: Mat4,
    to_local: bool,
) -> Result<Mat4> {
    let (rot, loc, scale) = channel_basis(
        armature,
        index,
        armature.bones[index].parent.map(|p| pose[p]),
    )?;
    if to_local {
        ensure!(
            rot.determinant().abs() > 1e-20
                && loc.determinant().abs() > 1e-20
                && scale.abs().min_element() > 1e-20,
            "singular local bone space"
        );
        Ok(apply_parent_transform(
            m,
            rot.inverse(),
            loc.inverse(),
            scale.recip(),
        ))
    } else {
        Ok(apply_parent_transform(m, rot, loc, scale))
    }
}

/// Evaluate the pose hierarchy without constraints.
///
/// `local` must contain one transform per entry of `armature.bones`. Bones are
/// evaluated in hierarchy order (arbitrary ordering is accepted; cycles and
/// invalid parent links are rejected). The result is returned in world space,
/// i.e. each armature-space pose matrix premultiplied by `world` (the
/// armature object's object-to-world matrix). Pass `Mat4::IDENTITY` to get
/// armature-space matrices as in [`PosePlan`](crate::pose::PosePlan).
pub fn solve(armature: &Armature, local: &[Transform], world: Mat4) -> Result<Vec<Mat4>> {
    let count = armature.bones.len();
    ensure!(
        local.len() == count,
        "pose channel count {} does not match bone count {count}",
        local.len()
    );
    ensure!(world.is_finite(), "non-finite world matrix");

    let mut state = vec![0u8; count]; // 0 = new, 1 = visiting, 2 = solved
    let mut pose = vec![Mat4::IDENTITY; count];
    for start in 0..count {
        if state[start] == 2 {
            continue;
        }
        let mut stack = vec![start];
        while let Some(&i) = stack.last() {
            if state[i] == 2 {
                stack.pop();
                continue;
            }
            if state[i] == 0 {
                state[i] = 1;
                if let Some(parent) = armature.bones[i].parent {
                    ensure!(
                        parent < count,
                        "bone {} has invalid parent index {parent}",
                        armature.bones[i].name
                    );
                    match state[parent] {
                        0 => {
                            stack.push(parent);
                            continue;
                        }
                        1 => {
                            bail!("cyclic bone hierarchy involving {}", armature.bones[i].name);
                        }
                        2 => {}
                        _ => unreachable!(),
                    }
                }
            }
            let parent_pose = armature.bones[i].parent.map(|parent| pose[parent]);
            pose[i] = solve_bone(armature, i, local[i], parent_pose)?;
            state[i] = 2;
            stack.pop();
        }
    }

    for (i, matrix) in pose.iter_mut().enumerate() {
        *matrix = world * *matrix;
        ensure!(
            matrix.is_finite(),
            "bone {} world pose matrix is not finite",
            armature.bones[i].name
        );
    }
    Ok(pose)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::EulerRot;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_3};

    fn assert_mat(a: Mat4, b: Mat4, eps: f32) {
        for (x, y) in a.to_cols_array().iter().zip(b.to_cols_array()) {
            assert!(
                (x - y).abs() <= eps,
                "matrix mismatch: {a:?} != {b:?} (delta {})",
                (x - y).abs()
            );
        }
    }

    fn assert_vec(a: Vec3, b: Vec3, eps: f32) {
        assert!((a - b).length() <= eps, "vector mismatch: {a:?} != {b:?}");
    }

    #[allow(clippy::too_many_arguments)] // Fixture mirrors the independent rest inputs.
    fn make_bone(
        name: &str,
        parent: Option<usize>,
        parent_length: f32,
        bone_mat: Mat3,
        rest: Mat4,
        length: f32,
        flag: i32,
        inherit: i32,
    ) -> Bone {
        let head = rest.w_axis.truncate();
        let tail = head + rest.y_axis.truncate() * length;
        let mut local_head = head;
        if flag & BONE_CONNECTED != 0 {
            local_head = Vec3::ZERO;
        } else if parent.is_some() {
            local_head.y -= parent_length;
        }
        Bone {
            old: 0,
            name: name.to_owned(),
            parent,
            parent_old: 0,
            children: Vec::new(),
            head: local_head.to_array(),
            tail: tail.to_array(),
            roll: 0.0,
            arm_head: head.to_array(),
            arm_tail: tail.to_array(),
            arm_roll: 0.0,
            rest: rest.to_cols_array_2d(),
            bone_mat: bone_mat.to_cols_array_2d(),
            length,
            flag,
            segments: 1,
            inherit_scale_mode: inherit,
        }
    }

    fn armature(bones: Vec<Bone>) -> Armature {
        let roots = bones
            .iter()
            .enumerate()
            .filter(|(_, b)| b.parent.is_none())
            .map(|(i, _)| i)
            .collect();
        Armature {
            old: 0,
            name: "Armature".to_owned(),
            flag: 0,
            bones,
            roots,
        }
    }

    fn chain() -> Armature {
        let root = make_bone(
            "root",
            None,
            0.0,
            Mat3::IDENTITY,
            Mat4::IDENTITY,
            1.0,
            0,
            INHERIT_FULL,
        );
        let child = make_bone(
            "child",
            Some(0),
            1.0,
            Mat3::IDENTITY,
            Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            1.0,
            BONE_CONNECTED,
            INHERIT_FULL,
        );
        let tip = make_bone(
            "tip",
            Some(1),
            1.0,
            Mat3::IDENTITY,
            Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
            1.0,
            BONE_CONNECTED,
            INHERIT_FULL,
        );
        armature(vec![root, child, tip])
    }

    #[test]
    fn default_transform_is_identity() {
        let t = Transform::default();
        assert_eq!(t.scale, Vec3::ONE);
        assert_eq!(t.rotation_quaternion, Quat::IDENTITY);
        assert_eq!(t.rotation_mode, 0);
        assert_mat(t.matrix().unwrap(), Mat4::IDENTITY, 1.0e-7);
    }

    #[test]
    fn local_matrix_composes_location_rotation_scale() {
        let t = Transform {
            location: Vec3::new(1.0, 2.0, 3.0),
            rotation_mode: 0,
            rotation_quaternion: Quat::from_rotation_z(FRAC_PI_2),
            scale: Vec3::new(2.0, 3.0, 4.0),
            ..Transform::default()
        };
        let m = t.matrix().unwrap();
        assert_vec(m.w_axis.truncate(), Vec3::new(1.0, 2.0, 3.0), 1.0e-6);
        // Local +X scaled by 2 rotates onto +Y; local +Y scaled by 3 onto -X.
        assert_vec(m.x_axis.truncate(), Vec3::new(0.0, 2.0, 0.0), 1.0e-5);
        assert_vec(m.y_axis.truncate(), Vec3::new(-3.0, 0.0, 0.0), 1.0e-5);
        assert_vec(m.z_axis.truncate(), Vec3::new(0.0, 0.0, 4.0), 1.0e-5);
    }

    #[test]
    fn euler_orders_match_blender_composition() {
        let angles = Vec3::new(0.3, -0.4, 0.55);
        let (x, y, z) = (angles.x, angles.y, angles.z);
        let rx = Mat3::from_rotation_x(x);
        let ry = Mat3::from_rotation_y(y);
        let rz = Mat3::from_rotation_z(z);
        let expected = [
            rz * ry * rx, // XYZ
            ry * rz * rx, // XZY
            rz * rx * ry, // YXZ
            rx * rz * ry, // YZX
            ry * rx * rz, // ZXY
            rx * ry * rz, // ZYX
        ];
        for (offset, want) in expected.into_iter().enumerate() {
            let mode = offset as i32 + 1;
            let t = Transform {
                rotation_mode: mode,
                rotation_euler: angles,
                ..Transform::default()
            };
            let got = Mat3::from_mat4(t.matrix().unwrap());
            assert_mat(Mat4::from_mat3(got), Mat4::from_mat3(want), 1.0e-5);
        }
        // glam's extrinsic variant agrees with Blender's XYZ order.
        let extrinsic = Mat3::from_euler(EulerRot::XYZEx, x, y, z);
        assert_mat(
            Mat4::from_mat3(extrinsic),
            Mat4::from_mat3(expected[0]),
            1.0e-5,
        );
    }

    #[test]
    fn quaternion_axis_angle_and_channel_conversion() {
        let q = Quat::from_rotation_z(FRAC_PI_3);
        let quat_t = Transform {
            rotation_mode: 0,
            rotation_quaternion: q,
            ..Transform::default()
        };
        let angle_t = Transform {
            rotation_mode: -1,
            axis: Vec3::Z,
            angle: FRAC_PI_3,
            ..Transform::default()
        };
        let base = Mat4::from_rotation_z(FRAC_PI_3);
        assert_mat(quat_t.matrix().unwrap(), base, 1.0e-6);
        assert_mat(angle_t.matrix().unwrap(), base, 1.0e-6);

        // Zero axis is identity; zero quaternion follows Blender's 180-degree X fallback.
        let zero_axis = Transform {
            rotation_mode: -1,
            axis: Vec3::ZERO,
            angle: 1.0,
            ..Transform::default()
        };
        assert_mat(zero_axis.matrix().unwrap(), Mat4::IDENTITY, 1.0e-7);
        let zero_quat = Transform {
            rotation_quaternion: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
            ..Transform::default()
        };
        assert_mat(
            zero_quat.matrix().unwrap(),
            Mat4::from_rotation_x(std::f32::consts::PI),
            1.0e-6,
        );

        let channel = PoseChannel {
            name: "bone".to_owned(),
            location: [1.0, 2.0, 3.0],
            rotation_euler: [0.1, 0.2, 0.3],
            rotation_quaternion: [q.w, q.x, q.y, q.z],
            axis: [0.0, 0.0, 1.0],
            angle: 0.5,
            rotation_mode: 0,
            scale: [2.0, 2.0, 2.0],
            constraints: Vec::new(),
        };
        let from = Transform::from_channel(&channel);
        assert_eq!(from.location, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(from.rotation_quaternion, q);
        assert_eq!(from.rotation_mode, 0);
        assert_eq!(from.scale, Vec3::splat(2.0));
    }

    #[test]
    fn rejects_invalid_inputs() {
        let bad_mode = Transform {
            rotation_mode: 7,
            ..Transform::default()
        };
        assert!(bad_mode.matrix().is_err());
        let nan = Transform {
            location: Vec3::new(f32::NAN, 0.0, 0.0),
            ..Transform::default()
        };
        assert!(nan.matrix().is_err());
        let arm = chain();
        assert!(solve_bone(&arm, 99, Transform::default(), None).is_err());
        assert!(solve_bone(&arm, 1, Transform::default(), None).is_err());
        assert!(solve(&arm, &[], Mat4::IDENTITY).is_err());
        assert!(
            solve(
                &arm,
                &[Transform::default(); 3],
                Mat4::from_scale(Vec3::splat(f32::NAN))
            )
            .is_err()
        );
    }

    #[test]
    fn connected_hierarchy_rotates_about_parent_tail() {
        let arm = chain();
        let local = [
            Transform {
                rotation_quaternion: Quat::from_rotation_z(FRAC_PI_2),
                ..Transform::default()
            },
            // Connected: this translation must be ignored.
            Transform {
                location: Vec3::new(5.0, 5.0, 5.0),
                ..Transform::default()
            },
            Transform::default(),
        ];
        let pose = solve(&arm, &local, Mat4::IDENTITY).unwrap();
        assert_vec(pose[0].w_axis.truncate(), Vec3::ZERO, 1.0e-6);
        assert_vec(pose[1].w_axis.truncate(), Vec3::new(-1.0, 0.0, 0.0), 1.0e-6);
        assert_vec(pose[2].w_axis.truncate(), Vec3::new(-2.0, 0.0, 0.0), 1.0e-6);
        assert_vec(pose[2].y_axis.truncate(), Vec3::new(-1.0, 0.0, 0.0), 1.0e-6);
    }

    #[test]
    fn disconnected_child_applies_local_translation() {
        let mut arm = chain();
        arm.bones[1].flag = 0;
        let local = [
            Transform {
                rotation_quaternion: Quat::from_rotation_z(FRAC_PI_2),
                ..Transform::default()
            },
            Transform {
                location: Vec3::new(1.0, 0.0, 0.0),
                ..Transform::default()
            },
            Transform::default(),
        ];
        let pose = solve(&arm, &local, Mat4::IDENTITY).unwrap();
        // Parent tail (0,1,0) plus local (1,0,0), rotated 90 degrees about Z.
        assert_vec(pose[1].w_axis.truncate(), Vec3::new(-1.0, 1.0, 0.0), 1.0e-5);
    }

    #[test]
    fn scale_inheritance_modes() {
        let parent_local = Transform {
            scale: Vec3::new(2.0, 4.0, 1.0),
            ..Transform::default()
        };
        for mode in [
            INHERIT_FULL,
            INHERIT_FIX_SHEAR,
            INHERIT_AVERAGE,
            INHERIT_NONE,
            INHERIT_NONE_LEGACY,
            INHERIT_ALIGNED,
        ] {
            let root = make_bone(
                "root",
                None,
                0.0,
                Mat3::IDENTITY,
                Mat4::IDENTITY,
                1.0,
                0,
                INHERIT_FULL,
            );
            let child = make_bone(
                "child",
                Some(0),
                1.0,
                Mat3::IDENTITY,
                Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
                1.0,
                0,
                mode,
            );
            let arm = armature(vec![root, child]);
            let pose = solve(&arm, &[parent_local, Transform::default()], Mat4::IDENTITY).unwrap();
            let child_scale = Vec3::new(
                pose[1].x_axis.truncate().length(),
                pose[1].y_axis.truncate().length(),
                pose[1].z_axis.truncate().length(),
            );
            match mode {
                INHERIT_FULL | INHERIT_FIX_SHEAR | INHERIT_ALIGNED => {
                    assert_vec(child_scale, Vec3::new(2.0, 4.0, 1.0), 1.0e-5);
                    assert_vec(pose[1].w_axis.truncate(), Vec3::new(0.0, 4.0, 0.0), 1.0e-5);
                }
                INHERIT_AVERAGE => {
                    assert_vec(child_scale, Vec3::splat(2.0), 1.0e-5);
                    assert_vec(pose[1].w_axis.truncate(), Vec3::new(0.0, 4.0, 0.0), 1.0e-5);
                }
                INHERIT_NONE | INHERIT_NONE_LEGACY => {
                    assert_vec(child_scale, Vec3::ONE, 1.0e-5);
                    assert_vec(pose[1].w_axis.truncate(), Vec3::new(0.0, 4.0, 0.0), 1.0e-4);
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn hinge_ignores_parent_rotation_but_follows_position() {
        let mut arm = chain();
        arm.bones[1].flag = BONE_HINGE | BONE_CONNECTED;
        let local = [
            Transform {
                rotation_quaternion: Quat::from_rotation_z(FRAC_PI_2),
                ..Transform::default()
            },
            Transform::default(),
            Transform::default(),
        ];
        let pose = solve(&arm, &local, Mat4::IDENTITY).unwrap();
        assert_vec(pose[1].w_axis.truncate(), Vec3::new(-1.0, 0.0, 0.0), 1.0e-5);
        assert_mat(
            pose[1],
            Mat4::from_translation(Vec3::new(-1.0, 0.0, 0.0)),
            1.0e-5,
        );
    }

    #[test]
    fn world_matrix_premultiplies_result() {
        let arm = chain();
        let world = Mat4::from_translation(Vec3::new(10.0, 20.0, 30.0));
        let local = [
            Transform::default(),
            Transform::default(),
            Transform::default(),
        ];
        let pose = solve(&arm, &local, world).unwrap();
        assert_vec(
            pose[0].w_axis.truncate(),
            Vec3::new(10.0, 20.0, 30.0),
            1.0e-6,
        );
        assert_vec(
            pose[2].w_axis.truncate(),
            Vec3::new(10.0, 22.0, 30.0),
            1.0e-6,
        );
    }

    #[test]
    fn solve_accepts_out_of_order_bones_and_rejects_cycles() {
        let child = make_bone(
            "child",
            Some(1),
            1.0,
            Mat3::IDENTITY,
            Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            1.0,
            0,
            INHERIT_FULL,
        );
        let root = make_bone(
            "root",
            None,
            0.0,
            Mat3::IDENTITY,
            Mat4::IDENTITY,
            1.0,
            0,
            INHERIT_FULL,
        );
        let arm = armature(vec![child, root]);
        let pose = solve(
            &arm,
            &[Transform::default(), Transform::default()],
            Mat4::IDENTITY,
        )
        .unwrap();
        assert_vec(pose[0].w_axis.truncate(), Vec3::new(0.0, 1.0, 0.0), 1.0e-6);

        let mut cyclic = armature(vec![
            make_bone(
                "a",
                Some(1),
                0.0,
                Mat3::IDENTITY,
                Mat4::IDENTITY,
                1.0,
                0,
                INHERIT_FULL,
            ),
            make_bone(
                "b",
                Some(0),
                0.0,
                Mat3::IDENTITY,
                Mat4::IDENTITY,
                1.0,
                0,
                INHERIT_FULL,
            ),
        ]);
        cyclic.roots.clear();
        assert!(
            solve(
                &cyclic,
                &[Transform::default(), Transform::default()],
                Mat4::IDENTITY
            )
            .is_err()
        );
    }
    #[test]
    fn pose_child_of_returns_world_only_once() {
        use crate::pose::{ObjectSpace, PosePlan};
        use ba_data_abi::blend::pose::{CHILD_OF, Constraint, Pose};
        let world = Mat4::from_translation(Vec3::X * 10.);
        let targets = std::collections::HashMap::from([(
            2,
            ObjectSpace {
                world,
                local: world,
            },
        )]);
        for data_flags in [511, 1023] {
            let channel = PoseChannel {
                name: "root".into(),
                constraints: vec![Constraint {
                    kind: CHILD_OF,
                    owner_space: 2,
                    target: 2,
                    data_flags,
                    influence: 0.5,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let plan = PosePlan::new(
                chain(),
                1,
                &Pose {
                    channels: vec![channel],
                },
            )
            .unwrap();
            let matrices = plan
                .evaluate(plan.channels(), world, &targets, &Default::default())
                .unwrap();
            assert_mat(matrices[0], Mat4::IDENTITY, 1e-6);
        }
    }

    #[test]
    fn limit_location_uses_parent_scale_even_without_rotation_scale_inheritance() {
        use crate::pose::PosePlan;
        use ba_data_abi::blend::pose::{Constraint, LIMIT_LOCATION, Pose};
        let mut arm = chain();
        arm.bones[1].flag = 0;
        arm.bones[1].inherit_scale_mode = INHERIT_NONE;
        let root = PoseChannel {
            name: "root".into(),
            scale: [2., 1., 1.],
            ..Default::default()
        };
        let channel = PoseChannel {
            name: "child".into(),
            location: [1., 0., 0.],
            constraints: vec![Constraint {
                kind: LIMIT_LOCATION,
                owner_space: 1,
                data_flags: 2,
                max: [0.5, 0., 0.],
                ..Default::default()
            }],
            ..Default::default()
        };
        let plan = PosePlan::new(
            arm,
            1,
            &Pose {
                channels: vec![root, channel],
            },
        )
        .unwrap();
        let matrices = plan
            .evaluate(
                plan.channels(),
                Mat4::IDENTITY,
                &Default::default(),
                &Default::default(),
            )
            .unwrap();
        assert_vec(matrices[1].w_axis.truncate(), Vec3::new(1., 1., 0.), 1e-6);
    }

    #[test]
    fn partial_ik_keeps_joints_connected_and_accepts_pre_ik_targets() {
        use crate::pose::{ObjectSpace, PosePlan};
        use ba_data_abi::blend::pose::{COPY_ROTATION, Constraint, IK, Pose};
        let channel = PoseChannel {
            name: "child".into(),
            constraints: vec![
                Constraint {
                    kind: COPY_ROTATION,
                    target: 1,
                    subtarget: "root".into(),
                    data_flags: 7,
                    ..Default::default()
                },
                Constraint {
                    kind: IK,
                    target: 2,
                    pole_target: 3,
                    chain_length: 2,
                    iterations: 32,
                    data_flags: 1,
                    influence: 0.5,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let space = |x, y| ObjectSpace {
            world: Mat4::from_translation(Vec3::new(x, y, 0.)),
            local: Mat4::IDENTITY,
        };
        let targets = std::collections::HashMap::from([(2, space(-2., 0.)), (3, space(-1., -1.))]);
        let plan = PosePlan::new(
            chain(),
            1,
            &Pose {
                channels: vec![channel],
            },
        )
        .unwrap();
        let m = plan
            .evaluate(
                plan.channels(),
                Mat4::IDENTITY,
                &targets,
                &Default::default(),
            )
            .unwrap();
        assert_vec(m[1].w_axis.truncate(), m[0].transform_point3(Vec3::Y), 1e-6);
    }

    #[test]
    fn pole_roll_preserves_the_existing_bend_plane() {
        let root = Mat4::from_rotation_x(0.2);
        let mut chain = [
            root,
            Mat4::from_translation(root.y_axis.truncate()) * Mat4::from_rotation_x(-0.2),
        ];
        crate::ik::solve(
            &mut chain,
            &[1., 1.],
            Vec3::Y * 1.4,
            Some((Vec3::X * 2., 0.)),
            64,
        )
        .unwrap();
        assert_vec(
            chain[1].w_axis.truncate(),
            Vec3::new(0., 0.7, 0.51f32.sqrt()),
            1e-5,
        );
    }
    #[test]
    fn pole_reference_survives_disconnected_offsets() {
        use crate::pose::{ObjectSpace, PosePlan};
        use ba_data_abi::blend::pose::{Constraint, IK, Pose};
        for (offset, pole) in [
            (Vec3::new(0.5, 1., 0.5), Vec3::X * 2.),
            (Vec3::new(2., -1.5, 0.), Vec3::Y * 2.),
        ] {
            let mut arm = chain();
            arm.bones[1].flag = 0;
            arm.bones[1].head = (offset - Vec3::Y).to_array();
            arm.bones[1].rest = Mat4::from_translation(offset).to_cols_array_2d();
            let channel = PoseChannel {
                name: "child".into(),
                constraints: vec![Constraint {
                    kind: IK,
                    target: 2,
                    pole_target: 3,
                    chain_length: 2,
                    iterations: 500,
                    data_flags: 1,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let space = |p| ObjectSpace {
                world: Mat4::from_translation(p),
                local: Mat4::IDENTITY,
            };
            let targets =
                std::collections::HashMap::from([(2, space(offset + Vec3::Y)), (3, space(pole))]);
            let plan = PosePlan::new(
                arm,
                1,
                &Pose {
                    channels: vec![channel],
                },
            )
            .unwrap();
            let m = plan
                .evaluate(
                    plan.channels(),
                    Mat4::IDENTITY,
                    &targets,
                    &Default::default(),
                )
                .unwrap();
            assert_mat(m[0], Mat4::IDENTITY, 1e-5);
            assert_mat(m[1], Mat4::from_translation(offset), 1e-5);
        }
    }

    #[test]
    fn pole_roll_for_single_and_overfolded_chains() {
        let mut one = [Mat4::IDENTITY];
        crate::ik::solve(
            &mut one,
            &[1.],
            Vec3::X + Vec3::Z,
            Some((Vec3::Y * 2., 0.)),
            500,
        )
        .unwrap();
        assert_vec(one[0].x_axis.truncate(), Vec3::Y, 1e-5);
        let mut folded = [
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::Y) * Mat4::from_rotation_x(150f32.to_radians()),
        ];
        assert!(crate::planar::solve(
            &mut folded,
            &[1., 3.],
            -Vec3::Y * 2.5,
            Some((Vec3::Z * 2., FRAC_PI_2)),
            500
        ));
        assert_vec(folded[0].x_axis.truncate(), Vec3::X, 1e-5);
        assert_vec(
            folded[1].w_axis.truncate(),
            Vec3::new(0., 0.35000062, 0.93674946),
            1e-5,
        );
    }
}
