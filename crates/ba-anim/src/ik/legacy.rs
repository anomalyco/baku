//! Blender's bundled selectively damped least-squares IK solver.
//!
//! This is a direct port of the legacy `intern/iksolver` used by the IK
//! constraint: 3-DoF spherical segments, position task clamping, SDLS pseudo
//! inverse, pole-vector pre-rotation and Blender's convergence stopping rule.

use super::{BoneFrame, bone_matrix};
use glam::{DMat3, DVec3, Mat3, Mat4, Quat, Vec3};
use std::f64::consts::FRAC_PI_4;

struct Segment {
    start: DVec3,
    local: DMat3,
    length: f64,
    max_extension: f64,
    global_start: DVec3,
    global_rotation: DMat3,
    global_end: DVec3,
}

impl Segment {
    fn update(&mut self, parent_start: DVec3, parent_rotation: DMat3) {
        self.global_start = parent_start + parent_rotation * self.start;
        self.global_rotation = parent_rotation * self.local;
        self.global_end = self.global_start + self.global_rotation * DVec3::Y * self.length;
    }
}

fn rotation_from_quat(rotation: Quat) -> DMat3 {
    DMat3::from_cols(
        (rotation * Vec3::X).as_dvec3(),
        (rotation * Vec3::Y).as_dvec3(),
        (rotation * Vec3::Z).as_dvec3(),
    )
}

fn quat_from_rotation(rotation: DMat3) -> Quat {
    let matrix = Mat3::from_cols(
        rotation.x_axis.as_vec3(),
        rotation.y_axis.as_vec3(),
        rotation.z_axis.as_vec3(),
    );
    Quat::from_mat3(&matrix).normalize()
}

fn rotation_from_axis_angle(vector: DVec3, theta: f64) -> DMat3 {
    if theta.abs() <= 1e-20 {
        return DMat3::IDENTITY;
    }
    let w = vector / theta;
    let (sine, cosine) = theta.sin_cos();
    let cosine_inv = 1.0 - cosine;
    let x = w.x * sine;
    let y = w.y * sine;
    let z = w.z * sine;
    let xx = w.x * w.x * cosine_inv;
    let xy = w.x * w.y * cosine_inv;
    let xz = w.x * w.z * cosine_inv;
    let yy = w.y * w.y * cosine_inv;
    let yz = w.y * w.z * cosine_inv;
    let zz = w.z * w.z * cosine_inv;
    DMat3::from_cols(
        DVec3::new(cosine + xx, z + xy, -y + xz),
        DVec3::new(-z + xy, cosine + yy, x + yz),
        DVec3::new(y + xz, -x + yz, cosine + zz),
    )
}

fn update_tree(segments: &mut [Segment], root_matrix: DMat3) {
    if segments.is_empty() {
        return;
    }
    {
        let root = &mut segments[0];
        root.global_start = DVec3::ZERO;
        root.global_rotation = root_matrix * root.local;
        root.global_end = root.global_start + root.global_rotation * DVec3::Y * root.length;
    }
    for index in 1..segments.len() {
        let (before, after) = segments.split_at_mut(index);
        let parent = &before[index - 1];
        let segment = &mut after[0];
        segment.update(parent.global_end, parent.global_rotation);
    }
}

fn row_matrix(row0: DVec3, row1: DVec3, row2: DVec3) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(row0.x, row1.x, row2.x),
        DVec3::new(row0.y, row1.y, row2.y),
        DVec3::new(row0.z, row1.z, row2.z),
    )
}

fn normalize(vector: DVec3) -> DVec3 {
    let length = vector.length();
    if length > 1e-20 {
        vector / length
    } else {
        DVec3::ZERO
    }
}

fn eigen_decompose_symmetric(mut matrix: [[f64; 3]; 3]) -> ([f64; 3], [DVec3; 3]) {
    let mut vectors = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let off =
            matrix[0][1] * matrix[0][1] + matrix[0][2] * matrix[0][2] + matrix[1][2] * matrix[1][2];
        if off < 1e-30 {
            break;
        }
        for p in 0..3 {
            for q in (p + 1)..3 {
                let apq = matrix[p][q];
                if apq.abs() < 1e-30 {
                    continue;
                }
                let tau = (matrix[q][q] - matrix[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = matrix[p][p];
                let aqq = matrix[q][q];
                matrix[p][p] = app - t * apq;
                matrix[q][q] = aqq + t * apq;
                matrix[p][q] = 0.0;
                matrix[q][p] = 0.0;
                // The only axis outside the (p, q) Jacobi plane.
                let r = 3 - p - q;
                {
                    let arp = matrix[r][p];
                    let arq = matrix[r][q];
                    matrix[r][p] = c * arp - s * arq;
                    matrix[p][r] = matrix[r][p];
                    matrix[r][q] = s * arp + c * arq;
                    matrix[q][r] = matrix[r][q];
                }
                for row in &mut vectors {
                    let vrp = row[p];
                    let vrq = row[q];
                    row[p] = c * vrp - s * vrq;
                    row[q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let values = [matrix[0][0], matrix[1][1], matrix[2][2]];
    let mut order = [0_usize, 1, 2];
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let mut singular = [0.0_f64; 3];
    let mut axes = [DVec3::ZERO; 3];
    for (slot, &source) in order.iter().enumerate() {
        singular[slot] = values[source].max(0.0).sqrt();
        axes[slot] = DVec3::new(vectors[0][source], vectors[1][source], vectors[2][source])
            .normalize_or_zero();
    }
    (singular, axes)
}

/// Transform a pose matrix into an armature-space rotation and local head.
pub(super) fn solve(
    frames: &[BoneFrame],
    lengths: &[f32],
    target: Vec3,
    pole: Option<(Vec3, f32)>,
    iterations: usize,
    root_override: Option<Quat>,
) -> Vec<Mat4> {
    let count = frames.len();
    let rotations: Vec<DMat3> = frames
        .iter()
        .map(|frame| rotation_from_quat(frame.rotation))
        .collect();
    let heads: Vec<DVec3> = frames
        .iter()
        .map(|frame| frame.translation.as_dvec3())
        .collect();
    let head0 = heads[0];
    let mut segments = Vec::with_capacity(count);
    let mut total_extension = 0.0_f64;
    for index in 0..count {
        let (start, local) = if index == 0 {
            (DVec3::ZERO, rotations[0])
        } else {
            let length = f64::from(lengths[index - 1]);
            let previous_tail = heads[index - 1] + rotations[index - 1] * DVec3::Y * length;
            let offset = heads[index] - previous_tail;
            let start = rotations[index - 1].transpose() * offset;
            let local = rotations[index - 1].transpose() * rotations[index];
            (start, local)
        };
        let length = f64::from(lengths[index]);
        let max_extension = start.length() + length;
        total_extension += max_extension;
        segments.push(Segment {
            start,
            local,
            length,
            max_extension,
            global_start: DVec3::ZERO,
            global_rotation: DMat3::IDENTITY,
            global_end: DVec3::ZERO,
        });
    }

    let scale = if total_extension > 0.0 && total_extension.is_finite() {
        1.0 / total_extension
    } else {
        1.0
    };
    for segment in &mut segments {
        segment.start *= scale;
        segment.length *= scale;
        segment.max_extension *= scale;
    }
    let goal = (target - frames[0].translation).as_dvec3() * scale;
    let pole_goal = pole.map(|(point, angle)| {
        (
            (point - frames[0].translation).as_dvec3() * scale,
            f64::from(angle),
        )
    });

    let mut root_matrix = DMat3::IDENTITY;
    update_tree(&mut segments, root_matrix);
    if let Some((pole_point, pole_angle)) = pole_goal {
        let rootpos = segments[0].global_start;
        let endpos = segments[count - 1].global_end;
        let direction = normalize(endpos - rootpos);
        let pole_basis = root_override
            .map(rotation_from_quat)
            .unwrap_or(segments[0].global_rotation);
        let rootx = pole_basis.x_axis;
        let rootz = pole_basis.z_axis;
        let (sin_angle, cos_angle) = pole_angle.sin_cos();
        let up = rootx * cos_angle + rootz * sin_angle;
        let pole_direction = normalize(goal - rootpos);
        let pole_up = normalize(pole_point - rootpos);
        let mat_r0 = normalize(direction.cross(up));
        let mat_r1 = mat_r0.cross(direction);
        let mat_r2 = -direction;
        let pole_r0 = normalize(pole_direction.cross(pole_up));
        let pole_r1 = pole_r0.cross(pole_direction);
        let pole_r2 = -pole_direction;
        if mat_r0.length_squared() > 0.5
            && pole_r0.length_squared() > 0.5
            && direction.length_squared() > 0.5
            && pole_direction.length_squared() > 0.5
        {
            let mat = row_matrix(mat_r0, mat_r1, mat_r2);
            let pole_mat = row_matrix(pole_r0, pole_r1, pole_r2);
            root_matrix = pole_mat.transpose() * mat;
        }
    }
    update_tree(&mut segments, root_matrix);

    let dof = 3 * count;
    let clamp_length = segments
        .iter()
        .map(|segment| segment.max_extension)
        .sum::<f64>()
        / (2.0 * count as f64);
    let max_iterations = iterations.min(super::MAX_FABRIK_ITERATIONS);
    let mut columns = vec![DVec3::ZERO; dof];
    let mut normals = vec![0.0_f64; dof];
    let mut temporary = vec![0.0_f64; dof];
    let mut delta_theta = vec![0.0_f64; dof];

    for iteration in 0..max_iterations {
        update_tree(&mut segments, root_matrix);
        let position = segments[count - 1].global_end;
        let mut beta = goal - position;
        let beta_length = beta.length();
        if beta_length > clamp_length && beta_length > 0.0 {
            beta *= clamp_length / beta_length;
        }
        for segment_index in (0..count).rev() {
            let segment = &segments[segment_index];
            let offset = segment.global_start - position;
            let axes = [
                segment.global_rotation.x_axis,
                segment.global_rotation.y_axis,
                segment.global_rotation.z_axis,
            ];
            for (axis_index, &axis) in axes.iter().enumerate() {
                columns[3 * segment_index + axis_index] = offset.cross(axis);
            }
        }
        for (dof, column) in columns.iter().enumerate() {
            normals[dof] = column.length();
        }
        let mut covariance = [[0.0_f64; 3]; 3];
        for column in &columns {
            let values = column.to_array();
            for row in 0..3 {
                for col in 0..3 {
                    covariance[row][col] += values[row] * values[col];
                }
            }
        }
        let (singular, axes) = eigen_decompose_symmetric(covariance);
        delta_theta.fill(0.0);
        for mode in 0..3 {
            let singular_value = singular[mode];
            if singular_value <= 1e-10 {
                continue;
            }
            let axis = axes[mode];
            let alpha = axis.dot(beta) / singular_value;
            let n_value = axis.length();
            let mut max_delta: f64 = 0.0;
            let mut m_value = 0.0_f64;
            for dof in 0..dof {
                let v = columns[dof].dot(axis) / singular_value;
                m_value += v.abs() * normals[dof];
                temporary[dof] = v * alpha;
                max_delta = max_delta.max(temporary[dof].abs());
            }
            m_value /= singular_value;
            let mut gamma = FRAC_PI_4;
            if n_value < m_value {
                gamma *= n_value / m_value;
            }
            let damp = if gamma < max_delta && max_delta > 0.0 {
                gamma / max_delta
            } else {
                1.0
            };
            for dof in 0..dof {
                delta_theta[dof] += 0.80 * damp.min(1.0) * temporary[dof];
            }
        }
        let mut max_angle = 0.0_f64;
        for &value in &delta_theta {
            max_angle = max_angle.max(value.abs());
        }
        if max_angle > FRAC_PI_4 {
            let factor = FRAC_PI_4 / (FRAC_PI_4 + max_angle);
            for value in &mut delta_theta {
                *value *= factor;
            }
        }
        for (index, segment) in segments.iter_mut().enumerate() {
            let dq = DVec3::new(
                delta_theta[3 * index],
                delta_theta[3 * index + 1],
                delta_theta[3 * index + 2],
            );
            let theta = dq.length();
            if theta >= 1e-20 {
                segment.local *= rotation_from_axis_angle(dq, theta);
            }
        }
        let norm = delta_theta
            .iter()
            .fold(0.0_f64, |best, value| best.max(value.abs()));
        if norm < 1e-3 && iteration > 10 {
            break;
        }
    }
    update_tree(&mut segments, root_matrix);
    segments
        .iter()
        .zip(frames)
        .map(|(segment, frame)| {
            let translation = (head0 + segment.global_start / scale).as_vec3();
            let rotation = quat_from_rotation(segment.global_rotation);
            bone_matrix(rotation, frame.scale, translation)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Blender 5.3.1: three connected unit Y bones, no pole or stretch.
    // An endpoint-only check misses the redundancy in this chain.
    #[test]
    fn three_link_position_task_matches_saved_constraint() {
        let mut chain = [0., 1., 2.].map(|y| Mat4::from_translation(Vec3::Y * y));
        super::super::solve_with_root(
            &mut chain,
            &[1.; 3],
            Vec3::new(1.6, 1.7, 0.7),
            None,
            32,
            None,
        )
        .unwrap();
        for (bone, tail) in chain.into_iter().zip([
            [0.01353049, 0.9998909, 0.00591959],
            [0.6841261, 1.6812326, 0.2993051],
            [1.6001204, 1.700094, 0.7000526],
        ]) {
            let actual = bone.transform_point3(Vec3::Y);
            assert!(actual.abs_diff_eq(tail.into(), 1e-5), "{actual:?}");
        }
    }
}
