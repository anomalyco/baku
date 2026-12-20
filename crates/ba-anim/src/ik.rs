//! Inverse kinematics for Blender-style bone chains.
//!
//! Each matrix in `chain` is a posed armature-space bone transform, ordered
//! from root to tip. Blender bones point along their local `+Y` axis, with the
//! bone head at the matrix translation. A bone's local `+X` / `+Z` axes define
//! its roll; the pole angle in [`solve`] follows Blender's convention where
//! `up = X cos(angle) + Z sin(angle)` is aligned to the pole target.
//!
//! Two-bone chains use an exact analytic solve. Chains with three or more bones
//! use FABRIK, with the intermediate joints kept in the pole plane when a pole
//! target is supplied. One-bone chains orient the single bone at the target.

mod legacy;

use anyhow::ensure;
use glam::{Mat3, Mat4, Quat, Vec3};

/// Relative tolerance used for length-scale comparisons.
const REL_EPS: f32 = 1e-6;
/// Tolerance for deciding that a unit direction projection is degenerate.
const DIR_EPS: f32 = 1e-7;
/// Smallest accepted column length when extracting a bone rotation.
const MIN_AXIS: f32 = 1e-8;
/// Blender caps IK iterations at 10,000 in the constraint UI/RNA.
const MAX_FABRIK_ITERATIONS: usize = 10_000;

#[derive(Clone, Copy)]
struct BoneFrame {
    rotation: Quat,
    /// Local axis scales, with a negative Z scale representing reflection.
    scale: Vec3,
    translation: Vec3,
}

#[derive(Clone, Copy)]
struct PoleFrame {
    /// Rigid rotation about the root-to-target axis that aligns the root
    /// bone's pole reference with the pole target.
    pre_rotation: Quat,
    /// Effective pole/bend direction after applying the pole angle.
    bend: Vec3,
}

/// Solve an IK chain in posed armature space.
///
/// `chain` contains one pose matrix per bone from root to tip; `lengths` has
/// one finite, positive bone length per matrix. Matrices are of the Blender
/// pose form: translation at the bone head, local `+Y` along the bone. Local
/// axis scales are preserved in magnitude (a reflected basis keeps a negative
/// Z scale), and bone heads after the root are moved to the preceding bone's
/// tail.
///
/// `target` and the optional `(pole point, pole angle)` are in the same
/// armature space as `chain`. The pole angle is in radians. With a pole target,
/// angle zero places the bending plane toward the pole point; positive angles
/// follow Blender's `+X cos(angle) + Z sin(angle)` pole-reference convention.
///
/// Two-bone chains are solved analytically and ignore `iterations`. Longer
/// chains use FABRIK; zero iterations is treated as one so the returned chain
/// still satisfies its bone lengths, and values above 10,000 are capped.
///
/// Invalid input (empty chain, mismatched lengths, non-finite values, or a
/// degenerate bone basis) returns an error without modifying `chain`.
/// Degenerate geometry such as a target at the root, an unreachable target, or
/// a pole point on the root-to-target axis is handled without producing NaNs.
pub fn solve(
    chain: &mut [Mat4],
    lengths: &[f32],
    target: Vec3,
    pole: Option<(Vec3, f32)>,
    iterations: usize,
) -> anyhow::Result<()> {
    solve_impl(chain, lengths, target, pole, iterations, None, false)
}

/// Blender's saved constraint uses a damped position task. Its stopping
/// point need not coincide with the analytic solution of an isolated chain.
pub(crate) fn solve_with_root(
    chain: &mut [Mat4],
    lengths: &[f32],
    target: Vec3,
    pole: Option<(Vec3, f32)>,
    iterations: usize,
    root: Option<Mat4>,
) -> anyhow::Result<()> {
    solve_impl(chain, lengths, target, pole, iterations, root, true)
}

/// A disconnected joint can require a virtual link along the offset to its
/// child. The real root axes still define the pole reference for that chain.
fn solve_impl(
    chain: &mut [Mat4],
    lengths: &[f32],
    target: Vec3,
    pole: Option<(Vec3, f32)>,
    iterations: usize,
    root: Option<Mat4>,
    saved_constraint: bool,
) -> anyhow::Result<()> {
    ensure!(!chain.is_empty(), "IK chain must contain at least one bone");
    ensure!(
        lengths.len() == chain.len(),
        "IK chain has {} bone matrices but {} lengths",
        chain.len(),
        lengths.len()
    );
    ensure!(target.is_finite(), "IK target must be finite");
    if let Some((point, angle)) = pole {
        ensure!(point.is_finite(), "IK pole target must be finite");
        ensure!(angle.is_finite(), "IK pole angle must be finite");
    }
    let mut total_length = 0.0_f32;
    for (index, &length) in lengths.iter().enumerate() {
        ensure!(
            length.is_finite() && length > 0.0,
            "IK bone {index} length must be finite and positive"
        );
        total_length += length;
        ensure!(
            total_length.is_finite(),
            "IK chain total length must be finite"
        );
    }

    let frames = chain
        .iter()
        .enumerate()
        .map(|(index, &matrix)| decompose(matrix, index))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let pole_basis = if let Some(m) = root {
        decompose(m, 0)?.rotation
    } else {
        frames[0].rotation
    };
    let solved = if saved_constraint {
        legacy::solve(
            &frames,
            lengths,
            target,
            pole,
            iterations,
            root.map(|_| pole_basis),
        )
    } else {
        match frames.len() {
            1 => solve_single(&frames[0], lengths[0], target, pole),
            2 => solve_two_bone(&frames, lengths, target, pole, pole_basis),
            _ => solve_fabrik(&frames, lengths, target, pole, iterations, pole_basis),
        }
    };

    ensure!(
        solved.iter().all(|matrix| matrix_is_finite(*matrix)),
        "IK solve produced a non-finite transform"
    );

    // Commit only after a complete finite result is available, so an error
    // never leaves the caller with a half-updated chain.
    for (destination, matrix) in chain.iter_mut().zip(solved) {
        *destination = matrix;
    }
    Ok(())
}

fn matrix_is_finite(matrix: Mat4) -> bool {
    matrix.to_cols_array().iter().all(|value| value.is_finite())
}

fn unit(vector: Vec3) -> Option<Vec3> {
    let length = vector.length();
    if length.is_finite() && length > 1e-12 {
        Some(vector / length)
    } else {
        None
    }
}

fn project_perp(vector: Vec3, axis: Vec3) -> Vec3 {
    vector - axis * vector.dot(axis)
}

fn any_perp(axis: Vec3) -> Vec3 {
    let helper = if axis.x.abs() <= axis.y.abs() && axis.x.abs() <= axis.z.abs() {
        Vec3::X
    } else if axis.y.abs() <= axis.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    unit(axis.cross(helper)).unwrap_or(Vec3::X)
}

fn decompose(matrix: Mat4, index: usize) -> anyhow::Result<BoneFrame> {
    ensure!(
        matrix_is_finite(matrix),
        "IK bone {index} matrix must be finite"
    );
    let x_raw = matrix.x_axis.truncate();
    let y_raw = matrix.y_axis.truncate();
    let z_raw = matrix.z_axis.truncate();
    let sx = x_raw.length();
    let sy = y_raw.length();
    let sz = z_raw.length();
    ensure!(
        sx > MIN_AXIS && sy > MIN_AXIS && sz > MIN_AXIS,
        "IK bone {index} has a degenerate basis"
    );

    let y = y_raw / sy;
    let x_projected = x_raw - y * x_raw.dot(y);
    let x = if let Some(axis) = unit(x_projected) {
        axis
    } else {
        let z_projected = z_raw - y * z_raw.dot(y);
        match unit(z_projected) {
            Some(z_axis) => unit(y.cross(z_axis)).unwrap_or_else(|| any_perp(y)),
            None => any_perp(y),
        }
    };
    let z = unit(x.cross(y)).unwrap_or_else(|| any_perp(y));
    let z_sign = if z_raw.dot(z) < 0.0 { -1.0 } else { 1.0 };
    let rotation = Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize();

    Ok(BoneFrame {
        rotation,
        scale: Vec3::new(sx, sy, sz * z_sign),
        translation: matrix.w_axis.truncate(),
    })
}

fn bone_matrix(rotation: Quat, scale: Vec3, translation: Vec3) -> Mat4 {
    let x = (rotation * Vec3::X) * scale.x;
    let y = (rotation * Vec3::Y) * scale.y;
    let z = (rotation * Vec3::Z) * scale.z;
    Mat4::from_cols(
        x.extend(0.0),
        y.extend(0.0),
        z.extend(0.0),
        translation.extend(1.0),
    )
}

/// Shortest-arc rotation taking unit `from` to unit `to`. For antiparallel
/// directions the 180-degree axis is selected from `hint` to keep roll stable.
fn shortest_arc(from: Vec3, to: Vec3, hint: Vec3) -> Quat {
    let dot = from.dot(to).clamp(-1.0, 1.0);
    let cross = from.cross(to);
    let sine = cross.length();

    if sine <= DIR_EPS {
        if dot >= 0.0 {
            return Quat::IDENTITY;
        }
        let mut axis = project_perp(hint, from);
        if axis.length_squared() <= 1e-12 {
            axis = project_perp(Vec3::X, from);
        }
        if axis.length_squared() <= 1e-12 {
            axis = any_perp(from);
        }
        let axis = unit(axis).unwrap_or_else(|| any_perp(from));
        return Quat::from_axis_angle(axis, std::f32::consts::PI);
    }

    let axis = cross / sine;
    let angle = sine.atan2(dot);
    Quat::from_axis_angle(axis, angle)
}

/// Rotation about `axis` taking the projected direction `from` to `to`.
fn twist_between(axis: Vec3, from: Vec3, to: Vec3) -> Quat {
    let (Some(from), Some(to)) = (unit(from), unit(to)) else {
        return Quat::IDENTITY;
    };
    let sine = axis.dot(from.cross(to));
    let cosine = from.dot(to).clamp(-1.0, 1.0);
    let angle = sine.atan2(cosine);
    if angle.abs() <= DIR_EPS {
        Quat::IDENTITY
    } else {
        Quat::from_axis_angle(axis, angle)
    }
}

/// Compute Blender's pole pre-rotation and the effective bending direction.
///
/// This mirrors the legacy Blender IK solver: `up = X cos(angle) + Z sin(angle)`
/// in the root bone's frame is rotated about the root-to-target axis until it
/// points at the projected pole target. The root bone's `+X` axis after that
/// rotation gives the bending side, so angle zero follows the pole target and a
/// positive angle rotates the pole offset around the target axis.
fn pole_frame(
    axis: Vec3,
    root_rotation: Quat,
    pole_point: Vec3,
    pole_angle: f32,
    origin: Vec3,
    pole_eps: f32,
) -> Option<PoleFrame> {
    let pole = project_perp(pole_point - origin, axis);
    if pole.length() <= pole_eps {
        return None;
    }
    let pole = unit(pole)?;

    let x0 = root_rotation * Vec3::X;
    let z0 = root_rotation * Vec3::Z;
    let (sin_angle, cos_angle) = pole_angle.sin_cos();
    let up = x0 * cos_angle + z0 * sin_angle;
    let mut reference = project_perp(up, axis);
    if reference.length() <= DIR_EPS {
        reference = project_perp(x0, axis);
        if reference.length() <= DIR_EPS {
            reference = project_perp(z0, axis);
        }
        if reference.length() <= DIR_EPS {
            reference = any_perp(axis);
        }
    }
    let reference = unit(reference).unwrap_or_else(|| any_perp(axis));
    let pre_rotation = twist_between(axis, reference, pole);

    let mut bend = None;
    for candidate in [pre_rotation * x0, pre_rotation * z0] {
        let projected = project_perp(candidate, axis);
        if projected.length() > DIR_EPS
            && let Some(direction) = unit(projected)
        {
            bend = Some(direction);
            break;
        }
    }

    Some(PoleFrame {
        pre_rotation,
        bend: bend.unwrap_or_else(|| any_perp(axis)),
    })
}

/// Align the original root-to-tip ray first. Pole roll operates around
/// that aligned ray, not around the root's local X axis. Preserve the
/// actual pre-bend (for example a hinge whose elbow is in local Z).
fn chain_pole_frame(
    frames: &[BoneFrame],
    lengths: &[f32],
    axis: Vec3,
    point: Vec3,
    angle: f32,
    eps: f32,
    pole_basis: Quat,
) -> Option<PoleFrame> {
    let root = frames.first()?;
    let tip = frames.last()?;
    let end = tip.translation + tip.rotation * Vec3::Y * *lengths.last()?;
    let initial = unit(end - root.translation).unwrap_or(axis);
    let swing = shortest_arc(initial, axis, pole_basis * Vec3::X);
    let mut frame = pole_frame(
        axis,
        swing * pole_basis,
        point,
        angle,
        root.translation,
        eps,
    )?;
    frame.pre_rotation *= swing;
    for joint in &frames[1..] {
        let bend = project_perp(
            frame.pre_rotation * (joint.translation - root.translation),
            axis,
        );
        if bend.length() > eps
            && let Some(bend) = unit(bend)
        {
            frame.bend = bend;
            break;
        }
    }
    Some(frame)
}

/// Bending direction without a usable pole target: preserve the current bend
/// if there is one, otherwise prefer the root bone's local `+X` reference.
fn default_bend(axis: Vec3, root_rotation: Quat, current_bend: Vec3, eps: f32) -> Vec3 {
    let current = project_perp(current_bend, axis);
    if current.length() > eps
        && let Some(direction) = unit(current)
    {
        return direction;
    }
    for candidate in [root_rotation * Vec3::X, root_rotation * Vec3::Z] {
        if let Some(direction) = unit(project_perp(candidate, axis)) {
            return direction;
        }
    }
    any_perp(axis)
}

fn orient_bone(frame: BoneFrame, direction: Vec3, pre_rotation: Quat, translation: Vec3) -> Mat4 {
    let pre_rotated = pre_rotation * frame.rotation;
    let from = pre_rotated * Vec3::Y;
    let to = unit(direction).unwrap_or(from);
    let swing = shortest_arc(from, to, pre_rotated * Vec3::X);
    let rotation = (swing * pre_rotated).normalize();
    bone_matrix(rotation, frame.scale, translation)
}

fn solve_single(
    frame: &BoneFrame,
    length: f32,
    target: Vec3,
    pole: Option<(Vec3, f32)>,
) -> Vec<Mat4> {
    let head = frame.translation;
    let Some(axis) = unit(target - head) else {
        return vec![bone_matrix(frame.rotation, frame.scale, head)];
    };
    let pole_eps = (length * REL_EPS).max(1e-9);
    let pre_rotation = pole
        .and_then(|(point, angle)| {
            chain_pole_frame(
                std::slice::from_ref(frame),
                &[length],
                axis,
                point,
                angle,
                pole_eps,
                frame.rotation,
            )
        })
        .map(|pole_frame| pole_frame.pre_rotation)
        .unwrap_or(Quat::IDENTITY);
    vec![orient_bone(*frame, axis, pre_rotation, head)]
}

fn solve_two_bone(
    frames: &[BoneFrame],
    lengths: &[f32],
    target: Vec3,
    pole: Option<(Vec3, f32)>,
    pole_basis: Quat,
) -> Vec<Mat4> {
    let l1 = lengths[0];
    let l2 = lengths[1];
    let root = frames[0].translation;
    let initial_elbow = frames[1].translation;
    let total = l1 + l2;
    let min_reach = (l1 - l2).abs();
    let max_reach = total;
    let reach_eps = (total * REL_EPS).max(1e-9);
    let zero_eps = (total * 1e-8).max(1e-12);

    let target_offset = target - root;
    let target_distance = target_offset.length();
    let axis = unit(target_offset)
        .unwrap_or_else(|| unit(frames[0].rotation * Vec3::Y).unwrap_or(Vec3::Y));
    let distance = target_distance.clamp(min_reach, max_reach);
    let tip = root + axis * distance;

    let pole_eps = (total * REL_EPS).max(1e-9);
    let pole_frame = pole.and_then(|(point, angle)| {
        chain_pole_frame(frames, lengths, axis, point, angle, pole_eps, pole_basis)
    });
    let pre_rotation = pole_frame
        .map(|frame| frame.pre_rotation)
        .unwrap_or(Quat::IDENTITY);
    let bend = pole_frame
        .map(|frame| frame.bend)
        .unwrap_or_else(|| default_bend(axis, frames[0].rotation, initial_elbow - root, reach_eps));

    let (elbow, root_direction, child_direction) = if distance <= zero_eps && min_reach <= zero_eps
    {
        // Equal-length chain folded completely back onto the root.
        (root + axis * l1, axis, -axis)
    } else {
        let along = (l1 * l1 - l2 * l2 + distance * distance) / (2.0 * distance);
        let height_sq = (l1 * l1 - along * along).max(0.0);
        let height = height_sq.sqrt();
        let elbow = root + axis * along + bend * height;
        let root_direction = unit(elbow - root).unwrap_or(axis);
        let child_direction = unit(tip - elbow).unwrap_or(axis);
        (elbow, root_direction, child_direction)
    };

    vec![
        orient_bone(frames[0], root_direction, pre_rotation, root),
        orient_bone(frames[1], child_direction, pre_rotation, elbow),
    ]
}

/// Solve `sin(alpha) / alpha = chord_ratio` for a circular arc seed.
/// `alpha` approaches zero for a straight chord and pi for a closed loop.
fn circular_arc_angle(chord_ratio: f32) -> f32 {
    if chord_ratio >= 1.0 {
        return 0.0;
    }
    if chord_ratio <= 0.0 {
        return std::f32::consts::PI;
    }
    let mut low = 0.0_f32;
    let mut high = std::f32::consts::PI;
    for _ in 0..32 {
        let middle = 0.5 * (low + high);
        let value = if middle < 1e-5 {
            1.0 - middle * middle / 6.0
        } else {
            middle.sin() / middle
        };
        if value > chord_ratio {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// Seed a collinear chain on a circular arc from root to target in the
/// root-target / bend plane. This gives FABRIK a well-conditioned bending
/// direction instead of the symmetry it cannot break from a straight chain.
#[allow(clippy::too_many_arguments)]
fn seed_planar_arc(
    joints: &mut [Vec3],
    lengths: &[f32],
    root: Vec3,
    axis: Vec3,
    bend: Vec3,
    target_distance: f32,
    target: Vec3,
) {
    let count = lengths.len();
    let total: f32 = lengths.iter().sum();
    let ratio = (target_distance / total).clamp(0.0, 1.0);
    let alpha = circular_arc_angle(ratio);
    if alpha <= 1e-4 {
        let mut arc = 0.0_f32;
        let amplitude = total * 1e-3;
        for index in 1..count {
            arc += lengths[index - 1];
            let phase = std::f32::consts::PI * arc / total;
            joints[index] = root + axis * arc + bend * (amplitude * phase.sin());
        }
        joints[count] = target;
        return;
    }

    let radius = total / (2.0 * alpha);
    let sin_alpha = alpha.sin();
    let cos_alpha = alpha.cos();
    let mut arc = 0.0_f32;
    for index in 1..count {
        arc += lengths[index - 1];
        let theta = -alpha + 2.0 * alpha * arc / total;
        let along = radius * (theta.sin() + sin_alpha);
        let lateral = radius * (theta.cos() - cos_alpha);
        joints[index] = root + axis * along + bend * lateral;
    }
    joints[count] = target;
}

fn solve_fabrik(
    frames: &[BoneFrame],
    lengths: &[f32],
    target: Vec3,
    pole: Option<(Vec3, f32)>,
    iterations: usize,
    pole_basis: Quat,
) -> Vec<Mat4> {
    let count = frames.len();
    let total: f32 = lengths.iter().sum();
    let root = frames[0].translation;
    let reach_eps = (total * 1e-7).max(1e-9);
    let pole_eps = (total * REL_EPS).max(1e-9);

    let (max_length, max_index) = lengths.iter().copied().enumerate().fold(
        (0.0_f32, 0usize),
        |(best, index), (i, length)| {
            if length > best {
                (length, i)
            } else {
                (best, index)
            }
        },
    );
    let folded_rest = total - max_length;
    let min_reach = if max_length > folded_rest {
        max_length - folded_rest
    } else {
        0.0
    };
    let max_reach = total;

    let mut joints = vec![Vec3::ZERO; count + 1];
    joints[0] = root;
    for index in 1..count {
        joints[index] = frames[index].translation;
    }
    let last_direction = unit(frames[count - 1].rotation * Vec3::Y).unwrap_or(Vec3::Y);
    joints[count] = frames[count - 1].translation + last_direction * lengths[count - 1];

    let target_offset = target - root;
    let target_distance = target_offset.length();
    let axis = unit(target_offset).unwrap_or_else(|| {
        unit(joints[count] - root)
            .or_else(|| unit(frames[0].rotation * Vec3::Y))
            .unwrap_or(Vec3::Y)
    });
    let clamped_distance = target_distance.clamp(min_reach, max_reach);
    let effective_target = if (target_distance - clamped_distance).abs() > reach_eps {
        root + axis * clamped_distance
    } else {
        target
    };

    let pole_frame = pole.and_then(|(point, angle)| {
        chain_pole_frame(frames, lengths, axis, point, angle, pole_eps, pole_basis)
    });
    let pre_rotation = pole_frame
        .map(|frame| frame.pre_rotation)
        .unwrap_or(Quat::IDENTITY);
    let initial_bend = joints[1] - root;
    let bend = pole_frame
        .map(|frame| frame.bend)
        .unwrap_or_else(|| default_bend(axis, frames[0].rotation, initial_bend, reach_eps));

    let solved_joints = if min_reach > reach_eps && target_distance <= min_reach + reach_eps {
        // Too close to the root to reach: the longest bone points along the
        // target axis and every other bone folds back along it.
        let mut folded = vec![Vec3::ZERO; count + 1];
        folded[0] = root;
        for index in 0..count {
            let direction = if index == max_index { axis } else { -axis };
            folded[index + 1] = folded[index] + direction * lengths[index];
        }
        folded
    } else if target_distance >= max_reach - reach_eps {
        // Fully extended, including all targets beyond maximum reach.
        let mut straight = vec![Vec3::ZERO; count + 1];
        straight[0] = root;
        for index in 0..count {
            straight[index + 1] = straight[index] + axis * lengths[index];
        }
        straight
    } else {
        // Reachable interior target. A valid pole target keeps the chain in
        // the root-target / pole plane; without one, preserve the 3D shape.
        if pole_frame.is_some() {
            for joint in &mut joints[1..count] {
                let relative = pre_rotation * (*joint - root);
                let along = relative.dot(axis);
                let lateral = relative.dot(bend);
                *joint = root + axis * along + bend * lateral;
            }
            joints[count] = effective_target;

            let max_lateral = (1..count)
                .map(|index| (joints[index] - root).dot(bend).abs())
                .fold(0.0_f32, f32::max);
            if max_lateral < total * 1e-4 {
                seed_planar_arc(
                    &mut joints,
                    lengths,
                    root,
                    axis,
                    bend,
                    target_distance,
                    effective_target,
                );
            } else {
                let highest_lateral = (1..count)
                    .map(|index| (joints[index] - root).dot(bend))
                    .fold(f32::NEG_INFINITY, f32::max);
                if highest_lateral <= 0.0 {
                    for joint in &mut joints[1..count] {
                        let relative = *joint - root;
                        let along = relative.dot(axis);
                        let lateral = relative.dot(bend);
                        *joint = root + axis * along - bend * lateral;
                    }
                }
            }
        } else {
            let max_perpendicular = (1..count)
                .map(|index| {
                    let relative = joints[index] - root;
                    project_perp(relative, axis).length()
                })
                .fold(0.0_f32, f32::max);
            if max_perpendicular < total * 1e-4 {
                seed_planar_arc(
                    &mut joints,
                    lengths,
                    root,
                    axis,
                    bend,
                    target_distance,
                    effective_target,
                );
            }
        }

        let max_iterations = iterations.clamp(1, MAX_FABRIK_ITERATIONS);
        let tolerance_sq = ((total * REL_EPS).max(1e-8)).powi(2);
        for _ in 0..max_iterations {
            // Backward pass: pin the tip to the target and pull toward root.
            joints[count] = effective_target;
            for index in (0..count).rev() {
                let direction = unit(joints[index] - joints[index + 1]).unwrap_or(-axis);
                joints[index] = joints[index + 1] + direction * lengths[index];
            }

            // Forward pass: restore the root and push toward the tip.
            joints[0] = root;
            for index in 0..count {
                let direction = unit(joints[index + 1] - joints[index]).unwrap_or(axis);
                joints[index + 1] = joints[index] + direction * lengths[index];
            }

            if joints[count].distance_squared(effective_target) <= tolerance_sq {
                break;
            }
        }
        joints
    };

    let mut result = Vec::with_capacity(count);
    for index in 0..count {
        let direction = unit(solved_joints[index + 1] - solved_joints[index]).unwrap_or(axis);
        result.push(orient_bone(
            frames[index],
            direction,
            pre_rotation,
            solved_joints[index],
        ));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn assert_close(actual: Vec3, expected: Vec3, tolerance: f32) {
        assert!(
            actual.distance(expected) <= tolerance,
            "expected {expected:?}, got {actual:?} (error {})",
            actual.distance(expected)
        );
    }

    fn tail(chain: &[Mat4], lengths: &[f32]) -> Vec3 {
        let last = chain[chain.len() - 1];
        let direction = unit(last.y_axis.truncate()).expect("last bone direction");
        last.w_axis.truncate() + direction * lengths[lengths.len() - 1]
    }

    fn assert_orthonormal(chain: &[Mat4]) {
        for matrix in chain {
            let x = matrix.x_axis.truncate();
            let y = matrix.y_axis.truncate();
            let z = matrix.z_axis.truncate();
            assert!((x.length() - 1.0).abs() < 1e-4);
            assert!((y.length() - 1.0).abs() < 1e-4);
            assert!((z.length() - 1.0).abs() < 1e-4);
            assert!(x.dot(y).abs() < 1e-4);
            assert!(x.dot(z).abs() < 1e-4);
            assert!(y.dot(z).abs() < 1e-4);
            assert!(x.cross(y).dot(z) > 0.0);
        }
    }

    fn connected_chain(lengths: &[f32]) -> Vec<Mat4> {
        let mut chain = Vec::with_capacity(lengths.len());
        let mut head = Vec3::ZERO;
        for &length in lengths {
            chain.push(Mat4::from_translation(head));
            head += Vec3::Y * length;
        }
        chain
    }

    #[test]
    fn two_bone_reaches_target_with_pole() {
        let lengths = [1.0, 1.0];
        let mut chain = connected_chain(&lengths);
        let root = chain[0];
        let target = Vec3::new(0.0, 1.6, 0.0);
        solve(&mut chain, &lengths, target, Some((Vec3::Z, 0.0)), 16).unwrap();

        assert_close(tail(&chain, &lengths), target, 1e-4);
        assert_eq!(chain[0].w_axis, root.w_axis);
        assert_close(chain[1].w_axis.truncate(), Vec3::new(0.0, 0.8, 0.6), 1e-4);
        assert_close(
            chain[0].w_axis.truncate() + (chain[0].y_axis.truncate() * lengths[0]),
            chain[1].w_axis.truncate(),
            1e-4,
        );
        assert_orthonormal(&chain);
    }

    #[test]
    fn pole_angle_follows_blender_bone_x_convention() {
        let lengths = [1.0, 1.0];
        let target = Vec3::new(0.0, 1.6, 0.0);

        // Pole at +Z, zero angle: root +Z reference points at the pole, so the
        // elbow bends toward +Z and the root's +X axis carries positive Z.
        let mut chain = connected_chain(&lengths);
        solve(&mut chain, &lengths, target, Some((Vec3::Z, 0.0)), 8).unwrap();
        assert!(chain[1].w_axis.z > 0.1);
        assert!(chain[0].x_axis.z > 0.1);

        // A +90 degree pole offset rotates the effective pole around +Y from
        // +Z to +X, matching Blender's X*cos(angle) + Z*sin(angle) basis.
        let mut chain = connected_chain(&lengths);
        solve(
            &mut chain,
            &lengths,
            target,
            Some((Vec3::Z, std::f32::consts::FRAC_PI_2)),
            8,
        )
        .unwrap();
        assert!(chain[1].w_axis.x > 0.1);
        assert!(chain[1].w_axis.z.abs() < 1e-4);

        // Pole at +X with +90 degrees gives the -Z bend side.
        let mut chain = connected_chain(&lengths);
        solve(
            &mut chain,
            &lengths,
            target,
            Some((Vec3::X, std::f32::consts::FRAC_PI_2)),
            8,
        )
        .unwrap();
        assert!(chain[1].w_axis.z < -0.1);
        assert!(chain[1].w_axis.x.abs() < 1e-4);
    }

    #[test]
    fn unreachable_straight_chain_aligns_bone_x_to_pole() {
        let lengths = [1.0, 1.0];
        let mut chain = connected_chain(&lengths);
        let target = Vec3::new(0.0, 3.0, 0.0);
        solve(&mut chain, &lengths, target, Some((Vec3::Z, 0.0)), 8).unwrap();

        assert_close(tail(&chain, &lengths), Vec3::new(0.0, 2.0, 0.0), 1e-4);
        // Pole reference X*cos(0)+Z*sin(0) is rotated to +Z at the root.
        assert_close(chain[0].x_axis.truncate(), Vec3::Z, 1e-4);
        assert_close(chain[0].y_axis.truncate(), Vec3::Y, 1e-4);
        assert_orthonormal(&chain);
    }

    #[test]
    fn two_bone_clamps_minimum_and_maximum_reach() {
        let lengths = [2.0, 1.0];
        let mut chain = connected_chain(&lengths);
        let target = Vec3::new(0.0, 0.2, 0.0);
        solve(&mut chain, &lengths, target, None, 8).unwrap();
        assert_close(tail(&chain, &lengths), Vec3::new(0.0, 1.0, 0.0), 1e-4);
        assert_close(
            chain[0].w_axis.truncate() + chain[0].y_axis.truncate() * lengths[0],
            chain[1].w_axis.truncate(),
            1e-4,
        );

        let mut chain = connected_chain(&lengths);
        let target = Vec3::new(0.0, 10.0, 0.0);
        solve(&mut chain, &lengths, target, None, 8).unwrap();
        assert_close(tail(&chain, &lengths), Vec3::new(0.0, 3.0, 0.0), 1e-4);
        assert_close(chain[1].y_axis.truncate(), Vec3::Y, 1e-4);
    }

    #[test]
    fn two_bone_folds_to_root_at_zero_reach() {
        let lengths = [1.0, 1.0];
        let mut chain = connected_chain(&lengths);
        solve(&mut chain, &lengths, Vec3::ZERO, None, 8).unwrap();
        assert_close(tail(&chain, &lengths), Vec3::ZERO, 1e-4);
        assert_close(
            chain[1].w_axis.truncate(),
            Vec3::new(0.0, 0.5 * 2.0, 0.0),
            1e-4,
        );
        assert_close(chain[1].y_axis.truncate(), -Vec3::Y, 1e-4);
        assert!(chain.iter().all(|matrix| matrix_is_finite(*matrix)));
    }

    #[test]
    fn single_bone_aims_and_handles_zero_target() {
        let mut chain = [Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0))];
        let lengths = [0.5];
        let target = Vec3::new(2.0, 2.0, 3.0);
        solve(&mut chain, &lengths, target, None, 4).unwrap();
        assert_close(chain[0].y_axis.truncate(), Vec3::X, 1e-4);
        assert_close(chain[0].w_axis.truncate(), Vec3::new(1.0, 2.0, 3.0), 1e-4);

        let before = chain[0];
        solve(
            &mut chain,
            &lengths,
            Vec3::new(1.0, 2.0, 3.0),
            Some((Vec3::Z, 0.5)),
            4,
        )
        .unwrap();
        assert_close(chain[0].y_axis.truncate(), before.y_axis.truncate(), 1e-4);
    }

    #[test]
    fn fabrik_three_bones_reaches_target_and_pole_plane() {
        let lengths = [1.0, 1.0, 1.0];
        let mut chain = connected_chain(&lengths);
        let target = Vec3::new(0.0, 2.0, 0.0);
        solve(&mut chain, &lengths, target, Some((Vec3::Z, 0.0)), 96).unwrap();

        assert_close(tail(&chain, &lengths), target, 1e-3);
        assert_close(chain[0].w_axis.truncate(), Vec3::ZERO, 1e-5);
        for index in 0..3 {
            let head = chain[index].w_axis.truncate();
            let direction = unit(chain[index].y_axis.truncate()).unwrap();
            let next_head = if index + 1 < 3 {
                chain[index + 1].w_axis.truncate()
            } else {
                tail(&chain, &lengths)
            };
            assert_close(head + direction * lengths[index], next_head, 1e-3);
        }
        assert!(chain[1].w_axis.z > 0.1 || chain[2].w_axis.z > 0.1);
        assert!(chain.iter().all(|matrix| matrix_is_finite(*matrix)));
        assert_orthonormal(&chain);
    }

    #[test]
    fn fabrik_unreachable_is_straight() {
        let lengths = [1.0, 1.0, 1.0];
        let mut chain = connected_chain(&lengths);
        let target = Vec3::new(10.0, 0.0, 0.0);
        solve(&mut chain, &lengths, target, None, 32).unwrap();
        assert_close(tail(&chain, &lengths), Vec3::new(3.0, 0.0, 0.0), 1e-4);
        for matrix in &chain {
            assert_close(matrix.y_axis.truncate(), Vec3::X, 1e-4);
        }
        assert_orthonormal(&chain);
    }

    #[test]
    fn fabrik_folds_at_minimum_reach() {
        let lengths = [1.0, 1.0, 3.0];
        let mut chain = connected_chain(&lengths);
        solve(&mut chain, &lengths, Vec3::ZERO, None, 32).unwrap();
        // min reach = 2*3 - 5 = 1 along the initial chain axis (+Y).
        assert_close(tail(&chain, &lengths), Vec3::Y, 1e-4);
        assert_close(chain[2].y_axis.truncate(), Vec3::Y, 1e-4);
        assert_close(chain[0].y_axis.truncate(), -Vec3::Y, 1e-4);
        assert_orthonormal(&chain);
    }

    #[test]
    fn degenerate_pole_on_axis_is_finite() {
        let lengths = [1.0, 1.0];
        let mut chain = connected_chain(&lengths);
        let target = Vec3::new(0.0, 1.6, 0.0);
        solve(&mut chain, &lengths, target, Some((Vec3::ZERO, 0.7)), 8).unwrap();
        assert_close(tail(&chain, &lengths), target, 1e-4);
        assert!(chain.iter().all(|matrix| matrix_is_finite(*matrix)));

        let lengths = [1.0, 1.0, 1.0];
        let mut chain = connected_chain(&lengths);
        solve(
            &mut chain,
            &lengths,
            Vec3::new(0.0, 2.0, 0.0),
            Some((Vec3::new(0.0, 1.0, 0.0), 0.0)),
            64,
        )
        .unwrap();
        assert_close(tail(&chain, &lengths), Vec3::new(0.0, 2.0, 0.0), 1e-3);
        assert!(chain.iter().all(|matrix| matrix_is_finite(*matrix)));
    }

    #[test]
    fn malformed_inputs_error_without_modification() {
        let mut chain = connected_chain(&[1.0, 1.0]);
        let before = chain.clone();
        assert!(solve(&mut chain, &[1.0], Vec3::ZERO, None, 8).is_err());
        assert_eq!(chain, before);
        assert!(solve(&mut chain, &[1.0, -1.0], Vec3::ZERO, None, 8).is_err());
        assert_eq!(chain, before);
        assert!(solve(&mut chain, &[1.0, f32::NAN], Vec3::ZERO, None, 8).is_err());
        assert_eq!(chain, before);
        assert!(solve(&mut chain, &[1.0, 1.0], Vec3::NAN, None, 8).is_err());
        assert_eq!(chain, before);
        assert!(
            solve(
                &mut chain,
                &[1.0, 1.0],
                Vec3::ZERO,
                Some((Vec3::ZERO, f32::INFINITY)),
                8
            )
            .is_err()
        );
        assert_eq!(chain, before);

        let mut empty: [Mat4; 0] = [];
        assert!(solve(&mut empty, &[], Vec3::ZERO, None, 8).is_err());

        let mut degenerate = [Mat4::ZERO, Mat4::IDENTITY];
        assert!(solve(&mut degenerate, &[1.0, 1.0], Vec3::ZERO, None, 8).is_err());
        assert_eq!(degenerate[1], Mat4::IDENTITY);
    }

    #[test]
    fn preserves_local_axis_scales() {
        let scale = Vec3::new(2.0, 3.0, 4.0);
        let root = Mat4::from_scale_rotation_translation(scale, Quat::IDENTITY, Vec3::ZERO);
        let child =
            Mat4::from_scale_rotation_translation(scale, Quat::IDENTITY, Vec3::new(0.0, 3.0, 0.0));
        let mut chain = [root, child];
        let lengths = [3.0, 3.0];
        solve(
            &mut chain,
            &lengths,
            Vec3::new(0.0, 4.0, 0.0),
            Some((Vec3::Z, 0.0)),
            8,
        )
        .unwrap();
        for matrix in &chain {
            assert!((matrix.x_axis.truncate().length() - scale.x).abs() < 1e-4);
            assert!((matrix.y_axis.truncate().length() - scale.y).abs() < 1e-4);
            assert!((matrix.z_axis.truncate().length() - scale.z).abs() < 1e-4);
            let x = unit(matrix.x_axis.truncate()).unwrap();
            let y = unit(matrix.y_axis.truncate()).unwrap();
            let z = unit(matrix.z_axis.truncate()).unwrap();
            assert!(x.dot(y).abs() < 1e-4);
            assert!(x.dot(z).abs() < 1e-4);
            assert!(y.dot(z).abs() < 1e-4);
        }
        assert_close(tail(&chain, &lengths), Vec3::new(0.0, 4.0, 0.0), 1e-3);
    }
}
