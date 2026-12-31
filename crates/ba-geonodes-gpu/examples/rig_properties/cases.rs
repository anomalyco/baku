//! Cases for Tear's shrinkable seed batches, compiled against the native crates.
use ba_anim::{constraints, fcurve};
use ba_data_abi::blend::linked::{LinkedGraph, LinkedWarningKind, ResolveOptions};
use ba_data_abi::blend::pose::{Constraint, Pose, PoseChannel};
use ba_data_abi::blend::rig::{FCurve, Keyframe};
use ba_data_abi::blend::writer::Scene;
use ba_data_abi::blend::{Blend, Compression};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::sync::OnceLock;

const BEZT_IPO_BEZIER: u8 = 2;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn unit(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) / ((1u64 << 24) as f32)
}

fn range(state: &mut u64, low: f32, high: f32) -> f32 {
    low + (high - low) * unit(state)
}

fn random_axis(state: &mut u64) -> Vec3 {
    loop {
        let v = Vec3::new(
            range(state, -1.0, 1.0),
            range(state, -1.0, 1.0),
            range(state, -1.0, 1.0),
        );
        if v.length_squared() > 1e-4 {
            return v.normalize();
        }
    }
}

fn random_trs(state: &mut u64, scale: bool) -> Mat4 {
    let rotation = Quat::from_axis_angle(random_axis(state), range(state, -3.0, 3.0));
    let translation = Vec3::new(
        range(state, -3.0, 3.0),
        range(state, -3.0, 3.0),
        range(state, -3.0, 3.0),
    );
    let scale = if scale {
        Vec3::new(
            range(state, 0.4, 2.0),
            range(state, 0.4, 2.0),
            range(state, 0.4, 2.0),
        )
    } else {
        Vec3::ONE
    };
    Mat4::from_scale_rotation_translation(scale, rotation, translation)
}

fn assert_mat_close(label: &str, actual: Mat4, expected: Mat4, tol: f32) {
    assert!(actual.is_finite(), "{label}: non-finite matrix {actual:?}");
    for (index, (a, b)) in actual
        .to_cols_array()
        .iter()
        .zip(expected.to_cols_array())
        .enumerate()
    {
        assert!(
            (*a - b).abs() <= tol,
            "{label}: component {index} differs: {a} vs {b} (tol {tol})"
        );
    }
}

fn axis_vector(m: Mat4, axis: i32) -> Vec3 {
    match axis {
        0 => m.x_axis.truncate(),
        1 => m.y_axis.truncate(),
        2 => m.z_axis.truncate(),
        3 => -m.x_axis.truncate(),
        4 => -m.y_axis.truncate(),
        _ => -m.z_axis.truncate(),
    }
}

fn quat_dot(a: Mat4, b: Mat4) -> f32 {
    let qa = a.to_scale_rotation_translation().1;
    let qb = b.to_scale_rotation_translation().1;
    qa.dot(qb).abs()
}

pub fn curve(seed: u64) {
    let mut state = seed;
    let start_frame = (splitmix64(&mut state) % 121) as i16 - 60;
    let start_value = (splitmix64(&mut state) % 121) as i16 - 60;
    let descending = splitmix64(&mut state) & 1 != 0;
    let steps = (0..2 + splitmix64(&mut state) % 11)
        .map(|_| {
            (
                1 + (splitmix64(&mut state) % 12) as u16,
                (splitmix64(&mut state) % 9) as u16,
            )
        })
        .collect::<Vec<_>>();
    let mut frames = Vec::with_capacity(steps.len());
    let mut values = Vec::with_capacity(steps.len());
    let mut frame = start_frame as f32 * 0.25;
    let mut value = start_value as f32 * 0.25;
    for (index, &_) in steps.iter().enumerate() {
        if index > 0 {
            let (previous_gap, previous_delta) = steps[index - 1];
            frame += 1.0 + previous_gap as f32 * 0.25;
            let increment = previous_delta as f32 * 0.125;
            value += if descending { -increment } else { increment };
        }
        frames.push(frame);
        values.push(value);
    }
    let count = frames.len();
    let keys: Vec<Keyframe> = (0..count)
        .map(|index| {
            let x = frames[index];
            let y = values[index];
            let left_dx = if index == 0 {
                (frames[1] - frames[0]) / 3.0
            } else {
                (frames[index] - frames[index - 1]) / 3.0
            };
            let right_dx = if index + 1 == count {
                left_dx
            } else {
                (frames[index + 1] - frames[index]) / 3.0
            };
            Keyframe {
                frame: x,
                value: y,
                co: [x, y],
                handle_left: [x - left_dx, y],
                handle_right: [x + right_dx, y],
                interpolation: BEZT_IPO_BEZIER,
                ..Default::default()
            }
        })
        .collect();
    let curve = FCurve {
        keyframes: keys,
        ..Default::default()
    };

    for (index, (&x, &y)) in frames.iter().zip(&values).enumerate() {
        let evaluated = fcurve::evaluate(&curve, x);
        assert!(
            evaluated.is_ok(),
            "key {index} at {x} failed to evaluate: {:?}",
            evaluated.as_ref().err()
        );
        let evaluated = evaluated.unwrap();
        assert!(
            (evaluated - y).abs() <= 1e-4,
            "key {index} at {x}: expected {y}, got {evaluated}"
        );
    }

    let first_frame = frames[0];
    let last_frame = frames[count - 1];
    let before = fcurve::evaluate(&curve, first_frame - 3.75).unwrap();
    let after = fcurve::evaluate(&curve, last_frame + 5.25).unwrap();
    assert!(
        (before - values[0]).abs() <= 1e-5,
        "left endpoint: expected {}, got {before}",
        values[0]
    );
    assert!(
        (after - values[count - 1]).abs() <= 1e-5,
        "right endpoint: expected {}, got {after}",
        values[count - 1]
    );
    let at_first = fcurve::evaluate(&curve, first_frame).unwrap();
    let at_last = fcurve::evaluate(&curve, last_frame).unwrap();
    assert!((at_first - values[0]).abs() <= 1e-5);
    assert!((at_last - values[count - 1]).abs() <= 1e-5);

    let min_value = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max_value = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut previous = None;
    for sample in 0..=96 {
        let t = sample as f32 / 96.0;
        let x = first_frame + (last_frame - first_frame) * t;
        let evaluated = fcurve::evaluate(&curve, x);
        assert!(
            evaluated.is_ok(),
            "sample {sample} at {x} failed: {:?}",
            evaluated.as_ref().err()
        );
        let evaluated = evaluated.unwrap();
        assert!(
            evaluated.is_finite(),
            "sample {sample} at {x} is non-finite"
        );
        assert!(
            evaluated >= min_value - 2e-4 && evaluated <= max_value + 2e-4,
            "sample {sample} at {x}: {evaluated} outside [{min_value}, {max_value}]"
        );
        if let Some(old) = previous {
            if descending {
                assert!(
                    evaluated <= old + 2e-4,
                    "sample {sample} at {x}: {evaluated} increased after {old}"
                );
            } else {
                assert!(
                    evaluated + 2e-4 >= old,
                    "sample {sample} at {x}: {evaluated} decreased after {old}"
                );
            }
        }
        previous = Some(evaluated);
    }
}
fn check_constraint_invariants(state: &mut u64) {
    let owner = random_trs(state, true);
    let target = random_trs(state, true);

    let disabled = Constraint {
        kind: ba_data_abi::blend::pose::COPY_TRANSFORMS,
        flags: 1 << 2,
        ..Default::default()
    };
    assert_mat_close(
        "disabled constraint",
        constraints::apply(&disabled, owner, Some(target)).unwrap(),
        owner,
        1e-6,
    );
    let off = Constraint {
        kind: ba_data_abi::blend::pose::COPY_TRANSFORMS,
        flags: 1 << 9,
        ..Default::default()
    };
    assert_mat_close(
        "off constraint",
        constraints::apply(&off, owner, Some(target)).unwrap(),
        owner,
        1e-6,
    );
    let zero = Constraint {
        kind: ba_data_abi::blend::pose::COPY_TRANSFORMS,
        influence: 0.0,
        ..Default::default()
    };
    assert_mat_close(
        "zero-influence constraint",
        constraints::apply(&zero, owner, Some(target)).unwrap(),
        owner,
        1e-6,
    );

    let copy_transforms = Constraint {
        kind: ba_data_abi::blend::pose::COPY_TRANSFORMS,
        ..Default::default()
    };
    let out = constraints::apply(&copy_transforms, owner, Some(target)).unwrap();
    assert_mat_close("copy transforms", out, target, 1e-4);

    let copy_location = Constraint {
        kind: ba_data_abi::blend::pose::COPY_LOCATION,
        data_flags: 7,
        ..Default::default()
    };
    let out = constraints::apply(&copy_location, owner, Some(target)).unwrap();
    assert_mat_close(
        "copy location translation",
        Mat4::from_translation(out.w_axis.truncate()),
        Mat4::from_translation(target.w_axis.truncate()),
        1e-4,
    );
    for (actual, expected) in [
        (out.x_axis, owner.x_axis),
        (out.y_axis, owner.y_axis),
        (out.z_axis, owner.z_axis),
    ] {
        assert!(
            (actual - expected).abs().max_element() <= 1e-5,
            "copy location changed an untouched axis column: {actual:?} vs {expected:?}"
        );
    }

    let copy_rotation = Constraint {
        kind: ba_data_abi::blend::pose::COPY_ROTATION,
        data_flags: 7,
        ..Default::default()
    };
    let out = constraints::apply(&copy_rotation, owner, Some(target)).unwrap();
    assert!(
        out.is_finite(),
        "copy rotation produced a non-finite matrix"
    );
    assert!(
        (out.w_axis - owner.w_axis).abs().max_element() <= 2e-4,
        "copy rotation changed translation: {:?} vs {:?}",
        out.w_axis,
        owner.w_axis
    );
    assert!(
        quat_dot(out, target) > 0.9995,
        "copy rotation did not copy target rotation: dot {}",
        quat_dot(out, target)
    );

    let copy_scale = Constraint {
        kind: ba_data_abi::blend::pose::COPY_SCALE,
        data_flags: 7,
        ..Default::default()
    };
    let out = constraints::apply(&copy_scale, owner, Some(target)).unwrap();
    assert!(out.is_finite(), "copy scale produced a non-finite matrix");
    let (out_scale, _, out_translation) = out.to_scale_rotation_translation();
    let (target_scale, _, _) = target.to_scale_rotation_translation();
    assert!(
        (out_scale - target_scale.abs()).length() <= 2e-3,
        "copy scale: expected {target_scale}, got {out_scale}"
    );
    assert!(
        (out_translation - owner.w_axis.truncate()).length() <= 2e-4,
        "copy scale moved the owner"
    );
    assert!(
        quat_dot(out, owner) > 0.9995,
        "copy scale changed the owner rotation"
    );

    let track_axis = (splitmix64(state) % 6) as i32;
    let damped_track = Constraint {
        kind: ba_data_abi::blend::pose::DAMPED_TRACK,
        track_axis,
        ..Default::default()
    };
    let out = constraints::apply(&damped_track, owner, Some(target)).unwrap();
    let direction = target.w_axis.truncate() - owner.w_axis.truncate();
    assert!(out.is_finite(), "damped track produced a non-finite matrix");
    assert!(
        (out.w_axis - owner.w_axis).abs().max_element() <= 1e-4,
        "damped track moved the owner"
    );
    if direction.length() > 1e-4 {
        let tracked = axis_vector(out, track_axis).normalize();
        assert!(
            tracked.dot(direction.normalize()) > 0.999,
            "damped track axis {track_axis} points {tracked:?} instead of {:?}",
            direction.normalize()
        );
    }

    let track_axis = (splitmix64(state) % 3) as i32;
    let up_axis = (track_axis + 1 + (splitmix64(state) % 2) as i32) % 3;
    let track_to = Constraint {
        kind: ba_data_abi::blend::pose::TRACK_TO,
        track_axis,
        up_axis,
        ..Default::default()
    };
    let out = constraints::apply(&track_to, owner, Some(target)).unwrap();
    assert!(out.is_finite(), "track to produced a non-finite matrix");
    assert!(
        (out.w_axis - owner.w_axis).abs().max_element() <= 1e-4,
        "track to moved the owner"
    );
    if direction.length() > 1e-4 {
        let tracked = axis_vector(out, track_axis).normalize();
        assert!(
            tracked.dot(direction.normalize()) > 0.999,
            "track to axis {track_axis} points {tracked:?} instead of {:?}",
            direction.normalize()
        );
    }
    for (a, b) in [
        (
            out.x_axis.truncate().normalize(),
            out.y_axis.truncate().normalize(),
        ),
        (
            out.y_axis.truncate().normalize(),
            out.z_axis.truncate().normalize(),
        ),
        (
            out.z_axis.truncate().normalize(),
            out.x_axis.truncate().normalize(),
        ),
    ] {
        assert!(
            a.dot(b).abs() < 1e-3,
            "track to axes are not orthogonal: {a:?} dot {b:?}"
        );
    }

    let limit_flags = (splitmix64(state) % 64) as i32;
    let mut min = [0.0f32; 3];
    let mut max = [0.0f32; 3];
    for i in 0..3 {
        min[i] = range(state, -2.0, 0.0);
        max[i] = min[i] + range(state, 0.05, 2.0);
    }
    let limit_location = Constraint {
        kind: ba_data_abi::blend::pose::LIMIT_LOCATION,
        data_flags: limit_flags,
        min,
        max,
        ..Default::default()
    };
    let out = constraints::apply(&limit_location, owner, None).unwrap();
    assert!(
        out.is_finite(),
        "limit location produced a non-finite matrix"
    );
    for (index, (actual, original)) in [
        (out.w_axis.truncate().x, owner.w_axis.truncate().x),
        (out.w_axis.truncate().y, owner.w_axis.truncate().y),
        (out.w_axis.truncate().z, owner.w_axis.truncate().z),
    ]
    .into_iter()
    .enumerate()
    {
        let min_on = limit_flags & (1 << (2 * index)) != 0;
        let max_on = limit_flags & (1 << (2 * index + 1)) != 0;
        if min_on {
            assert!(
                actual >= min[index] - 1e-4,
                "limit location axis {index}: {actual} below {}",
                min[index]
            );
        }
        if max_on {
            assert!(
                actual <= max[index] + 1e-4,
                "limit location axis {index}: {actual} above {}",
                max[index]
            );
        }
        if !min_on && !max_on {
            assert!(
                (actual - original).abs() <= 1e-5,
                "limit location changed unconstrained axis {index}"
            );
        }
    }
    for (a, b) in [
        (out.x_axis, owner.x_axis),
        (out.y_axis, owner.y_axis),
        (out.z_axis, owner.z_axis),
    ] {
        assert!(
            (a - b).abs().max_element() <= 1e-5,
            "limit location changed a linear column"
        );
    }

    let owner_scale = Vec3::new(
        range(state, 0.3, 2.5),
        range(state, 0.3, 2.5),
        range(state, 0.3, 2.5),
    );
    let owner_s =
        Mat4::from_scale_rotation_translation(owner_scale, Quat::IDENTITY, owner.w_axis.truncate());
    let mut scale_min = [0.0f32; 3];
    let mut scale_max = [0.0f32; 3];
    for i in 0..3 {
        scale_min[i] = range(state, 0.1, 1.0);
        scale_max[i] = scale_min[i] + range(state, 0.05, 2.0);
    }
    let limit_flags = (splitmix64(state) % 64) as i32;
    let limit_scale = Constraint {
        kind: ba_data_abi::blend::pose::LIMIT_SCALE,
        data_flags: limit_flags,
        min: scale_min,
        max: scale_max,
        ..Default::default()
    };
    let out = constraints::apply(&limit_scale, owner_s, None).unwrap();
    assert!(out.is_finite(), "limit scale produced a non-finite matrix");
    let out_scale = out.to_scale_rotation_translation().0;
    for (index, (actual, original)) in [
        (out_scale.x, owner_scale.x),
        (out_scale.y, owner_scale.y),
        (out_scale.z, owner_scale.z),
    ]
    .into_iter()
    .enumerate()
    {
        let min_on = limit_flags & (1 << (2 * index)) != 0;
        let max_on = limit_flags & (1 << (2 * index + 1)) != 0;
        if min_on {
            assert!(
                actual >= scale_min[index] - 1e-4,
                "limit scale axis {index}: {actual} below {}",
                scale_min[index]
            );
        }
        if max_on {
            assert!(
                actual <= scale_max[index] + 1e-4,
                "limit scale axis {index}: {actual} above {}",
                scale_max[index]
            );
        }
        if !min_on && !max_on {
            assert!(
                (actual - original).abs() <= 1e-4,
                "limit scale changed unconstrained axis {index}: {actual} vs {original}"
            );
        }
    }

    let mut child_of = Constraint {
        kind: ba_data_abi::blend::pose::CHILD_OF,
        data_flags: 511,
        ..Default::default()
    };
    let out = constraints::apply(&child_of, owner, Some(target)).unwrap();
    assert_mat_close("child of identity inverse", out, target * owner, 2e-4);
    child_of.inverse = target.inverse().to_cols_array_2d();
    let out = constraints::apply(&child_of, owner, Some(target)).unwrap();
    assert_mat_close("child of cancelling inverse", out, owner, 2e-3);
}

fn connected_chain(state: &mut u64, lengths: &[f32]) -> Vec<Mat4> {
    let mut chain = Vec::with_capacity(lengths.len());
    let mut rotation = Quat::from_axis_angle(random_axis(state), range(state, -1.5, 1.5));
    let mut head = Vec3::new(
        range(state, -2.0, 2.0),
        range(state, -2.0, 2.0),
        range(state, -2.0, 2.0),
    );
    for (index, &length) in lengths.iter().enumerate() {
        chain.push(Mat4::from_rotation_translation(rotation, head));
        head += (rotation * Vec3::Y) * length;
        if index + 1 < lengths.len() {
            rotation =
                Quat::from_axis_angle(random_axis(state), range(state, -0.6, 0.6)) * rotation;
        }
    }
    chain
}

fn chain_tip(chain: &[Mat4], lengths: &[f32]) -> Vec3 {
    let last = chain.last().expect("non-empty chain");
    last.w_axis.truncate() + last.y_axis.truncate().normalize() * lengths[lengths.len() - 1]
}

fn assert_orthonormal_chain(chain: &[Mat4], label: &str, tol: f32) {
    for (index, matrix) in chain.iter().enumerate() {
        assert!(
            matrix.is_finite(),
            "{label}: bone {index} is non-finite: {matrix:?}"
        );
        let x = matrix.x_axis.truncate();
        let y = matrix.y_axis.truncate();
        let z = matrix.z_axis.truncate();
        assert!(
            (x.length() - 1.0).abs() <= tol
                && (y.length() - 1.0).abs() <= tol
                && (z.length() - 1.0).abs() <= tol,
            "{label}: bone {index} changed axis scales: {}, {}, {}",
            x.length(),
            y.length(),
            z.length()
        );
        assert!(
            x.dot(y).abs() <= tol && x.dot(z).abs() <= tol && y.dot(z).abs() <= tol,
            "{label}: bone {index} lost orthogonality"
        );
        assert!(
            x.cross(y).dot(z) > 0.0,
            "{label}: bone {index} lost handedness"
        );
    }
}

fn assert_connected_chain(chain: &[Mat4], lengths: &[f32], root_head: Vec3, label: &str, tol: f32) {
    assert!(
        (chain[0].w_axis.truncate() - root_head).length() <= tol,
        "{label}: root head moved from {root_head:?} to {:?}",
        chain[0].w_axis.truncate()
    );
    for index in 0..chain.len().saturating_sub(1) {
        let expected = chain[index].w_axis.truncate()
            + chain[index].y_axis.truncate().normalize() * lengths[index];
        assert!(
            (chain[index + 1].w_axis.truncate() - expected).length() <= tol,
            "{label}: joint {} head {:?} does not meet parent tail {expected:?}",
            index + 1,
            chain[index + 1].w_axis.truncate()
        );
    }
}

pub fn pose(seed: u64) {
    let mut invariants = seed;
    check_constraint_invariants(&mut invariants);
    let mut state = seed;
    for iteration in 0..4 {
        let count = 1 + (splitmix64(&mut state) % 4) as usize;
        let lengths: Vec<f32> = (0..count).map(|_| range(&mut state, 0.5, 1.5)).collect();
        let total: f32 = lengths.iter().sum();
        let max_length = lengths.iter().copied().fold(0.0f32, f32::max);
        let min_reach = (2.0 * max_length - total).max(0.0);
        let mut chain = connected_chain(&mut state, &lengths);
        let root = chain[0].w_axis.truncate();
        let direction = random_axis(&mut state);
        let distance = if count == 1 {
            lengths[0]
        } else {
            min_reach + (total - min_reach) * range(&mut state, 0.15, 0.85)
        };
        let target = root + direction * distance;
        let side = random_axis(&mut state);
        let perpendicular = (side - direction * side.dot(direction))
            .try_normalize()
            .unwrap_or_else(|| random_axis(&mut state));
        let pole = match iteration {
            0 => Some((
                root + direction * range(&mut state, -1.0, total)
                    + perpendicular * range(&mut state, 0.5, 1.5),
                0.0,
            )),
            1 => Some((root, range(&mut state, -3.1, 3.1))),
            2 => Some((
                root + direction * range(&mut state, 0.2, total * 1.2),
                range(&mut state, -3.1, 3.1),
            )),
            _ => None,
        };
        let iterations = match splitmix64(&mut state) % 4 {
            0 => 0,
            1 => 1,
            2 => 8,
            _ => 128,
        };
        let solve_iterations = if count >= 3 { 256 } else { iterations };
        let result = ba_anim::ik::solve(&mut chain, &lengths, target, pole, solve_iterations);
        assert!(
            result.is_ok(),
            "IK solve failed for seed {seed} iteration {iteration}: {:?}",
            result.as_ref().err()
        );
        assert_orthonormal_chain(&chain, "ik reachable", 2e-3);
        assert_connected_chain(&chain, &lengths, root, "ik reachable", 3e-3);
        let tip = chain_tip(&chain, &lengths);
        assert!(
            (tip - target).length() <= 5e-3,
            "IK tip {tip:?} missed reachable target {target:?} by {} (seed {seed}, count {count})",
            (tip - target).length()
        );

        // Unreachable target: the chain must fully extend toward it without
        // excess length or non-finite values.
        let mut far_chain = connected_chain(&mut state, &lengths);
        let far_root = far_chain[0].w_axis.truncate();
        let far_direction = random_axis(&mut state);
        let far_target = far_root + far_direction * (total * 1.75 + 1.0);
        let far_pole = match splitmix64(&mut state) % 3 {
            0 => Some((far_root, 0.0)),
            1 => Some((far_root + far_direction * 0.2, 0.75)),
            _ => None,
        };
        ba_anim::ik::solve(&mut far_chain, &lengths, far_target, far_pole, 32).unwrap();
        assert_orthonormal_chain(&far_chain, "ik unreachable", 2e-3);
        assert_connected_chain(&far_chain, &lengths, far_root, "ik unreachable", 3e-3);
        let far_tip = chain_tip(&far_chain, &lengths);
        let expected_tip = far_root + far_direction * total;
        assert!(
            (far_tip - expected_tip).length() <= 5e-3,
            "IK unreachable tip {far_tip:?} is not at {expected_tip:?} (seed {seed})"
        );

        // Frame equivariance under a common rigid transform, using a
        // non-degenerate interior target and pole.
        if count >= 2 {
            let base_chain = connected_chain(&mut state, &lengths);
            let base_root = base_chain[0].w_axis.truncate();
            let base_dir = random_axis(&mut state);
            let side = random_axis(&mut state);
            let base_perp = (side - base_dir * side.dot(base_dir))
                .try_normalize()
                .unwrap_or_else(|| random_axis(&mut state));
            let base_target = base_root
                + base_dir * (min_reach + (total - min_reach) * range(&mut state, 0.2, 0.8));
            let base_pole = base_root
                + base_dir * range(&mut state, 0.0, 1.0)
                + base_perp * range(&mut state, 0.8, 1.5);
            let mut solved_base = base_chain.clone();
            ba_anim::ik::solve(
                &mut solved_base,
                &lengths,
                base_target,
                Some((base_pole, 0.0)),
                256,
            )
            .unwrap();
            let rigid = random_trs(&mut state, false);
            let rotation = rigid.to_scale_rotation_translation().1;
            let motion = Mat4::from_rotation_translation(
                rotation,
                Vec3::new(
                    range(&mut state, -2.0, 2.0),
                    range(&mut state, -2.0, 2.0),
                    range(&mut state, -2.0, 2.0),
                ),
            );
            let mut moved_chain: Vec<Mat4> = base_chain.into_iter().map(|m| motion * m).collect();
            let moved_target = motion.transform_point3(base_target);
            let moved_pole = motion.transform_point3(base_pole);
            ba_anim::ik::solve(
                &mut moved_chain,
                &lengths,
                moved_target,
                Some((moved_pole, 0.0)),
                256,
            )
            .unwrap();
            for (index, (base, moved)) in solved_base.iter().zip(&moved_chain).enumerate() {
                let expected = motion * *base;
                let error = expected
                    .to_cols_array()
                    .iter()
                    .zip(moved.to_cols_array())
                    .map(|(a, b)| (*a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    error <= 3e-3,
                    "IK is not rigid-motion invariant at bone {index}: error {error} (seed {seed})"
                );
            }
        }
    }
}
pub fn malformed(seed: u64) {
    let mut state = seed;
    let owner = random_trs(&mut state, true);
    let target = random_trs(&mut state, true);

    let mut invalid_frames = vec![
        fcurve::evaluate(&FCurve::default(), f32::NAN),
        fcurve::evaluate(
            &FCurve {
                keyframes: vec![
                    Keyframe {
                        frame: 10.0,
                        value: 0.0,
                        co: [10.0, 0.0],
                        ..Default::default()
                    },
                    Keyframe {
                        frame: 0.0,
                        value: 1.0,
                        co: [0.0, 1.0],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            5.0,
        ),
    ];
    let mut bad_key = Keyframe {
        frame: 0.0,
        value: 0.0,
        co: [0.0, 0.0],
        ..Default::default()
    };
    bad_key.value = f32::INFINITY;
    invalid_frames.push(fcurve::evaluate(
        &FCurve {
            keyframes: vec![bad_key],
            ..Default::default()
        },
        0.0,
    ));
    let mut bad_handle = Keyframe {
        frame: 0.0,
        value: 0.0,
        co: [0.0, 0.0],
        ..Default::default()
    };
    bad_handle.handle_right = [f32::NAN, 0.0];
    invalid_frames.push(fcurve::evaluate(
        &FCurve {
            keyframes: vec![bad_handle],
            ..Default::default()
        },
        0.0,
    ));
    assert!(
        invalid_frames.iter().all(|result| result.is_err()),
        "malformed curve was accepted: {invalid_frames:?}"
    );

    let non_finite_owner = Mat4::from_translation(Vec3::new(f32::NAN, 0.0, 0.0));
    let non_finite_target = Mat4::from_translation(Vec3::new(f32::INFINITY, 0.0, 0.0));
    let mut bad_influence = Constraint {
        kind: ba_data_abi::blend::pose::COPY_TRANSFORMS,
        ..Default::default()
    };
    bad_influence.influence = f32::NAN;
    let mut too_large_influence = Constraint {
        kind: ba_data_abi::blend::pose::COPY_TRANSFORMS,
        ..Default::default()
    };
    too_large_influence.influence = 1.5;
    let negative_influence = Constraint {
        kind: ba_data_abi::blend::pose::COPY_TRANSFORMS,
        influence: -0.25,
        ..Default::default()
    };
    let unsupported = Constraint {
        kind: 999,
        ..Default::default()
    };
    let kinematic = Constraint {
        kind: ba_data_abi::blend::pose::IK,
        ..Default::default()
    };
    let bad_rotation_mix = Constraint {
        kind: ba_data_abi::blend::pose::COPY_ROTATION,
        mix_mode: 99,
        data_flags: 7,
        ..Default::default()
    };
    let bad_transforms_mix = Constraint {
        kind: ba_data_abi::blend::pose::COPY_TRANSFORMS,
        mix_mode: -1,
        ..Default::default()
    };
    let bad_track_axis = Constraint {
        kind: ba_data_abi::blend::pose::DAMPED_TRACK,
        track_axis: 9,
        ..Default::default()
    };
    let bad_up_axis = Constraint {
        kind: ba_data_abi::blend::pose::TRACK_TO,
        track_axis: 1,
        up_axis: 8,
        ..Default::default()
    };
    let mut bad_limit = Constraint {
        kind: ba_data_abi::blend::pose::LIMIT_LOCATION,
        data_flags: 3,
        min: [3.0, 0.0, 0.0],
        max: [1.0, 0.0, 0.0],
        ..Default::default()
    };
    let bad_limit_nonfinite = Constraint {
        kind: ba_data_abi::blend::pose::LIMIT_SCALE,
        data_flags: 1,
        min: [f32::NAN, 0.0, 0.0],
        max: [1.0, 1.0, 1.0],
        ..Default::default()
    };
    let bad_child_inverse = Constraint {
        kind: ba_data_abi::blend::pose::CHILD_OF,
        data_flags: 511,
        inverse: [[f32::NAN; 4]; 4],
        ..Default::default()
    };

    for (name, constraint) in [
        ("bad influence", &bad_influence),
        ("too large influence", &too_large_influence),
        ("negative influence", &negative_influence),
        ("unsupported kind", &unsupported),
        ("IK kind", &kinematic),
        ("bad rotation mix", &bad_rotation_mix),
        ("bad transforms mix", &bad_transforms_mix),
        ("bad track axis", &bad_track_axis),
        ("bad up axis", &bad_up_axis),
        ("bad limit range", &bad_limit),
        ("non-finite limit", &bad_limit_nonfinite),
        ("non-finite child inverse", &bad_child_inverse),
    ] {
        let result = constraints::apply(constraint, owner, Some(target));
        assert!(
            result.is_err(),
            "constraint {name} with seed {seed} was accepted: {:?}",
            result.ok()
        );
    }
    for (name, bad_owner, bad_target) in [
        ("non-finite owner", non_finite_owner, Some(target)),
        ("non-finite target", owner, Some(non_finite_target)),
    ] {
        let constraint = Constraint {
            kind: ba_data_abi::blend::pose::COPY_LOCATION,
            data_flags: 7,
            ..Default::default()
        };
        let result = constraints::apply(&constraint, bad_owner, bad_target);
        assert!(
            result.is_err(),
            "constraint {name} with seed {seed} was accepted: {:?}",
            result.ok()
        );
    }
    bad_limit.min = [f32::INFINITY, 0.0, 0.0];
    let result = constraints::apply(&bad_limit, owner, None);
    assert!(
        result.is_err(),
        "non-finite finite limit was accepted: {:?}",
        result.ok()
    );

    let lengths = [0.75f32, 1.25];
    let target = Vec3::new(0.5, 1.0, -0.25);
    let mut chain = [
        Mat4::IDENTITY,
        Mat4::from_translation(Vec3::new(0.0, 0.75, 0.0)),
    ];
    let original = chain;
    assert!(
        ba_anim::ik::solve(&mut chain, &[0.75], target, None, 8).is_err(),
        "mismatched IK lengths accepted"
    );
    assert_eq!(chain, original);
    assert!(
        ba_anim::ik::solve(&mut chain, &[0.75, -1.25], target, None, 8).is_err(),
        "negative IK length accepted"
    );
    assert_eq!(chain, original);
    assert!(
        ba_anim::ik::solve(&mut chain, &[0.75, 0.0], target, None, 8).is_err(),
        "zero IK length accepted"
    );
    assert_eq!(chain, original);
    assert!(
        ba_anim::ik::solve(&mut chain, &[0.75, 1.25], Vec3::NAN, None, 8).is_err(),
        "non-finite IK target accepted"
    );
    assert_eq!(chain, original);
    assert!(
        ba_anim::ik::solve(
            &mut chain,
            &[0.75, 1.25],
            target,
            Some((Vec3::ZERO, f32::INFINITY)),
            8
        )
        .is_err(),
        "non-finite IK pole angle accepted"
    );
    assert_eq!(chain, original);
    assert!(
        ba_anim::ik::solve(
            &mut chain,
            &[0.75, 1.25],
            target,
            Some((Vec3::new(f32::NAN, 0.0, 0.0), 0.0)),
            8
        )
        .is_err(),
        "non-finite IK pole point accepted"
    );
    assert_eq!(chain, original);
    let mut empty: [Mat4; 0] = [];
    assert!(
        ba_anim::ik::solve(&mut empty, &[], target, None, 8).is_err(),
        "empty IK chain accepted"
    );
    let mut degenerate = [Mat4::ZERO, Mat4::IDENTITY];
    let degenerate_original = degenerate;
    assert!(
        ba_anim::ik::solve(&mut degenerate, &lengths, target, None, 8).is_err(),
        "degenerate IK bone basis accepted"
    );
    assert_eq!(degenerate, degenerate_original);

    let armature = ba_data_abi::blend::rig::Armature {
        old: 0,
        name: String::new(),
        flag: 0,
        bones: Vec::new(),
        roots: Vec::new(),
    };
    let pose = Pose {
        channels: vec![PoseChannel {
            name: "MissingBone".to_owned(),
            ..Default::default()
        }],
    };
    let plan = ba_anim::pose::PosePlan::new(armature, 7, &pose);
    assert!(
        plan.is_err(),
        "pose channel referencing a missing bone was accepted"
    );

    static BASE: OnceLock<(Vec<u8>, usize, usize)> = OnceLock::new();
    let (base, block_start, field_offset) = BASE.get_or_init(|| {
        let bytes = Scene::default()
            .encode(Compression::Raw)
            .expect("encode default blend");
        let file = Blend::parse(&bytes).expect("parse default blend");
        let object = file.ids("OB").next().expect("default scene object");
        let field = object
            .field("id.override_library")
            .expect("object ID override_library field");
        let start = file.block(object.old()).expect("object block").start;
        let offset = field.offset();
        (bytes, start, offset)
    });
    let pointer = 0xdead_beef_0000_0000 | (seed & 0xffff_ffff);
    let mut bytes = base.to_vec();
    let offset = *block_start + *field_offset;
    bytes[offset..offset + 8].copy_from_slice(&pointer.to_le_bytes());
    let file = Blend::parse(&bytes).expect("parse blend with malformed override pointer");
    let mut provider: HashMap<String, Vec<u8>> = HashMap::new();
    let graph = LinkedGraph::resolve(&file, ResolveOptions::default(), &mut provider)
        .expect("malformed override must be reported, not fatal");
    assert_eq!(graph.local_overrides(0).count(), 0);
    assert!(
        graph.warnings.iter().any(|warning| matches!(
            &warning.kind,
            LinkedWarningKind::InvalidOverridePointer { pointer: found } if *found == pointer
        )),
        "malformed override pointer was not reported: {:?}",
        graph.warnings
    );
}
