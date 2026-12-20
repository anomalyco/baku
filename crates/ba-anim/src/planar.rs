//! The planar specialization of Blender's selectively damped least-squares
//! IK step. A fully converged law-of-cosines solution can differ from Blender's
//! stopping point by more than 1e-4 even for a reachable two-segment limb.
use glam::{DVec2, Mat4, Vec3};
use std::f64::consts::FRAC_PI_4;

fn angles(lengths: DVec2, distance: f64, mut angles: DVec2, iterations: usize) -> DVec2 {
    // In the pole plane the two nonzero singular channels are the two
    // eigenvectors of J^T J. Units cancel between J and the position error.
    let clamp = (lengths.x + lengths.y) * 0.25;
    for iteration in 0..iterations {
        let tip = DVec2::from_angle(angles.y) * lengths.y;
        let end = DVec2::from_angle(angles.x) * lengths.x + tip;
        let error = (DVec2::new(distance, 0.0) - end).clamp_length_max(clamp);
        let a = end.perp();
        let b = tip.perp();
        let phi = 0.5 * (2.0 * a.dot(b)).atan2(a.length_squared() - b.length_squared());
        let axis = DVec2::from_angle(phi);
        let mut update = DVec2::ZERO;
        for v in [axis, axis.perp()] {
            let col = a * v.x + b * v.y;
            let sigma = col.length();
            if sigma <= 1e-10 {
                continue;
            }
            let bound = v.x.abs() * a.length() + v.y.abs() * b.length();
            let gamma = FRAC_PI_4 * (sigma / bound).min(1.0);
            let step = v * (col.dot(error) / (sigma * sigma));
            let peak = step.abs().max_element();
            update += step
                * if peak > gamma {
                    0.8 * gamma / peak
                } else {
                    0.8
                };
        }
        let peak = update.abs().max_element();
        if peak > FRAC_PI_4 {
            update *= FRAC_PI_4 / (FRAC_PI_4 + peak)
        }
        angles += DVec2::new(update.x, update.x + update.y);
        if iteration > 10 && peak < 1e-3 {
            break;
        }
    }
    angles
}

/// A connected, pre-bent chain with a shared local X hinge and pole up
/// along ±Z stays planar under the position task. Other configurations
/// use the general IK solver.
pub(super) fn solve(
    chain: &mut [Mat4],
    lengths: &[f32],
    target: Vec3,
    pole: Option<(Vec3, f32)>,
    iterations: usize,
) -> bool {
    let ([root, tip], [a, b], Some((pole, angle))) = (chain, lengths, pole) else {
        return false;
    };
    if !(1..=10000).contains(&iterations)
        || !angle.is_finite()
        || angle.cos().abs() > 1e-6
        || *a <= 0.0
        || *b <= 0.0
    {
        return false;
    }
    // The hinge reconstruction uses a right-handed orthogonal frame.
    // Preserve mirrored or sheared inputs via the general solver instead.
    for m in [&*root, &*tip] {
        let x = m.x_axis.truncate().normalize_or_zero();
        let y = m.y_axis.truncate().normalize_or_zero();
        let z = m.z_axis.truncate().normalize_or_zero();
        if x.cross(y).dot(z) < 0.999999
            || x.dot(y).abs() > 1e-4
            || x.dot(z).abs() > 1e-4
            || y.dot(z).abs() > 1e-4
        {
            return false;
        }
    }
    let x = root.x_axis.truncate().normalize_or_zero();
    if x.dot(tip.x_axis.truncate().normalize_or_zero()) < 0.999999 {
        return false;
    }
    let start = root.w_axis.truncate();
    let dir_a = root.y_axis.truncate().normalize_or_zero();
    let dir_b = tip.y_axis.truncate().normalize_or_zero();
    if (start + dir_a * *a).distance(tip.w_axis.truncate()) > 1e-5
        || dir_a.cross(dir_b).length_squared() < 1e-10
    {
        return false;
    }
    let Some(rest_dir) = (dir_a * *a + dir_b * *b).try_normalize() else {
        return false;
    };
    let rest_z = x.cross(rest_dir);
    let delta = target - start;
    let Some(e) = delta.try_normalize() else {
        return false;
    };
    let Some(hinge) = e.cross(pole - start).try_normalize() else {
        return false;
    };
    // The projected pole-up vector reverses when an overfolded longer
    // distal bone puts the initial tip behind the first segment.
    let alignment = dir_a.dot(rest_dir);
    if alignment.abs() < 1e-6 {
        return false;
    }
    let hinge = hinge * (angle.sin() * alignment).signum();
    let z = hinge.cross(e);
    let initial = |y: Vec3| f64::from(y.dot(rest_z)).atan2(f64::from(y.dot(rest_dir)));
    let result = angles(
        DVec2::new((*a).into(), (*b).into()),
        delta.length().into(),
        DVec2::new(initial(dir_a), initial(dir_b)),
        iterations,
    );
    let rotate = |m: &mut Mat4, angle: f64| {
        let (sin, cos) = (angle as f32).sin_cos();
        let y = e * cos + z * sin;
        m.x_axis = (hinge * m.x_axis.truncate().length()).extend(0.0);
        m.y_axis = (y * m.y_axis.truncate().length()).extend(0.0);
        m.z_axis = (hinge.cross(y) * m.z_axis.truncate().length()).extend(0.0);
        y
    };
    let direction = rotate(root, result.x);
    rotate(tip, result.y);
    tip.w_axis = (start + direction * *a).extend(1.);
    true
}
