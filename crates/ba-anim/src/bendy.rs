//! Automatic, connected B-Bone handles and rest-space mapping.
//! Expand a group weight into adjacent spline rings at bind time. The GPU
//! consumes ordinary palette indices, without another vertex pass.
mod handles;
use crate::rig::matrix::{invert_m4_m4, mul_m4_m4m4};
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::rig::Armature;
use glam::{Mat4, Quat, Vec3};

const CONNECTED: i32 = 1 << 4;

pub(super) struct Segments {
    ranges: Vec<(usize, usize)>,
    handles: std::collections::HashMap<usize, handles::Handles>,
    rest: Vec<Mat4>,
    inverse: Vec<Mat4>,
}

// Keep sub-milliradian bends that a near-parallel arc shortcut would drop.
fn align_y(axis: Vec3) -> Quat {
    let q = Quat::from_xyzw(axis.z, 0., -axis.x, 1. + axis.y);
    if q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::from_rotation_z(std::f32::consts::PI)
    }
}

fn roll(m: Mat4, axis: Vec3) -> f32 {
    let swing = align_y(axis);
    // Extract twist after removing the tangent frame. Converting the
    // whole sheared matrix to a quaternion first loses part of the roll.
    let relative = Mat4::from_quat(swing.conjugate()) * m;
    let mut q = relative.to_scale_rotation_translation().1;
    if q.w < 0. {
        q = -q;
    }
    2. * q.y.atan2(q.w)
}

// BKE ease_handle_axis fades towards the second derivative when the
// handle is shorter than 10% of it. In particular zero ease does not
// imply a straight joint when the opposite control point is off-axis.
fn endpoint(first: Vec3, second: Vec3) -> Vec3 {
    let d = second.length_squared();
    let mut axis = first;
    if d > 0. {
        let ratio = first.length_squared() / d;
        if ratio < 0.01 {
            axis += second * (0.1 - ratio.sqrt());
        }
    }
    axis.try_normalize().unwrap_or(Vec3::Y)
}

fn spline(
    arm: &Armature,
    pose: &[Mat4],
    i: usize,
    count: usize,
    ease: [f32; 2],
) -> Result<Vec<Mat4>> {
    let b = &arm.bones[i];
    let matrix = pose[i];
    ensure!(
        matrix.determinant().abs() > 1e-20 && b.length > 0.,
        "singular bendy bone"
    );
    // A non-uniformly scaled pose is fitted in the normalized bone
    // frame at the scaled length. Restore the scale on the right of
    // every segment, including its endpoints (BKE armature.cc).
    let size = Vec3::new(
        matrix.x_axis.truncate().length(),
        matrix.y_axis.truncate().length(),
        matrix.z_axis.truncate().length(),
    );
    let scale = if (size.x - size.y).abs() > 1e-6 || (size.y - size.z).abs() > 1e-6 {
        size
    } else {
        Vec3::ONE
    };
    let length = b.length * scale.y;
    let frame = matrix * Mat4::from_scale(scale.recip());
    let inv = frame.inverse();
    let end = Vec3::Y * length;
    let mut a = Vec3::Y;
    let mut z = Vec3::Y;
    let (mut r0, mut r1) = (0., 0.);
    if b.flag & CONNECTED != 0
        && let Some(parent) = b.parent
    {
        let prev = inv * pose[parent];
        ensure!(prev.determinant().abs() > 1e-20, "singular previous handle");
        let joint = arm.bones[parent].segments > 1;
        a = ((if joint { end } else { Vec3::ZERO }) - prev.w_axis.truncate())
            .try_normalize()
            .unwrap_or(Vec3::Y);
        if !joint {
            r0 = roll(prev, a);
        }
    }
    if let Some(&child) = b
        .children
        .iter()
        .find(|&&j| arm.bones[j].flag & CONNECTED != 0)
    {
        let next = inv * pose[child];
        ensure!(next.determinant().abs() > 1e-20, "singular next handle");
        let c = &arm.bones[child];
        let tail = next.transform_point3(Vec3::Y * c.length);
        z = (tail - if c.segments > 1 { Vec3::ZERO } else { end })
            .try_normalize()
            .unwrap_or(Vec3::Y);
        r1 = roll(next, z);
    }
    let cos = a.dot(z).clamp(-1., 1.);
    let radius = length / (1.5 * (1. + ((1. + cos) * 0.5).sqrt()));
    let p = a * (radius * ease[0]);
    let q = end - z * (radius * ease[1]);
    let eval = |t: f32| {
        let mid = p.lerp(q, t);
        let left = (p * t).lerp(mid, t);
        let right = mid.lerp(q.lerp(end, t), t);
        (
            left.lerp(right, t),
            (right - left).try_normalize().unwrap_or(Vec3::Y),
        )
    };
    // Equal arc length with Blender's 32-subdivision reference polyline.
    let mut distances = [0f32; 33];
    let mut prev = Vec3::ZERO;
    for j in 1..=32 {
        let point = eval(j as f32 / 32.).0;
        distances[j] = distances[j - 1] + point.distance(prev);
        prev = point;
    }
    let mut out = Vec::with_capacity(count + 1);
    for j in 0..=count {
        let fraction = j as f32 / count as f32;
        let d = distances[32] * fraction;
        let hi = distances.partition_point(|&v| v < d).clamp(1, 32);
        let span = distances[hi] - distances[hi - 1];
        let t = (hi as f32 - (distances[hi] - d) / span.max(f32::MIN_POSITIVE)) / 32.;
        let (point, axis) = if j == 0 {
            (Vec3::ZERO, endpoint(p, q - 2. * p))
        } else if j == count {
            (end, endpoint(end - q, (q - p) - (end - q)))
        } else {
            eval(t)
        };
        let rotation = align_y(axis) * Quat::from_rotation_y(r0 + (r1 - r0) * fraction);
        out.push(
            frame * Mat4::from_rotation_translation(rotation, point) * Mat4::from_scale(scale),
        );
    }
    ensure!(
        out.iter().all(|m| m.is_finite()),
        "invalid bendy bone transform"
    );
    Ok(out)
}

impl Segments {
    pub fn new(
        arm: &Armature,
        data: ba_data_abi::blend::Value<'_>,
        owner: ba_data_abi::blend::Value<'_>,
    ) -> Result<Self> {
        let mut handles = std::collections::HashMap::new();
        let mut channels = std::collections::HashMap::new();
        if arm.bones.iter().any(|b| b.segments > 1)
            && let Some(pose) = owner.follow("pose")
        {
            for channel in pose.list("chanbase") {
                channels.insert(channel.string("name"), channel);
            }
        }
        let mut rest: Vec<_> = arm
            .bones
            .iter()
            .map(|b| Mat4::from_cols_array_2d(&b.rest))
            .collect();
        let mut ranges = Vec::new();
        for (i, b) in arm.bones.iter().enumerate() {
            if b.segments > 1 {
                let n = (b.segments as usize).min(32);
                ranges.push((rest.len(), n));
                let bone = data
                    .get(b.old)
                    .filter(|v| v.ty() == "Bone")
                    .context("missing B-Bone data")?;
                let mut settings =
                    handles::Handles::read(bone, channels.get(b.name.as_str()).copied(), &b.name)?;
                let rings = spline(arm, &rest, i, n, settings.rest)?;
                settings.bind(&rings)?;
                handles.insert(i, settings);
                rest.extend(rings);
            } else {
                ranges.push((i, 0))
            }
        }
        // A bone's deform matrix is Blender's pose_mat * inverse(arm_mat).
        let bones = arm.bones.len();
        let inverse = rest
            .iter()
            .enumerate()
            .map(|(i, m)| {
                (i < bones)
                    .then(|| invert_m4_m4(*m))
                    .flatten()
                    .unwrap_or_else(|| m.inverse())
            })
            .collect();
        Ok(Self {
            ranges,
            handles,
            rest,
            inverse,
        })
    }

    pub fn enabled(&self) -> bool {
        self.rest.len() != self.ranges.len()
    }
    pub fn rest(&self) -> &[Mat4] {
        &self.rest
    }
    pub fn split(
        &self,
        arm: &Armature,
        to_armature: Mat4,
        basis: &[Vec3],
        weights: &mut [Vec<(u32, f32)>],
    ) {
        for (&point, entries) in basis.iter().zip(weights) {
            let co = to_armature.transform_point3(point);
            let mut out = Vec::new();
            for &(i, w) in entries.iter() {
                let (start, n) = self.ranges[i as usize];
                if n == 0 {
                    out.push((i, w));
                    continue;
                }
                let index = if let Some(mapping) = &self.handles[&(i as usize)].mapping {
                    mapping.index(co)
                } else {
                    let y = self.inverse[i as usize].transform_point3(co).y;
                    (y / arm.bones[i as usize].length).clamp(0., 1.) * n as f32
                };
                let lower = (index as usize).min(n - 1);
                let frac = index - lower as f32;
                out.push(((start + lower) as u32, w * (1. - frac)));
                out.push(((start + lower + 1) as u32, w * frac));
            }
            *entries = out;
        }
    }
    pub fn matrices(
        &self,
        arm: &Armature,
        bones: &[Mat4],
        values: &crate::action::Values,
    ) -> Result<Vec<Mat4>> {
        let mut palette = Vec::with_capacity(self.rest.len());
        palette.extend(
            bones
                .iter()
                .zip(&self.inverse)
                .map(|(&bone, &inv)| mul_m4_m4m4(bone, inv)),
        );
        if self.enabled() {
            for (i, &(start, n)) in self.ranges.iter().enumerate() {
                if n == 0 {
                    continue;
                }
                let segments = spline(arm, bones, i, n, self.handles[&i].sample(values))?;
                palette.extend(
                    segments
                        .iter()
                        .zip(&self.inverse[start..])
                        .map(|(&m, &inv)| m * inv),
                );
            }
        }
        Ok(palette)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_ease_follows_the_next_control_point() {
        let tangent = Vec3::new(1., 2., 0.);
        assert!(endpoint(Vec3::ZERO, tangent).abs_diff_eq(tangent.normalize(), 1e-6));
    }
}
