//! B-Bone handle lengths and curved rest-space binding. Plane search and
//! smoothing follow Blender BKE armature.cc (B-Bone vertex mapping, #110758).
use crate::action::Values;
use anyhow::{Result, ensure};
use glam::{Mat4, Vec3};

pub(super) struct Handles {
    pub rest: [f32; 2],
    offsets: [f32; 2],
    paths: [(String, i32); 2],
    curved: bool,
    pub mapping: Option<Mapping>,
}
impl Handles {
    pub fn read(
        bone: ba_data_abi::blend::Value<'_>,
        channel: Option<ba_data_abi::blend::Value<'_>>,
        name: &str,
    ) -> Result<Self> {
        let rest = ["ease1", "ease2"].map(|key| bone.field(key).map_or(1., |v| v.float("")));
        let offsets = ["ease1", "ease2"].map(|key| channel.map_or(0., |c| c.float(key)));
        ensure!(
            rest.into_iter().chain(offsets).all(f32::is_finite),
            "invalid B-Bone ease"
        );
        Ok(Self {
            rest,
            offsets,
            paths: ["easein", "easeout"]
                .map(|key| (format!("pose.bones[{name:?}].bbone_{key}"), 0)),
            curved: bone.int("bbone_mapping_mode") == 1,
            mapping: None,
        })
    }
    pub fn sample(&self, values: &Values) -> [f32; 2] {
        std::array::from_fn(|i| {
            self.rest[i]
                + values
                    .get(&self.paths[i])
                    .copied()
                    .unwrap_or(self.offsets[i])
        })
    }
    pub fn bind(&mut self, rings: &[Mat4]) -> Result<()> {
        if self.curved {
            self.mapping = Some(Mapping::new(rings)?);
        }
        Ok(())
    }
}

pub(super) struct Mapping {
    planes: Vec<(Vec3, f32)>,
    inverse_length: f32,
    widths: Vec<f32>,
}
impl Mapping {
    fn new(rings: &[Mat4]) -> Result<Self> {
        let n = rings.len() - 1;
        let points: Vec<_> = rings.iter().map(|m| m.w_axis.truncate()).collect();
        let length: f32 = points.windows(2).map(|p| p[0].distance(p[1])).sum();
        let chord = points[0].distance(points[n]);
        ensure!(
            length.is_finite() && chord > 0. && length > 0.,
            "invalid B-Bone rest curve"
        );
        let planes = rings
            .iter()
            .zip(points)
            .map(|(m, p)| {
                let normal = m.y_axis.truncate().normalize();
                (normal, normal.dot(p))
            })
            .collect();
        let depth = (n + 2).next_power_of_two().ilog2() as usize;
        let radius = n as f32 * chord / length * 0.222;
        let ratio = radius.max(1.).powf(1. / (depth - 1) as f32);
        let widths = (0..depth)
            .map(|d| n as f32 / radius * ratio.powi(d as i32))
            .collect();
        Ok(Self {
            planes,
            inverse_length: length.recip(),
            widths,
        })
    }
    pub fn index(&self, p: Vec3) -> f32 {
        let count = self.planes.len() - 1;
        let mut path = [(0, 0.); 6]; // ceil(log2(32 segments + two end intervals))
        let (mut lo, mut hi) = (-1, count as i32 + 1);
        let (mut left, mut right) = (0., 0.);
        let (mut depth, mut bias) = (0, 0);
        while hi - lo > 1 {
            let mid = (lo + hi + bias) / 2;
            let (normal, offset) = self.planes[mid as usize];
            let distance = normal.dot(p) - offset;
            path[depth] = (mid, distance);
            depth += 1;
            if distance < 0. {
                hi = mid;
                right = -distance;
                bias = 1;
            } else {
                lo = mid;
                left = distance;
                bias = 0;
            }
        }
        let scale = 1. / count as f32;
        let mut t = if hi == 0 {
            0.
        } else if lo == count as i32 {
            1.
        } else {
            (lo as f32 + left / (left + right)) * scale
        };
        for (d, &(plane, distance)) in path[..depth].iter().enumerate().rev() {
            let ideal = distance * self.inverse_length;
            let origin = plane as f32 * scale;
            let gap = (t - origin).abs() - ideal.abs();
            let proximity = 1. - ideal.abs() * self.widths[d];
            if gap > 0. && proximity > 0. {
                let blend = 3. * gap / (3. * gap + ideal.abs()) * 8. * proximity * proximity
                    / (7. * proximity + 1.);
                t += (origin + ideal - t) * blend;
            }
        }
        t.clamp(0., 1.) * count as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn straight_limit_and_end_clamps() -> Result<()> {
        for n in 2..=32 {
            let rings: Vec<_> = (0..=n)
                .map(|i| Mat4::from_translation(Vec3::Y * (i as f32 / n as f32)))
                .collect();
            let m = Mapping::new(&rings)?;
            for step in -2..=66 {
                let y = step as f32 / 64.;
                let actual = m.index(Vec3::new(0.31, y, 0.77));
                assert!((actual - y.clamp(0., 1.) * n as f32).abs() < 1e-5);
            }
        }
        Ok(())
    }
}
