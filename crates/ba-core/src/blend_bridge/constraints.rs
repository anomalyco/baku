//! Saved-frame world constraints for mesh leaves. Applying a partial stack,
//! reusing an unevaluated constrained target, or moving a parent without
//! recomputing its children would give a different space to later operations.
use super::{Id, Scene, matrix};
use ba_blend::{Blend, Value};
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::collections::HashSet;

pub(super) fn apply(blend: &Blend<'_>, scene: &mut Scene, id: impl Fn(u64) -> Id) {
    let mut parents = HashSet::new();
    let mut owners = Vec::new();
    for object in blend.ids("OB") {
        if object.ptr("parent") != 0 {
            parents.insert(object.ptr("parent"));
        } else if object.ptr("constraints.first") != 0
            && scene
                .entities
                .get(&id(object.old()))
                .is_some_and(|e| e.geometry != [0; 16])
        {
            owners.push(object);
        }
    }
    for object in owners {
        if parents.contains(&object.old()) {
            continue;
        }
        let key = id(object.old());
        let target = |data: Value<'_>| {
            let addr = data.ptr("tar");
            let obj = blend.get(addr)?;
            if !data.string("subtarget").is_empty()
                || obj.ptr("constraints.first") != 0
                || obj.ptr("parent") != 0
            {
                return None;
            }
            Some(matrix(scene.entities.get(&id(addr))?.transform))
        };
        let initial = matrix(scene.entities[&key].transform);
        if let Some(pose) = evaluate(object, initial, target)
            && pose.is_finite()
            && pose.determinant() != 0.
        {
            let cols = pose.to_cols_array_2d();
            scene.entities.get_mut(&key).unwrap().transform =
                std::array::from_fn(|i| cols[i % 4][i / 4]);
        }
    }
}

fn evaluate(
    object: Value<'_>,
    mut pose: Mat4,
    target: impl Fn(Value<'_>) -> Option<Mat4>,
) -> Option<Mat4> {
    for c in object.list("constraints") {
        // CONSTRAINT_DISABLE | CONSTRAINT_OFF
        if c.int("flag") & ((1 << 2) | (1 << 9)) != 0 || c.float("enforce") == 0. {
            continue;
        }
        if c.float("enforce") != 1. || c.int("ownspace") != 0 || c.int("tarspace") != 0 {
            return None;
        }
        let data = c.follow("data")?;
        let flags = data.int("flag");
        match data.ty() {
            // All nine channels, with an already computed inverse.
            "bChildOfConstraint" if flags == 0x1ff => {
                let inv = Mat4::from_cols_array(&data.floats("invmat"));
                pose = target(data)? * inv * pose;
            }
            "bDistLimitConstraint" if flags == 0 && data.int("mode") == 0 => {
                let distance = data.float("dist");
                if distance > 0. {
                    let center = target(data)?.w_axis.truncate();
                    let delta = pose.w_axis.truncate() - center;
                    pose.w_axis = (center + delta.clamp_length_max(distance)).extend(1.);
                }
            }
            "bRotLimitConstraint" if data.int("euler_order") == 1 && flags & !7 == 0 => {
                let min = Vec3::new(data.float("xmin"), data.float("ymin"), data.float("zmin"));
                let max = Vec3::new(data.float("xmax"), data.float("ymax"), data.float("zmax"));
                pose = limit_xyz(pose, flags, min, max)?;
            }
            _ => return None,
        }
    }
    Some(pose)
}

fn limit_xyz(pose: Mat4, flags: i64, min: Vec3, max: Vec3) -> Option<Mat4> {
    use std::f32::consts::FRAC_PI_2;
    if pose.determinant() <= 0. {
        return None;
    }
    let (scale, rot, loc) = pose.to_scale_rotation_translation();
    if !Mat4::from_scale_rotation_translation(scale, rot, loc).abs_diff_eq(pose, 1e-5) {
        return None;
    }
    // Blender's XYZ order is extrinsic. Restrict to the principal octant
    // where decomposition and clamping don't cross an Euler wrap.
    let (z, y, x) = rot.to_euler(EulerRot::ZYX);
    let mut angles = [x, y, z];
    for i in 0..3 {
        if angles[i].abs() >= FRAC_PI_2 {
            return None;
        }
        if flags & (1 << i) != 0 {
            if !(min[i] >= -FRAC_PI_2 && min[i] <= max[i] && max[i] <= FRAC_PI_2) {
                return None;
            }
            angles[i] = angles[i].clamp(min[i], max[i]);
        }
    }
    let [x, y, z] = angles;
    Some(Mat4::from_scale_rotation_translation(
        scale,
        Quat::from_euler(EulerRot::ZYX, z, y, x),
        loc,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_xyz_limits_preserve_scale_and_translation() {
        let mut state = 0xc78a_0273u32;
        let mut scalar = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8_388_608. - 1.
        };
        for _ in 0..1024 {
            let xyz = [scalar(), scalar(), scalar()];
            let rotation = |[x, y, z]: [f32; 3]| {
                Mat4::from_rotation_z(z) * Mat4::from_rotation_y(y) * Mat4::from_rotation_x(x)
            };
            let scale = Mat4::from_scale(Vec3::new(2. + scalar(), 2. + scalar(), 2. + scalar()));
            let translate = Mat4::from_translation(Vec3::new(scalar(), scalar(), scalar()));
            let pose = translate * rotation(xyz) * scale;
            let expected = translate * rotation(xyz.map(|a| a.clamp(-0.45, 0.45))) * scale;
            let actual = limit_xyz(pose, 7, Vec3::splat(-0.45), Vec3::splat(0.45)).unwrap();
            assert!(actual.abs_diff_eq(expected, 3e-6));
        }
        assert!(limit_xyz(Mat4::from_rotation_y(2.), 7, Vec3::ZERO, Vec3::ONE).is_none());
    }
}
