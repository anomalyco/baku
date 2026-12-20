//! Saved-frame world constraints for mesh leaves. Applying a partial stack,
//! reusing an unevaluated constrained target, or moving a parent without
//! recomputing its children would give a different space to later operations.
use super::rigs::Pose;
use super::{Id, Scene, matrix};
use ba_blend::{Blend, Value};
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::collections::{HashMap, HashSet};

pub(super) fn apply(
    blend: &Blend<'_>,
    scene: &mut Scene,
    rigs: &HashMap<u64, Pose>,
    id: impl Fn(u64) -> Id,
) {
    let mut parents = HashSet::new();
    let mut owners = Vec::new();
    for object in blend.ids("OB") {
        let parent = object.ptr("parent");
        if parent != 0 {
            parents.insert(parent);
        }
        let bone_parented = parent != 0
            && object.int("partype") & 15 == 7
            && !object.string("parsubstr").is_empty();
        if (object.ptr("constraints.first") != 0 || bone_parented)
            && (parent == 0 || bone_parented)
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
        let parent = object.ptr("parent");
        let initial = if parent == 0 {
            initial
        } else {
            let Some(rig) = rigs.get(&parent) else {
                continue;
            };
            let Some((bone, length)) = rig.bones.get(object.string("parsubstr")) else {
                continue;
            };
            let Some(parent_entity) = scene.entities.get(&id(parent)) else {
                continue;
            };
            let authored = matrix(parent_entity.transform);
            if authored.determinant() == 0. {
                continue;
            }
            bone_parented_initial(rig.world, *bone, *length, authored.inverse(), initial)
        };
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

fn bone_parented_initial(
    armature_world: Mat4,
    bone_pose: Mat4,
    bone_length: f32,
    authored_parent_world_inv: Mat4,
    initial: Mat4,
) -> Mat4 {
    armature_world
        * bone_pose
        * Mat4::from_translation(Vec3::new(0., bone_length, 0.))
        * authored_parent_world_inv
        * initial
}

fn damped_track(pose: Mat4, target: Mat4, track_axis: i32) -> Option<Mat4> {
    let constraint = ba_blend::pose::Constraint {
        kind: ba_blend::pose::DAMPED_TRACK,
        track_axis,
        ..Default::default()
    };
    ba_anim::constraints::apply(&constraint, pose, Some(target)).ok()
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
            "bDampTrackConstraint" => {
                let track_axis = data.int("trackflag") as i32;
                pose = damped_track(pose, target(data)?, track_axis)?;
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

    fn mat(rows: [[f32; 4]; 4]) -> Mat4 {
        Mat4::from_cols_array_2d(&std::array::from_fn(|c| {
            std::array::from_fn(|r| rows[r][c])
        }))
    }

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

    #[test]
    fn damped_track_aligns_axis_preserves_transform_and_rejects_invalid_axis() {
        let pose = Mat4::from_scale_rotation_translation(
            Vec3::new(2., 3., 4.),
            Quat::from_rotation_z(0.4),
            Vec3::new(1., 2., 3.),
        );
        let target = Mat4::from_translation(Vec3::new(4., 6., 3.));
        let expected = (target.w_axis.truncate() - pose.w_axis.truncate()).normalize();
        let out = damped_track(pose, target, 1).unwrap();
        assert!(out.y_axis.truncate().normalize().distance(expected) < 1e-5);
        assert!(out.w_axis.truncate().distance(pose.w_axis.truncate()) < 1e-6);
        assert!((out.x_axis.truncate().length() - 2.).abs() < 1e-5);
        assert!((out.z_axis.truncate().length() - 4.).abs() < 1e-5);

        let negative = damped_track(pose, target, 4).unwrap();
        assert!(negative.y_axis.truncate().normalize().distance(-expected) < 1e-5);
        assert!(damped_track(pose, target, 9).is_none());
    }

    #[test]
    fn bone_parented_damped_track_matches_golden_eye_transforms() {
        let rig = Mat4::from_translation(Vec3::new(0., 0., 0.046_296_295));
        let head = mat([
            [0.244_829_54, 0.966_157_3, 0.081_230_775, -0.070_292_81],
            [0.054_831_587, 0.069_849_36, -0.996_049_46, 0.000_344_606_52],
            [-0.968_014_5, 0.248_316_35, -0.035_874_76, 2.017_250_8],
            [0., 0., 0., 1.],
        ]);
        let parent_inv = mat([
            [1., -0., 0., -0.],
            [-0., 0., 1.000_000_1, -2.420_000_3],
            [0., -1., 0., -0.],
            [-0., 0., -0., 1.],
        ]);
        let cases = [
            (
                Vec3::new(0.1, -0.295, 2.27),
                Vec3::new(1.934_832_8, -0.109_502_14, 2.807_142),
                mat([
                    [0.386_780_32, 0.905_215_8, 0.176_026_39, 0.219_692_8],
                    [0.241_066_96, 0.084_994_875, -0.966_779_53, -0.270_544_47],
                    [-0.890_105_25, 0.416_365_44, -0.185_343_31, 2.018_241_6],
                    [0., 0., 0., 1.],
                ]),
            ),
            (
                Vec3::new(-0.1, -0.295, 2.27),
                Vec3::new(-1.598_531_5, 0.472_996_44, 2.963_435_4),
                mat([
                    [-0.106_642_485, -0.856_761_6, 0.504_566_2, 0.170_726_9],
                    [0.564_964_4, 0.365_369_38, 0.739_811_1, -0.281_510_77],
                    [-0.818_194_8, 0.363_957_2, 0.445_075_93, 2.211_844_4],
                    [0., 0., 0., 1.],
                ]),
            ),
        ];
        for (local, target, expected) in cases {
            let initial = rig * parent_inv * Mat4::from_translation(local);
            let base = bone_parented_initial(rig, head, 0.400_000_15, rig.inverse(), initial);
            let actual = damped_track(base, Mat4::from_translation(target), 1).unwrap();
            assert!(
                actual.abs_diff_eq(expected, 1e-5),
                "{actual:?} != {expected:?}"
            );
        }
    }
}
