//! Saved-frame world constraints for mesh leaves. Applying a partial stack,
//! reusing an unevaluated constrained target, or moving a parent without
//! recomputing its children would give a different space to later operations.
use super::animation;
use super::rigs::Pose;
use super::{Id, Scene, matrix};
use ba_blend::pose::Constraint;
use ba_blend::{Blend, Value};
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet};

const KIND_DIST_LIMIT: i32 = 14;
const CONSTRAINT_DISABLE: i32 = 1 << 2;
const CONSTRAINT_OFF: i32 = 1 << 9;
const LIMITDIST_USESOFT: i32 = 1 << 0;

pub(super) fn apply(
    blend: &Blend<'_>,
    scene: &mut Scene,
    rigs: &HashMap<u64, Pose>,
    sampled: &animation::Influences,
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
    let empty = HashMap::new();
    for object in owners {
        if parents.contains(&object.old()) {
            continue;
        }
        let key = id(object.old());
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
        let Ok(constraints) = ba_blend::pose::constraints(object) else {
            continue;
        };
        let raw: Vec<_> = object.list("constraints").collect();
        if raw.len() != constraints.len() {
            continue;
        }
        let influences = sampled.get(&object.old()).unwrap_or(&empty);
        let resolve = |c: &Constraint, raw: Value<'_>| {
            if c.kind == KIND_DIST_LIMIT {
                let data = raw.follow("data")?;
                resolve_target(
                    blend,
                    scene,
                    rigs,
                    &id,
                    data.ptr("tar"),
                    data.string("subtarget"),
                    c.head_tail,
                )
            } else {
                resolve_target(blend, scene, rigs, &id, c.target, &c.subtarget, c.head_tail)
            }
        };
        if let Some(pose) = evaluate(&constraints, &raw, influences, initial, resolve)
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

/// Resolve a constraint target to world space. `None` fails closed when a
/// referenced object or bone cannot be evaluated in its authored space.
fn resolve_target(
    blend: &Blend<'_>,
    scene: &Scene,
    rigs: &HashMap<u64, Pose>,
    id: &impl Fn(u64) -> Id,
    target: u64,
    subtarget: &str,
    head_tail: f32,
) -> Option<Option<Mat4>> {
    if target == 0 {
        return Some(None);
    }
    if !subtarget.is_empty() {
        let rig = rigs.get(&target)?;
        let (bone, length) = rig.bones.get(subtarget)?;
        let mut local = *bone;
        if head_tail != 0. {
            local *= Mat4::from_translation(Vec3::new(0., *length * head_tail, 0.));
        }
        return Some(Some(rig.world * local));
    }
    let object = blend.get(target)?;
    if object.ptr("constraints.first") != 0 || object.ptr("parent") != 0 {
        return None;
    }
    Some(Some(matrix(scene.entities.get(&id(target))?.transform)))
}

fn evaluate(
    constraints: &[Constraint],
    raw: &[Value<'_>],
    influences: &HashMap<String, f32>,
    mut pose: Mat4,
    resolve: impl Fn(&Constraint, Value<'_>) -> Option<Option<Mat4>>,
) -> Option<Mat4> {
    for (mut c, raw) in constraints.iter().cloned().zip(raw.iter().copied()) {
        if let Some(&influence) = influences.get(&c.name) {
            if !influence.is_finite() || !(0.0..=1.0).contains(&influence) {
                return None;
            }
            c.influence = influence;
        }
        if c.flags & (CONSTRAINT_DISABLE | CONSTRAINT_OFF) != 0 || c.influence <= 0.0 {
            continue;
        }
        if !c.influence.is_finite() || c.influence > 1.0 {
            return None;
        }
        // The saved-frame bridge works in world space; a partial space stack
        // would need the parent and pose spaces around every constraint.
        if c.owner_space != 0 || c.target_space != 0 {
            return None;
        }
        if c.kind == KIND_DIST_LIMIT {
            let target = resolve(&c, raw)?;
            pose = distance_limit(&c, &raw, pose, target)?;
        } else {
            let target = resolve(&c, raw)?;
            pose = ba_anim::constraints::apply(&c, pose, target).ok()?;
        }
        if !pose.is_finite() {
            return None;
        }
    }
    Some(pose)
}

fn distance_limit(
    c: &Constraint,
    raw: &Value<'_>,
    pose: Mat4,
    target: Option<Mat4>,
) -> Option<Mat4> {
    let data = raw.follow("data")?;
    apply_distance_limit(
        pose,
        target,
        data.int("flag"),
        data.int("mode"),
        data.float("dist"),
        data.float("soft"),
        c.influence,
    )
}

fn apply_distance_limit(
    pose: Mat4,
    target: Option<Mat4>,
    flags: i64,
    mode: i64,
    distance: f32,
    soft: f32,
    influence: f32,
) -> Option<Mat4> {
    if !(0..=2).contains(&mode)
        || !distance.is_finite()
        || distance < 0.0
        || !soft.is_finite()
        || soft < 0.0
        || !influence.is_finite()
        || !(0.0..=1.0).contains(&influence)
    {
        return None;
    }
    let Some(target) = target else {
        return Some(pose);
    };
    let center = target.w_axis.truncate();
    let offset = pose.w_axis.truncate() - center;
    let dist = offset.length();
    if distance == 0.0 {
        return Some(pose);
    }
    let mut sfac = 1.0f32;
    let mut clamp = false;
    match mode {
        0 => {
            if dist >= distance {
                clamp = true;
                if dist != 0.0 {
                    sfac = distance / dist;
                }
            } else if soft > 0.0
                && flags & i64::from(LIMITDIST_USESOFT) != 0
                && dist >= distance - soft
            {
                sfac = soft * (1.0 - (-(dist - distance) / soft).exp()) + distance;
                if dist != 0.0 {
                    sfac /= dist;
                }
                clamp = true;
            }
        }
        1 => {
            if dist <= distance {
                clamp = true;
                if dist != 0.0 {
                    sfac = distance / dist;
                }
            }
        }
        _ => {
            if dist != distance {
                clamp = true;
                if dist != 0.0 {
                    sfac = distance / dist;
                }
            }
        }
    }
    let mut solved = pose;
    if clamp {
        let location = center + offset * sfac;
        solved.w_axis = location.extend(pose.w_axis.w);
    }
    if influence < 1.0 {
        let location = pose
            .w_axis
            .truncate()
            .lerp(solved.w_axis.truncate(), influence);
        let mut blended = pose;
        blended.w_axis = location.extend(pose.w_axis.w);
        Some(blended)
    } else {
        Some(solved)
    }
}

#[cfg(test)]
fn damped_track(pose: Mat4, target: Mat4, track_axis: i32) -> Option<Mat4> {
    let constraint = Constraint {
        kind: ba_blend::pose::DAMPED_TRACK,
        track_axis,
        ..Default::default()
    };
    ba_anim::constraints::apply(&constraint, pose, Some(target)).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};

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
            let constraint = Constraint {
                kind: ba_blend::pose::LIMIT_ROTATION,
                data_flags: 7,
                euler_order: 1,
                min: [-0.45; 3],
                max: [0.45; 3],
                ..Default::default()
            };
            let actual = ba_anim::constraints::apply(&constraint, pose, None).unwrap();
            assert!(actual.abs_diff_eq(expected, 3e-6));
        }
    }

    #[test]
    fn child_of_influence_blends_from_previous_transform() {
        let pose = Mat4::from_translation(Vec3::new(1., 2., 3.));
        let target = Mat4::from_translation(Vec3::new(5., 0., 0.));
        let constraint = Constraint {
            kind: ba_blend::pose::CHILD_OF,
            data_flags: 0x1ff,
            inverse: Mat4::from_translation(Vec3::new(-1., 0., 0.)).to_cols_array_2d(),
            influence: 0.5,
            ..Default::default()
        };
        let actual = ba_anim::constraints::apply(&constraint, pose, Some(target)).unwrap();
        assert!(actual.w_axis.truncate().distance(Vec3::new(3., 2., 3.)) < 1e-5);
    }

    #[test]
    fn distance_limit_modes_and_influence_match_blender() {
        let center = Mat4::from_translation(Vec3::new(2., 3., 4.));
        let pose = Mat4::from_translation(Vec3::new(5., 3., 4.));
        let inside = apply_distance_limit(pose, Some(center), 0, 0, 1.0, 0.0, 1.0).unwrap();
        assert!(inside.w_axis.truncate().distance(Vec3::new(3., 3., 4.)) < 1e-5);
        let half = apply_distance_limit(pose, Some(center), 0, 0, 1.0, 0.0, 0.5).unwrap();
        assert!(half.w_axis.truncate().distance(Vec3::new(4., 3., 4.)) < 1e-5);
        let outside = apply_distance_limit(pose, Some(center), 0, 1, 5.0, 0.0, 1.0).unwrap();
        assert!(outside.w_axis.truncate().distance(Vec3::new(7., 3., 4.)) < 1e-5);
        let inside_kept = apply_distance_limit(pose, Some(center), 0, 0, 5.0, 0.0, 1.0).unwrap();
        assert_eq!(inside_kept, pose);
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
