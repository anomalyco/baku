//! Armature bones at rest and in the pose the document stores.
use ba_data_abi::blend::{Blend, Value, rig::Bone as Record};
use glam::{DMat4, DQuat, DVec3, DVec4};
use std::collections::HashMap;

const ARM_RESTPOS: i64 = 1;
/// The bone's head is locked to its parent's tail: its stored location is not used.
const BONE_CONNECTED: i32 = 1 << 4;
/// The bone keeps its rest orientation whatever its parent's rotation.
const BONE_HINGE: i32 = 1 << 9;
const BONE_NO_DEFORM: i32 = 1 << 12;
/// The bone's location is along the armature's axes, not its own.
const BONE_NO_LOCAL_LOCATION: i32 = 1 << 22;
/// The scale inheritance that multiplies the parent's matrix in as it is.
const INHERIT_FULL: i32 = 0;

pub(super) struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub deform: bool,
    pub length: f64,
    /// Armature-space rest matrix.
    pub rest: DMat4,
    /// The channel's own location, rotation and scale.
    pub basis: DMat4,
    /// Armature-space matrix after the channels of the bone and its ancestors.
    pub posed: DMat4,
    /// Whether `posed` is the stored pose: not for a bone that takes its
    /// parent's scale in another way than whole, nor for one below it.
    pub solved: bool,
}

pub(super) struct Skeleton {
    pub rest_position: bool,
    /// Parents before children.
    pub bones: Vec<Bone>,
}

impl Skeleton {
    pub fn bone(&self, name: &str) -> Option<&Bone> {
        self.bones.iter().find(|bone| bone.name == name)
    }
}

/// One stored pose channel, as its record holds it: a number that is not
/// finite is kept, so that the bone it poses shows.
#[derive(Clone)]
pub(super) struct Channel {
    pub location: [f32; 3],
    pub euler: [f32; 3],
    /// w, x, y, z.
    pub quaternion: [f32; 4],
    pub axis: [f32; 3],
    pub angle: f32,
    /// Below zero an axis and angle, zero a quaternion, else an Euler order.
    pub mode: i64,
    pub scale: [f32; 3],
    /// Whether a constraint, IK included, also poses the bone.
    pub constrained: bool,
}

// The channels of an armature object by bone, each read on its own: one
// that holds no number, or a constraint of a kind or space unknown here,
// says nothing about the others. Of two for one bone the first counts.
fn channels(object: Value<'_>) -> HashMap<String, Channel> {
    let mut out = HashMap::new();
    let stored = object
        .follow("pose")
        .filter(|pose| pose.ty() == "bPose")
        .into_iter()
        .flat_map(|pose| pose.list("chanbase"))
        .filter(|channel| channel.ty() == "bPoseChannel");
    for record in stored {
        // The member is `scale` in newer files and `size` in older ones.
        let scale = if record.field("scale").is_some() {
            "scale"
        } else {
            "size"
        };
        out.entry(record.string("name").to_owned())
            .or_insert_with(|| Channel {
                location: record.floats("loc"),
                euler: record.floats("eul"),
                quaternion: record.floats("quat"),
                axis: record.floats("rotAxis"),
                angle: record.float("rotAngle"),
                mode: record.int("rotmode"),
                scale: record.floats(scale),
                constrained: record
                    .list("constraints")
                    .any(|constraint| constraint.ty() == "bConstraint"),
            });
    }
    out
}

fn basis(channel: Option<&Channel>) -> DMat4 {
    let Some(channel) = channel else {
        return DMat4::IDENTITY;
    };
    let finite = |values: &[f32]| values.iter().all(|value| value.is_finite());
    // Only what the rotation mode reads has to be a number.
    let turned = match channel.mode {
        0 => finite(&channel.quaternion),
        mode if mode < 0 => finite(&channel.axis) && channel.angle.is_finite(),
        _ => finite(&channel.euler),
    };
    if !turned || !finite(&channel.location) || !finite(&channel.scale) {
        return DMat4::NAN;
    }
    let rotation = match channel.mode {
        0 => {
            let [w, x, y, z] = channel.quaternion.map(f64::from);
            let q = DQuat::from_xyzw(x, y, z, w);
            if q.length_squared() > 0. {
                q.normalize()
            } else {
                DQuat::IDENTITY
            }
        }
        mode if mode < 0 => DVec3::from(channel.axis.map(f64::from))
            .try_normalize()
            .map_or(DQuat::IDENTITY, |axis| {
                DQuat::from_axis_angle(axis, f64::from(channel.angle))
            }),
        mode => {
            // XYZ, XZY, YXZ, YZX, ZXY, ZYX: the first axis turns first.
            let order = match mode {
                1 => [0, 1, 2],
                2 => [0, 2, 1],
                3 => [1, 0, 2],
                4 => [1, 2, 0],
                5 => [2, 0, 1],
                _ => [2, 1, 0],
            };
            let turn = |axis: usize| {
                DQuat::from_axis_angle(DVec3::AXES[axis], f64::from(channel.euler[axis]))
            };
            turn(order[2]) * turn(order[1]) * turn(order[0])
        }
    };
    DMat4::from_scale_rotation_translation(
        DVec3::from(channel.scale.map(f64::from)),
        rotation,
        DVec3::from(channel.location.map(f64::from)),
    )
}
// A bone's armature-space matrix from its channel and its parent's pose. A
// connected bone has no location of its own; a hinge keeps the parent's
// rest orientation, with the parent's posed scale on its axes; location is
// taken along the bone's own axes unless the bone says otherwise.
fn compose(flag: i32, rest: DMat4, basis: DMat4, parent: Option<&Bone>) -> DMat4 {
    let mut channel = basis;
    if flag & BONE_CONNECTED != 0 {
        channel.w_axis = DVec4::W;
    }
    let location = channel.w_axis.truncate();
    let unrotated = |m: DMat4, origin: DVec3| {
        DMat4::from_cols(
            m.x_axis.truncate().extend(0.),
            m.y_axis.truncate().extend(0.),
            m.z_axis.truncate().extend(0.),
            origin.extend(1.),
        )
    };
    let (oriented, placed) = match parent {
        None if flag & BONE_NO_LOCAL_LOCATION != 0 => {
            (rest, unrotated(DMat4::IDENTITY, rest.w_axis.truncate()))
        }
        None => (rest, rest),
        Some(parent) => {
            let offset = parent.rest.inverse() * rest;
            let followed = parent.posed * offset;
            let oriented = if flag & BONE_HINGE == 0 {
                followed
            } else {
                let size = |axis: DVec4| axis.truncate().length();
                let mut kept = parent.rest;
                kept.x_axis *= DVec3::splat(size(parent.posed.x_axis)).extend(1.);
                kept.y_axis *= DVec3::splat(size(parent.posed.y_axis)).extend(1.);
                kept.z_axis *= DVec3::splat(size(parent.posed.z_axis)).extend(1.);
                kept * offset
            };
            let placed = if flag & BONE_NO_LOCAL_LOCATION != 0 {
                unrotated(
                    parent.posed,
                    parent.posed.transform_point3(offset.w_axis.truncate()),
                )
            } else {
                followed
            };
            (oriented, placed)
        }
    };
    let mut posed = oriented * channel;
    posed.w_axis = placed.transform_point3(location).extend(posed.w_axis.w);
    posed
}

// The bones of an armature, parents first, posed by `channel`.
fn solve<'a>(
    records: &[Record],
    channel: impl Fn(&str) -> Option<&'a Channel>,
    rest_position: bool,
) -> Vec<Bone> {
    let mut bones: Vec<Bone> = Vec::with_capacity(records.len());
    for record in records {
        let rest = DMat4::from_cols_array_2d(&record.rest.map(|column| column.map(f64::from)));
        let basis = basis(channel(&record.name));
        let parent = record.parent.filter(|&parent| parent < bones.len());
        let above = parent.map(|parent| &bones[parent]);
        let posed = if rest_position {
            rest
        } else {
            compose(record.flag, rest, basis, above)
        };
        let solved = rest_position
            || (above.is_none_or(|parent| parent.solved)
                && (parent.is_none() || record.inherit_scale_mode == INHERIT_FULL));
        bones.push(Bone {
            name: record.name.clone(),
            parent,
            deform: record.flag & BONE_NO_DEFORM == 0,
            length: f64::from(record.length),
            rest,
            basis,
            posed,
            solved,
        });
    }
    bones
}

/// The bones of an armature object. Channels are applied down the
/// hierarchy as stored; animation, constraints and IK are not solved here,
/// and [`driven`] tells when they would have to be.
pub(super) fn skeleton(file: &Blend<'_>, object: Value<'_>) -> Option<Skeleton> {
    let data = object
        .follow("data")
        .filter(|data| data.ty() == "bArmature")?;
    let armature = file
        .armatures()
        .find(|armature| armature.old == data.old())?;
    let rest_position = data.int("flag") & ARM_RESTPOS != 0;
    let channels = channels(object);
    Some(Skeleton {
        rest_position,
        bones: solve(&armature.bones, |name| channels.get(name), rest_position),
    })
}

/// What moves the bones of an armature besides its stored channels.
pub(super) struct Driven {
    /// An action, an NLA track or a driver addresses a pose bone.
    pub animated: bool,
    /// The bones with constraints, IK included.
    pub constrained: Vec<String>,
}

/// Why the stored channels are not the pose the scene evaluates, if they
/// are not. A curve that cannot be read counts as one that moves a bone.
pub(super) fn driven(object: Value<'_>) -> Option<Driven> {
    let poses = |path: &str| path.starts_with("pose.bones[");
    let animated = object.follow("adt").is_some_and(|data| {
        data.list("nla_tracks").next().is_some()
            || data.list("drivers").any(|curve| {
                ba_data_abi::blend::rig::driver_curve(curve).is_none_or(|curve| poses(curve.path()))
            })
            || data.follow("action").is_some_and(|action| {
                ba_data_abi::blend::rig::action(action)
                    .is_none_or(|action| action.all_fcurves().any(|curve| poses(curve.path())))
            })
    });
    let mut constrained: Vec<String> = channels(object)
        .into_iter()
        .filter(|(_, channel)| channel.constrained)
        .map(|(bone, _)| bone)
        .collect();
    constrained.sort_unstable();
    (animated || !constrained.is_empty()).then_some(Driven {
        animated,
        constrained,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// An upright bone of unit length with its head at `head`, in armature space.
    pub(in super::super) fn record(name: &str, parent: Option<usize>, head: [f32; 3]) -> Record {
        // Bone Y is the armature's Z.
        let rest = [
            [1., 0., 0., 0.],
            [0., 0., 1., 0.],
            [0., -1., 0., 0.],
            [head[0], head[1], head[2], 1.],
        ];
        Record {
            old: 0,
            name: name.into(),
            parent,
            parent_old: 0,
            children: vec![],
            head,
            tail: [head[0], head[1], head[2] + 1.],
            roll: 0.,
            arm_head: head,
            arm_tail: [head[0], head[1], head[2] + 1.],
            arm_roll: 0.,
            rest,
            bone_mat: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            length: 1.,
            flag: 0,
            segments: 1,
            inherit_scale_mode: INHERIT_FULL,
        }
    }

    /// A bone's channel: its name, location, XYZ Euler angles and scale.
    pub(in super::super) type Stored<'a> = (&'a str, [f32; 3], [f32; 3], [f32; 3]);

    /// `records` posed by `channels`.
    pub(in super::super) fn posed(records: &[Record], channels: &[Stored<'_>]) -> Vec<Bone> {
        let channels: HashMap<&str, Channel> = channels
            .iter()
            .map(|(name, location, euler, scale)| {
                let channel = Channel {
                    location: *location,
                    euler: *euler,
                    quaternion: [1., 0., 0., 0.],
                    axis: [0., 1., 0.],
                    angle: 0.,
                    mode: 1,
                    scale: *scale,
                    constrained: false,
                };
                (*name, channel)
            })
            .collect();
        solve(records, |name| channels.get(name), false)
    }

    fn chain(flag: i32, mode: i32) -> Vec<Record> {
        let mut lower = record("Lower", Some(0), [0., 0., 1.]);
        lower.flag = flag;
        lower.inherit_scale_mode = mode;
        vec![record("Upper", None, [0., 0., 0.]), lower]
    }

    const TURN: [f32; 3] = [0., 2.1, 0.];

    #[test]
    fn a_child_follows_its_parent_unless_it_is_a_hinge() {
        let turned = [("Upper", [0.; 3], TURN, [1.; 3])];
        let bones = posed(&chain(0, INHERIT_FULL), &turned);
        let spin = DMat4::from_rotation_z(f64::from(TURN[1]));
        // A twist of the upper bone about its length carries the lower one round.
        assert!(bones[0].posed.abs_diff_eq(spin * bones[0].rest, 1e-9));
        assert!(bones[1].posed.abs_diff_eq(spin * bones[1].rest, 1e-9));
        assert!(bones.iter().all(|bone| bone.solved));

        // A hinge keeps its rest orientation and still hangs from the parent's tail.
        let bones = posed(&chain(BONE_HINGE, INHERIT_FULL), &turned);
        assert!(bones[1].posed.abs_diff_eq(bones[1].rest, 1e-9));
        let swung = [("Upper", [0.; 3], [0.5, 0., 0.], [1.; 3])];
        let bones = posed(&chain(BONE_HINGE, INHERIT_FULL), &swung);
        let tail = bones[0].posed.transform_point3(DVec3::Y);
        assert!(bones[1].posed.w_axis.truncate().abs_diff_eq(tail, 1e-9));
        let upright = glam::DMat3::from_mat4(bones[1].rest);
        assert!(glam::DMat3::from_mat4(bones[1].posed).abs_diff_eq(upright, 1e-9));
        // The parent's scale still reaches it.
        let grown = [("Upper", [0.; 3], TURN, [2., 3., 4.])];
        let bones = posed(&chain(BONE_HINGE, INHERIT_FULL), &grown);
        let lengths = [
            bones[1].posed.x_axis,
            bones[1].posed.y_axis,
            bones[1].posed.z_axis,
        ]
        .map(|axis| axis.truncate().length());
        assert!(DVec3::from(lengths).abs_diff_eq(DVec3::new(2., 3., 4.), 1e-9));
    }

    #[test]
    fn stored_locations_follow_the_bone_flags() {
        let moved = [
            ("Upper", [0.; 3], [0.5, 0., 0.], [1.; 3]),
            ("Lower", [0.25, 0.5, 0.], [0.; 3], [1.; 3]),
        ];
        let at = |flag: i32| {
            posed(&chain(flag, INHERIT_FULL), &moved)[1]
                .posed
                .w_axis
                .truncate()
        };
        let upper = posed(&chain(0, INHERIT_FULL), &moved)[0].posed;
        // Along the bone's own axes, which the parent has swung.
        assert!(at(0).abs_diff_eq(upper.transform_point3(DVec3::new(0.25, 1.5, 0.)), 1e-9));
        // A connected bone stays on its parent's tail.
        assert!(at(BONE_CONNECTED).abs_diff_eq(upper.transform_point3(DVec3::Y), 1e-9));
        // Along the armature's axes as the parent turned them.
        let tail = upper.transform_point3(DVec3::Y);
        let offset = upper.transform_vector3(DVec3::new(0.25, 0.5, 0.));
        assert!(at(BONE_NO_LOCAL_LOCATION).abs_diff_eq(tail + offset, 1e-9));
        // A root bone's location is along the armature's own axes then.
        let mut root = record("Root", None, [1., 2., 3.]);
        root.flag = BONE_NO_LOCAL_LOCATION;
        let bones = posed(&[root], &[("Root", [0.5, 0., 0.25], [0.; 3], [1.; 3])]);
        let expected = DVec3::new(1.5, 2., 3.25);
        assert!(bones[0].posed.w_axis.truncate().abs_diff_eq(expected, 1e-9));
    }

    #[test]
    fn other_scale_inheritance_is_left_unsolved_down_the_chain() {
        let mut records = chain(0, 3);
        records.push(record("Hand", Some(1), [0., 0., 2.]));
        records.push(record("Tail", Some(0), [0., 0., 1.]));
        let bones = posed(&records, &[]);
        let solved: Vec<_> = bones.iter().map(|bone| bone.solved).collect();
        assert_eq!(solved, [true, false, false, true]);
        // At rest nothing is inherited that is not there.
        assert!(
            solve(&records, |_| None, true)
                .iter()
                .all(|bone| bone.solved)
        );
        // A parent index that names no earlier bone is no parent.
        let mut stray = record("Stray", Some(7), [0.; 3]);
        stray.inherit_scale_mode = 5;
        let bones = posed(&[stray], &[]);
        assert!(bones[0].parent.is_none() && bones[0].solved);
        assert!(bones[0].posed.abs_diff_eq(bones[0].rest, 1e-12));
    }

    #[test]
    fn a_channel_that_is_no_number_is_no_pose() {
        let rest = Channel {
            location: [0.; 3],
            euler: [0.; 3],
            quaternion: [1., 0., 0., 0.],
            axis: [0., 1., 0.],
            angle: 0.,
            mode: 1,
            scale: [1.; 3],
            constrained: false,
        };
        assert!(basis(Some(&rest)).abs_diff_eq(DMat4::IDENTITY, 1e-12));
        assert!(basis(None) == DMat4::IDENTITY);
        let broken = |edit: &dyn Fn(&mut Channel)| {
            let mut channel = rest.clone();
            edit(&mut channel);
            !basis(Some(&channel)).is_finite()
        };
        assert!(broken(&|c| c.location[2] = f32::NAN));
        assert!(broken(&|c| c.scale[0] = f32::INFINITY));
        assert!(broken(&|c| c.euler[1] = f32::NEG_INFINITY));
        // What the rotation mode does not read may hold anything.
        assert!(!broken(&|c| c.quaternion[0] = f32::NAN));
        assert!(!broken(&|c| c.angle = f32::NAN));
        assert!(broken(&|c| (c.mode, c.quaternion[3]) = (0, f32::NAN)));
        assert!(!broken(&|c| (c.mode, c.euler[0]) = (0, f32::NAN)));
        assert!(broken(&|c| (c.mode, c.angle) = (-1, f32::NAN)));
        assert!(broken(&|c| (c.mode, c.axis[0]) = (-1, f32::NAN)));
        // A quaternion or an axis of no length turns nothing.
        assert!(!broken(&|c| (c.mode, c.quaternion) = (0, [0.; 4])));
        assert!(!broken(&|c| (c.mode, c.axis) = (-1, [0.; 3])));
        // One bad channel is that bone's and those below it.
        let mut records = chain(0, INHERIT_FULL);
        records.push(record("Other", None, [3., 0., 0.]));
        let bones = posed(&records, &[("Upper", [f32::NAN, 0., 0.], [0.; 3], [1.; 3])]);
        let finite: Vec<_> = bones.iter().map(|bone| bone.posed.is_finite()).collect();
        assert_eq!(finite, [false, false, true]);
    }
}
