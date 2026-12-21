//! Action, Locked Track, Limit Distance and Floor pose constraints.
//!
//! `ba_blend::pose::Constraint` carries only the common fields for these
//! kinds, so the binder reads their data blocks from the raw constraint.
//! The solvers mirror `actcon_get_tarmat`/`actcon_evaluate`,
//! `locktrack_evaluate`, `distlimit_evaluate` and `minmax_evaluate` in
//! Blender's constraint.cc.

use super::{mat3_of, mat4_to_eul_ordered, mat4_to_size, mul_aligned_scale, mul_split_channels};
use crate::{action::Values, armature::Transform, binding};
use anyhow::{Context, Result, bail, ensure};
use ba_blend::{
    Value,
    pose::{Constraint, Pose},
    rig::{Action, FCurve},
};
use glam::{Mat3, Mat4, Vec3, Vec4};

/// Blender constraint type code for Action.
pub const ACTION: i32 = 12;
/// Blender constraint type code for Locked Track.
pub const LOCKED_TRACK: i32 = 13;
/// Blender constraint type code for Limit Distance.
pub const LIMIT_DISTANCE: i32 = 14;
/// Blender constraint type code for Floor.
pub const FLOOR: i32 = 16;

const ACTCON_BONE_USE_OBJECT_ACTION: i32 = 1 << 0;
const ACTCON_USE_EVAL_TIME: i32 = 1 << 1;
const ACTCON_MIX_AFTER_FULL: i32 = 0;
const ACTCON_MIX_AFTER: i32 = 1;
const ACTCON_MIX_BEFORE: i32 = 2;
const ACTCON_MIX_BEFORE_FULL: i32 = 3;
const ACTCON_MIX_AFTER_SPLIT: i32 = 4;
const ACTCON_MIX_BEFORE_SPLIT: i32 = 5;
const ACTCON_MIX_REPLACE: i32 = 6;

const MINMAX_USEROT: i32 = 1 << 2;

const LIMITDIST_USESOFT: i32 = 1 << 0;
const LIMITDIST_INSIDE: i32 = 0;
const LIMITDIST_OUTSIDE: i32 = 1;

const FCURVE_MUTED: i32 = 1 << 4;
const FCURVE_DISABLED: i32 = 1 << 10;
const AGRP_MUTED: i64 = 1 << 4;
const FCURVE_MOD_OFF: i64 = 1 << 6;

/// `bActionConstraint`, with the action as an index into the decoded list.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionData {
    /// Target channel: 0..=2 rotation, 10..=12 scale, 20..=22 location.
    pub channel: i32,
    pub start: i32,
    pub end: i32,
    pub min: f32,
    pub max: f32,
    pub flag: i32,
    pub mix_mode: i32,
    pub eval_time: f32,
    pub action: Option<usize>,
    pub slot: i32,
    /// The owner's channel group is muted or holds no curve, so the
    /// action leaves the channel at rest.
    pub muted: bool,
}

/// Type-specific constraint fields.
#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    Action(ActionData),
    LockedTrack {
        track: i32,
        lock: i32,
    },
    LimitDistance {
        distance: f32,
        soft: f32,
        flag: i32,
        mode: i32,
    },
    Floor {
        axis: i32,
        offset: f32,
        flag: i32,
    },
}

/// One decoded constraint in pose-channel order.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    /// Serialized target Object address from the data block's `tar`.
    pub target: u64,
    /// Target bone or vertex group name.
    pub subtarget: String,
    pub data: Data,
}

/// The pose channel an Action constraint evaluates its action for.
pub struct Owner<'a> {
    pub name: &'a str,
    pub rotation_mode: i32,
    /// `BONE_CONNECTED`: the action cannot move the bone.
    pub connected: bool,
}

fn float(data: Value<'_>, name: &str) -> Result<f32> {
    ensure!(
        data.field(name).is_some(),
        "missing constraint field {name}"
    );
    let value = data.float(name);
    ensure!(value.is_finite(), "non-finite constraint field {name}");
    Ok(value)
}

fn int(data: Value<'_>, name: &str) -> Result<i32> {
    ensure!(
        data.field(name).is_some(),
        "missing constraint field {name}"
    );
    i32::try_from(data.int(name)).with_context(|| format!("invalid constraint field {name}"))
}

/// Decode the constraints of a pose that this module evaluates, aligned with
/// `pose.channels` and each channel's constraint list. `action` maps the raw
/// `bActionConstraint.act` value to the action datablock it stands for.
/// Actions are appended to `actions` once each.
pub fn decode_pose<'a>(
    owner: Value<'a>,
    pose: &Pose,
    action: impl Fn(Value<'a>) -> Result<Value<'a>>,
    actions: &mut Vec<Action>,
) -> Result<Vec<Vec<Option<Decoded>>>> {
    let wanted = |c: &Constraint| {
        matches!(c.kind, ACTION | LOCKED_TRACK | LIMIT_DISTANCE | FLOOR)
            && c.flags & ((1 << 2) | (1 << 9)) == 0
    };
    if !pose
        .channels
        .iter()
        .any(|channel| channel.constraints.iter().any(wanted))
    {
        return Ok(Vec::new());
    }
    let pose_raw = owner
        .follow("pose")
        .context("missing pose block for constraint decoding")?;
    ensure!(pose_raw.ty() == "bPose", "not a pose block");
    let raw_channels: Vec<_> = pose_raw.list("chanbase").collect();
    ensure!(
        raw_channels.len() == pose.channels.len(),
        "pose channel list mismatch"
    );
    let mut sources = Vec::<(usize, u64)>::new();
    let mut out = Vec::with_capacity(pose.channels.len());
    for (raw_channel, channel) in raw_channels.into_iter().zip(&pose.channels) {
        ensure!(
            raw_channel.string("name") == channel.name,
            "pose channel order mismatch"
        );
        let raw_constraints: Vec<_> = raw_channel.list("constraints").collect();
        ensure!(
            raw_constraints.len() == channel.constraints.len(),
            "constraint list mismatch for {}",
            channel.name
        );
        let mut row = Vec::with_capacity(channel.constraints.len());
        for (raw, c) in raw_constraints.into_iter().zip(&channel.constraints) {
            if !wanted(c) {
                row.push(None);
                continue;
            }
            let data = raw.follow("data").context("missing constraint data")?;
            let expected = match c.kind {
                ACTION => "bActionConstraint",
                LOCKED_TRACK => "bLockTrackConstraint",
                LIMIT_DISTANCE => "bDistLimitConstraint",
                _ => "bMinMaxConstraint",
            };
            ensure!(data.ty() == expected, "wrong constraint data type");
            ensure!(
                data.field("tar").is_some() && data.field("subtarget").is_some(),
                "missing constraint target"
            );
            let decoded = match c.kind {
                ACTION => {
                    let slot = int(data, "action_slot_handle").unwrap_or(0);
                    let mut muted = false;
                    let index = match data.ptr("act") {
                        0 => None,
                        old => {
                            let source =
                                action(data.file().get(old).context("missing constraint action")?)?;
                            let key = (std::ptr::from_ref(source.file()) as usize, source.old());
                            let index = match sources.iter().position(|&k| k == key) {
                                Some(index) => index,
                                None => {
                                    sources.push(key);
                                    let decoded = ba_blend::rig::action(source)
                                        .context("expected constraint action")?;
                                    // `action_matrix` samples keys without
                                    // any F-Modifier.
                                    ensure!(
                                        decoded
                                            .all_fcurves()
                                            .all(|curve| unmodified(source, curve)),
                                        "unsupported Action constraint F-Modifier"
                                    );
                                    actions.push(decoded);
                                    actions.len() - 1
                                }
                            };
                            muted = group_muted(source, &actions[index], slot, &channel.name)?;
                            Some(index)
                        }
                    };
                    Data::Action(ActionData {
                        channel: int(data, "type")?,
                        start: int(data, "start")?,
                        end: int(data, "end")?,
                        min: float(data, "min")?,
                        max: float(data, "max")?,
                        flag: int(data, "flag")?,
                        // Absent before Blender 2.90, 2.91 and 4.4: zero.
                        mix_mode: int(data, "mix_mode").unwrap_or(0),
                        eval_time: float(data, "eval_time").unwrap_or(0.0),
                        action: index,
                        slot,
                        muted,
                    })
                }
                LOCKED_TRACK => Data::LockedTrack {
                    track: int(data, "trackflag")?,
                    lock: int(data, "lockflag")?,
                },
                LIMIT_DISTANCE => Data::LimitDistance {
                    distance: float(data, "dist")?,
                    soft: float(data, "soft")?,
                    flag: int(data, "flag")?,
                    mode: int(data, "mode")?,
                },
                _ => Data::Floor {
                    axis: int(data, "minmaxflag")?,
                    offset: float(data, "offset")?,
                    flag: int(data, "flag")?,
                },
            };
            row.push(Some(Decoded {
                target: data.ptr("tar"),
                subtarget: data.string("subtarget").to_owned(),
                data: decoded,
            }));
        }
        out.push(row);
    }
    // The first `actions` entries belong to earlier callers.
    debug_assert!(actions.len() >= sources.len());
    Ok(out)
}

/// Whether Blender evaluates `curve` of the action `source` from its keys
/// alone: it has no F-Modifier, or the curve switches its modifiers off.
fn unmodified(source: Value<'_>, curve: &FCurve) -> bool {
    source
        .file()
        .get(curve.old)
        .filter(|raw| {
            raw.ty() == "FCurve" && raw.int("array_index") == i64::from(curve.array_index)
        })
        .is_some_and(|raw| {
            raw.int("flag") & FCURVE_MOD_OFF != 0 || raw.list("modifiers").next().is_none()
        })
}

/// Whether `what_does_obaction` evaluates nothing for the channel group
/// `group`: the group is muted or empty. Without such a group the action
/// runs through the whole animation system; that is only the plain curve
/// list of [`curves`] for one unbounded strip without muted or disabled
/// channels, and anything else is declined.
fn group_muted(source: Value<'_>, action: &Action, slot: i32, group: &str) -> Result<bool> {
    let muted = |raw: Value<'_>| raw.int("flag") & AGRP_MUTED != 0;
    let enabled = |curves: &[FCurve]| curves.iter().all(|c| c.flag & FCURVE_DISABLED == 0);
    if action.layers.is_empty() {
        let groups: Vec<_> = source.list("groups").collect();
        let mut named = groups.iter().filter(|raw| raw.string("name") == group);
        return match (named.next(), named.next()) {
            (Some(&raw), None) => {
                Ok(muted(raw) || !action.fcurves.iter().any(|c| c.group == group))
            }
            (None, _) => {
                ensure!(
                    !groups.iter().any(|&raw| muted(raw)) && enabled(&action.fcurves),
                    "unsupported muted channels in a constraint action"
                );
                Ok(false)
            }
            _ => bail!("ambiguous channel group in a constraint action"),
        };
    }
    let [layer] = action.layers.as_slice() else {
        bail!("unsupported layered constraint action");
    };
    let [strip] = layer.strips.as_slice() else {
        bail!("unsupported layered constraint action");
    };
    ensure!(
        strip.strip_type == 0,
        "unsupported layered constraint action"
    );
    let Some(bag) = strip
        .channelbags
        .iter()
        .find(|bag| bag.slot_handle == slot)
        .filter(|_| slot != 0)
    else {
        return Ok(false);
    };
    let raw = |old: u64| {
        source
            .file()
            .get(old)
            .filter(|raw| raw.ty() == "bActionGroup")
            .context("missing channel group of a constraint action")
    };
    let mut named = bag.groups.iter().filter(|g| g.name == group);
    match (named.next(), named.next()) {
        (Some(g), None) => Ok(muted(raw(g.old)?) || g.fcurve_range_length <= 0),
        (None, _) => {
            ensure!(
                strip.frame_start == f32::NEG_INFINITY
                    && strip.frame_end == f32::INFINITY
                    && strip.frame_offset == 0.0
                    && layer.influence == 1.0,
                "unsupported layered constraint action"
            );
            for g in &bag.groups {
                ensure!(
                    !muted(raw(g.old)?),
                    "unsupported muted channels in a constraint action"
                );
            }
            ensure!(
                enabled(&bag.fcurves),
                "unsupported muted channels in a constraint action"
            );
            Ok(false)
        }
        _ => bail!("ambiguous channel group in a constraint action"),
    }
}

/// F-Curves `what_does_obaction` evaluates for a pose channel: its channel
/// group in the slot's channel bag, or every curve of the slot without one.
fn curves<'a>(action: &'a Action, slot: i32, group: &str) -> Vec<&'a FCurve> {
    if action.layers.is_empty() {
        // An unversioned legacy action is one slot with groups by name.
        return if action.fcurves.iter().any(|c| c.group == group) {
            action.fcurves.iter().filter(|c| c.group == group).collect()
        } else {
            action.fcurves.iter().collect()
        };
    }
    if slot == 0 {
        return Vec::new();
    }
    let bag = action
        .layers
        .iter()
        .flat_map(|layer| &layer.strips)
        .filter(|strip| strip.strip_type == 0)
        .find_map(|strip| strip.channelbags.iter().find(|bag| bag.slot_handle == slot));
    let Some(bag) = bag else {
        return Vec::new();
    };
    match bag.groups.iter().find(|g| g.name == group) {
        Some(g) => {
            let start = usize::try_from(g.fcurve_range_start).unwrap_or(usize::MAX);
            let length = usize::try_from(g.fcurve_range_length).unwrap_or(0);
            bag.fcurves.iter().skip(start).take(length).collect()
        }
        None => bag.fcurves.iter().collect(),
    }
}

/// The owner's channel matrix after evaluating `action` at `time` on a pose
/// that holds nothing but a fresh channel of the same name.
pub fn action_matrix(action: &Action, slot: i32, owner: &Owner<'_>, time: f32) -> Result<Mat4> {
    channel_matrix(&curves(action, slot, owner.name), owner, time)
}

fn channel_matrix(curves: &[&FCurve], owner: &Owner<'_>, time: f32) -> Result<Mat4> {
    let mut values = Values::new();
    for curve in curves {
        if curve.flag & FCURVE_MUTED != 0 || curve.keyframes.is_empty() {
            continue;
        }
        let Ok(Some((name, rest))) = binding::parse_named(&curve.rna_path, "pose.bones") else {
            continue;
        };
        if name != owner.name {
            continue;
        }
        let Some(property) = rest.strip_prefix('.') else {
            continue;
        };
        values.insert(
            (property.to_owned(), curve.array_index),
            crate::fcurve::evaluate(curve, time)?,
        );
    }
    let mut channel = Transform {
        rotation_mode: owner.rotation_mode,
        axis: Vec3::Y,
        ..Transform::default()
    };
    for ((property, index), &value) in &values {
        binding::apply_transform(&mut channel, property, *index, value)?;
    }
    let mut matrix = channel.matrix()?;
    if owner.connected {
        matrix.w_axis = Vec4::W;
    }
    Ok(matrix)
}

impl ActionData {
    /// Action time selected by the target transform (`actcon_get_tarmat`).
    pub fn time(&self, target: Option<Mat4>) -> f32 {
        let mut s = if self.flag & ACTCON_USE_EVAL_TIME != 0 {
            self.eval_time
        } else {
            let target = target.unwrap_or(Mat4::IDENTITY);
            let (vector, axis) = if self.channel < 10 {
                let euler = mat4_to_eul_ordered(target, 1);
                let degrees = 180.0 / std::f32::consts::PI;
                (
                    Vec3::new(euler[0] * degrees, euler[1] * degrees, euler[2] * degrees),
                    self.channel,
                )
            } else if self.channel < 20 {
                (mat4_to_size(target), self.channel - 10)
            } else {
                (target.w_axis.truncate(), self.channel - 20)
            };
            let range = self.max - self.min;
            if range == 0.0 || !(0..=2).contains(&axis) {
                0.0
            } else {
                (vector[axis as usize] - self.min) / range
            }
        };
        s = s.clamp(0.0, 1.0);
        s * (self.end.wrapping_sub(self.start)) as f32 + self.start as f32
    }

    fn evaluate(
        &self,
        actions: &[Action],
        bone: &Owner<'_>,
        owner: Mat4,
        target: Option<Mat4>,
    ) -> Result<Mat4> {
        let timed = self.flag & ACTCON_USE_EVAL_TIME != 0;
        if target.is_none() && !timed {
            return Ok(owner);
        }
        let matrix = match self.action {
            None => Mat4::IDENTITY,
            Some(index) => {
                ensure!(
                    self.flag & ACTCON_BONE_USE_OBJECT_ACTION == 0,
                    "unsupported Action constraint object action"
                );
                let action = actions.get(index).context("missing constraint action")?;
                if self.muted {
                    channel_matrix(&[], bone, 0.0)?
                } else {
                    action_matrix(action, self.slot, bone, self.time(target))?
                }
            }
        };
        Ok(match self.mix_mode {
            ACTCON_MIX_REPLACE => matrix,
            ACTCON_MIX_BEFORE_FULL => matrix * owner,
            ACTCON_MIX_AFTER_FULL => owner * matrix,
            ACTCON_MIX_BEFORE => mul_aligned_scale(matrix, owner),
            ACTCON_MIX_AFTER => mul_aligned_scale(owner, matrix),
            ACTCON_MIX_BEFORE_SPLIT => mul_split_channels(matrix, owner),
            ACTCON_MIX_AFTER_SPLIT => mul_split_channels(owner, matrix),
            other => bail!("invalid Action constraint mix mode {other}"),
        })
    }
}

fn normalized(v: Vec3) -> Vec3 {
    let d = v.dot(v);
    if d > 1.0e-35 {
        v / d.sqrt()
    } else {
        Vec3::ZERO
    }
}

fn locked_track(track: i32, lock: i32, owner: Mat4, target: Mat4) -> Mat4 {
    let vector = target.w_axis.truncate() - owner.w_axis.truncate();
    let axes = [
        owner.x_axis.truncate(),
        owner.y_axis.truncate(),
        owner.z_axis.truncate(),
    ];
    let mut total = [Vec3::X, Vec3::Y, Vec3::Z];
    if (0..3).contains(&lock) && (0..6).contains(&track) && track % 3 != lock {
        let lock = lock as usize;
        let tracked = (track % 3) as usize;
        let fixed = axes[lock];
        // project_v3_v3v3
        let projected = fixed * (vector.dot(fixed) / fixed.dot(fixed));
        total[tracked] = normalized(vector - projected);
        if track >= 3 {
            total[tracked] = -total[tracked];
        }
        total[lock] = normalized(fixed);
        let third = 3 - lock - tracked;
        total[third] = total[(third + 1) % 3].cross(total[(third + 2) % 3]);
    }
    // Keep the owner's heading: totmat * inverse(normalized owner).
    let basis = Mat3::from_cols(
        normalized(axes[0]),
        normalized(axes[1]),
        normalized(axes[2]),
    );
    let mut rotation = Mat3::from_cols(total[0], total[1], total[2]) * invert_m3(basis);
    if rotation.determinant() == 0.0 {
        rotation = Mat3::IDENTITY;
    }
    let rotated = rotation * mat3_of(owner);
    Mat4::from_cols(
        rotated.x_axis.extend(owner.x_axis.w),
        rotated.y_axis.extend(owner.y_axis.w),
        rotated.z_axis.extend(owner.z_axis.w),
        owner.w_axis,
    )
}

/// `invert_m3_m3`: adjoint scaled by the reciprocal determinant, or the bare
/// adjoint of a singular matrix.
fn invert_m3(m: Mat3) -> Mat3 {
    let [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = m.to_cols_array_2d();
    let adjoint = [
        m11 * m22 - m12 * m21,
        -m01 * m22 + m02 * m21,
        m01 * m12 - m02 * m11,
        -m10 * m22 + m12 * m20,
        m00 * m22 - m02 * m20,
        -m00 * m12 + m02 * m10,
        m10 * m21 - m11 * m20,
        -m00 * m21 + m01 * m20,
        m00 * m11 - m01 * m10,
    ];
    let det = m00 * (m11 * m22 - m12 * m21) - m10 * (m01 * m22 - m02 * m21)
        + m20 * (m01 * m12 - m02 * m11);
    if det == 0.0 {
        return Mat3::from_cols_array(&adjoint);
    }
    let det = 1.0 / det;
    Mat3::from_cols_array(&adjoint.map(|x| x * det))
}

fn limit_distance(
    distance: f32,
    soft: f32,
    flag: i32,
    mode: i32,
    owner: Mat4,
    target: Mat4,
) -> Mat4 {
    let own = owner.w_axis.truncate();
    let tar = target.w_axis.truncate();
    let delta = own - tar;
    let dist = delta.dot(delta).sqrt();
    // A zero radius is first set to the current distance.
    let radius = if distance == 0.0 { dist } else { distance };
    let mut factor = 1.0f32;
    let mut clamp = false;
    if mode == LIMITDIST_OUTSIDE {
        if dist <= radius {
            clamp = true;
            if dist != 0.0 {
                factor = radius / dist;
            }
        }
    } else if mode == LIMITDIST_INSIDE {
        if dist >= radius {
            clamp = true;
            if dist != 0.0 {
                factor = radius / dist;
            }
        } else if flag & LIMITDIST_USESOFT != 0 && dist >= radius - soft {
            factor = soft * (1.0 - (-(dist - radius) / soft).exp()) + radius;
            if dist != 0.0 {
                factor /= dist;
            }
            clamp = true;
        }
    } else if (dist - radius).abs() >= f32::EPSILON {
        clamp = true;
        if dist != 0.0 {
            factor = radius / dist;
        }
    }
    if !clamp {
        return owner;
    }
    // interp_v3_v3v3(target, owner, factor)
    let location = tar * (1.0 - factor) + own * factor;
    Mat4 {
        w_axis: location.extend(owner.w_axis.w),
        ..owner
    }
}

fn floor(axis: i32, offset: f32, flag: i32, owner: Mat4, target: Mat4) -> Result<Mat4> {
    if !(0..6).contains(&axis) {
        return Ok(owner);
    }
    let rotated = flag & MINMAX_USEROT != 0;
    let (mut obmat, tarmat) = if rotated {
        ensure!(
            target.determinant().abs() > 1e-20,
            "singular Floor constraint target"
        );
        (target.inverse() * owner, Mat4::IDENTITY)
    } else {
        (owner, target)
    };
    let index = (axis % 3) as usize;
    let (value1, value2) = if axis < 3 {
        (tarmat.w_axis[index], obmat.w_axis[index] - offset)
    } else {
        (obmat.w_axis[index] - offset, tarmat.w_axis[index])
    };
    if value1 <= value2 {
        return Ok(owner);
    }
    obmat.w_axis[index] = tarmat.w_axis[index] + offset;
    Ok(if rotated {
        target * obmat
    } else {
        Mat4 {
            w_axis: obmat.w_axis,
            ..owner
        }
    })
}

impl Data {
    /// Evaluate on `owner` and `target`, both already in the constraint's
    /// owner and target space. Without a target the owner is returned.
    pub fn evaluate(
        &self,
        actions: &[Action],
        bone: &Owner<'_>,
        owner: Mat4,
        target: Option<Mat4>,
    ) -> Result<Mat4> {
        if let Some(target) = target {
            ensure!(target.is_finite(), "non-finite constraint target");
        }
        let result = match (self, target) {
            (Self::Action(data), _) => data.evaluate(actions, bone, owner, target)?,
            (_, None) => owner,
            (&Self::LockedTrack { track, lock }, Some(target)) => {
                locked_track(track, lock, owner, target)
            }
            (
                &Self::LimitDistance {
                    distance,
                    soft,
                    flag,
                    mode,
                },
                Some(target),
            ) => limit_distance(distance, soft, flag, mode, owner, target),
            (&Self::Floor { axis, offset, flag }, Some(target)) => {
                floor(axis, offset, flag, owner, target)?
            }
        };
        ensure!(
            result.is_finite(),
            "constraint produced a non-finite transform"
        );
        Ok(result)
    }
}
