//! Typed pose channel and constraint snapshots from an Object's pose.

use super::core::decode_err;
use super::{Error, Result, Value};
use crate::wire::{R, W};

const OP_POSE: u32 = 0x0280;
const OP_CONSTRAINTS: u32 = 0x0281;

/// Blender constraint type code for Child Of.
pub const CHILD_OF: i32 = 1;
/// Blender constraint type code for Track To.
pub const TRACK_TO: i32 = 2;
/// Blender constraint type code for IK.
pub const IK: i32 = 3;
/// Blender constraint type code for Limit Rotation.
pub const LIMIT_ROTATION: i32 = 5;
/// Blender constraint type code for Limit Location.
pub const LIMIT_LOCATION: i32 = 6;
/// Blender constraint type code for Limit Scale.
pub const LIMIT_SCALE: i32 = 7;
/// Blender constraint type code for Copy Rotation.
pub const COPY_ROTATION: i32 = 8;
/// Blender constraint type code for Copy Location.
pub const COPY_LOCATION: i32 = 9;
/// Blender constraint type code for Copy Scale.
pub const COPY_SCALE: i32 = 10;
/// Blender constraint type code for Damped Track.
pub const DAMPED_TRACK: i32 = 21;
/// Blender constraint type code for Copy Transforms.
pub const COPY_TRANSFORMS: i32 = 23;

/// One armature object pose: its channels in `bPose.chanbase` order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Pose {
    pub channels: Vec<PoseChannel>,
}

impl Pose {
    /// Find a pose channel by bone name.
    #[must_use]
    pub fn channel(&self, name: &str) -> Option<&PoseChannel> {
        self.channels.iter().find(|channel| channel.name == name)
    }
}

/// One pose channel (`bPoseChannel`) with its local transform and constraints.
#[derive(Debug, Clone, PartialEq)]
pub struct PoseChannel {
    pub name: String,
    /// Local bone location (`bPoseChannel.loc`).
    pub location: [f32; 3],
    /// Local XYZ Euler angles (`bPoseChannel.eul`), radians.
    pub rotation_euler: [f32; 3],
    /// Local rotation quaternion (`bPoseChannel.quat`) in `(w, x, y, z)` order.
    pub rotation_quaternion: [f32; 4],
    /// Axis-angle rotation axis (`bPoseChannel.rotAxis`).
    pub axis: [f32; 3],
    /// Axis-angle rotation angle (`bPoseChannel.rotAngle`), radians.
    pub angle: f32,
    /// Raw `eRotationModes` value (`-1` is axis-angle, `0` quaternion, `1..=6` Euler).
    pub rotation_mode: i32,
    /// Local scale (`bPoseChannel.size` in the 5.3 SDNA, renamed from `scale`).
    pub scale: [f32; 3],
    /// Constraints in `bPoseChannel.constraints` list order.
    pub constraints: Vec<Constraint>,
}

impl Default for PoseChannel {
    fn default() -> Self {
        Self {
            name: String::new(),
            location: [0.0; 3],
            rotation_euler: [0.0; 3],
            rotation_quaternion: [1.0, 0.0, 0.0, 0.0],
            axis: [0.0; 3],
            angle: 0.0,
            rotation_mode: 0,
            scale: [1.0; 3],
            constraints: Vec::new(),
        }
    }
}

/// One constraint (`bConstraint`) with the fields of its supported data block.
#[derive(Debug, Clone, PartialEq)]
pub struct Constraint {
    pub name: String,
    /// Raw `eBConstraint_Types` value (see the module's constraint constants).
    pub kind: i32,
    /// Raw `bConstraint.flag` bits.
    pub flags: i32,
    /// Constraint influence (`bConstraint.enforce`), in `0.0..=1.0`.
    pub influence: f32,
    /// Raw `bConstraint.ownspace` (`eBConstraint_SpaceTypes`).
    pub owner_space: i32,
    /// Raw `bConstraint.tarspace` (`eBConstraint_SpaceTypes`).
    pub target_space: i32,
    /// Serialized target Object address (`data->tar`), or 0.
    pub target: u64,
    /// Target bone or vertex-group name (`data->subtarget`), or empty.
    pub subtarget: String,
    /// Position along the target bone (`bConstraint.headtail`).
    pub head_tail: f32,
    /// Raw flags from the type-specific data block.
    pub data_flags: i32,
    /// Child Of inverse matrix (`bChildOfConstraint.invmat`), in Blender
    /// column-major DNA layout: `inverse[col][row]`. Identity when unused.
    pub inverse: [[f32; 4]; 4],
    /// Limit minimum values `[xmin, ymin, zmin]` for limit constraints.
    pub min: [f32; 3],
    /// Limit maximum values `[xmax, ymax, zmax]` for limit constraints.
    pub max: [f32; 3],
    /// Tracking axis (`eTrackToAxis_Modes`) for Track To and Damped Track.
    pub track_axis: i32,
    /// Up axis (`eUpAxis_Modes`) for Track To.
    pub up_axis: i32,
    /// Serialized pole target Object address (`bKinematicConstraint.poletar`).
    pub pole_target: u64,
    /// IK pole bone name (`bKinematicConstraint.polesubtarget`).
    pub pole_subtarget: String,
    /// IK pole rotation offset (`bKinematicConstraint.poleangle`), radians.
    pub pole_angle: f32,
    /// IK chain length (`bKinematicConstraint.rootbone`; 0 means whole chain).
    pub chain_length: usize,
    /// IK solver iteration limit (`bKinematicConstraint.iterations`).
    pub iterations: usize,
    /// Copy Rotation / Copy Transforms mix mode (`data->mix_mode`).
    pub mix_mode: i32,
    /// Copy Rotation / Limit Rotation Euler override (`data->euler_order`).
    pub euler_order: i32,
    /// Exponent applied before Copy Scale offset mixing.
    pub power: f32,
}

impl Default for Constraint {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: 0,
            flags: 0,
            influence: 1.0,
            owner_space: 0,
            target_space: 0,
            target: 0,
            subtarget: String::new(),
            head_tail: 0.0,
            data_flags: 0,
            inverse: identity(),
            min: [0.0; 3],
            max: [0.0; 3],
            track_axis: 0,
            up_axis: 0,
            pole_target: 0,
            pole_subtarget: String::new(),
            pole_angle: 0.0,
            chain_length: 0,
            iterations: 0,
            mix_mode: 0,
            euler_order: 0,
            power: 1.0,
        }
    }
}

const fn identity() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn read_constraint(r: &mut R<'_>) -> std::result::Result<Constraint, String> {
    Ok(Constraint {
        name: r.str()?,
        kind: r.i32()?,
        flags: r.i32()?,
        influence: r.f32()?,
        owner_space: r.i32()?,
        target_space: r.i32()?,
        target: r.u64()?,
        subtarget: r.str()?,
        head_tail: r.f32()?,
        data_flags: r.i32()?,
        inverse: r.mat4()?,
        min: r.f32_3()?,
        max: r.f32_3()?,
        track_axis: r.i32()?,
        up_axis: r.i32()?,
        pole_target: r.u64()?,
        pole_subtarget: r.str()?,
        pole_angle: r.f32()?,
        chain_length: r.usize()?,
        iterations: r.usize()?,
        mix_mode: r.i32()?,
        euler_order: r.i32()?,
        power: r.f32()?,
    })
}

fn read_constraints(r: &mut R<'_>) -> std::result::Result<Vec<Constraint>, String> {
    let n = r.usize()?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_constraint(r)?);
    }
    Ok(out)
}

fn read_channel(r: &mut R<'_>) -> std::result::Result<PoseChannel, String> {
    Ok(PoseChannel {
        name: r.str()?,
        location: r.f32_3()?,
        rotation_euler: r.f32_3()?,
        rotation_quaternion: r.f32_4()?,
        axis: r.f32_3()?,
        angle: r.f32()?,
        rotation_mode: r.i32()?,
        scale: r.f32_3()?,
        constraints: read_constraints(r)?,
    })
}

fn read_pose(r: &mut R<'_>) -> std::result::Result<Pose, String> {
    let n = r.usize()?;
    let mut channels = Vec::with_capacity(n);
    for _ in 0..n {
        channels.push(read_channel(r)?);
    }
    Ok(Pose { channels })
}

/// Read an Object's pose. Returns `None` when the object has no pose
/// (`Object.pose == nullptr`). A non-Object value or malformed pose is an error.
pub fn pose(object: Value<'_>) -> Result<Option<Pose>> {
    let mut w = W::new();
    let file = object.file();
    w.u64(file.handle());
    object.write_ref(&mut w);
    let (rc, out) = file.call(OP_POSE, &w.buf);
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    let mut r = R::new(&out);
    if r.bool().map_err(Error::Invalid)? {
        Ok(Some(read_pose(&mut r).map_err(Error::Invalid)?))
    } else {
        Ok(None)
    }
}

/// Read constraints from an Object or pose channel (`constraints` ListBase).
///
/// Supported constraint kinds decode their type-specific data. Unsupported
/// kinds are returned with only their common `bConstraint` fields populated.
pub fn constraints(owner: Value<'_>) -> Result<Vec<Constraint>> {
    let mut w = W::new();
    let file = owner.file();
    w.u64(file.handle());
    owner.write_ref(&mut w);
    let (rc, out) = file.call(OP_CONSTRAINTS, &w.buf);
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    let mut r = R::new(&out);
    read_constraints(&mut r).map_err(Error::Invalid)
}
