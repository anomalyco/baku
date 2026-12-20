//! Typed pose channel and constraint snapshots from an Object's pose.
//!
//! The reader returns owned, validated snapshots from Blender 5.3 DNA. Every
//! pointer and linked list is walked with cycle, type, bounds and list-tail
//! checks; strings must be NUL-terminated UTF-8 and floats must be finite.
//!
//! Supported constraint data layouts: Copy Location, Copy Rotation, Copy
//! Scale, Copy Transforms, Damped Track, Track To, Limit Location, Limit
//! Rotation, Limit Scale, Child Of and IK. Other constraint kinds retain their
//! common `bConstraint` fields (name, kind, flags, influence, spaces and
//! head/tail) with type-specific fields left at their neutral defaults.

use crate::{Error, Result, Value};
use std::collections::HashSet;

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

const MAX_CHANNELS: usize = 16_384;
const MAX_CONSTRAINTS_PER_OWNER: usize = 16_384;
const MAX_CONSTRAINTS: usize = 65_536;

const INT_TYPES: &[&str] = &[
    "char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "bool", "int8_t",
    "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t", "size_t",
    "ssize_t",
];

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

/// Read an Object's pose. Returns `None` when the object has no pose
/// (`Object.pose == nullptr`). A non-Object value or malformed pose is an error.
pub fn pose(object: Value<'_>) -> Result<Option<Pose>> {
    if object.ty() != "Object" {
        return Err(Error::Invalid("not an object"));
    }
    let pose_old = ptr_field(object, "pose", "missing object pose field")?;
    if pose_old == 0 {
        return Ok(None);
    }
    let value = object
        .get(pose_old)
        .ok_or(Error::Invalid("missing pose block"))?;
    if value.ty() != "bPose" {
        return Err(Error::Invalid("not a pose block"));
    }
    let items = list_items(
        value,
        "chanbase",
        "bPoseChannel",
        MAX_CHANNELS,
        "missing pose channel list",
    )?;
    let mut channels = Vec::with_capacity(items.len());
    let mut names = HashSet::with_capacity(items.len());
    let mut constraint_count = 0usize;
    for item in items {
        channels.push(parse_channel(item, &mut names, &mut constraint_count)?);
    }
    Ok(Some(Pose { channels }))
}

/// Read constraints from an Object or pose channel (`constraints` ListBase).
///
/// Supported constraint kinds decode their type-specific data. Unsupported
/// kinds are returned with only their common `bConstraint` fields populated.
pub fn constraints(owner: Value<'_>) -> Result<Vec<Constraint>> {
    match owner.ty() {
        "Object" | "bPoseChannel" => parse_constraints(owner, MAX_CONSTRAINTS_PER_OWNER),
        _ => Err(Error::Invalid("not a constraint owner")),
    }
}

fn parse_channel(
    value: Value<'_>,
    names: &mut HashSet<String>,
    constraint_count: &mut usize,
) -> Result<PoseChannel> {
    if value.ty() != "bPoseChannel" {
        return Err(Error::Invalid("not a pose channel"));
    }
    let name = string_field(value, &["name"], "missing pose channel name")?;
    if name.is_empty() {
        return Err(Error::Invalid("empty pose channel name"));
    }
    if !names.insert(name.clone()) {
        return Err(Error::Invalid("duplicate pose channel name"));
    }
    let location = floats_field::<3>(value, &["loc"], "missing pose location")?;
    let rotation_euler = floats_field::<3>(value, &["eul"], "missing pose euler rotation")?;
    let rotation_quaternion =
        floats_field::<4>(value, &["quat"], "missing pose quaternion rotation")?;
    let axis = floats_field::<3>(value, &["rotAxis"], "missing pose rotation axis")?;
    let angle = floats_field::<1>(value, &["rotAngle"], "missing pose rotation angle")?[0];
    let rotation_mode = i32_field(value, &["rotmode"], "missing pose rotation mode")?;
    if !(-1..=6).contains(&rotation_mode) {
        return Err(Error::Invalid("invalid pose rotation mode"));
    }
    let scale = floats_field::<3>(value, &["scale", "size"], "missing pose scale")?;
    let constraints = parse_constraints(value, MAX_CONSTRAINTS_PER_OWNER)?;
    *constraint_count = constraint_count
        .checked_add(constraints.len())
        .ok_or(Error::Invalid("too many pose constraints"))?;
    if *constraint_count > MAX_CONSTRAINTS {
        return Err(Error::Invalid("too many pose constraints"));
    }
    Ok(PoseChannel {
        name,
        location,
        rotation_euler,
        rotation_quaternion,
        axis,
        angle,
        rotation_mode,
        scale,
        constraints,
    })
}

fn parse_constraints(owner: Value<'_>, cap: usize) -> Result<Vec<Constraint>> {
    let items = list_items(
        owner,
        "constraints",
        "bConstraint",
        cap,
        "missing constraints list",
    )?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(parse_constraint(item)?);
    }
    Ok(out)
}

fn parse_constraint(value: Value<'_>) -> Result<Constraint> {
    if value.ty() != "bConstraint" {
        return Err(Error::Invalid("not a constraint"));
    }
    let name = string_field(value, &["name"], "missing constraint name")?;
    let kind = i32_field(value, &["type"], "missing constraint type")?;
    let flags = i32_field(value, &["flag"], "missing constraint flags")?;
    let owner_space = i32_field(value, &["ownspace"], "missing constraint owner space")?;
    let target_space = i32_field(value, &["tarspace"], "missing constraint target space")?;
    validate_space(owner_space)?;
    validate_space(target_space)?;
    let influence = floats_field::<1>(value, &["enforce"], "missing constraint influence")?[0];
    if !(0.0..=1.0).contains(&influence) {
        return Err(Error::Invalid("invalid constraint influence"));
    }
    let head_tail = floats_field::<1>(value, &["headtail"], "missing constraint head_tail")?[0];
    let data_old = ptr_field(value, "data", "missing constraint data pointer")?;
    let mut out = Constraint {
        name,
        kind,
        flags,
        influence,
        owner_space,
        target_space,
        head_tail,
        ..Constraint::default()
    };

    let Some(expected_ty) = data_type(kind) else {
        if data_old != 0 && value.get(data_old).is_none() {
            return Err(Error::Invalid("missing constraint data"));
        }
        return Ok(out);
    };
    if data_old == 0 {
        return Err(Error::Invalid("missing constraint data"));
    }
    let data = value
        .get(data_old)
        .ok_or(Error::Invalid("missing constraint data"))?;
    if data.ty() != expected_ty {
        return Err(Error::Invalid("wrong constraint data type"));
    }

    if !matches!(kind, LIMIT_ROTATION | LIMIT_LOCATION | LIMIT_SCALE) {
        out.target = ptr_field(data, "tar", "missing constraint target")?;
        out.subtarget = string_field(data, &["subtarget"], "missing constraint subtarget")?;
    }

    // Pre-2.8 files predate these sockets. Use the historic defaults
    // only for absent fields, never for malformed contemporary values.
    let legacy = |name: &str, error, default| legacy_i32(data, name, error, default);
    match kind {
        COPY_LOCATION => {
            out.data_flags = i32_field(data, &["flag"], "missing copy location flags")?;
        }
        COPY_ROTATION => {
            out.data_flags = i32_field(data, &["flag"], "missing copy rotation flags")?;
            out.mix_mode = legacy(
                "mix_mode",
                "missing copy rotation mix mode",
                i32::from(out.data_flags & (1 << 7) != 0),
            )?;
            if !(0..=4).contains(&out.mix_mode) {
                return Err(Error::Invalid("invalid copy rotation mix mode"));
            }
            out.euler_order = legacy("euler_order", "missing copy rotation euler order", 0)?;
            validate_euler_order(out.euler_order)?;
        }
        COPY_SCALE => {
            out.data_flags = i32_field(data, &["flag"], "missing copy scale flags")?;
            if data.field("power").is_some() {
                out.power = floats_field::<1>(data, &["power"], "invalid copy scale power")?[0];
            }
        }
        COPY_TRANSFORMS => {
            out.data_flags = legacy("flag", "missing copy transforms flags", 0)?;
            out.mix_mode = legacy("mix_mode", "missing copy transforms mix mode", 0)?;
            if !(0..=6).contains(&out.mix_mode) {
                return Err(Error::Invalid("invalid copy transforms mix mode"));
            }
        }
        DAMPED_TRACK => {
            out.data_flags = 0;
            out.track_axis = i32_field(
                data,
                &["trackflag", "reserved1"],
                "missing damped track axis",
            )?;
            validate_track_axis(out.track_axis)?;
        }
        TRACK_TO => {
            out.data_flags = i32_field(data, &["flags", "flag"], "missing track to flags")?;
            out.track_axis = i32_field(
                data,
                &["reserved1", "trackflag"],
                "missing track to tracking axis",
            )?;
            out.up_axis = i32_field(data, &["reserved2", "upflag"], "missing track to up axis")?;
            validate_track_axis(out.track_axis)?;
            if !(0..=2).contains(&out.up_axis) {
                return Err(Error::Invalid("invalid track to up axis"));
            }
        }
        LIMIT_LOCATION | LIMIT_ROTATION | LIMIT_SCALE => {
            out.data_flags = i32_field(data, &["flag"], "missing limit flags")?;
            out.min = [
                floats_field::<1>(data, &["xmin"], "missing limit xmin")?[0],
                floats_field::<1>(data, &["ymin"], "missing limit ymin")?[0],
                floats_field::<1>(data, &["zmin"], "missing limit zmin")?[0],
            ];
            out.max = [
                floats_field::<1>(data, &["xmax"], "missing limit xmax")?[0],
                floats_field::<1>(data, &["ymax"], "missing limit ymax")?[0],
                floats_field::<1>(data, &["zmax"], "missing limit zmax")?[0],
            ];
            if kind == LIMIT_ROTATION {
                out.euler_order = legacy("euler_order", "missing limit rotation euler order", 0)?;
                validate_euler_order(out.euler_order)?;
            }
        }
        CHILD_OF => {
            out.data_flags = i32_field(data, &["flag"], "missing child of flags")?;
            let flat = floats_field::<16>(data, &["invmat"], "missing child of inverse")?;
            out.inverse = matrix4_from_flat(flat);
        }
        IK => {
            out.data_flags = i32_field(data, &["flag"], "missing ik flags")?;
            out.pole_target = ptr_field(data, "poletar", "missing ik pole target")?;
            out.pole_subtarget =
                string_field(data, &["polesubtarget"], "missing ik pole subtarget")?;
            out.pole_angle = floats_field::<1>(data, &["poleangle"], "missing ik pole angle")?[0];
            out.chain_length = usize_field(data, &["rootbone"], "invalid ik chain length")?;
            out.iterations = usize_field(data, &["iterations"], "invalid ik iterations")?;
        }
        _ => return Err(Error::Invalid("unexpected constraint kind")),
    }
    Ok(out)
}

fn data_type(kind: i32) -> Option<&'static str> {
    match kind {
        CHILD_OF => Some("bChildOfConstraint"),
        TRACK_TO => Some("bTrackToConstraint"),
        IK => Some("bKinematicConstraint"),
        LIMIT_ROTATION => Some("bRotLimitConstraint"),
        LIMIT_LOCATION => Some("bLocLimitConstraint"),
        LIMIT_SCALE => Some("bSizeLimitConstraint"),
        COPY_ROTATION => Some("bRotateLikeConstraint"),
        COPY_LOCATION => Some("bLocateLikeConstraint"),
        COPY_SCALE => Some("bSizeLikeConstraint"),
        COPY_TRANSFORMS => Some("bTransLikeConstraint"),
        DAMPED_TRACK => Some("bDampTrackConstraint"),
        _ => None,
    }
}

fn validate_space(space: i32) -> Result<()> {
    match space {
        0 | 1 | 2 | 3 | 5 | 6 => Ok(()),
        _ => Err(Error::Invalid("invalid constraint space")),
    }
}

fn validate_euler_order(order: i32) -> Result<()> {
    if (0..=6).contains(&order) {
        Ok(())
    } else {
        Err(Error::Invalid("invalid constraint euler order"))
    }
}

fn validate_track_axis(axis: i32) -> Result<()> {
    if (0..=5).contains(&axis) {
        Ok(())
    } else {
        Err(Error::Invalid("invalid tracking axis"))
    }
}

fn matrix4_from_flat(flat: [f32; 16]) -> [[f32; 4]; 4] {
    std::array::from_fn(|col| std::array::from_fn(|row| flat[col * 4 + row]))
}

fn find_field<'a>(value: Value<'a>, names: &[&str], error: &'static str) -> Result<Value<'a>> {
    for name in names {
        if let Some(field) = value.field(name) {
            return Ok(field);
        }
    }
    Err(Error::Invalid(error))
}

fn int_field(value: Value<'_>, names: &[&str], error: &'static str) -> Result<i64> {
    let field = find_field(value, names, error)?;
    if !INT_TYPES.contains(&field.ty()) || !matches!(field.bytes().len(), 1 | 2 | 4 | 8) {
        return Err(Error::Invalid(error));
    }
    Ok(field.int(""))
}

fn i32_field(value: Value<'_>, names: &[&str], error: &'static str) -> Result<i32> {
    let value = int_field(value, names, error)?;
    i32::try_from(value).map_err(|_| Error::Invalid(error))
}

fn legacy_i32(value: Value<'_>, name: &str, error: &'static str, default: i32) -> Result<i32> {
    if value.header().version < 280 && value.field(name).is_none() {
        Ok(default)
    } else {
        i32_field(value, &[name], error)
    }
}

fn usize_field(value: Value<'_>, names: &[&str], error: &'static str) -> Result<usize> {
    let value = int_field(value, names, error)?;
    usize::try_from(value).map_err(|_| Error::Invalid(error))
}

fn floats_field<const N: usize>(
    value: Value<'_>,
    names: &[&str],
    error: &'static str,
) -> Result<[f32; N]> {
    let field = find_field(value, names, error)?;
    if field.ty() != "float" || field.bytes().len() != N * 4 {
        return Err(Error::Invalid(error));
    }
    let out = field.floats::<N>("");
    if out.iter().any(|value| !value.is_finite()) {
        return Err(Error::Invalid("non-finite pose float"));
    }
    Ok(out)
}

fn string_field(value: Value<'_>, names: &[&str], error: &'static str) -> Result<String> {
    let field = find_field(value, names, error)?;
    if field.ty() != "char" {
        return Err(Error::Invalid(error));
    }
    let bytes = field.bytes();
    if bytes.is_empty() {
        return Err(Error::Invalid(error));
    }
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .ok_or(Error::Invalid("unterminated pose string"))?;
    let text =
        std::str::from_utf8(&bytes[..end]).map_err(|_| Error::Invalid("invalid pose string"))?;
    Ok(text.to_owned())
}

fn ptr_field(value: Value<'_>, name: &'static str, error: &'static str) -> Result<u64> {
    let field = value.field(name).ok_or(Error::Invalid(error))?;
    if field.ty() == "float"
        || field.ty() == "double"
        || INT_TYPES.contains(&field.ty())
        || field.bytes().len() != value.header().pointer_size
    {
        return Err(Error::Invalid(error));
    }
    Ok(field.ptr(""))
}

fn list_items<'a>(
    owner: Value<'a>,
    list_name: &'static str,
    item_type: &'static str,
    cap: usize,
    error: &'static str,
) -> Result<Vec<Value<'a>>> {
    let list = owner.field(list_name).ok_or(Error::Invalid(error))?;
    if list.ty() != "ListBase" {
        return Err(Error::Invalid(error));
    }
    let first = ptr_field(list, "first", error)?;
    let last = ptr_field(list, "last", error)?;
    if first == 0 {
        if last != 0 {
            return Err(Error::Invalid("invalid pose list tail"));
        }
        return Ok(Vec::new());
    }
    if last == 0 {
        return Err(Error::Invalid("invalid pose list tail"));
    }
    let mut seen = HashSet::new();
    let mut current = first;
    let mut items = Vec::new();
    let mut tail = 0u64;
    while current != 0 {
        if items.len() >= cap {
            return Err(Error::Invalid("too many pose list items"));
        }
        if !seen.insert(current) {
            return Err(Error::Invalid("cyclic pose list"));
        }
        let item = owner
            .get(current)
            .ok_or(Error::Invalid("missing pose list item"))?;
        if item.ty() != item_type {
            return Err(Error::Invalid("wrong pose list item type"));
        }
        tail = current;
        items.push(item);
        current = ptr_field(item, "next", "missing pose list link")?;
    }
    if tail != last {
        return Err(Error::Invalid("invalid pose list tail"));
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Blend, Block, Dna, Header};

    struct Fixture {
        header: Header,
        dna: Dna,
        dna_bytes: Vec<u8>,
        records: Vec<([u8; 4], u64, usize, Vec<u8>)>,
        next: u64,
    }

    impl Fixture {
        fn new() -> Self {
            let header = Header::parse(b"BLENDER17-01v0503").unwrap();
            let dna_bytes = crate::compression::decode(include_bytes!("dna.bin.gz"), 1 << 20)
                .unwrap()
                .into_owned();
            let dna = Dna::parse(&dna_bytes, header).unwrap();
            Self {
                header,
                dna,
                dna_bytes,
                records: Vec::new(),
                next: 0x1000,
            }
        }

        fn alloc(&mut self) -> u64 {
            self.next += 0x10;
            self.next
        }

        fn empty(&self, ty: &str) -> Vec<u8> {
            let sdna = self.dna.find(ty).unwrap();
            vec![0; self.dna.structure(sdna).unwrap().size]
        }

        fn push(&mut self, code: [u8; 4], old: u64, ty: &str, bytes: Vec<u8>) {
            let sdna = self.dna.find(ty).unwrap();
            assert_eq!(bytes.len(), self.dna.structure(sdna).unwrap().size);
            self.records.push((code, old, sdna, bytes));
        }

        fn patch_ptr(&mut self, old: u64, ty: &str, path: &str, value: u64) {
            let (offset, size) = locate(&self.dna, ty, path);
            assert_eq!(size, 8);
            let record = self.records.iter_mut().find(|r| r.1 == old).unwrap();
            record.3[offset..offset + size].copy_from_slice(&value.to_le_bytes());
        }

        fn patch_i32(&mut self, old: u64, ty: &str, path: &str, value: i32) {
            let (offset, size) = locate(&self.dna, ty, path);
            let raw = (value as i64).to_le_bytes();
            let record = self.records.iter_mut().find(|r| r.1 == old).unwrap();
            record.3[offset..offset + size].copy_from_slice(&raw[..size]);
        }

        fn patch_f32(&mut self, old: u64, ty: &str, path: &str, value: f32) {
            let (offset, size) = locate(&self.dna, ty, path);
            assert!(size >= 4);
            let record = self.records.iter_mut().find(|r| r.1 == old).unwrap();
            record.3[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }

        fn patch_bytes(&mut self, old: u64, ty: &str, path: &str, value: &[u8]) {
            let (offset, size) = locate(&self.dna, ty, path);
            assert_eq!(size, value.len());
            let record = self.records.iter_mut().find(|r| r.1 == old).unwrap();
            record.3[offset..offset + size].copy_from_slice(value);
        }

        fn finish(&self) -> Vec<u8> {
            let mut out = self.header.encode().unwrap();
            for (code, old, sdna, payload) in &self.records {
                let block = Block {
                    code: *code,
                    old: *old,
                    sdna: *sdna,
                    count: 1,
                    len: payload.len(),
                    start: 0,
                };
                out.extend(block.encode(self.header).unwrap());
                out.extend_from_slice(payload);
            }
            let dna = Block {
                code: *b"DNA1",
                old: self.next + 0x1000,
                sdna: 0,
                count: 1,
                len: self.dna_bytes.len(),
                start: 0,
            };
            out.extend(dna.encode(self.header).unwrap());
            out.extend_from_slice(&self.dna_bytes);
            let end = Block {
                code: *b"ENDB",
                old: 0,
                sdna: 0,
                count: 0,
                len: 0,
                start: 0,
            };
            out.extend(end.encode(self.header).unwrap());
            out
        }
    }

    fn locate(dna: &Dna, ty: &str, path: &str) -> (usize, usize) {
        let mut sdna = dna.find(ty).unwrap();
        let mut offset = 0usize;
        let parts: Vec<_> = path.split('.').collect();
        for (index, part) in parts.iter().enumerate() {
            let field = dna
                .field(sdna, part)
                .unwrap_or_else(|| panic!("{ty}.{path}"));
            offset += field.offset;
            if index + 1 == parts.len() {
                return (offset, field.size);
            }
            sdna = dna.find(dna.type_name(field.ty)).unwrap();
        }
        unreachable!()
    }

    fn write_ptr(dna: &Dna, ty: &str, path: &str, buf: &mut [u8], value: u64) {
        let (offset, size) = locate(dna, ty, path);
        assert_eq!(size, 8);
        buf[offset..offset + size].copy_from_slice(&value.to_le_bytes());
    }

    fn write_i32(dna: &Dna, ty: &str, path: &str, buf: &mut [u8], value: i32) {
        let (offset, size) = locate(dna, ty, path);
        let raw = (value as i64).to_le_bytes();
        buf[offset..offset + size].copy_from_slice(&raw[..size]);
    }

    fn write_f32s(dna: &Dna, ty: &str, path: &str, buf: &mut [u8], values: &[f32]) {
        let (offset, size) = locate(dna, ty, path);
        assert_eq!(size, values.len() * 4);
        for (dst, value) in buf[offset..offset + size]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(values)
        {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }

    fn write_str(dna: &Dna, ty: &str, path: &str, buf: &mut [u8], value: &str) {
        let (offset, size) = locate(dna, ty, path);
        assert!(value.len() < size);
        buf[offset..offset + size].fill(0);
        buf[offset..offset + value.len()].copy_from_slice(value.as_bytes());
    }

    struct Sample {
        fx: Fixture,
        object: u64,
        pose: u64,
        channel: u64,
        constraint: u64,
        data: u64,
    }

    fn sample() -> Sample {
        let mut fx = Fixture::new();
        let target = 0xBEEF;
        let constraint = fx.alloc();
        let data = fx.alloc();
        let channel = fx.alloc();
        let pose = fx.alloc();
        let object = fx.alloc();

        let mut obj = fx.empty("Object");
        write_ptr(&fx.dna, "Object", "pose", &mut obj, pose);
        fx.push(*b"OB\0\0", object, "Object", obj);

        let mut p = fx.empty("bPose");
        write_ptr(&fx.dna, "bPose", "chanbase.first", &mut p, channel);
        write_ptr(&fx.dna, "bPose", "chanbase.last", &mut p, channel);
        fx.push(*b"DATA", pose, "bPose", p);

        let mut ch = fx.empty("bPoseChannel");
        write_str(&fx.dna, "bPoseChannel", "name", &mut ch, "Bone");
        write_f32s(&fx.dna, "bPoseChannel", "loc", &mut ch, &[1.0, 2.0, 3.0]);
        write_f32s(&fx.dna, "bPoseChannel", "eul", &mut ch, &[0.1, 0.2, 0.3]);
        write_f32s(
            &fx.dna,
            "bPoseChannel",
            "quat",
            &mut ch,
            &[0.5, 0.1, 0.2, 0.3],
        );
        write_f32s(
            &fx.dna,
            "bPoseChannel",
            "rotAxis",
            &mut ch,
            &[0.0, 1.0, 0.0],
        );
        write_f32s(&fx.dna, "bPoseChannel", "rotAngle", &mut ch, &[0.75]);
        write_i32(&fx.dna, "bPoseChannel", "rotmode", &mut ch, 1);
        write_f32s(&fx.dna, "bPoseChannel", "size", &mut ch, &[1.5, 2.5, 3.5]);
        write_ptr(
            &fx.dna,
            "bPoseChannel",
            "constraints.first",
            &mut ch,
            constraint,
        );
        write_ptr(
            &fx.dna,
            "bPoseChannel",
            "constraints.last",
            &mut ch,
            constraint,
        );
        write_ptr(&fx.dna, "bPoseChannel", "next", &mut ch, 0);
        write_ptr(&fx.dna, "bPoseChannel", "prev", &mut ch, 0);
        fx.push(*b"DATA", channel, "bPoseChannel", ch);

        let mut cb = fx.empty("bConstraint");
        write_str(&fx.dna, "bConstraint", "name", &mut cb, "Follow");
        write_i32(&fx.dna, "bConstraint", "type", &mut cb, COPY_LOCATION);
        write_i32(&fx.dna, "bConstraint", "flag", &mut cb, 0);
        write_i32(&fx.dna, "bConstraint", "ownspace", &mut cb, 2);
        write_i32(&fx.dna, "bConstraint", "tarspace", &mut cb, 0);
        write_f32s(&fx.dna, "bConstraint", "enforce", &mut cb, &[1.0]);
        write_f32s(&fx.dna, "bConstraint", "headtail", &mut cb, &[0.25]);
        write_ptr(&fx.dna, "bConstraint", "data", &mut cb, data);
        write_ptr(&fx.dna, "bConstraint", "next", &mut cb, 0);
        write_ptr(&fx.dna, "bConstraint", "prev", &mut cb, 0);
        fx.push(*b"DATA", constraint, "bConstraint", cb);

        let mut d = fx.empty("bLocateLikeConstraint");
        write_ptr(&fx.dna, "bLocateLikeConstraint", "tar", &mut d, target);
        write_str(
            &fx.dna,
            "bLocateLikeConstraint",
            "subtarget",
            &mut d,
            "Target",
        );
        write_i32(&fx.dna, "bLocateLikeConstraint", "flag", &mut d, 0b111);
        fx.push(*b"DATA", data, "bLocateLikeConstraint", d);

        Sample {
            fx,
            object,
            pose,
            channel,
            constraint,
            data,
        }
    }

    fn parse_sample(sample: &Sample) -> Vec<u8> {
        let raw = sample.fx.finish();
        assert!(Blend::parse(&raw).is_ok());
        raw
    }

    fn assert_invalid(raw: &[u8], object: u64) {
        let file = Blend::parse(raw).unwrap();
        let value = file.get(object).unwrap();
        assert!(pose(value).is_err());
    }

    #[test]
    fn reads_pose_channel_constraints_and_dna_aliases() {
        let s = sample();
        let raw = parse_sample(&s);
        let file = Blend::parse(&raw).unwrap();
        let object = file.get(s.object).unwrap();
        let pose = pose(object).unwrap().unwrap();
        assert_eq!(pose.channels.len(), 1);
        let channel = &pose.channels[0];
        assert_eq!(channel.name, "Bone");
        assert_eq!(channel.location, [1.0, 2.0, 3.0]);
        assert_eq!(channel.rotation_euler, [0.1, 0.2, 0.3]);
        assert_eq!(channel.rotation_quaternion, [0.5, 0.1, 0.2, 0.3]);
        assert_eq!(channel.axis, [0.0, 1.0, 0.0]);
        assert_eq!(channel.angle, 0.75);
        assert_eq!(channel.rotation_mode, 1);
        assert_eq!(channel.scale, [1.5, 2.5, 3.5]);
        assert_eq!(channel.constraints.len(), 1);
        let c = &channel.constraints[0];
        assert_eq!(c.name, "Follow");
        assert_eq!(c.kind, COPY_LOCATION);
        assert_eq!(c.flags, 0);
        assert_eq!(c.influence, 1.0);
        assert_eq!(c.owner_space, 2);
        assert_eq!(c.target_space, 0);
        assert_eq!(c.target, 0xBEEF);
        assert_eq!(c.subtarget, "Target");
        assert_eq!(c.head_tail, 0.25);
        assert_eq!(c.data_flags, 0b111);
        assert_eq!(c.inverse, identity());
        assert_eq!(c.min, [0.0; 3]);
        assert_eq!(c.max, [0.0; 3]);
        assert_eq!(c.track_axis, 0);
        assert_eq!(c.up_axis, 0);
        assert_eq!(c.pole_target, 0);
        assert!(c.pole_subtarget.is_empty());
        assert_eq!(c.pole_angle, 0.0);
        assert_eq!(c.chain_length, 0);
        assert_eq!(c.iterations, 0);
        assert_eq!(c.mix_mode, 0);
        assert_eq!(c.euler_order, 0);
        assert_eq!(pose.channel("Bone"), Some(channel));

        let direct = constraints(file.get(s.channel).unwrap()).unwrap();
        assert_eq!(direct, channel.constraints);
        let on_object = constraints(file.get(s.object).unwrap()).unwrap();
        assert!(on_object.is_empty());
        assert!(constraints(file.get(s.pose).unwrap()).is_err());
    }

    fn add_constraint(
        fx: &mut Fixture,
        kind: i32,
        data_ty: &str,
        name: &str,
        configure: impl FnOnce(&Fixture, &mut Vec<u8>),
    ) -> (u64, u64) {
        let constraint = fx.alloc();
        let data = fx.alloc();
        let mut bytes = fx.empty(data_ty);
        configure(fx, &mut bytes);
        fx.push(*b"DATA", data, data_ty, bytes);
        let mut cb = fx.empty("bConstraint");
        write_str(&fx.dna, "bConstraint", "name", &mut cb, name);
        write_i32(&fx.dna, "bConstraint", "type", &mut cb, kind);
        write_i32(&fx.dna, "bConstraint", "flag", &mut cb, 0);
        write_i32(&fx.dna, "bConstraint", "ownspace", &mut cb, 0);
        write_i32(&fx.dna, "bConstraint", "tarspace", &mut cb, 0);
        write_f32s(&fx.dna, "bConstraint", "enforce", &mut cb, &[0.5]);
        write_f32s(&fx.dna, "bConstraint", "headtail", &mut cb, &[0.5]);
        write_ptr(&fx.dna, "bConstraint", "data", &mut cb, data);
        write_ptr(&fx.dna, "bConstraint", "next", &mut cb, 0);
        write_ptr(&fx.dna, "bConstraint", "prev", &mut cb, 0);
        fx.push(*b"DATA", constraint, "bConstraint", cb);
        (constraint, data)
    }

    fn set_tar_sub(fx: &Fixture, ty: &str, bytes: &mut [u8], target: u64, sub: &str) {
        write_ptr(&fx.dna, ty, "tar", bytes, target);
        write_str(&fx.dna, ty, "subtarget", bytes, sub);
    }

    #[test]
    fn decodes_every_supported_constraint_kind() {
        let mut fx = Fixture::new();
        let target = 0xCAFE;
        let pole = 0xBEEF;
        let pose_old = fx.alloc();
        let channel = fx.alloc();
        let object = fx.alloc();

        let mut obj = fx.empty("Object");
        write_ptr(&fx.dna, "Object", "pose", &mut obj, pose_old);
        fx.push(*b"OB\0\0", object, "Object", obj);

        let mut p = fx.empty("bPose");
        write_ptr(&fx.dna, "bPose", "chanbase.first", &mut p, channel);
        write_ptr(&fx.dna, "bPose", "chanbase.last", &mut p, channel);
        fx.push(*b"DATA", pose_old, "bPose", p);

        let mut ids = Vec::new();
        let (c, _) = add_constraint(
            &mut fx,
            COPY_LOCATION,
            "bLocateLikeConstraint",
            "Loc",
            |fx, d| {
                set_tar_sub(fx, "bLocateLikeConstraint", d, target, "Hand");
                write_i32(&fx.dna, "bLocateLikeConstraint", "flag", d, 5);
            },
        );
        ids.push(c);
        let (c, _) = add_constraint(
            &mut fx,
            COPY_ROTATION,
            "bRotateLikeConstraint",
            "Rot",
            |fx, d| {
                set_tar_sub(fx, "bRotateLikeConstraint", d, target, "Head");
                write_i32(&fx.dna, "bRotateLikeConstraint", "flag", d, 7);
                write_i32(&fx.dna, "bRotateLikeConstraint", "mix_mode", d, 4);
                write_i32(&fx.dna, "bRotateLikeConstraint", "euler_order", d, 3);
            },
        );
        ids.push(c);
        let (c, _) = add_constraint(
            &mut fx,
            COPY_SCALE,
            "bSizeLikeConstraint",
            "Scale",
            |fx, d| {
                set_tar_sub(fx, "bSizeLikeConstraint", d, target, "");
                write_i32(&fx.dna, "bSizeLikeConstraint", "flag", d, 0x30);
            },
        );
        ids.push(c);
        let (c, _) = add_constraint(
            &mut fx,
            COPY_TRANSFORMS,
            "bTransLikeConstraint",
            "Trans",
            |fx, d| {
                set_tar_sub(fx, "bTransLikeConstraint", d, target, "Arm");
                write_i32(&fx.dna, "bTransLikeConstraint", "flag", d, 1);
                write_i32(&fx.dna, "bTransLikeConstraint", "mix_mode", d, 6);
            },
        );
        ids.push(c);
        let (c, _) = add_constraint(
            &mut fx,
            DAMPED_TRACK,
            "bDampTrackConstraint",
            "Damp",
            |fx, d| {
                set_tar_sub(fx, "bDampTrackConstraint", d, target, "Spine");
                write_i32(&fx.dna, "bDampTrackConstraint", "trackflag", d, 4);
            },
        );
        ids.push(c);
        let (c, _) = add_constraint(&mut fx, TRACK_TO, "bTrackToConstraint", "Track", |fx, d| {
            set_tar_sub(fx, "bTrackToConstraint", d, target, "Eye");
            write_i32(&fx.dna, "bTrackToConstraint", "reserved1", d, 3);
            write_i32(&fx.dna, "bTrackToConstraint", "reserved2", d, 2);
            write_i32(&fx.dna, "bTrackToConstraint", "flags", d, 1);
        });
        ids.push(c);
        let (c, _) = add_constraint(
            &mut fx,
            LIMIT_LOCATION,
            "bLocLimitConstraint",
            "LimLoc",
            |fx, d| {
                for (name, value) in [
                    ("xmin", -1.0),
                    ("xmax", 1.0),
                    ("ymin", -2.0),
                    ("ymax", 2.0),
                    ("zmin", -3.0),
                    ("zmax", 3.0),
                ] {
                    write_f32s(&fx.dna, "bLocLimitConstraint", name, d, &[value]);
                }
                write_i32(&fx.dna, "bLocLimitConstraint", "flag", d, 0x3F);
            },
        );
        ids.push(c);
        let (c, _) = add_constraint(
            &mut fx,
            LIMIT_ROTATION,
            "bRotLimitConstraint",
            "LimRot",
            |fx, d| {
                for (name, value) in [
                    ("xmin", -0.5),
                    ("xmax", 0.5),
                    ("ymin", -0.6),
                    ("ymax", 0.6),
                    ("zmin", -0.7),
                    ("zmax", 0.7),
                ] {
                    write_f32s(&fx.dna, "bRotLimitConstraint", name, d, &[value]);
                }
                write_i32(&fx.dna, "bRotLimitConstraint", "flag", d, 7);
                write_i32(&fx.dna, "bRotLimitConstraint", "euler_order", d, 6);
            },
        );
        ids.push(c);
        let (c, _) = add_constraint(
            &mut fx,
            LIMIT_SCALE,
            "bSizeLimitConstraint",
            "LimScale",
            |fx, d| {
                for (name, value) in [
                    ("xmin", 0.5),
                    ("xmax", 2.0),
                    ("ymin", 0.6),
                    ("ymax", 2.5),
                    ("zmin", 0.7),
                    ("zmax", 3.0),
                ] {
                    write_f32s(&fx.dna, "bSizeLimitConstraint", name, d, &[value]);
                }
                write_i32(&fx.dna, "bSizeLimitConstraint", "flag", d, 0x15);
            },
        );
        ids.push(c);
        let (c, _) = add_constraint(&mut fx, CHILD_OF, "bChildOfConstraint", "Child", |fx, d| {
            set_tar_sub(fx, "bChildOfConstraint", d, target, "Root");
            write_i32(&fx.dna, "bChildOfConstraint", "flag", d, 511);
            let matrix: Vec<f32> = (0..16).map(|i| i as f32).collect();
            write_f32s(&fx.dna, "bChildOfConstraint", "invmat", d, &matrix);
        });
        ids.push(c);
        let (c, _) = add_constraint(&mut fx, IK, "bKinematicConstraint", "Solve", |fx, d| {
            set_tar_sub(fx, "bKinematicConstraint", d, target, "Tip");
            write_ptr(&fx.dna, "bKinematicConstraint", "poletar", d, pole);
            write_str(&fx.dna, "bKinematicConstraint", "polesubtarget", d, "Pole");
            write_f32s(&fx.dna, "bKinematicConstraint", "poleangle", d, &[0.5]);
            write_i32(&fx.dna, "bKinematicConstraint", "flag", d, 3);
            write_i32(&fx.dna, "bKinematicConstraint", "iterations", d, 77);
            write_i32(&fx.dna, "bKinematicConstraint", "rootbone", d, 4);
        });
        ids.push(c);

        for (i, &old) in ids.iter().enumerate() {
            let next = ids.get(i + 1).copied().unwrap_or(0);
            let prev = if i == 0 { 0 } else { ids[i - 1] };
            fx.patch_ptr(old, "bConstraint", "next", next);
            fx.patch_ptr(old, "bConstraint", "prev", prev);
        }

        let mut ch = fx.empty("bPoseChannel");
        write_str(&fx.dna, "bPoseChannel", "name", &mut ch, "Rig");
        write_i32(&fx.dna, "bPoseChannel", "rotmode", &mut ch, -1);
        write_f32s(&fx.dna, "bPoseChannel", "size", &mut ch, &[1.0, 1.0, 1.0]);
        write_ptr(
            &fx.dna,
            "bPoseChannel",
            "constraints.first",
            &mut ch,
            ids[0],
        );
        write_ptr(
            &fx.dna,
            "bPoseChannel",
            "constraints.last",
            &mut ch,
            *ids.last().unwrap(),
        );
        fx.push(*b"DATA", channel, "bPoseChannel", ch);

        let raw = fx.finish();
        let file = Blend::parse(&raw).unwrap();
        let pose = super::pose(file.get(object).unwrap()).unwrap().unwrap();
        let ch = &pose.channels[0];
        assert_eq!(ch.rotation_mode, -1);
        assert_eq!(ch.constraints.len(), 11);
        let c = &ch.constraints;
        assert_eq!(c[0].data_flags, 5);
        assert_eq!(c[1].mix_mode, 4);
        assert_eq!(c[1].euler_order, 3);
        assert_eq!(c[2].data_flags, 0x30);
        assert_eq!(c[3].mix_mode, 6);
        assert_eq!(c[4].track_axis, 4);
        assert_eq!(c[4].data_flags, 0);
        assert_eq!(c[5].track_axis, 3);
        assert_eq!(c[5].up_axis, 2);
        assert_eq!(c[5].data_flags, 1);
        assert_eq!(c[6].min, [-1.0, -2.0, -3.0]);
        assert_eq!(c[6].max, [1.0, 2.0, 3.0]);
        assert_eq!(c[7].min, [-0.5, -0.6, -0.7]);
        assert_eq!(c[7].max, [0.5, 0.6, 0.7]);
        assert_eq!(c[7].euler_order, 6);
        assert_eq!(c[8].min, [0.5, 0.6, 0.7]);
        assert_eq!(c[8].max, [2.0, 2.5, 3.0]);
        assert_eq!(c[9].data_flags, 511);
        let expected_inverse: [[f32; 4]; 4] =
            std::array::from_fn(|col| std::array::from_fn(|row| (col * 4 + row) as f32));
        assert_eq!(c[9].inverse, expected_inverse);
        assert_eq!(c[10].data_flags, 3);
        assert_eq!(c[10].target, target);
        assert_eq!(c[10].subtarget, "Tip");
        assert_eq!(c[10].pole_target, pole);
        assert_eq!(c[10].pole_subtarget, "Pole");
        assert_eq!(c[10].pole_angle, 0.5);
        assert_eq!(c[10].chain_length, 4);
        assert_eq!(c[10].iterations, 77);
    }

    #[test]
    fn rejects_bad_object_pose_pointers_and_types() {
        let mut s = sample();
        let obj = s.object;
        s.fx.patch_ptr(obj, "Object", "pose", 0);
        let raw = parse_sample(&s);
        let file = Blend::parse(&raw).unwrap();
        assert!(pose(file.get(obj).unwrap()).unwrap().is_none());

        let mut s = sample();
        s.fx.patch_ptr(obj, "Object", "pose", 0x999_999);
        let raw = parse_sample(&s);
        assert_invalid(&raw, obj);

        let mut s = sample();
        let channel = s.channel;
        s.fx.patch_ptr(obj, "Object", "pose", channel);
        let raw = parse_sample(&s);
        assert_invalid(&raw, obj);

        let s = sample();
        let raw = parse_sample(&s);
        let file = Blend::parse(&raw).unwrap();
        assert!(pose(file.get(s.pose).unwrap()).is_err());
    }

    #[test]
    fn rejects_malformed_pose_lists() {
        let mut s = sample();
        let pose_old = s.pose;
        s.fx.patch_ptr(pose_old, "bPose", "chanbase.first", 0x999_999);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let pose_old = s.pose;
        s.fx.patch_ptr(pose_old, "bPose", "chanbase.last", 0);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let pose_old = s.pose;
        let channel = s.channel;
        s.fx.patch_ptr(pose_old, "bPose", "chanbase.first", 0);
        s.fx.patch_ptr(pose_old, "bPose", "chanbase.last", channel);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let channel = s.channel;
        s.fx.patch_ptr(channel, "bPoseChannel", "next", channel);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let channel = s.channel;
        let pose_old = s.pose;
        s.fx.patch_ptr(channel, "bPoseChannel", "next", pose_old);
        s.fx.patch_ptr(pose_old, "bPose", "chanbase.last", pose_old);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let channel = s.channel;
        s.fx.patch_ptr(channel, "bPoseChannel", "constraints.first", 0x999_999);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let channel = s.channel;
        s.fx.patch_ptr(channel, "bPoseChannel", "constraints.last", 0);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let constraint = s.constraint;
        s.fx.patch_ptr(constraint, "bConstraint", "next", constraint);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);
    }

    #[test]
    fn rejects_bad_constraint_data_and_values() {
        let mut s = sample();
        let constraint = s.constraint;
        s.fx.patch_ptr(constraint, "bConstraint", "data", 0);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let constraint = s.constraint;
        s.fx.patch_ptr(constraint, "bConstraint", "data", 0x999_999);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let constraint = s.constraint;
        s.fx.patch_i32(constraint, "bConstraint", "type", COPY_ROTATION);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let channel = s.channel;
        s.fx.patch_f32(channel, "bPoseChannel", "loc", f32::NAN);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let constraint = s.constraint;
        s.fx.patch_f32(constraint, "bConstraint", "enforce", 1.5);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let channel = s.channel;
        s.fx.patch_i32(channel, "bPoseChannel", "rotmode", 7);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let constraint = s.constraint;
        s.fx.patch_i32(constraint, "bConstraint", "ownspace", 4);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let channel = s.channel;
        s.fx.patch_bytes(channel, "bPoseChannel", "name", &[b'A'; 64]);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let channel = s.channel;
        let mut bad = [0u8; 64];
        bad[0] = 0xFF;
        s.fx.patch_bytes(channel, "bPoseChannel", "name", &bad);
        let raw = parse_sample(&s);
        assert_invalid(&raw, s.object);

        let mut s = sample();
        let data = s.data;
        s.fx.patch_ptr(data, "bLocateLikeConstraint", "tar", 0);
        let raw = parse_sample(&s);
        let file = Blend::parse(&raw).unwrap();
        assert_eq!(
            pose(file.get(s.object).unwrap()).unwrap().unwrap().channels[0].constraints[0].target,
            0
        );
    }

    #[test]
    fn unsupported_kinds_keep_common_fields() {
        let mut s = sample();
        let constraint = s.constraint;
        s.fx.patch_i32(constraint, "bConstraint", "type", 15);
        let raw = parse_sample(&s);
        let file = Blend::parse(&raw).unwrap();
        let parsed = pose(file.get(s.object).unwrap()).unwrap().unwrap();
        let c = &parsed.channels[0].constraints[0];
        assert_eq!(c.kind, 15);
        assert_eq!(c.name, "Follow");
        assert_eq!(c.influence, 1.0);
        assert_eq!(c.target, 0);
        assert!(c.subtarget.is_empty());
        assert_eq!(c.data_flags, 0);
    }

    #[test]
    fn rejects_negative_ik_counts_and_bad_owner() {
        for (iterations, chain) in [(-1, 1), (1, -2)] {
            let mut fx = Fixture::new();
            let pose_old = fx.alloc();
            let channel = fx.alloc();
            let object = fx.alloc();
            let mut obj = fx.empty("Object");
            write_ptr(&fx.dna, "Object", "pose", &mut obj, pose_old);
            fx.push(*b"OB\0\0", object, "Object", obj);
            let mut p = fx.empty("bPose");
            write_ptr(&fx.dna, "bPose", "chanbase.first", &mut p, channel);
            write_ptr(&fx.dna, "bPose", "chanbase.last", &mut p, channel);
            fx.push(*b"DATA", pose_old, "bPose", p);
            let (constraint, data) =
                add_constraint(&mut fx, IK, "bKinematicConstraint", "IK", |fx, d| {
                    set_tar_sub(fx, "bKinematicConstraint", d, 0xCAFE, "Tip");
                    write_i32(&fx.dna, "bKinematicConstraint", "iterations", d, iterations);
                    write_i32(&fx.dna, "bKinematicConstraint", "rootbone", d, chain);
                });
            let mut ch = fx.empty("bPoseChannel");
            write_str(&fx.dna, "bPoseChannel", "name", &mut ch, "Bone");
            write_ptr(
                &fx.dna,
                "bPoseChannel",
                "constraints.first",
                &mut ch,
                constraint,
            );
            write_ptr(
                &fx.dna,
                "bPoseChannel",
                "constraints.last",
                &mut ch,
                constraint,
            );
            fx.push(*b"DATA", channel, "bPoseChannel", ch);
            let raw = fx.finish();
            let file = Blend::parse(&raw).unwrap();
            assert!(super::pose(file.get(object).unwrap()).is_err());
            assert!(constraints(file.get(channel).unwrap()).is_err());
            assert!(constraints(file.get(data).unwrap()).is_err());
        }
        let s = sample();
        let raw = parse_sample(&s);
        let file = Blend::parse(&raw).unwrap();
        assert!(constraints(file.get(s.data).unwrap()).is_err());
    }

    #[test]
    fn legacy_only_defaults_absent_pre_280_constraint_fields() {
        let mut fx = Fixture::new();
        fx.header = Header::parse(b"BLENDER-v279").unwrap();
        let owner = fx.alloc();
        fx.push(*b"OB\0\0", owner, "Object", fx.empty("Object"));
        let data = fx.alloc();
        let bytes = fx.empty("bConstraint");
        fx.push(*b"DATA", data, "bConstraint", bytes);
        let raw = fx.finish();
        let file = Blend::parse(&raw).unwrap();
        let value = file.get(data).unwrap();
        assert_eq!(
            legacy_i32(value, "mix_mode", "missing mix mode", 3).unwrap(),
            3
        );
        let mut fx = Fixture::new();
        let owner = fx.alloc();
        fx.push(*b"OB\0\0", owner, "Object", fx.empty("Object"));
        let data = fx.alloc();
        let bytes = fx.empty("bConstraint");
        fx.push(*b"DATA", data, "bConstraint", bytes);
        let raw = fx.finish();
        let file = Blend::parse(&raw).unwrap();
        let value = file.get(data).unwrap();
        assert!(legacy_i32(value, "mix_mode", "missing mix mode", 3).is_err());
    }
}
