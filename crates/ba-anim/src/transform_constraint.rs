//! Decoding for Blender's Transformation pose constraint (kind 19).
//!
//! `ba_blend::pose::Constraint` does not yet carry the type-specific fields
//! of `bTransformConstraint`, so binding reads the raw constraint data block
//! alongside the typed snapshot. Rotation and mix selectors absent in
//! pre-2.90 files migrate to auto rotation and add/add/replace mixing.

use anyhow::{Context, Result, ensure};
use ba_blend::Value;
use ba_blend::pose::Pose;

/// Blender constraint type code for the Transformation constraint.
pub const KIND: i32 = 19;

/// Type-specific fields of `bTransformConstraint`.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformConstraint {
    /// Source component: 0 location, 1 rotation, 2 scale.
    pub from: i32,
    /// Destination component: 0 location, 1 rotation, 2 scale.
    pub to: i32,
    /// Target axis copied to each owner axis.
    pub map: [usize; 3],
    /// Extrapolate outside the source range instead of clamping.
    pub expo: bool,
    /// Source rotation mode (driver target rotation modes 0..=10).
    pub from_rotation_mode: i32,
    /// Output Euler order override (0 auto, 1..=6 Euler orders).
    pub to_euler_order: i32,
    /// Location mixing: 0 add, 1 replace.
    pub mix_mode_loc: i32,
    /// Rotation mixing: 0 add, 1 replace, 2 before, 3 after.
    pub mix_mode_rot: i32,
    /// Scale mixing: 0 replace, 1 multiply.
    pub mix_mode_scale: i32,
    pub from_min: [f32; 3],
    pub from_max: [f32; 3],
    pub to_min: [f32; 3],
    pub to_max: [f32; 3],
    pub from_min_rot: [f32; 3],
    pub from_max_rot: [f32; 3],
    pub to_min_rot: [f32; 3],
    pub to_max_rot: [f32; 3],
    pub from_min_scale: [f32; 3],
    pub from_max_scale: [f32; 3],
    pub to_min_scale: [f32; 3],
    pub to_max_scale: [f32; 3],
}

impl Default for TransformConstraint {
    fn default() -> Self {
        Self {
            from: 0,
            to: 0,
            map: [0, 1, 2],
            expo: false,
            from_rotation_mode: 0,
            to_euler_order: 0,
            mix_mode_loc: 0,
            mix_mode_rot: 0,
            mix_mode_scale: 0,
            from_min: [0.0; 3],
            from_max: [0.0; 3],
            to_min: [0.0; 3],
            to_max: [0.0; 3],
            from_min_rot: [0.0; 3],
            from_max_rot: [0.0; 3],
            to_min_rot: [0.0; 3],
            to_max_rot: [0.0; 3],
            from_min_scale: [1.0; 3],
            from_max_scale: [1.0; 3],
            to_min_scale: [1.0; 3],
            to_max_scale: [1.0; 3],
        }
    }
}

/// One decoded Transform constraint in pose-channel order.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    /// Serialized target Object address from `bTransformConstraint.tar`.
    pub target: u64,
    /// Target bone or object name.
    pub subtarget: String,
    pub transform: TransformConstraint,
}

fn int_value(field: Value<'_>, what: &str) -> Result<i32> {
    ensure!(
        matches!(field.ty(), "char" | "uchar" | "short" | "ushort" | "int")
            && matches!(field.bytes().len(), 1 | 2 | 4),
        "invalid transform constraint field {what}"
    );
    let value = field.int("");
    i32::try_from(value).map_err(|_| anyhow::anyhow!("invalid transform constraint field {what}"))
}

fn int_field(data: Value<'_>, name: &str) -> Result<i32> {
    let field = data
        .field(name)
        .with_context(|| format!("missing transform constraint field {name}"))?;
    int_value(field, name)
}

fn float3_field(data: Value<'_>, name: &str) -> Result<[f32; 3]> {
    let field = data
        .field(name)
        .with_context(|| format!("missing transform constraint field {name}"))?;
    ensure!(
        field.ty() == "float" && field.bytes().len() == 12,
        "invalid transform constraint field {name}"
    );
    let values = data.floats::<3>(name);
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "non-finite transform constraint field {name}"
    );
    Ok(values)
}

/// Decode all Transformation constraints of a pose, aligned with `pose.channels`
/// and each channel's constraint list. Non-Transform constraints map to `None`.
pub fn decode_pose(owner: Value<'_>, pose: &Pose) -> Result<Vec<Vec<Option<Decoded>>>> {
    if !pose
        .channels
        .iter()
        .any(|channel| channel.constraints.iter().any(|c| c.kind == KIND))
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
            if c.kind == KIND && c.flags & ((1 << 2) | (1 << 9)) == 0 {
                row.push(Some(decode_one(raw, c)?));
            } else {
                row.push(None);
            }
        }
        out.push(row);
    }
    Ok(out)
}

/// Decode a single raw Transformation constraint block.
pub fn decode_constraint(raw: Value<'_>, c: &ba_blend::pose::Constraint) -> Result<Decoded> {
    decode_one(raw, c)
}

fn decode_one(raw: Value<'_>, c: &ba_blend::pose::Constraint) -> Result<Decoded> {
    ensure!(c.kind == KIND, "not a Transformation constraint");
    if raw.field("data").is_none() {
        anyhow::bail!("missing transform constraint data pointer");
    }
    let data = raw
        .follow("data")
        .context("missing transform constraint data")?;
    ensure!(data.ty() == "bTransformConstraint", "wrong data type");
    ensure!(
        data.field("tar").is_some() && data.field("subtarget").is_some(),
        "missing transform constraint target"
    );
    let from = int_field(data, "from")?;
    let to = int_field(data, "to")?;
    ensure!((0..=2).contains(&from), "invalid transform from {from}");
    ensure!((0..=2).contains(&to), "invalid transform to {to}");
    let map_field = data
        .field("map")
        .context("missing transform constraint field map")?;
    ensure!(
        matches!(map_field.ty(), "char" | "uchar") && map_field.bytes().len() == 3,
        "invalid transform constraint field map"
    );
    let mut map = [0usize; 3];
    for (i, slot) in map.iter_mut().enumerate() {
        let elem = map_field
            .at(i)
            .context("missing transform constraint map element")?;
        let value = int_value(elem, "map")?;
        ensure!((0..=2).contains(&value), "invalid transform map {value}");
        *slot = value as usize;
    }
    let expo = int_field(data, "expo")?;
    ensure!((0..=1).contains(&expo), "invalid transform expo {expo}");
    // Before the mix controls existed, location and rotation added
    // to the input transform and scale replaced it. These are the zero
    // enum values in the extended DNA; validate any explicitly saved field.
    let selector = |key: &str| {
        if data.header().version < 290 && data.field(key).is_none() {
            Ok(0)
        } else {
            int_field(data, key)
        }
    };
    let from_rotation_mode = selector("from_rotation_mode")?;
    ensure!(
        (0..=10).contains(&from_rotation_mode),
        "invalid transform source rotation mode {from_rotation_mode}"
    );
    let to_euler_order = selector("to_euler_order")?;
    ensure!(
        (0..=6).contains(&to_euler_order),
        "invalid transform output euler order {to_euler_order}"
    );
    let mix_mode_loc = selector("mix_mode_loc")?;
    ensure!(
        (0..=1).contains(&mix_mode_loc),
        "invalid transform location mix mode {mix_mode_loc}"
    );
    let mix_mode_rot = selector("mix_mode_rot")?;
    ensure!(
        (0..=3).contains(&mix_mode_rot),
        "invalid transform rotation mix mode {mix_mode_rot}"
    );
    let mix_mode_scale = selector("mix_mode_scale")?;
    ensure!(
        (0..=1).contains(&mix_mode_scale),
        "invalid transform scale mix mode {mix_mode_scale}"
    );
    Ok(Decoded {
        target: data.ptr("tar"),
        subtarget: data.string("subtarget").to_owned(),
        transform: TransformConstraint {
            from,
            to,
            map,
            expo: expo != 0,
            from_rotation_mode,
            to_euler_order,
            mix_mode_loc,
            mix_mode_rot,
            mix_mode_scale,
            from_min: float3_field(data, "from_min")?,
            from_max: float3_field(data, "from_max")?,
            to_min: float3_field(data, "to_min")?,
            to_max: float3_field(data, "to_max")?,
            from_min_rot: float3_field(data, "from_min_rot")?,
            from_max_rot: float3_field(data, "from_max_rot")?,
            to_min_rot: float3_field(data, "to_min_rot")?,
            to_max_rot: float3_field(data, "to_max_rot")?,
            from_min_scale: float3_field(data, "from_min_scale")?,
            from_max_scale: float3_field(data, "from_max_scale")?,
            to_min_scale: float3_field(data, "to_min_scale")?,
            to_max_scale: float3_field(data, "to_max_scale")?,
        },
    })
}
