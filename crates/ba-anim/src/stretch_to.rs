//! Decoding and evaluation for Blender's Stretch To pose constraint (kind 15).
//!
//! `ba_data_abi::blend::pose::Constraint` carries only the common fields for Stretch To,
//! so the binder reads `bStretchToConstraint` from the raw constraint block.
//! The solver mirrors `stretchto_evaluate` in Blender's constraint.cc.

use super::{damptrack_do_transform, orthogonalize_m4_stable};
use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::Value;
use ba_data_abi::blend::pose::{Constraint, Pose};
use glam::{Mat4, Vec3};

/// Blender constraint type code for Stretch To.
pub const KIND: i32 = 15;

const STRETCHTOCON_USE_BULGE_MIN: i32 = 1 << 0;
const STRETCHTOCON_USE_BULGE_MAX: i32 = 1 << 1;

const VOLUME_XZ: i32 = 0;
const VOLUME_X: i32 = 1;
const VOLUME_Z: i32 = 2;
const NO_VOLUME: i32 = 3;

const PLANE_X: i32 = 0;
const SWING_Y: i32 = 1;
const PLANE_Z: i32 = 2;

const TRACK_Y: i32 = 1;

/// Type-specific fields of `bStretchToConstraint`.
#[derive(Debug, Clone, PartialEq)]
pub struct StretchTo {
    pub flag: i32,
    pub volmode: i32,
    pub plane: i32,
    pub orglength: f32,
    pub bulge: f32,
    pub bulge_min: f32,
    pub bulge_max: f32,
    pub bulge_smooth: f32,
}

impl Default for StretchTo {
    fn default() -> Self {
        Self {
            flag: 0,
            volmode: VOLUME_XZ,
            plane: SWING_Y,
            orglength: 0.0,
            bulge: 1.0,
            bulge_min: 1.0,
            bulge_max: 1.0,
            bulge_smooth: 0.0,
        }
    }
}

/// One decoded Stretch To constraint in pose-channel order.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    /// Serialized target Object address from `bStretchToConstraint.tar`.
    pub target: u64,
    /// Target bone or object name.
    pub subtarget: String,
    pub stretch: StretchTo,
}

fn int_value(field: Value<'_>, what: &str) -> Result<i32> {
    ensure!(
        matches!(field.ty(), "char" | "uchar" | "short" | "ushort" | "int")
            && matches!(field.bytes().len(), 1 | 2 | 4),
        "invalid stretch constraint field {what}"
    );
    let value = field.int("");
    i32::try_from(value).map_err(|_| anyhow::anyhow!("invalid stretch constraint field {what}"))
}

fn int_field(data: Value<'_>, name: &str) -> Result<i32> {
    let field = data
        .field(name)
        .with_context(|| format!("missing stretch constraint field {name}"))?;
    int_value(field, name)
}

fn float_field(data: Value<'_>, name: &str) -> Result<f32> {
    let field = data
        .field(name)
        .with_context(|| format!("missing stretch constraint field {name}"))?;
    ensure!(
        field.ty() == "float" && field.bytes().len() == 4,
        "invalid stretch constraint field {name}"
    );
    let value = data.float(name);
    ensure!(
        value.is_finite(),
        "non-finite stretch constraint field {name}"
    );
    Ok(value)
}

fn decode_one(raw: Value<'_>, c: &Constraint) -> Result<Decoded> {
    ensure!(c.kind == KIND, "not a Stretch To constraint");
    let data = raw
        .follow("data")
        .context("missing stretch constraint data")?;
    ensure!(data.ty() == "bStretchToConstraint", "wrong data type");
    ensure!(
        data.field("tar").is_some() && data.field("subtarget").is_some(),
        "missing stretch constraint target"
    );
    let flag = if data.field("flag").is_some() {
        int_field(data, "flag")?
    } else {
        0
    };
    let volmode = int_field(data, "volmode")?;
    ensure!(
        (VOLUME_XZ..=NO_VOLUME).contains(&volmode),
        "invalid stretch volume mode {volmode}"
    );
    let plane = int_field(data, "plane")?;
    ensure!(
        (PLANE_X..=PLANE_Z).contains(&plane),
        "invalid stretch plane mode {plane}"
    );
    let orglength = float_field(data, "orglength")?;
    ensure!(orglength >= 0.0, "invalid stretch original length");
    let bulge = float_field(data, "bulge")?;
    let bulge_min = if flag & STRETCHTOCON_USE_BULGE_MIN != 0 {
        float_field(data, "bulge_min")?
    } else {
        1.
    };
    let bulge_max = if flag & STRETCHTOCON_USE_BULGE_MAX != 0 {
        float_field(data, "bulge_max")?
    } else {
        1.
    };
    let bulge_smooth = if flag & 3 != 0 {
        float_field(data, "bulge_smooth")?
    } else {
        0.
    };
    Ok(Decoded {
        target: data.ptr("tar"),
        subtarget: data.string("subtarget").to_owned(),
        stretch: StretchTo {
            flag,
            volmode,
            plane,
            orglength,
            bulge,
            bulge_min,
            bulge_max,
            bulge_smooth,
        },
    })
}

/// Decode all Stretch To constraints of a pose, aligned with `pose.channels`
/// and each channel's constraint list. Non-Stretch constraints map to `None`.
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
        .context("missing pose block for stretch constraint decoding")?;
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

fn normalize_m4_ex(matrix: &mut Mat4) -> Vec3 {
    let mut size = Vec3::ZERO;
    for (i, axis) in [&mut matrix.x_axis, &mut matrix.y_axis, &mut matrix.z_axis]
        .into_iter()
        .enumerate()
    {
        size[i] = axis.truncate().length();
        if size[i] > 0. {
            *axis /= size[i];
        }
    }
    size
}

fn rescale_m4(matrix: &mut Mat4, size: Vec3) {
    matrix.x_axis = (matrix.x_axis.truncate() * size.x).extend(matrix.x_axis.w);
    matrix.y_axis = (matrix.y_axis.truncate() * size.y).extend(matrix.y_axis.w);
    matrix.z_axis = (matrix.z_axis.truncate() * size.z).extend(matrix.z_axis.w);
}

fn interpf(a: f32, b: f32, t: f32) -> f32 {
    t * a + (1. - t) * b
}

/// Evaluate Stretch To in the constraint's owner/target spaces.
pub fn evaluate_raw(owner: Mat4, target: Option<Mat4>, data: &StretchTo) -> Result<Mat4> {
    let target = target.context("missing Stretch To target")?;
    ensure!(owner.is_finite(), "non-finite Stretch To owner");
    ensure!(target.is_finite(), "non-finite Stretch To target");
    ensure!(
        (VOLUME_XZ..=NO_VOLUME).contains(&data.volmode),
        "invalid stretch volume mode {}",
        data.volmode
    );
    ensure!(
        (PLANE_X..=PLANE_Z).contains(&data.plane),
        "invalid stretch plane mode {}",
        data.plane
    );
    ensure!(data.bulge.is_finite(), "non-finite stretch bulge");
    let mut owner = owner;
    if data.plane == SWING_Y {
        orthogonalize_m4_stable(&mut owner, 1, false);
    }
    let mut size = normalize_m4_ex(&mut owner);
    let xx = owner.x_axis.truncate();
    let zz = owner.z_axis.truncate();
    let mut direction = target.w_axis.truncate() - owner.w_axis.truncate();
    let distance = direction.length();
    if distance > 0.0 {
        direction /= distance;
    }
    ensure!(
        size.y.is_finite() && size.y.abs() > 1e-20,
        "degenerate Stretch To owner scale"
    );
    let dist = distance / size.y;
    // The saved-frame evaluator is order independent. Never initialize
    // a shared rest length from whichever seek happens to run first.
    let orglength = data.orglength;
    ensure!(
        orglength.is_finite() && orglength > 0. && dist > 0. && dist.is_finite(),
        "unbound or degenerate Stretch To length"
    );
    let mut scale = Vec3::new(1.0, dist / orglength, 1.0);
    let mut bulge = (orglength / dist).powf(data.bulge);
    if bulge > 1.0 && data.flag & STRETCHTOCON_USE_BULGE_MAX != 0 {
        let bulge_max = data.bulge_max.max(1.0);
        let hard = bulge.min(bulge_max);
        let range = bulge_max - 1.0;
        let scale_fac = if range > 0.0 { 1.0 / range } else { 0.0 };
        let soft = 1.0 + range * ((bulge - 1.0) * scale_fac).atan() / std::f32::consts::FRAC_PI_2;
        bulge = interpf(soft, hard, data.bulge_smooth);
    }
    if bulge < 1.0 && data.flag & STRETCHTOCON_USE_BULGE_MIN != 0 {
        let bulge_min = data.bulge_min.clamp(0.0, 1.0);
        let hard = bulge.max(bulge_min);
        let range = 1.0 - bulge_min;
        let scale_fac = if range > 0.0 { 1.0 / range } else { 0.0 };
        let soft = 1.0 - range * ((1.0 - bulge) * scale_fac).atan() / std::f32::consts::FRAC_PI_2;
        bulge = interpf(soft, hard, data.bulge_smooth);
    }
    match data.volmode {
        VOLUME_XZ => {
            scale.x = bulge.sqrt();
            scale.z = scale.x;
        }
        VOLUME_X => {
            scale.x = bulge;
            scale.z = 1.0;
        }
        VOLUME_Z => {
            scale.x = 1.0;
            scale.z = bulge;
        }
        NO_VOLUME => {
            scale.x = 1.0;
            scale.z = 1.0;
        }
        _ => unreachable!(),
    }
    ensure!(scale.is_finite(), "invalid Stretch To scale");
    size *= scale;
    match data.plane {
        SWING_Y => {
            owner = damptrack_do_transform(owner, direction, TRACK_Y);
        }
        PLANE_X => {
            let orth = {
                let v = xx.cross(direction);
                let len = v.length();
                ensure!(len > 1e-20, "degenerate Stretch To plane X");
                v / len
            };
            owner.y_axis = direction.extend(0.0);
            owner.z_axis = orth.extend(0.0);
            let x = {
                let v = direction.cross(orth);
                let len = v.length();
                ensure!(len > 1e-20, "degenerate Stretch To plane X");
                v / len
            };
            owner.x_axis = x.extend(0.0);
        }
        PLANE_Z => {
            let orth = {
                let v = zz.cross(direction);
                let len = v.length();
                ensure!(len > 1e-20, "degenerate Stretch To plane Z");
                v / len
            };
            owner.y_axis = direction.extend(0.0);
            owner.x_axis = (-orth).extend(0.0);
            let z = {
                let v = direction.cross(orth);
                let len = v.length();
                ensure!(len > 1e-20, "degenerate Stretch To plane Z");
                v / len
            };
            owner.z_axis = z.extend(0.0);
        }
        _ => unreachable!(),
    }
    rescale_m4(&mut owner, size);
    ensure!(
        owner.is_finite(),
        "Stretch To produced a non-finite transform"
    );
    Ok(owner)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stretch_aims_y_and_preserves_volume() -> Result<()> {
        for plane in [PLANE_X, SWING_Y, PLANE_Z] {
            let data = StretchTo {
                plane,
                orglength: 2.,
                bulge: 1.,
                ..Default::default()
            };
            let start = Vec3::new(3., 4., -1.);
            let owner = Mat4::from_scale_rotation_translation(
                Vec3::new(2., 3., 4.),
                glam::Quat::IDENTITY,
                start,
            );
            let target = Vec3::new(8., -2., 3.);
            let m = evaluate_raw(owner, Some(Mat4::from_translation(target)), &data)?;
            assert!(m.transform_point3(2. * Vec3::Y).abs_diff_eq(target, 2e-5));
            assert!((m.determinant() - owner.determinant()).abs() < 3e-5);
        }
        Ok(())
    }

    #[test]
    fn hard_bulge_limits_and_unbound_length() -> Result<()> {
        let target = Some(Mat4::from_translation(Vec3::Y * 4.));
        let mut data = StretchTo {
            flag: STRETCHTOCON_USE_BULGE_MIN,
            bulge: 1.,
            bulge_min: 0.5,
            volmode: VOLUME_X,
            ..Default::default()
        };
        assert!(evaluate_raw(Mat4::IDENTITY, target, &data).is_err());
        data.orglength = 1.;
        let m = evaluate_raw(Mat4::IDENTITY, target, &data)?;
        assert_eq!(m.x_axis.x, 0.5);
        assert_eq!(m.y_axis.y, 4.);
        assert_eq!(m.z_axis.z, 1.);
        Ok(())
    }
}
