//! Legacy Curve deformation. Path lengths are computed in curve space;
//! only Array fit converts them by the target's uniform scale factor.
use super::{Blend, Mesh, Object};
use ba_blend::curves::DeformPath;
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::FRAC_1_SQRT_2 as H;

pub(super) fn apply(file: &Blend<'_>, owner: &Object, old: u64, mesh: &Mesh) -> Option<Mesh> {
    let m = file.get(old)?;
    if m.ty() != "CurveModifierData" || !m.string("name").is_empty() || m.int("flag") != 0 {
        return None;
    }
    let target = m.ptr("object");
    let axis = usize::try_from(m.int("defaxis") - 1).ok()?;
    let transform = Mat4::from_cols_array_2d(&file.object_world(target)?).inverse()
        * Mat4::from_cols_array_2d(&file.object_world(owner.old)?);
    let inverse = transform.inverse();
    if !inverse.is_finite() || !transform.is_finite() {
        return None;
    }
    let path = DeformPath::read(file, target)?;
    let mut output = mesh.clone();
    output.normals.clear();
    output.custom_normals = None;
    let index = axis % 3;
    let mut low = f32::INFINITY;
    let mut high = f32::NEG_INFINITY;
    for p in &mut output.positions {
        *p = transform.transform_point3((*p).into()).to_array();
        low = low.min(p[index]);
        high = high.max(p[index]);
    }
    let reverse = axis > 2;
    let start = if path.bounds_off {
        0.
    } else if reverse {
        high
    } else {
        low
    };
    let length = if !path.stretch {
        path.length()
    } else if path.bounds_off {
        1.
    } else {
        high - low
    };
    let track = match axis {
        0 => Quat::from_xyzw(0., -H, 0., H),
        1 => Quat::from_xyzw(0.5, 0.5, 0.5, 0.5),
        2 => Quat::IDENTITY,
        3 => Quat::from_xyzw(0., H, 0., H),
        4 => Quat::from_xyzw(-0.5, -0.5, 0.5, 0.5),
        5 => Quat::from_xyzw(H, H, 0., 0.),
        _ => return None,
    };
    for p in &mut output.positions {
        let distance = if reverse {
            start - p[index]
        } else {
            p[index] - start
        };
        let t = if length > f32::EPSILON {
            distance / length
        } else {
            0.
        };
        let (point, [w, x, y, z], radius) = path.sample(t)?;
        let delta = match axis {
            0 | 3 => Vec3::new(0., p[2], -p[1]),
            1 => Vec3::new(p[0], 0., p[2]),
            2 => Vec3::new(p[0], p[1], 0.),
            4 => Vec3::new(-p[2], 0., p[0]),
            _ => Vec3::new(-p[0], -p[1], 0.),
        };
        let q = (Quat::from_xyzw(x, y, z, w) * track).normalize();
        let out = inverse.transform_point3(Vec3::from(point) + q * (radius * delta));
        if !out.is_finite() {
            return None;
        }
        *p = out.to_array();
    }
    Some(output)
}
