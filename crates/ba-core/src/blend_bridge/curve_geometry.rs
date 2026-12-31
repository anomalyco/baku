//! Legacy Curve deformation. Path lengths are computed in curve space;
//! only Array fit converts them by the target's uniform scale factor.
use super::{Blend, Mesh, Object};
use ba_data_abi::blend::curves::DeformPath;
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::FRAC_1_SQRT_2 as H;

const MOD_CURVE_INVERT_VGROUP: i64 = 1 << 0;

pub(super) fn track_quat(axis: usize) -> Option<Quat> {
    Some(match axis {
        0 => Quat::from_xyzw(0., -H, 0., H),
        1 => Quat::from_xyzw(0.5, 0.5, 0.5, 0.5),
        2 => Quat::IDENTITY,
        3 => Quat::from_xyzw(-0.5, 0.5, 0.5, 0.5),
        4 => Quat::from_xyzw(-0.5, -0.5, 0.5, 0.5),
        5 => Quat::from_xyzw(H, H, 0., 0.),
        _ => return None,
    })
}

pub(super) fn deform_local(
    axis: usize,
    local: [f32; 3],
    point: [f32; 3],
    [w, x, y, z]: [f32; 4],
    radius: f32,
) -> Option<Vec3> {
    let delta = match axis {
        0 | 3 => Vec3::new(0., local[2], -local[1]),
        1 => Vec3::new(local[0], 0., local[2]),
        2 => Vec3::new(local[0], local[1], 0.),
        4 => Vec3::new(-local[2], 0., local[0]),
        5 => Vec3::new(-local[0], -local[1], 0.),
        _ => return None,
    };
    let q = (Quat::from_xyzw(x, y, z, w) * track_quat(axis)?).normalize();
    Some(Vec3::from(point) + q * (radius * delta))
}

pub(super) fn apply(file: &Blend<'_>, owner: &Object, old: u64, mesh: &Mesh) -> Option<Mesh> {
    let m = file.get(old)?;
    if m.ty() != "CurveModifierData" || m.int("flag") & !MOD_CURVE_INVERT_VGROUP != 0 {
        return None;
    }
    let target = m.ptr("object");
    let axis = (m.int("defaxis") - 1).clamp(0, 5) as usize;
    let transform = Mat4::from_cols_array_2d(&file.object_world(target)?).inverse()
        * Mat4::from_cols_array_2d(&owner.matrix_world);
    let inverse = transform.inverse();
    if !inverse.is_finite() || !transform.is_finite() {
        return None;
    }
    let path = DeformPath::read(file, target)?;
    let mut output = mesh.clone();
    output.normals.clear();
    output.custom_normals = None;
    let index = axis % 3;
    let group_name = m.string("name");
    let group = if group_name.is_empty() {
        None
    } else {
        mesh.vertex_groups.iter().position(|g| g == group_name)
    };
    let has_deform = file.get(mesh.old).is_some_and(|mesh| {
        mesh.ptr("dvert") != 0
            || mesh
                .array("vert_data.layers")
                .chain(mesh.array("vdata.layers"))
                .any(|l| l.int("type") == 2 && l.ptr("data") != 0)
    });
    let use_dverts = group.is_some() && has_deform;
    if use_dverts && mesh.weights.len() != mesh.positions.len() {
        return None;
    }
    let invert = m.int("flag") & MOD_CURVE_INVERT_VGROUP != 0;
    let weight = |vertex: usize| -> f32 {
        let Some(group) = group else { return 1. };
        if !use_dverts {
            return 1.;
        }
        let found = mesh.weights[vertex]
            .iter()
            .find(|w| w.0 as usize == group)
            .map_or(0., |w| w.1);
        if invert { 1. - found } else { found }
    };
    let mut low = f32::INFINITY;
    let mut high = f32::NEG_INFINITY;
    if !path.bounds_off {
        for (i, p) in output.positions.iter_mut().enumerate() {
            if weight(i) <= 0. {
                continue;
            }
            let q = transform.transform_point3((*p).into());
            *p = q.to_array();
            low = low.min(p[index]);
            high = high.max(p[index]);
        }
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
    for (i, p) in output.positions.iter_mut().enumerate() {
        let weight = weight(i);
        if weight <= 0. {
            continue;
        }
        let local = if path.bounds_off {
            transform.transform_point3((*p).into()).to_array()
        } else {
            *p
        };
        let distance = if reverse {
            start - local[index]
        } else {
            local[index] - start
        };
        let t = if length > f32::EPSILON {
            distance / length
        } else {
            0.
        };
        let (point, quat, radius) = path.sample(t)?;
        let deformed = deform_local(axis, local, point, quat, radius)?;
        let blended = Vec3::from(local).lerp(deformed, weight);
        let out = inverse.transform_point3(blended);
        if !out.is_finite() {
            return None;
        }
        *p = out.to_array();
    }
    Some(output)
}
