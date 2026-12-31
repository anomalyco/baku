//! Blender 5.3 `MOD_cast.cc` evaluator (sphere, cylinder, and cuboid modes).
use ba_data_abi::blend::{Blend, mesh::Mesh, scene::Object};
use glam::{Mat4, Vec3};

const INVERT_VGROUP: i64 = 1 << 0;
const CAST_X: i64 = 1 << 1;
const CAST_Y: i64 = 1 << 2;
const CAST_Z: i64 = 1 << 3;
const USE_OB_TRANSFORM: i64 = 1 << 4;
const SIZE_FROM_RADIUS: i64 = 1 << 5;

const TYPE_SPHERE: i64 = 0;
const TYPE_CYLINDER: i64 = 1;
const TYPE_CUBOID: i64 = 2;

fn invert(m: Mat4) -> Option<Mat4> {
    let det = m.determinant();
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let inv = m.inverse();
    inv.is_finite().then_some(inv)
}

pub(super) fn apply(
    file: &Blend<'_>,
    owner: &Object,
    old: u64,
    mesh: &Mesh,
    nodes: &super::nodes_mesh::NodesContext,
) -> Option<Mesh> {
    let raw = file.get(old).filter(|v| v.ty() == "CastModifierData")?;
    let cast_type = raw.int("type");
    if !matches!(cast_type, TYPE_SPHERE | TYPE_CYLINDER | TYPE_CUBOID) {
        return None;
    }
    let mut flag = raw.int("flag");
    if cast_type == TYPE_CYLINDER {
        flag &= !CAST_Z;
    }
    if flag & (CAST_X | CAST_Y | CAST_Z) == 0 || mesh.positions.is_empty() {
        return Some(mesh.clone());
    }
    let fac_orig = raw.float("fac");
    let radius = raw.float("radius");
    let size = raw.float("size");
    if !fac_orig.is_finite() || !radius.is_finite() || !size.is_finite() {
        return None;
    }
    let has_radius = radius > f32::EPSILON;
    let invert_vg = flag & INVERT_VGROUP != 0;
    let defgrp_name = raw.string("defgrp_name");
    let group_idx = if defgrp_name.is_empty() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|g| g == defgrp_name)
            .and_then(|i| u32::try_from(i).ok())
    };
    let use_dvert = group_idx.is_some() && !mesh.weights.is_empty();

    let ctrl_old = raw.ptr("object");
    let mut center = Vec3::ZERO;
    let mut mat = Mat4::IDENTITY;
    let mut imat = Mat4::IDENTITY;
    let has_ctrl = ctrl_old != 0;
    if has_ctrl {
        let owner_world = nodes.worlds.get(&owner.old).copied().or_else(|| {
            file.object_world(owner.old)
                .map(|m| Mat4::from_cols_array_2d(&m))
        })?;
        let ctrl_world = nodes.worlds.get(&ctrl_old).copied().or_else(|| {
            file.object_world(ctrl_old)
                .map(|m| Mat4::from_cols_array_2d(&m))
        })?;
        if flag & USE_OB_TRANSFORM != 0 {
            let ctrl_inv = invert(ctrl_world)?;
            mat = ctrl_inv * owner_world;
            imat = invert(mat)?;
        }
        let world_to_obj = invert(owner_world)?;
        center = world_to_obj.transform_point3(ctrl_world.w_axis.truncate());
    }

    let mut out = mesh.clone();
    out.normals.clear();
    out.custom_normals = None;

    if cast_type == TYPE_CUBOID {
        let (min_b, max_b) = if (flag & SIZE_FROM_RADIUS != 0) && has_radius {
            (Vec3::splat(-radius), Vec3::splat(radius))
        } else if (flag & SIZE_FROM_RADIUS == 0) && size > 0.0 {
            (Vec3::splat(-size), Vec3::splat(size))
        } else {
            let mut mn = Vec3::splat(f32::INFINITY);
            let mut mx = Vec3::splat(f32::NEG_INFINITY);
            if has_ctrl {
                mn = mn.min(center);
                mx = mx.max(center);
                for &p in &out.positions {
                    let v = Vec3::from(p) - center;
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            } else {
                for &p in &out.positions {
                    let v = Vec3::from(p);
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            let sym = Vec3::new(
                mn.x.abs().max(mx.x.abs()),
                mn.y.abs().max(mx.y.abs()),
                mn.z.abs().max(mx.z.abs()),
            );
            (-sym, sym)
        };

        for (i, pos_slot) in out.positions.iter_mut().enumerate() {
            let mut tmp = Vec3::from(*pos_slot);
            if has_ctrl {
                if flag & USE_OB_TRANSFORM != 0 {
                    tmp = mat.transform_point3(tmp);
                } else {
                    tmp -= center;
                }
            }
            if has_radius && (tmp.x.abs() > radius || tmp.y.abs() > radius || tmp.z.abs() > radius)
            {
                continue;
            }
            let mut fac = fac_orig;
            if use_dvert && let Some(g) = group_idx {
                let raw_w = out
                    .weights
                    .get(i)
                    .and_then(|l| l.iter().find(|&&(idx, _)| idx == g).map(|&(_, w)| w))
                    .unwrap_or(0.0);
                let w = if invert_vg { 1.0 - raw_w } else { raw_w };
                if w == 0.0 {
                    continue;
                }
                fac = fac_orig * w;
            }
            let facm = 1.0 - fac;
            let apex = Vec3::new(
                if tmp.x > 0.0 { max_b.x } else { min_b.x },
                if tmp.y > 0.0 { max_b.y } else { min_b.y },
                if tmp.z > 0.0 { max_b.z } else { min_b.z },
            );
            let d = [tmp.x / apex.x, tmp.y / apex.y, tmp.z / apex.z];
            let mut dmax = d[0];
            let mut coord = 0usize;
            if d[1] > dmax {
                dmax = d[1];
                coord = 1;
            }
            if d[2] > dmax {
                coord = 2;
            }
            let tc = tmp[coord];
            if tc.abs() < f32::EPSILON {
                continue;
            }
            let fbb = apex[coord] / tc;
            if flag & CAST_X != 0 {
                tmp.x = facm * tmp.x + fac * tmp.x * fbb;
            }
            if flag & CAST_Y != 0 {
                tmp.y = facm * tmp.y + fac * tmp.y * fbb;
            }
            if flag & CAST_Z != 0 {
                tmp.z = facm * tmp.z + fac * tmp.z * fbb;
            }
            if has_ctrl {
                if flag & USE_OB_TRANSFORM != 0 {
                    tmp = imat.transform_point3(tmp);
                } else {
                    tmp += center;
                }
            }
            if !tmp.is_finite() {
                return None;
            }
            *pos_slot = tmp.to_array();
        }
        return Some(out);
    }

    let mut len = if flag & SIZE_FROM_RADIUS != 0 {
        radius
    } else {
        size
    };
    if len <= 0.0 {
        let sum: f32 = out
            .positions
            .iter()
            .map(|&p| center.distance(Vec3::from(p)))
            .sum();
        len = sum / out.positions.len() as f32;
        if len == 0.0 {
            len = 10.0;
        }
    }

    for (i, pos_slot) in out.positions.iter_mut().enumerate() {
        let mut tmp = Vec3::from(*pos_slot);
        if has_ctrl {
            if flag & USE_OB_TRANSFORM != 0 {
                tmp = mat.transform_point3(tmp);
            } else {
                tmp -= center;
            }
        }
        let mut vec = tmp;
        if cast_type == TYPE_CYLINDER {
            vec.z = 0.0;
        }
        if has_radius && vec.length() > radius {
            continue;
        }
        let mut fac = fac_orig;
        if use_dvert && let Some(g) = group_idx {
            let raw_w = out
                .weights
                .get(i)
                .and_then(|l| l.iter().find(|&&(idx, _)| idx == g).map(|&(_, w)| w))
                .unwrap_or(0.0);
            let w = if invert_vg { 1.0 - raw_w } else { raw_w };
            if w == 0.0 {
                continue;
            }
            fac = fac_orig * w;
        }
        let facm = 1.0 - fac;
        vec = vec.normalize_or_zero();
        if flag & CAST_X != 0 {
            tmp.x = fac * vec.x * len + facm * tmp.x;
        }
        if flag & CAST_Y != 0 {
            tmp.y = fac * vec.y * len + facm * tmp.y;
        }
        if flag & CAST_Z != 0 {
            tmp.z = fac * vec.z * len + facm * tmp.z;
        }
        if has_ctrl {
            if flag & USE_OB_TRANSFORM != 0 {
                tmp = imat.transform_point3(tmp);
            } else {
                tmp += center;
            }
        }
        if !tmp.is_finite() {
            return None;
        }
        *pos_slot = tmp.to_array();
    }
    Some(out)
}
