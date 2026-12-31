//! Blender 5.3 `MOD_warp.cc` evaluator (`warpModifier_do`).
use ba_data_abi::blend::{Blend, mesh::Mesh, scene::Object};
use glam::{Mat4, Vec3};

const VOLUME_PRESERVE: i64 = 1 << 0;
const INVERT_VGROUP: i64 = 1 << 1;

fn invert(m: Mat4) -> Option<Mat4> {
    let det = m.determinant();
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let inv = m.inverse();
    inv.is_finite().then_some(inv)
}

fn blend_m4(a: Mat4, b: Mat4, fac: f32) -> Mat4 {
    let (sa, ra, ta) = a.to_scale_rotation_translation();
    let (sb, rb, tb) = b.to_scale_rotation_translation();
    let s = sa.lerp(sb, fac);
    let r = ra.slerp(if ra.dot(rb) < 0.0 { -rb } else { rb }, fac);
    let t = ta.lerp(tb, fac);
    Mat4::from_scale_rotation_translation(s, r.normalize(), t)
}

pub(super) fn apply(
    file: &Blend<'_>,
    owner: &Object,
    old: u64,
    mesh: &Mesh,
    nodes: &super::nodes_mesh::NodesContext,
) -> Option<Mesh> {
    let raw = file.get(old).filter(|v| v.ty() == "WarpModifierData")?;
    if raw.ptr("texture") != 0 {
        return None;
    }
    if !raw.string("bone_from").is_empty() || !raw.string("bone_to").is_empty() {
        return None;
    }
    let from_old = raw.ptr("object_from");
    let to_old = raw.ptr("object_to");
    if from_old == 0 || to_old == 0 || mesh.positions.is_empty() {
        return Some(mesh.clone());
    }
    let falloff_type = raw.int("falloff_type");
    // Curve falloff (1) requires CurveMapping evaluation; decline if selected.
    if falloff_type == 1 || !(0..=8).contains(&falloff_type) {
        return None;
    }
    let mut strength = raw.float("strength");
    let falloff_radius = raw.float("falloff_radius");
    if !strength.is_finite() || !falloff_radius.is_finite() {
        return None;
    }
    let owner_world = nodes.worlds.get(&owner.old).copied().or_else(|| {
        file.object_world(owner.old)
            .map(|m| Mat4::from_cols_array_2d(&m))
    })?;
    let from_world = nodes.worlds.get(&from_old).copied().or_else(|| {
        file.object_world(from_old)
            .map(|m| Mat4::from_cols_array_2d(&m))
    })?;
    let to_world = nodes.worlds.get(&to_old).copied().or_else(|| {
        file.object_world(to_old)
            .map(|m| Mat4::from_cols_array_2d(&m))
    })?;

    let obinv = invert(owner_world)?;
    let mat_from = obinv * from_world;
    let mat_to = obinv * to_world;
    let mat_from_inv = invert(mat_from)?;
    let mut mat_final = mat_from_inv * mat_to;

    if strength < 0.0 {
        strength = -strength;
        let loc = mat_final.w_axis.truncate();
        mat_final = invert(mat_final)?;
        mat_final.w_axis = (-loc).extend(1.0);
    }

    let flag = raw.int("flag");
    let invert_vg = flag & INVERT_VGROUP != 0;
    let vol_preserve = flag & VOLUME_PRESERVE != 0;
    let defgrp_name = raw.string("defgrp_name");
    let group_idx = if defgrp_name.is_empty() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|g| g == defgrp_name)
            .and_then(|i| u32::try_from(i).ok())
    };
    if !defgrp_name.is_empty() && (group_idx.is_none() || mesh.weights.is_empty()) {
        // MOD_get_vgroup leaves defgrp_index = -1 when group is missing on mesh -> acts unmasked or wait:
        // In MOD_warp.cc: if dvert == nullptr, defgrp_index = -1 -> uses weight = strength.
    }
    let use_dvert = group_idx.is_some() && !mesh.weights.is_empty();
    let falloff_radius_sq = falloff_radius * falloff_radius;
    let from_origin = mat_from.w_axis.truncate();

    let mut out = mesh.clone();
    out.normals.clear();
    out.custom_normals = None;

    for (i, pos_slot) in out.positions.iter_mut().enumerate() {
        let mut co = Vec3::from(*pos_slot);
        let mut fac = if falloff_type == 0 {
            1.0
        } else {
            let d2 = co.distance_squared(from_origin);
            if !(d2 < falloff_radius_sq && falloff_radius != 0.0) {
                continue;
            }
            let f = (falloff_radius - d2.sqrt()) / falloff_radius;
            if f == 0.0 {
                continue;
            }
            f
        };

        let weight = if use_dvert && let Some(g) = group_idx {
            let raw_w = out
                .weights
                .get(i)
                .and_then(|l| l.iter().find(|&&(idx, _)| idx == g).map(|&(_, w)| w))
                .unwrap_or(0.0);
            let w = (if invert_vg { 1.0 - raw_w } else { raw_w }) * strength;
            if w <= 0.0 {
                continue;
            }
            w
        } else {
            strength
        };

        fac = match falloff_type {
            0 | 6 => 1.0,
            2 => fac * fac,
            3 => 3.0 * fac * fac - 2.0 * fac * fac * fac,
            4 => fac.sqrt(),
            5 => fac,
            7 => (2.0 * fac - fac * fac).max(0.0).sqrt(),
            8 => fac * (2.0 - fac),
            _ => return None,
        };
        fac *= weight;
        if fac != 0.0 {
            co = mat_from_inv.transform_point3(co);
            if (fac - 1.0).abs() == 0.0 {
                co = mat_final.transform_point3(co);
            } else if vol_preserve {
                let tmat = blend_m4(Mat4::IDENTITY, mat_final, fac);
                co = tmat.transform_point3(co);
            } else {
                let tvec = mat_final.transform_point3(co);
                co = co.lerp(tvec, fac);
            }
            co = mat_from.transform_point3(co);
            if !co.is_finite() {
                return None;
            }
            *pos_slot = co.to_array();
        }
    }
    Some(out)
}
