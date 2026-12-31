//! Blender 5.3 `MOD_meshdeform.cc` evaluator for bound static and dynamic
//! Mesh Deform cages (`bindcagecos`, `bindinfluences`/`bindoffsets`,
//! `bindweights` legacy fallback, and `dyngrid`/`dyninfluences`/`dynverts`).
use ba_data_abi::blend::{
    Blend,
    mesh::Mesh,
    scene::{Object, ObjectType},
};
use glam::{Mat3, Mat4, Vec3};

const INVERT_VGROUP: i64 = 1 << 0;
const DYNAMIC_BIND: i64 = 1 << 1;
const MIN_INFLUENCE: f32 = 0.00001;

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
    remaining: &mut usize,
    nodes: &super::nodes_mesh::NodesContext,
) -> Option<Mesh> {
    let raw = file
        .get(old)
        .filter(|v| v.ty() == "MeshDeformModifierData")?;
    let target_old = raw.ptr("object");
    if target_old == 0 || target_old == owner.old {
        return Some(mesh.clone());
    }
    let target_obj = match nodes.objects.iter().find(|o| o.old == target_old) {
        Some(o) => o.clone(),
        None => file.object(target_old)?,
    };
    if target_obj.ty != ObjectType::Mesh {
        return None;
    }
    let Some(bindcage_bytes) = raw.data("bindcagecos") else {
        return Some(mesh.clone());
    };
    let verts_num = usize::try_from(raw.int("verts_num").max(raw.int("totvert"))).ok()?;
    let cage_verts_num =
        usize::try_from(raw.int("cage_verts_num").max(raw.int("totcagevert"))).ok()?;
    if verts_num != mesh.positions.len() {
        return Some(mesh.clone());
    }
    if bindcage_bytes.len() < cage_verts_num.checked_mul(12)? {
        return None;
    }

    let target_mesh = super::target_mesh(file, target_old, remaining, nodes).ok()?;
    if target_mesh.positions.len() != cage_verts_num {
        return Some(mesh.clone());
    }

    let owner_world = nodes.worlds.get(&owner.old).copied().or_else(|| {
        file.object_world(owner.old)
            .map(|m| Mat4::from_cols_array_2d(&m))
    })?;
    let target_world = nodes.worlds.get(&target_old).copied().or_else(|| {
        file.object_world(target_old)
            .map(|m| Mat4::from_cols_array_2d(&m))
    })?;
    let imat = invert(target_world)?;
    let cagemat = imat * owner_world;
    let bindmat = Mat4::from_cols_array(&raw.floats::<16>("bindmat"));
    if !bindmat.is_finite() {
        return None;
    }
    let cmat = bindmat * cagemat;
    let iobmat = invert(cmat)?;
    let icagemat = Mat3::from_mat4(iobmat);

    let endian = raw.header().endian;
    let read_f32 = |bytes: &[u8], off: usize| -> Option<f32> {
        Some(endian.f32(bytes.get(off..off + 4)?.try_into().ok()?))
    };
    let read_i32 = |bytes: &[u8], off: usize| -> Option<i32> {
        Some(endian.u32(bytes.get(off..off + 4)?.try_into().ok()?) as i32)
    };

    let mut dco = Vec::with_capacity(cage_verts_num);
    for (a, &cage_pos) in target_mesh.positions.iter().enumerate() {
        let bx = read_f32(bindcage_bytes, a * 12)?;
        let by = read_f32(bindcage_bytes, a * 12 + 4)?;
        let bz = read_f32(bindcage_bytes, a * 12 + 8)?;
        let co = bindmat.transform_point3(Vec3::from(cage_pos));
        let delta = co - Vec3::new(bx, by, bz);
        if !delta.is_finite() {
            return None;
        }
        dco.push(delta);
    }

    let flag = raw.int("flag");
    let invert_vg = flag & INVERT_VGROUP != 0;
    let dynamic = flag & DYNAMIC_BIND != 0;
    let defgrp_name = raw.string("defgrp_name");
    let group_idx = if defgrp_name.is_empty() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|g| g == defgrp_name)
            .and_then(|i| u32::try_from(i).ok())
    };
    if !defgrp_name.is_empty() && group_idx.is_none() && invert_vg {
        // Missing group with invert_vgroup behaves as fac = 1.0 in Blender ONLY when dvert is null;
        // when dvert is non-null and defgrp_index == -1,MOD_get_vgroup sets dvert = nullptr!
    }

    let mut out = mesh.clone();
    out.normals.clear();
    out.custom_normals = None;

    if dynamic {
        let dynverts_bytes = raw.data("dynverts")?;
        let dyngrid_bytes = raw.data("dyngrid")?;
        let dyninf_bytes = raw.data("dyninfluences")?;
        let size = i32::try_from(raw.int("dyngridsize")).ok()?;
        if size <= 0 {
            return None;
        }
        let size_u = size as usize;
        let total_cells = size_u.checked_mul(size_u)?.checked_mul(size_u)?;
        if dynverts_bytes.len() < verts_num.checked_mul(4)?
            || dyngrid_bytes.len() < total_cells.checked_mul(8)?
        {
            return None;
        }
        let cellmin = Vec3::from(raw.floats::<3>("dyncellmin"));
        let cellwidth = raw.float("dyncellwidth");
        if !cellmin.is_finite() || !cellwidth.is_finite() || cellwidth <= 0.0 {
            return None;
        }
        super::charge(remaining, verts_num.saturating_mul(8)).ok()?;

        for (iter, pos_slot) in out.positions.iter_mut().enumerate() {
            if read_i32(dynverts_bytes, iter * 4)? == 0 {
                continue;
            }
            let mut fac = 1.0f32;
            if let Some(g) = group_idx {
                let w = out
                    .weights
                    .get(iter)
                    .and_then(|list| list.iter().find(|&&(idx, _)| idx == g).map(|&(_, w)| w))
                    .unwrap_or(0.0);
                fac = if invert_vg { 1.0 - w } else { w };
                if fac <= 0.0 {
                    continue;
                }
            }
            let vec = cagemat.transform_point3(Vec3::from(*pos_slot));
            let gridvec = (vec - cellmin - Vec3::splat(cellwidth * 0.5)) / cellwidth;
            let ix = gridvec.x as i32;
            let iy = gridvec.y as i32;
            let iz = gridvec.z as i32;
            let dx = gridvec.x - ix as f32;
            let dy = gridvec.y - iy as f32;
            let dz = gridvec.z - iz as f32;
            let mut co = Vec3::ZERO;
            let mut totweight = 0.0f32;
            for corner in 0..8 {
                let (mut x, wx) = if corner & 1 != 0 {
                    (ix + 1, dx)
                } else {
                    (ix, 1.0 - dx)
                };
                let (mut y, wy) = if corner & 2 != 0 {
                    (iy + 1, dy)
                } else {
                    (iy, 1.0 - dy)
                };
                let (mut z, wz) = if corner & 4 != 0 {
                    (iz + 1, dz)
                } else {
                    (iz, 1.0 - dz)
                };
                x = x.clamp(0, size - 1);
                y = y.clamp(0, size - 1);
                z = z.clamp(0, size - 1);
                let cell_idx =
                    (x as usize) + (y as usize) * size_u + (z as usize) * size_u * size_u;
                let weight = wx * wy * wz;
                let cell_off = usize::try_from(read_i32(dyngrid_bytes, cell_idx * 8)?).ok()?;
                let cell_num = usize::try_from(read_i32(dyngrid_bytes, cell_idx * 8 + 4)?).ok()?;
                for j in 0..cell_num {
                    let inf_byte = (cell_off.checked_add(j)?).checked_mul(8)?;
                    let v_idx = usize::try_from(read_i32(dyninf_bytes, inf_byte)?).ok()?;
                    let inf_w = read_f32(dyninf_bytes, inf_byte + 4)?;
                    let cw = weight * inf_w;
                    co += *dco.get(v_idx)? * cw;
                    totweight += cw;
                }
            }
            if totweight > 0.0 {
                let delta = icagemat * (co * (fac / totweight));
                let updated = Vec3::from(*pos_slot) + delta;
                if !updated.is_finite() {
                    return None;
                }
                *pos_slot = updated.to_array();
            }
        }
        return Some(out);
    }

    if let (Some(off_bytes), Some(inf_bytes)) =
        (raw.data("bindoffsets"), raw.data("bindinfluences"))
    {
        if off_bytes.len() < (verts_num + 1).checked_mul(4)? {
            return None;
        }
        super::charge(remaining, inf_bytes.len() / 8 + verts_num).ok()?;
        for (iter, pos_slot) in out.positions.iter_mut().enumerate() {
            let mut fac = 1.0f32;
            if let Some(g) = group_idx {
                let w = out
                    .weights
                    .get(iter)
                    .and_then(|list| list.iter().find(|&&(idx, _)| idx == g).map(|&(_, w)| w))
                    .unwrap_or(0.0);
                fac = if invert_vg { 1.0 - w } else { w };
                if fac <= 0.0 {
                    continue;
                }
            }
            let start = usize::try_from(read_i32(off_bytes, iter * 4)?).ok()?;
            let end = usize::try_from(read_i32(off_bytes, (iter + 1) * 4)?).ok()?;
            if start > end || end.checked_mul(8)? > inf_bytes.len() {
                return None;
            }
            let mut co = Vec3::ZERO;
            let mut totweight = 0.0f32;
            for a in start..end {
                let v_idx = usize::try_from(read_i32(inf_bytes, a * 8)?).ok()?;
                let w = read_f32(inf_bytes, a * 8 + 4)?;
                co += *dco.get(v_idx)? * w;
                totweight += w;
            }
            if totweight > 0.0 {
                let delta = icagemat * (co * (fac / totweight));
                let updated = Vec3::from(*pos_slot) + delta;
                if !updated.is_finite() {
                    return None;
                }
                *pos_slot = updated.to_array();
            }
        }
        return Some(out);
    }

    // Legacy pre-compact bindweights matrix fallback (`BKE_modifier_mdef_compact_influences`).
    let bw_bytes = raw.data("bindweights")?;
    let total_bw = verts_num.checked_mul(cage_verts_num)?;
    if bw_bytes.len() < total_bw.checked_mul(4)? {
        return None;
    }
    super::charge(remaining, total_bw).ok()?;
    for (iter, pos_slot) in out.positions.iter_mut().enumerate() {
        let mut fac = 1.0f32;
        if let Some(g) = group_idx {
            let w = out
                .weights
                .get(iter)
                .and_then(|list| list.iter().find(|&&(idx, _)| idx == g).map(|&(_, w)| w))
                .unwrap_or(0.0);
            fac = if invert_vg { 1.0 - w } else { w };
            if fac <= 0.0 {
                continue;
            }
        }
        let row_base = iter * cage_verts_num;
        let mut tot = 0.0f32;
        for a in 0..cage_verts_num {
            let w = read_f32(bw_bytes, (row_base + a) * 4)?;
            if w > MIN_INFLUENCE {
                tot += w;
            }
        }
        if tot <= 0.0 {
            continue;
        }
        let mut co = Vec3::ZERO;
        let mut totweight = 0.0f32;
        for (a, &delta) in dco.iter().enumerate() {
            let w = read_f32(bw_bytes, (row_base + a) * 4)?;
            if w > MIN_INFLUENCE {
                let nw = w / tot;
                co += delta * nw;
                totweight += nw;
            }
        }
        if totweight > 0.0 {
            let delta = icagemat * (co * (fac / totweight));
            let updated = Vec3::from(*pos_slot) + delta;
            if !updated.is_finite() {
                return None;
            }
            *pos_slot = updated.to_array();
        }
    }
    Some(out)
}
