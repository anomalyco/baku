//! Bulk mesh instance clouds (`BAINST01`) and native point clouds (`BAPCLD02`)
//! for engine-backed scenes.

use super::{BA_OBJ_MESH, BA_OBJ_POINTCLOUD, EngineCtx, object_kind_code, read_id_name, shim_err};
use crate::{Result, invalid};
use ba_core::dom::{Handle, Kind, MeshAttributeType, MeshAttributeValues};
use glam::{Mat3, Quat};

/// Slice lengths at or above this threshold validate geometry/attributes in parallel.
const PARALLEL_THRESHOLD: usize = 65_536;

fn dom<T>(result: ba_core::dom::Result<T>) -> Result<T> {
    result.map_err(shim_err)
}

fn all_finite(values: &[f32]) -> bool {
    if values.len() >= PARALLEL_THRESHOLD {
        use rayon::prelude::*;
        values.par_iter().all(|value| value.is_finite())
    } else {
        values.iter().all(|value| value.is_finite())
    }
}

fn all_finite_non_negative(values: &[f32]) -> bool {
    if values.len() >= PARALLEL_THRESHOLD {
        use rayon::prelude::*;
        values
            .par_iter()
            .all(|value| value.is_finite() && *value >= 0.0)
    } else {
        values
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
    }
}

/// Blender's XYZ Euler rotation matrix in standard column-vector layout:
/// `Rz * Ry * Rx`.
fn euler_xyz_matrix(rot: [f32; 3]) -> Mat3 {
    let (ti, tj, th) = (f64::from(rot[0]), f64::from(rot[1]), f64::from(rot[2]));
    let (si, ci) = ti.sin_cos();
    let (sj, cj) = tj.sin_cos();
    let (sh, ch) = th.sin_cos();
    Mat3::from_cols_array(&[
        (cj * ch) as f32,
        (cj * sh) as f32,
        (-sj) as f32,
        (sj * si * ch - ci * sh) as f32,
        (sj * si * sh + ci * ch) as f32,
        (cj * si) as f32,
        (sj * ci * ch + si * sh) as f32,
        (sj * ci * sh - si * ch) as f32,
        (cj * ci) as f32,
    ])
}

/// Compose packed local-space row-major 3x4 affine transforms from positions,
/// optional rotations and optional scales.
pub(crate) fn compose_transforms(
    positions: &[[f32; 3]],
    rotations: &[f32],
    rot_mode: u32,
    scales: &[f32],
    scale_stride: u32,
) -> Result<Vec<[f32; 12]>> {
    if rot_mode > 1 {
        return Err(invalid(
            "rotation mode must be 0 (XYZ Euler) or 1 (quaternion)",
        ));
    }
    if !matches!(scale_stride, 0 | 1 | 3) {
        return Err(invalid("scale stride must be 0, 1 or 3"));
    }
    let count = positions.len();
    if !all_finite(positions.as_flattened()) {
        return Err(invalid("instance positions must be finite"));
    }
    if !rotations.is_empty() {
        let width = if rot_mode == 0 { 3 } else { 4 };
        let expected = count
            .checked_mul(width)
            .ok_or_else(|| invalid("instance rotation overflow"))?;
        if rotations.len() != expected {
            return Err(invalid(
                "instance rotations must have one tuple per position",
            ));
        }
        if !all_finite(rotations) {
            return Err(invalid("instance rotations must be finite"));
        }
    }
    let scale_stride = if scales.is_empty() { 0 } else { scale_stride };
    if scale_stride != 0 {
        let expected = count
            .checked_mul(scale_stride as usize)
            .ok_or_else(|| invalid("instance scale overflow"))?;
        if scales.len() != expected {
            return Err(invalid(
                "instance scales must have one value or triple per position",
            ));
        }
        if !all_finite(scales) {
            return Err(invalid("instance scales must be finite"));
        }
    }
    let compose = |index: usize, position: [f32; 3]| -> Result<[f32; 12]> {
        let rotation = if rotations.is_empty() {
            Mat3::IDENTITY
        } else if rot_mode == 0 {
            let offset = index * 3;
            euler_xyz_matrix([
                rotations[offset],
                rotations[offset + 1],
                rotations[offset + 2],
            ])
        } else {
            let offset = index * 4;
            let quat = Quat::from_xyzw(
                rotations[offset],
                rotations[offset + 1],
                rotations[offset + 2],
                rotations[offset + 3],
            );
            if !quat.is_finite() {
                return Err(invalid("instance quaternion must be finite"));
            }
            let length = quat.length();
            if !length.is_finite() || length <= 0.0 {
                return Err(invalid("instance quaternion must be non-zero"));
            }
            Mat3::from_quat(quat / length)
        };
        let scale = match scale_stride {
            0 => [1.0f32; 3],
            1 => {
                let value = scales[index];
                [value, value, value]
            }
            _ => {
                let offset = index * 3;
                [scales[offset], scales[offset + 1], scales[offset + 2]]
            }
        };
        let columns = rotation.to_cols_array_2d();
        Ok([
            columns[0][0] * scale[0],
            columns[1][0] * scale[1],
            columns[2][0] * scale[2],
            position[0],
            columns[0][1] * scale[0],
            columns[1][1] * scale[1],
            columns[2][1] * scale[2],
            position[1],
            columns[0][2] * scale[0],
            columns[1][2] * scale[1],
            columns[2][2] * scale[2],
            position[2],
        ])
    };
    let transforms: Vec<[f32; 12]> = if count >= PARALLEL_THRESHOLD {
        use rayon::prelude::*;
        positions
            .par_iter()
            .enumerate()
            .map(|(index, &position)| compose(index, position))
            .collect::<Result<Vec<_>>>()?
    } else {
        positions
            .iter()
            .enumerate()
            .map(|(index, &position)| compose(index, position))
            .collect::<Result<Vec<_>>>()?
    };
    Ok(transforms)
}

fn mesh_prototype(ctx: &EngineCtx<'_>, id: u32) -> Result<(String, String)> {
    let object = ctx.resolve_object(id)?;
    if object_kind_code(ctx.engine, object) != BA_OBJ_MESH {
        return Err(invalid(&format!("object {id} is not a mesh prototype")));
    }
    let data = dom(ctx.engine.ptr(object, "data"))?
        .ok_or_else(|| invalid(&format!("object {id} has no mesh data")))?;
    if dom(ctx.engine.kind(data))? != Kind::Mesh {
        return Err(invalid(&format!("object {id} is not a mesh prototype")));
    }
    Ok((
        read_id_name(ctx.engine, object),
        read_id_name(ctx.engine, data),
    ))
}

pub(crate) fn create_instances(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    prototype: u32,
    transforms: &[[f32; 12]],
) -> Result<u32> {
    if transforms.len() > i32::MAX as usize {
        return Err(invalid("instance count exceeds limit"));
    }
    if !all_finite(transforms.as_flattened()) {
        return Err(invalid("instance transforms must be finite"));
    }
    let (prototype_object, prototype_mesh) = mesh_prototype(ctx, prototype)?;
    let mut inner: Option<Result<Handle>> = None;
    let deferred = ctx.engine.defer_evaluation(|engine| {
        let res = (|| {
            let cloud = dom(engine.create(Kind::PointCloud, name))?;
            dom(engine.instance_cloud_upload(
                cloud,
                &prototype_object,
                Some(&prototype_mesh),
                transforms,
            ))?;
            dom(engine.create_object(name, Some(cloud)))
        })();
        inner = Some(res);
        Ok(())
    });
    let object = inner.unwrap_or_else(|| Err(invalid("failed to create instance cloud object")))?;
    dom(deferred)?;
    ctx.mark_edited();
    Ok(ctx.intern_object(object))
}

pub(crate) fn create_point_cloud(
    ctx: &mut EngineCtx<'_>,
    name: &str,
    positions: &[[f32; 3]],
    radii: &[f32],
) -> Result<u32> {
    if positions.len() != radii.len() {
        return Err(invalid(
            "point cloud positions are xyz triples with one radius per point",
        ));
    }
    if positions.len() > i32::MAX as usize {
        return Err(invalid("point cloud count exceeds limit"));
    }
    if !all_finite(positions.as_flattened()) {
        return Err(invalid("point positions must be finite"));
    }
    if !all_finite_non_negative(radii) {
        return Err(invalid("point radii must be finite and non-negative"));
    }
    let mut inner: Option<Result<Handle>> = None;
    let deferred = ctx.engine.defer_evaluation(|engine| {
        let res = (|| {
            let cloud = dom(engine.create(Kind::PointCloud, name))?;
            dom(engine.pointcloud_upload_points(cloud, positions, radii))?;
            dom(engine.create_object(name, Some(cloud)))
        })();
        inner = Some(res);
        Ok(())
    });
    let object = inner.unwrap_or_else(|| Err(invalid("failed to create point cloud object")))?;
    dom(deferred)?;
    ctx.mark_edited();
    Ok(ctx.intern_object(object))
}

fn resolve_point_cloud(ctx: &EngineCtx<'_>, id: u32) -> Result<Handle> {
    let object = ctx.resolve_object(id)?;
    if object_kind_code(ctx.engine, object) != BA_OBJ_POINTCLOUD {
        return Err(invalid(&format!("object {id} is not a point cloud object")));
    }
    let data = dom(ctx.engine.ptr(object, "data"))?
        .ok_or_else(|| invalid(&format!("object {id} has no point cloud data")))?;
    if dom(ctx.engine.kind(data))? != Kind::PointCloud {
        return Err(invalid(&format!("object {id} is not a point cloud object")));
    }
    Ok(data)
}

pub(crate) fn set_attribute(
    ctx: &mut EngineCtx<'_>,
    id: u32,
    name: &str,
    components: u32,
    data: &[f32],
) -> Result {
    let ty = match components {
        1 => MeshAttributeType::Float,
        3 => MeshAttributeType::FloatVector,
        4 => MeshAttributeType::FloatColor,
        _ => return Err(invalid("attribute tuple count or width")),
    };
    if name.is_empty() {
        return Err(invalid("attribute name must not be empty"));
    }
    if !all_finite(data) {
        return Err(invalid("nonfinite attribute"));
    }
    let cloud = resolve_point_cloud(ctx, id)?;
    let count = dom(ctx.engine.pointcloud_point_count(cloud))?;
    let expected = count
        .checked_mul(components as usize)
        .ok_or_else(|| invalid("attribute overflow"))?;
    if data.len() != expected {
        return Err(invalid("attribute tuple count or width"));
    }
    dom(ctx
        .engine
        .pointcloud_set_attribute(cloud, name, ty, MeshAttributeValues::Floats(data)))?;
    ctx.mark_edited();
    Ok(())
}

pub(crate) fn set_instance_ids(ctx: &mut EngineCtx<'_>, id: u32, ids: &[u32]) -> Result {
    let cloud = resolve_point_cloud(ctx, id)?;
    if !ctx.engine.is_instance_cloud(cloud) {
        return Err(invalid("object is not an instance cloud"));
    }
    let count = dom(ctx.engine.pointcloud_point_count(cloud))?;
    if ids.len() != count {
        return Err(invalid("instance id count does not match instance count"));
    }
    let values = bytemuck::cast_slice::<u32, i32>(ids);
    dom(ctx.engine.pointcloud_set_attribute(
        cloud,
        "random_id",
        MeshAttributeType::Int,
        MeshAttributeValues::Ints(values),
    ))?;
    ctx.mark_edited();
    Ok(())
}
